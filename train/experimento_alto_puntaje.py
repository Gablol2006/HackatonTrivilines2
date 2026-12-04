"""
Experimento de Alto Puntaje — Hackathon IA PUCP 2026 (ChacraEscudo 3K)
Pipeline GPU rapido y fuertemente regularizado (sin fuga de datos):
  1) Baseline 1: Climatologia por hora (score = 0.0000)
  2) Baseline 2: Starter Notebook Net (medido en vivo sobre el mismo val)
  3) Familia ML (MultiScaleRidge): PCA sinoptico + gradientes GFS + armonicos
  4) Familia DL-1 (RegAnomNet): ResNet dilatada regularizada sobre anomalia clim_trn[h]
  5) Familia DL-2 (3x RegDirectGFSNet): Adaptacion estacional directa sobre GFS+DEM,
     ponderacion temporal suave dentro de trn (0.55->1.45), mapa estatico compacto (6 ch),
     Dropout2d(0.12), ruido gaussiano (0.02) y cabezales separados Thermo/Wind.
  6) Ensamble Final calibrado en inner_val (sin tocar val).
"""
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA

RAIZ = Path(__file__).resolve().parent.parent
DATA_DIR = RAIZ / "data"
OUT_PATH = Path(__file__).resolve().parent / "ultimo_puntaje.txt"
VARS = ["RH", "T", "U", "V"]


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hour_of(times):
    return np.array([int(str(k)[-2:]) for k in times], dtype=np.int64)


def climatology(Y, times):
    h = hour_of(times)
    return np.stack([Y[h == k].mean(axis=0, dtype=np.float64) for k in range(24)], axis=0).astype(np.float32)


def compute_score(pred, true, clim_rmse_ref):
    pred_f64 = pred.astype(np.float64)
    true_f64 = true.astype(np.float64)
    rmse = np.sqrt(((pred_f64 - true_f64) ** 2).mean(axis=(0, 1, 2)))
    per_var_skill = 1.0 - rmse / clim_rmse_ref.astype(np.float64)
    score = float(per_var_skill.mean())
    return score, {v: round(float(r), 4) for v, r in zip(VARS, rmse)}, {
        v: round(float(s), 4) for v, s in zip(VARS, per_var_skill)
    }


def add_physical_channels(X):
    """(N, 17, 13, 4) -> (N, 17, 13, 6): RH, T, U, V, W, e_vapor."""
    rh = np.clip(X[..., 0], 1.0, 100.0)
    t_k = X[..., 1]
    u = X[..., 2]
    v = X[..., 3]
    w = np.sqrt(u * u + v * v)
    t_c = t_k - 273.15
    es = 6.112 * np.exp(17.67 * t_c / np.maximum(t_c + 243.5, 50.0))
    e_vap = (rh / 100.0) * es
    return np.stack([rh, t_k, u, v, w, e_vap], axis=-1).astype(np.float32)


def build_symmetric_windows(X_phys, times, lags=(-6, -3, -2, -1, 0, 1, 2, 3, 6)):
    ts = [datetime.strptime(str(k), "%Y%m%d%H") for k in times]
    pos = {k: i for i, k in enumerate(ts)}
    n = len(X_phys)
    out = np.empty((n, len(lags)) + X_phys.shape[1:], dtype=np.float32)
    for i, t in enumerate(ts):
        for j, lag in enumerate(lags):
            idx = pos.get(t + timedelta(hours=lag), None)
            if idx is None:
                step = -1 if lag < 0 else 1
                cur = lag
                while cur != 0 and idx is None:
                    cur -= step
                    idx = pos.get(t + timedelta(hours=cur), None)
            out[i, j] = X_phys[idx if idx is not None else i]
    return out


def build_causal_windows(X, times):
    """Ventana [t-2, t-1, t] exacta del starter_notebook para medir Baseline 2."""
    ts = [datetime.strptime(str(k), "%Y%m%d%H") for k in times]
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), 3) + X.shape[1:], dtype=np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate([2, 1, 0]):
            idx = pos.get(k - timedelta(hours=lag), None)
            out[i, j] = X[idx] if idx is not None else X[i]
    return out


def bilinear_interp_gfs_to_wrf(W_phys, gfs_lats, gfs_lons, wrf_lats, wrf_lons):
    lat_asc = gfs_lats[::-1]
    Xs = W_phys[:, :, ::-1, :, :]
    fi = np.interp(wrf_lats, lat_asc, np.arange(len(lat_asc)))
    fj = np.interp(wrf_lons, gfs_lons, np.arange(len(gfs_lons)))
    i0 = np.clip(np.floor(fi).astype(int), 0, len(lat_asc) - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, len(gfs_lons) - 2)
    di = (fi - i0)[None, None, :, None, None]
    dj = (fj - j0)[None, None, None, :, None]

    A = Xs[:, :, i0][:, :, :, j0]
    B = Xs[:, :, i0][:, :, :, j0 + 1]
    C = Xs[:, :, i0 + 1][:, :, :, j0]
    D = Xs[:, :, i0 + 1][:, :, :, j0 + 1]
    return ((A * (1 - dj) + B * dj) * (1 - di) + (C * (1 - dj) + D * dj) * di).astype(np.float32)


def gfs_spatial_gradients(W_phys):
    t0 = W_phys[:, 4, :, :, :4]
    gx = np.gradient(t0, axis=2)
    gy = np.gradient(t0, axis=1)
    return np.concatenate([gx, gy], axis=-1).astype(np.float32)


def smooth_2d(a, k):
    p = k // 2
    ap = np.pad(a, p, mode="edge")
    out = np.zeros_like(a, dtype=np.float32)
    for di in range(k):
        for dj in range(k):
            out += ap[di : di + a.shape[0], dj : dj + a.shape[1]]
    return out / float(k * k)


def build_topo_bank(st):
    dem = st["dem"].astype(np.float32)
    wlat = st["wrf_lats"].astype(np.float32)
    wlon = st["wrf_lons"].astype(np.float32)

    dem_mean = float(dem.mean(dtype=np.float64))
    dem_std = float(dem.std(dtype=np.float64)) + 1e-6
    dem_norm = (dem - dem_mean) / dem_std
    tpi3 = (dem - smooth_2d(dem, 3)) / 100.0
    dem_smooth9 = smooth_2d(dem, 9)
    tpi9 = (dem - dem_smooth9) / 300.0
    tpi17 = (dem - smooth_2d(dem, 17)) / 500.0

    dz_dy, dz_dx = np.gradient(dem, 3000.0)
    dz_dx = (dz_dx * 10.0).astype(np.float32)
    dz_dy = (dz_dy * 10.0).astype(np.float32)
    slope = np.sqrt(dz_dx ** 2 + dz_dy ** 2).astype(np.float32)
    lap = (smooth_2d(dem, 3) - dem) / 100.0

    lat_grid, lon_grid = np.meshgrid(
        (wlat - float(wlat.mean(dtype=np.float64))) / (float(wlat.std(dtype=np.float64)) + 1e-6),
        (wlon - float(wlon.mean(dtype=np.float64))) / (float(wlon.std(dtype=np.float64)) + 1e-6),
        indexing="ij",
    )
    bank = np.stack(
        [dem_norm, tpi3, tpi9, tpi17, dz_dx, dz_dy, slope, lap, lat_grid, lon_grid],
        axis=0,
    ).astype(np.float32)
    return bank, dz_dx, dz_dy, (dem - dem_smooth9).astype(np.float32)


def harmonic_features(times):
    h = hour_of(times).astype(np.float32)
    feats = []
    for k in (1, 2, 3):
        ang = 2.0 * np.pi * k * h / 24.0
        feats.append(np.sin(ang))
        feats.append(np.cos(ang))
    return np.stack(feats, axis=1).astype(np.float32)


def eval_starter_baseline(X_trn, Y_trn, t_trn, X_val, Y_val, t_val, clim_trn, clim_rmse_val, anom_sd, st, dev):
    """Mide exactamente el Baseline 2 (Net de starter_notebook.ipynb) en el mismo corte val."""
    set_seed(0)
    W_trn = build_causal_windows(X_trn, t_trn)
    W_val = build_causal_windows(X_val, t_val)
    mu_x = X_trn.mean((0, 1, 2), dtype=np.float64).astype(np.float32)
    sd_x = X_trn.std((0, 1, 2), dtype=np.float64).astype(np.float32)

    glat, glon = st["gfs_lats"], st["gfs_lons"]
    wlat, wlon = st["wrf_lats"], st["wrf_lons"]
    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
    dem = st["dem"].astype(np.float32)
    DEM = torch.tensor((dem - float(dem.mean(dtype=np.float64))) / float(dem.std(dtype=np.float64)), dtype=torch.float32, device=dev)[None, None]

    class StarterNet(nn.Module):
        def __init__(self, w=64):
            super().__init__()
            self.enc = nn.Sequential(nn.Conv2d(14, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
            self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
            self.dec = nn.Sequential(nn.Conv2d(w + 9, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 4, 1))

        def forward(self, x, h):
            B = x.shape[0]
            x = x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
            ang = 2 * np.pi * h / 24.0
            hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
            f = self.enc(torch.cat([x, hh], 1))
            f = F.grid_sample(f, GRID.expand(B, -1, -1, -1), align_corners=True)
            f = torch.cat([f, DEM.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
            return self.dec(f).permute(0, 2, 3, 1)

    CLIM = torch.tensor(clim_trn, dtype=torch.float32, device=dev)
    ASD = torch.tensor(anom_sd, dtype=torch.float32, device=dev)
    Xt = torch.tensor((W_trn - mu_x) / sd_x, dtype=torch.float32, device=dev)
    Ht = torch.tensor(hour_of(t_trn), dtype=torch.long, device=dev)
    Yt = torch.tensor(Y_trn, dtype=torch.float32, device=dev)
    Xv = torch.tensor((W_val - mu_x) / sd_x, dtype=torch.float32, device=dev)
    Hv = torch.tensor(hour_of(t_val), dtype=torch.long, device=dev)

    model = StarterNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    EPOCHS = 25
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * int(np.ceil(len(Xt) / 32)))
    N = len(Xt)
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, 32):
            b = perm[s : s + 32]
            y = (Yt[b] - CLIM[Ht[b]]) / ASD
            loss = F.mse_loss(model(Xt[b], Ht[b].float()), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    with torch.no_grad():
        pred_val = (CLIM[Hv] + model(Xv, Hv.float()) * ASD).cpu().numpy()
    sc, rmse_d, _ = compute_score(pred_val, Y_val, clim_rmse_val)
    del Xt, Ht, Yt, Xv, Hv, model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return sc, rmse_d


class MultiScaleRidge:
    def __init__(self, n_pca=16, alphas=(1000.0, 3000.0, 10000.0, 30000.0)):
        self.n_pca = n_pca
        self.alphas = alphas
        self.pca = None
        self.mu_glob = None
        self.sd_glob = None
        self.mu_loc = None
        self.sd_loc = None
        self.W_per_var = None
        self.best_alphas = None

    def _extract_features(self, W_gfs, W_wrf, G_wrf, times, fit_stats=False):
        W3_gfs = W_gfs[:, 3:6]
        W3_wrf = W_wrf[:, 3:6]
        N = W3_gfs.shape[0]

        gfs_flat = W3_gfs.reshape(N, -1)
        if fit_stats:
            self.mu_glob = gfs_flat.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            self.sd_glob = gfs_flat.std(axis=0, keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
            gfs_z = (gfs_flat - self.mu_glob) / self.sd_glob
            self.pca = PCA(n_components=self.n_pca, random_state=42)
            pcs = self.pca.fit_transform(gfs_z).astype(np.float32)
        else:
            gfs_z = (gfs_flat - self.mu_glob) / self.sd_glob
            pcs = self.pca.transform(gfs_z).astype(np.float32)

        harm = harmonic_features(times)
        inter_glob = (harm[:, :2, None] * pcs[:, None, :4]).reshape(N, -1)
        F_glob = np.concatenate([np.ones((N, 1), dtype=np.float32), harm, pcs, inter_glob], axis=1)

        loc_base = np.transpose(W3_wrf, (0, 2, 3, 1, 4)).reshape(N, 2450, 18)
        d_prev = loc_base[:, :, 6:12] - loc_base[:, :, 0:6]
        d_next = loc_base[:, :, 12:18] - loc_base[:, :, 6:12]
        grad_loc = G_wrf.reshape(N, 2450, 8)
        loc_raw = np.concatenate([loc_base, d_prev, d_next, grad_loc], axis=2)

        if fit_stats:
            self.mu_loc = loc_raw.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            self.sd_loc = loc_raw.std(axis=0, keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
        loc_z = (loc_raw - self.mu_loc) / self.sd_loc
        loc_t0_4 = loc_z[:, :, 6:10]
        inter_loc = (harm[:, :2, None, None] * loc_t0_4[:, None, :, :]).transpose(0, 2, 1, 3).reshape(N, 2450, 8)
        F_loc = np.concatenate([loc_z, inter_loc], axis=2).astype(np.float32)
        return F_glob, F_loc

    def _build_normal_eq(self, F_glob, F_loc, Y_anom):
        N, P, L = F_loc.shape
        G = F_glob.shape[1]
        D = G + L
        dev = "cuda" if torch.cuda.is_available() else "cpu"

        Fg = torch.tensor(F_glob, dtype=torch.float32, device=dev)
        Fl = torch.tensor(F_loc, dtype=torch.float32, device=dev)
        Yt = torch.tensor(Y_anom, dtype=torch.float32, device=dev)

        GG = Fg.T @ Fg
        Fl_p = Fl.permute(1, 0, 2)
        GL = torch.einsum("ng,pnl->pgl", Fg, Fl_p)
        LL = torch.bmm(Fl_p.transpose(1, 2), Fl_p)

        XtX = torch.empty((P, D, D), dtype=torch.float32, device=dev)
        XtX[:, :G, :G] = GG.unsqueeze(0)
        XtX[:, :G, G:] = GL
        XtX[:, G:, :G] = GL.transpose(1, 2)
        XtX[:, G:, G:] = LL

        GY = torch.einsum("ng,npk->pgk", Fg, Yt)
        LY = torch.bmm(Fl_p.transpose(1, 2), Yt.permute(1, 0, 2))
        XtY = torch.cat([GY, LY], dim=1)
        return XtX, XtY

    def _solve_from_normal(self, XtX, XtY, alpha_list):
        P, D, _ = XtX.shape
        dev = XtX.device
        eye = torch.eye(D, dtype=torch.float32, device=dev)
        eye[0, 0] = 0.0
        weights = []
        for k in range(4):
            A = XtX + alpha_list[k] * eye.unsqueeze(0)
            W_k = torch.linalg.solve(A, XtY[:, :, k : k + 1]).squeeze(-1)
            weights.append(W_k.cpu())
        return weights

    def _predict_with_weights(self, F_glob, F_loc, weights_by_var):
        N, P, _ = F_loc.shape
        G = F_glob.shape[1]
        out = np.empty((N, P, 4), dtype=np.float32)
        Fg = torch.tensor(F_glob, dtype=torch.float32)
        Fl = torch.tensor(F_loc, dtype=torch.float32)
        for k in range(4):
            W_k = weights_by_var[k]
            pred_g = Fg @ W_k[:, :G].T
            pred_l = torch.einsum("npl,pl->np", Fl, W_k[:, G:])
            out[:, :, k] = (pred_g + pred_l).numpy()
        return out

    def fit_and_tune(self, W_gfs_trn, W_wrf_trn, G_wrf_trn, times_trn, Y_trn, inner_trn_mask, inner_val_mask, clim_inner, clim_trn, anom_sd):
        h_trn = hour_of(times_trn)
        Fg_in, Fl_in = self._extract_features(
            W_gfs_trn[inner_trn_mask], W_wrf_trn[inner_trn_mask], G_wrf_trn[inner_trn_mask], times_trn[inner_trn_mask], fit_stats=True
        )
        Fg_iv, Fl_iv = self._extract_features(
            W_gfs_trn[inner_val_mask], W_wrf_trn[inner_val_mask], G_wrf_trn[inner_val_mask], times_trn[inner_val_mask], fit_stats=False
        )

        Y_in_anom = ((Y_trn[inner_trn_mask] - clim_inner[h_trn[inner_trn_mask]]) / anom_sd).reshape(-1, 2450, 4)
        Y_iv_true = Y_trn[inner_val_mask]
        clim_iv = clim_inner[h_trn[inner_val_mask]]

        XtX_in, XtY_in = self._build_normal_eq(Fg_in, Fl_in, Y_in_anom)
        best_alphas = [self.alphas[0]] * 4
        best_rmses = [1e9] * 4

        for a in self.alphas:
            ws = self._solve_from_normal(XtX_in, XtY_in, [a, a, a, a])
            pred_all = self._predict_with_weights(Fg_iv, Fl_iv, ws).reshape(-1, 70, 35, 4)
            for k in range(4):
                pred_phys = clim_iv[:, :, :, k] + pred_all[:, :, :, k] * anom_sd[k]
                rmse = float(np.sqrt(((pred_phys.astype(np.float64) - Y_iv_true[:, :, :, k].astype(np.float64)) ** 2).mean()))
                if rmse < best_rmses[k]:
                    best_rmses[k] = rmse
                    best_alphas[k] = a
        self.best_alphas = best_alphas

        ws_in = self._solve_from_normal(XtX_in, XtY_in, best_alphas)
        oof_iv = clim_iv + self._predict_with_weights(Fg_iv, Fl_iv, ws_in).reshape(-1, 70, 35, 4) * anom_sd

        Fg_all, Fl_all = self._extract_features(W_gfs_trn, W_wrf_trn, G_wrf_trn, times_trn, fit_stats=True)
        Y_all_anom = ((Y_trn - clim_trn[h_trn]) / anom_sd).reshape(-1, 2450, 4)
        XtX_all, XtY_all = self._build_normal_eq(Fg_all, Fl_all, Y_all_anom)
        self.W_per_var = self._solve_from_normal(XtX_all, XtY_all, best_alphas)

        return oof_iv

    def predict(self, W_gfs, W_wrf, G_wrf, times, clim_trn, anom_sd):
        Fg, Fl = self._extract_features(W_gfs, W_wrf, G_wrf, times, fit_stats=False)
        pred_anom = self._predict_with_weights(Fg, Fl, self.W_per_var).reshape(-1, 70, 35, 4)
        out = clim_trn[hour_of(times)] + pred_anom * anom_sd
        out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
        return out
class SEBlock(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, max(4, ch // r), 1),
            nn.GELU(),
            nn.Conv2d(max(4, ch // r), ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class DilatedResBlock(nn.Module):
    def __init__(self, ch, dilation=1, dropout=0.12):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.se = SEBlock(ch)

    def forward(self, x):
        return F.gelu(x + self.se(self.block(x)))


class SynopticAttention(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, 17 * 13, dim) * 0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim * 2, dim))

    def forward(self, x):
        B, C, H, W = x.shape
        tok = x.flatten(2).transpose(1, 2) + self.pos
        h = self.norm1(tok)
        tok = tok + self.attn(h, h, h, need_weights=False)[0]
        tok = tok + self.ffn(self.norm2(tok))
        return tok.transpose(1, 2).reshape(B, C, H, W)


class RegFastAndesNet(nn.Module):
    """
    Arquitectura compacta y fuertemente regularizada:
      - Encoder 17x13 con atencion sinoptica (221 nodos)
      - grid_sample a 70x35 + banco topografico (10 ch) + interacciones viento-relieve (27 ch)
      - Mapa estatico compacto (6 ch) para evitar memorizacion espacial
      - Decoder multi-escala dilatado (dilation 1, 2, 4) con cabezales separados Thermo/Wind
    """

    def __init__(self, n_lags=9, in_wrf_ch=27, topo_ch=10, w=64, direct_mode=True):
        super().__init__()
        self.direct_mode = direct_mode
        in_gfs_ch = n_lags * 6 + 6
        self.enc_gfs = nn.Sequential(
            nn.Conv2d(in_gfs_ch, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            DilatedResBlock(w, dilation=1, dropout=0.08),
            SynopticAttention(w, heads=4),
        )
        self.static_emb = nn.Parameter(torch.zeros(1, 6, 70, 35))
        self.hour_proj = nn.Linear(6, 6)

        in_fine = w + in_wrf_ch + topo_ch + 6
        self.stem = nn.Sequential(nn.Conv2d(in_fine, w, 1, bias=False), nn.BatchNorm2d(w), nn.GELU())
        self.res1 = DilatedResBlock(w, dilation=1, dropout=0.12)
        self.res2 = DilatedResBlock(w, dilation=2, dropout=0.12)
        self.res3 = DilatedResBlock(w, dilation=4, dropout=0.12)

        self.head_thermo = nn.Sequential(nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 2, 1))
        self.head_wind = nn.Sequential(DilatedResBlock(w, dilation=1, dropout=0.10), nn.Conv2d(w, 2, 1))
        self.register_buffer("phys_scale", torch.tensor([15.0, 5.0, 3.0, 3.0], dtype=torch.float32))

    def forward(self, x_gfs, x_wrf, y_base, harm, grid, topo_bank):
        B = x_gfs.shape[0]
        if self.training:
            x_gfs = x_gfs + 0.02 * torch.randn_like(x_gfs)
            x_wrf = x_wrf + 0.02 * torch.randn_like(x_wrf)

        xg = x_gfs.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        hh = harm[..., None, None].expand(B, 6, 17, 13)
        f_gfs = self.enc_gfs(torch.cat([xg, hh], dim=1))
        f_up = F.grid_sample(f_gfs, grid.expand(B, -1, -1, -1), align_corners=True)

        h_gate = torch.tanh(self.hour_proj(harm))[..., None, None]
        st_mod = self.static_emb.expand(B, -1, -1, -1) * (1.0 + 0.5 * h_gate)

        h = self.stem(torch.cat([f_up, x_wrf, topo_bank.expand(B, -1, -1, -1), st_mod], dim=1))
        h = self.res1(h)
        h = self.res2(h)
        h = self.res3(h)

        out = torch.cat([self.head_thermo(h), self.head_wind(h)], dim=1).permute(0, 2, 3, 1)
        if self.direct_mode:
            return y_base + out * self.phys_scale
        return out


def prepare_wrf_tensors(W_wrf_phys, G_wrf, dz_dx, dz_dy, mu_w=None, sd_w=None):
    t0 = W_wrf_phys[:, 4]
    tm1 = W_wrf_phys[:, 3]
    tp1 = W_wrf_phys[:, 5]
    d_prev = t0 - tm1
    d_next = (tp1 - t0)[..., :4]

    oro_uplift = t0[..., 2] * dz_dx[None] + t0[..., 3] * dz_dy[None]
    oro_cross = t0[..., 2] * dz_dy[None] - t0[..., 3] * dz_dx[None]
    oro_slope = t0[..., 4] * np.sqrt(dz_dx ** 2 + dz_dy ** 2)[None]

    raw = np.concatenate(
        [t0, d_prev, d_next, oro_uplift[..., None], oro_cross[..., None], oro_slope[..., None], G_wrf],
        axis=-1,
    )
    raw = np.transpose(raw, (0, 3, 1, 2)).astype(np.float32)

    if mu_w is None:
        mu_w = raw.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
        sd_w = raw.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    norm = (raw - mu_w) / sd_w
    return norm, mu_w, sd_w


def build_gfs_base_wrf(W_wrf_phys, d_elev9):
    """Base fisica en 70x35 a partir de GFS bilineal en t=0 + correccion adiabatica DEM."""
    base = W_wrf_phys[:, 4, :, :, :4].copy()
    base[..., 1] -= 0.0065 * d_elev9[None, :, :]
    return base.astype(np.float32)


def make_temporal_weights(n, low=0.55, high=1.45):
    """Pesos lineales crecientes dentro de trn (media 1.0) para priorizar regimen de otono/invierno."""
    w = np.linspace(low, high, n, dtype=np.float32)
    return (w / w.mean(dtype=np.float64)).astype(np.float32)


def train_reg_net(
    direct_mode,
    W_gfs_trn,
    X_wrf_trn,
    harm_trn,
    Y_target,
    y_base_trn,
    sample_w,
    clim_trn_rmse,
    anom_sd,
    grid_t,
    topo_t,
    lag_indices=None,
    seed=42,
    epochs=22,
    width=64,
    batch_size=64,
):
    set_seed(seed)
    dev = grid_t.device
    use_amp = dev.type == "cuda"

    Wg = W_gfs_trn if lag_indices is None else W_gfs_trn[:, lag_indices]
    n_lags = Wg.shape[1]
    N = len(Wg)

    mu_g = Wg.mean(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_g = Wg.std(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Xg_norm = ((Wg - mu_g) / sd_g).astype(np.float32)

    Xg_t = torch.tensor(Xg_norm, dtype=torch.float32, device=dev)
    Xw_t = torch.tensor(X_wrf_trn, dtype=torch.float32, device=dev)
    Hm_t = torch.tensor(harm_trn, dtype=torch.float32, device=dev)
    Yt_t = torch.tensor(Y_target, dtype=torch.float32, device=dev)
    Wt_t = torch.tensor(sample_w, dtype=torch.float32, device=dev)
    Yb_t = torch.tensor(y_base_trn, dtype=torch.float32, device=dev) if y_base_trn is not None else None

    model = RegFastAndesNet(n_lags=n_lags, in_wrf_ch=27, topo_ch=10, w=width, direct_mode=direct_mode).to(dev)
    if direct_mode:
        var_weights = torch.tensor(1.0 / (clim_trn_rmse + 1e-6), dtype=torch.float32, device=dev)
        grad_scale = torch.tensor([15.0, 5.0, 3.0, 3.0], dtype=torch.float32, device=dev).view(1, 1, 1, 4)
    else:
        var_weights = torch.tensor(anom_sd / (clim_trn_rmse + 1e-6), dtype=torch.float32, device=dev)
        grad_scale = torch.ones((1, 1, 1, 4), dtype=torch.float32, device=dev)

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.985

    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-3)
    steps_per_ep = int(np.ceil(N / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3.0e-3, epochs=epochs, steps_per_epoch=steps_per_ep)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tag = f"{'direct' if direct_mode else 'anom'}(L={n_lags},w={width},s={seed})"
    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        perm = torch.randperm(N, device=dev)
        ep_loss = 0.0
        for s in range(0, N, batch_size):
            b = perm[s : s + batch_size]
            xg, xw, hm, yt, wb = Xg_t[b], Xw_t[b], Hm_t[b], Yt_t[b], Wt_t[b]
            yb = Yb_t[b] if Yb_t is not None else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(xg, xw, yb, hm, grid_t, topo_t)
                sq = (pred.float() - yt) ** 2
                w_norm = wb / (wb.sum() + 1e-8)
                mse_var = (sq.mean(dim=(1, 2)) * w_norm[:, None]).sum(dim=0)
                rmse_norm = torch.sqrt(mse_var + 1e-6) * var_weights
                loss_main = rmse_norm.mean()

                diff_n = (pred.float() - yt) / grad_scale
                dy = torch.abs(diff_n[:, 1:, :, :] - diff_n[:, :-1, :, :]).mean()
                dx = torch.abs(diff_n[:, :, 1:, :] - diff_n[:, :, :-1, :]).mean()
                loss = loss_main + 0.03 * (dy + dx)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()
            sched.step()

            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                    else:
                        ema_state[k].copy_(v)
            ep_loss += float(loss.item())

        if (ep + 1) in (1, epochs // 2, epochs):
            print(f"    [{tag}] ep {ep+1:02d}/{epochs} · loss={ep_loss/steps_per_ep:.4f} ({time.time()-t_ep:.2f}s/ep)", flush=True)

    model.load_state_dict(ema_state)
    model.eval()
    del Xg_t, Xw_t, Hm_t, Yt_t, Wt_t, Yb_t
    if use_amp:
        torch.cuda.empty_cache()
    return model, mu_g, sd_g, lag_indices


@torch.no_grad()
def predict_reg_net(model, mu_g, sd_g, lag_indices, W_gfs, X_wrf, y_base, harm, grid_t, topo_t, clim_ref, anom_sd, bs=64):
    dev = grid_t.device
    Wg = W_gfs if lag_indices is None else W_gfs[:, lag_indices]
    Xg_norm = ((Wg - mu_g) / sd_g).astype(np.float32)
    preds = []
    for s in range(0, len(Wg), bs):
        xg = torch.tensor(Xg_norm[s : s + bs], dtype=torch.float32, device=dev)
        xw = torch.tensor(X_wrf[s : s + bs], dtype=torch.float32, device=dev)
        hm = torch.tensor(harm[s : s + bs], dtype=torch.float32, device=dev)
        yb = torch.tensor(y_base[s : s + bs], dtype=torch.float32, device=dev) if y_base is not None else None
        out = model(xg, xw, yb, hm, grid_t, topo_t).cpu().numpy()
        preds.append(out)
    arr = np.concatenate(preds, axis=0)
    phys = arr if model.direct_mode else (clim_ref + arr * anom_sd)
    phys[..., 0] = np.clip(phys[..., 0], 0.0, 100.0)
    return phys.astype(np.float32)


def find_simplex_weights(p1, p2, p3, y_true):
    weights = []
    grid_vals = np.round(np.linspace(0.0, 1.0, 21), 2)
    for k in range(4):
        yk = y_true[:, :, :, k].astype(np.float64)
        a1 = p1[:, :, :, k].astype(np.float64)
        a2 = p2[:, :, :, k].astype(np.float64)
        a3 = p3[:, :, :, k].astype(np.float64)
        best_w = (1.0, 0.0, 0.0)
        best_rmse = 1e9
        for w1 in grid_vals:
            for w2 in grid_vals:
                w3 = round(1.0 - w1 - w2, 2)
                if w3 < -1e-6:
                    continue
                w3 = max(0.0, w3)
                pred = w1 * a1 + w2 * a2 + w3 * a3
                if k == 0:
                    pred = np.clip(pred, 0.0, 100.0)
                rmse = float(np.sqrt(((pred - yk) ** 2).mean()))
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_w = (float(w1), float(w2), float(w3))
        weights.append(best_w)
    return weights


def main():
    t_start = time.time()
    set_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ChacraEscudo 3K · Experimento Rapido Regularizado (device={dev}) ===", flush=True)

    tr = np.load(DATA_DIR / "train.npz")
    st = np.load(DATA_DIR / "static.npz")
    Xtr, Ytr, ttr = tr["X"], tr["Y"], tr["times"].astype(str)

    val_mask = ttr >= "2024061600"
    trn_mask = ~val_mask
    print(f"Split oficial -> train: {trn_mask.sum()} h ({ttr[trn_mask][0]}..{ttr[trn_mask][-1]}), "
          f"val: {val_mask.sum()} h ({ttr[val_mask][0]}..{ttr[val_mask][-1]})", flush=True)

    clim_trn = climatology(Ytr[trn_mask], ttr[trn_mask])
    h_trn = hour_of(ttr[trn_mask])
    h_val = hour_of(ttr[val_mask])
    clim_pred_val = clim_trn[h_val]
    clim_rmse_val = np.sqrt(((clim_pred_val.astype(np.float64) - Ytr[val_mask].astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)
    anom_sd_trn = (Ytr[trn_mask] - clim_trn[h_trn]).std(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)

    print("\n[0/4] Midiendo Baseline 2 exacto (Net de starter_notebook.ipynb)...", flush=True)
    sc_starter, rmse_starter = eval_starter_baseline(
        Xtr[trn_mask], Ytr[trn_mask], ttr[trn_mask],
        Xtr[val_mask], Ytr[val_mask], ttr[val_mask],
        clim_trn, clim_rmse_val, anom_sd_trn, st, dev,
    )
    print(f"  -> Starter Notebook Net VAL={sc_starter:.4f} | {rmse_starter}", flush=True)

    t_trn_only = ttr[trn_mask]
    inner_val_mask = t_trn_only >= "2024060200"
    inner_trn_mask = ~inner_val_mask
    clim_inner = climatology(Ytr[trn_mask][inner_trn_mask], t_trn_only[inner_trn_mask])
    h_iv = hour_of(t_trn_only[inner_val_mask])
    h_in = hour_of(t_trn_only[inner_trn_mask])
    clim_rmse_iv = np.sqrt(((clim_inner[h_iv].astype(np.float64) - Ytr[trn_mask][inner_val_mask].astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)
    anom_sd_inner = (Ytr[trn_mask][inner_trn_mask] - clim_inner[h_in]).std(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    clim_trn_rmse_in = np.sqrt(((clim_inner[h_in].astype(np.float64) - Ytr[trn_mask][inner_trn_mask].astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)
    clim_trn_rmse_all = np.sqrt(((clim_trn[h_trn].astype(np.float64) - Ytr[trn_mask].astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)

    Xp_trn = add_physical_channels(Xtr[trn_mask])
    Xp_val = add_physical_channels(Xtr[val_mask])
    W_gfs_trn = build_symmetric_windows(Xp_trn, ttr[trn_mask])
    W_gfs_val = build_symmetric_windows(Xp_val, ttr[val_mask])

    glat, glon = st["gfs_lats"], st["gfs_lons"]
    wlat, wlon = st["wrf_lats"], st["wrf_lons"]
    W_wrf_trn = bilinear_interp_gfs_to_wrf(W_gfs_trn, glat, glon, wlat, wlon)
    W_wrf_val = bilinear_interp_gfs_to_wrf(W_gfs_val, glat, glon, wlat, wlon)

    G_gfs_trn = gfs_spatial_gradients(W_gfs_trn)[:, None]
    G_gfs_val = gfs_spatial_gradients(W_gfs_val)[:, None]
    G_wrf_trn = bilinear_interp_gfs_to_wrf(G_gfs_trn, glat, glon, wlat, wlon)[:, 0]
    G_wrf_val = bilinear_interp_gfs_to_wrf(G_gfs_val, glat, glon, wlat, wlon)[:, 0]

    print("\n[1/4] Entrenando Familia ML (MultiScaleRidge)...", flush=True)
    ridge = MultiScaleRidge(n_pca=16, alphas=(1000.0, 3000.0, 10000.0, 30000.0))
    ridge_oof_iv = ridge.fit_and_tune(
        W_gfs_trn, W_wrf_trn, G_wrf_trn, t_trn_only, Ytr[trn_mask], inner_trn_mask, inner_val_mask, clim_inner, clim_trn, anom_sd_trn
    )
    ridge_pred_val = ridge.predict(W_gfs_val, W_wrf_val, G_wrf_val, ttr[val_mask], clim_trn, anom_sd_trn)
    sc_ridge_iv, _, _ = compute_score(ridge_oof_iv, Ytr[trn_mask][inner_val_mask], clim_rmse_iv)
    sc_ridge_val, rmse_ridge, _ = compute_score(ridge_pred_val, Ytr[val_mask], clim_rmse_val)
    print(f"  -> Ridge alphas={ridge.best_alphas} | inner_val={sc_ridge_iv:.4f} | VAL={sc_ridge_val:.4f}", flush=True)

    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2.0 - 1.0
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0
    grid_t = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
    topo_np, dz_dx, dz_dy, d_elev9 = build_topo_bank(st)
    topo_t = torch.tensor(topo_np[None], dtype=torch.float32, device=dev)

    print("\n[2/4] Calibrando pesos (RegDirect vs RegAnom vs Ridge) en inner_val...", flush=True)
    X_wrf_in, mu_w_in, sd_w_in = prepare_wrf_tensors(W_wrf_trn[inner_trn_mask], G_wrf_trn[inner_trn_mask], dz_dx, dz_dy)
    X_wrf_iv, _, _ = prepare_wrf_tensors(W_wrf_trn[inner_val_mask], G_wrf_trn[inner_val_mask], dz_dx, dz_dy, mu_w_in, sd_w_in)
    harm_in = harmonic_features(t_trn_only[inner_trn_mask])
    harm_iv = harmonic_features(t_trn_only[inner_val_mask])
    y_base_in = build_gfs_base_wrf(W_wrf_trn[inner_trn_mask], d_elev9)
    y_base_iv = build_gfs_base_wrf(W_wrf_trn[inner_val_mask], d_elev9)
    Y_in_anom = ((Ytr[trn_mask][inner_trn_mask] - clim_inner[h_in]) / anom_sd_inner).astype(np.float32)
    sw_in = make_temporal_weights(inner_trn_mask.sum())

    m_dir_iv, mg_d, sg_d, li_d = train_reg_net(
        True, W_gfs_trn[inner_trn_mask], X_wrf_in, harm_in, Ytr[trn_mask][inner_trn_mask], y_base_in, sw_in, clim_trn_rmse_in, anom_sd_inner, grid_t, topo_t, None, seed=42, epochs=22, width=64
    )
    p_dir_iv = predict_reg_net(m_dir_iv, mg_d, sg_d, li_d, W_gfs_trn[inner_val_mask], X_wrf_iv, y_base_iv, harm_iv, grid_t, topo_t, clim_inner[h_iv], anom_sd_inner)

    m_anom_iv, mg_a, sg_a, li_a = train_reg_net(
        False, W_gfs_trn[inner_trn_mask], X_wrf_in, harm_in, Y_in_anom, None, sw_in, clim_trn_rmse_in, anom_sd_inner, grid_t, topo_t, None, seed=42, epochs=22, width=64
    )
    p_anom_iv = predict_reg_net(m_anom_iv, mg_a, sg_a, li_a, W_gfs_trn[inner_val_mask], X_wrf_iv, None, harm_iv, grid_t, topo_t, clim_inner[h_iv], anom_sd_inner)

    sc_d_iv, _, _ = compute_score(p_dir_iv, Ytr[trn_mask][inner_val_mask], clim_rmse_iv)
    sc_a_iv, _, _ = compute_score(p_anom_iv, Ytr[trn_mask][inner_val_mask], clim_rmse_iv)
    blend_weights = find_simplex_weights(p_dir_iv, p_anom_iv, ridge_oof_iv, Ytr[trn_mask][inner_val_mask])
    print(f"  -> inner_val: RegDirect={sc_d_iv:.4f} | RegAnom={sc_a_iv:.4f} | Ridge={sc_ridge_iv:.4f}", flush=True)
    print(f"  -> Pesos (Direct, Anom, Ridge) por [RH, T, U, V]: {blend_weights}", flush=True)

    print("\n[3/4] Entrenando Ensamble DL en TODO train (3x RegDirectGFSNet + 1x RegAnomNet)...", flush=True)
    X_wrf_all, mu_w_all, sd_w_all = prepare_wrf_tensors(W_wrf_trn, G_wrf_trn, dz_dx, dz_dy)
    X_wrf_val, _, _ = prepare_wrf_tensors(W_wrf_val, G_wrf_val, dz_dx, dz_dy, mu_w_all, sd_w_all)
    harm_all = harmonic_features(t_trn_only)
    harm_val = harmonic_features(ttr[val_mask])
    y_base_all = build_gfs_base_wrf(W_wrf_trn, d_elev9)
    y_base_val = build_gfs_base_wrf(W_wrf_val, d_elev9)
    Y_trn_anom = ((Ytr[trn_mask] - clim_trn[h_trn]) / anom_sd_trn).astype(np.float32)
    sw_all = make_temporal_weights(trn_mask.sum())

    # 3 variantes diversas de RegDirectGFSNet (9 lags w=64, 9 lags w=72, 5 lags w=64)
    lags5 = [2, 3, 4, 5, 6]
    dir_configs = [(42, 64, None), (101, 72, None), (202, 64, lags5)]
    dir_preds = []
    for seed, width, li in dir_configs:
        m, mg, sg, li_used = train_reg_net(
            True, W_gfs_trn, X_wrf_all, harm_all, Ytr[trn_mask], y_base_all, sw_all, clim_trn_rmse_all, anom_sd_trn, grid_t, topo_t, li, seed=seed, epochs=24, width=width
        )
        pv = predict_reg_net(m, mg, sg, li_used, W_gfs_val, X_wrf_val, y_base_val, harm_val, grid_t, topo_t, clim_pred_val, anom_sd_trn)
        dir_preds.append(pv)
        sc_m, rmse_m, _ = compute_score(pv, Ytr[val_mask], clim_rmse_val)
        print(f"  -> RegDirectGFSNet (seed={seed}, w={width}, lags={9 if li is None else 5}) VAL={sc_m:.4f} | {rmse_m}", flush=True)

    direct_ens_val = sum(dir_preds) / len(dir_preds)
    sc_direct_val, rmse_direct, _ = compute_score(direct_ens_val, Ytr[val_mask], clim_rmse_val)

    m_a, mg_a, sg_a, li_a = train_reg_net(
        False, W_gfs_trn, X_wrf_all, harm_all, Y_trn_anom, None, sw_all, clim_trn_rmse_all, anom_sd_trn, grid_t, topo_t, None, seed=42, epochs=24, width=64
    )
    anom_val = predict_reg_net(m_a, mg_a, sg_a, li_a, W_gfs_val, X_wrf_val, None, harm_val, grid_t, topo_t, clim_pred_val, anom_sd_trn)
    sc_anom_val, rmse_anom, _ = compute_score(anom_val, Ytr[val_mask], clim_rmse_val)
    print(f"  -> RegAnomNet VAL={sc_anom_val:.4f} | {rmse_anom}", flush=True)

    print("\n[4/4] Evaluando Ensamble Final sobre val oficial...", flush=True)
    final_val = np.empty_like(direct_ens_val)
    for k in range(4):
        w1, w2, w3 = blend_weights[k]
        final_val[:, :, :, k] = w1 * direct_ens_val[:, :, :, k] + w2 * anom_val[:, :, :, k] + w3 * ridge_pred_val[:, :, :, k]
    final_val[..., 0] = np.clip(final_val[..., 0], 0.0, 100.0)

    sc_final, rmse_final, skill_final = compute_score(final_val, Ytr[val_mask], clim_rmse_val)

    mask_3h = (h_val % 3) == 0
    clim_rmse_val_3h = np.sqrt(((clim_pred_val[mask_3h].astype(np.float64) - Ytr[val_mask][mask_3h].astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)
    sc_final_3h, rmse_final_3h, _ = compute_score(final_val[mask_3h], Ytr[val_mask][mask_3h], clim_rmse_val_3h)

    elapsed = time.time() - t_start
    clim_dict = {v: round(float(r), 4) for v, r in zip(VARS, clim_rmse_val)}

    lines = [
        "==========================================================================",
        "  CHACRAESCUDO 3K · REPORTE DE VALIDACION OFICIAL (HACKATHON IA PUCP 2026)",
        "==========================================================================",
        f"Hardware ejecutado     : {dev}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""),
        f"Tiempo total           : {elapsed:.1f} s",
        f"Corte temporal         : train < 2024061600 ({trn_mask.sum()} h) | val >= 2024061600 ({val_mask.sum()} h)",
        "",
        "RESUMEN COMPARATIVO DE PUNTAJE EN VALIDACION LOCAL (Mayor es mejor, 1.0 = perfecto):",
        f"  1) Baseline 1 (Climatologia)               : 0.0000  | RMSE={clim_dict}",
        f"  2) Baseline 2 (Starter Notebook Net)       : {sc_starter:.4f}  | RMSE={rmse_starter}",
        f"  3) Familia ML (MultiScaleRidge)            : {sc_ridge_val:.4f}  | RMSE={rmse_ridge}",
        f"  4) Familia DL-1 (RegAnomNet)               : {sc_anom_val:.4f}  | RMSE={rmse_anom}",
        f"  5) Familia DL-2 (3x RegDirectGFSNet)       : {sc_direct_val:.4f}  | RMSE={rmse_direct}",
        f"  6) ENSAMBLE FINAL (ML + DL-1 + DL-2) [24h] : {sc_final:.4f}  | RMSE={rmse_final}",
        f"  7) ENSAMBLE FINAL (cada 3h UTC Kaggle)     : {sc_final_3h:.4f}  | RMSE={rmse_final_3h}",
        "",
        f"MEJORA SOBRE STARTER NOTEBOOK ({sc_starter:.4f}): +{(sc_final - sc_starter):.4f} (24h) | +{(sc_final_3h - sc_starter):.4f} (3h)",
        "",
        "SKILL INDIVIDUAL POR VARIABLE (Ensamble Final vs Climatologia):",
        f"  RH (%) : {skill_final['RH']:.4f}  (RMSE {rmse_final['RH']:.4f} vs clim {clim_dict['RH']:.4f})",
        f"  T  (K) : {skill_final['T']:.4f}  (RMSE {rmse_final['T']:.4f} vs clim {clim_dict['T']:.4f})",
        f"  U (m/s): {skill_final['U']:.4f}  (RMSE {rmse_final['U']:.4f} vs clim {clim_dict['U']:.4f})",
        f"  V (m/s): {skill_final['V']:.4f}  (RMSE {rmse_final['V']:.4f} vs clim {clim_dict['V']:.4f})",
        "==========================================================================",
    ]
    report = "\n".join(lines)
    OUT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()