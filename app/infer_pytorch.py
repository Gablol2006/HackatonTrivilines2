"""
Puente de inferencia PyTorch para Amachay (ChacraEscudo 3K).
Carga prioritariamente el ensamble completo de train/submission_notebook.ipynb
(models/ensemble_v3.pt) con las 5 familias:
  - Redes de Diego (ResNet e45, CrossAttn e45, GRU, DirectGfsRidge)
  - Nuestras CNN y U-Net (hl45_ema_f3_e45 y unet64)
  - Ridge sobre PCA del GFS con horas futuras (t-3..t+3)
  - AndesMultiDayThermoUNetV3 (memoria 24h/72h/120h + Clausius-Clapeyron + Winstral)

Respaldo compatible con models/modelo.pt (red starter Net) si falta ensemble_v3.pt.

Uso interno desde app/engine/downscaler.js:
    python app/infer_pytorch.py <input.json> <output.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parent.parent
ENSEMBLE_V3 = RAIZ / "models" / "ensemble_v3.pt"
PESOS = RAIZ / "models" / "modelo.pt"
STATIC = RAIZ / "data" / "static.npz"
TRAIN_NPZ = RAIZ / "data" / "train.npz"
STATS_NPZ = RAIZ / "models" / "norm_stats.npz"


# ---------------------------------------------------------------------------
# Respaldo starter Net (models/modelo.pt)
# ---------------------------------------------------------------------------
class Net(nn.Module):
    def __init__(self, w=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(14, w, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1),
            nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(w + 9, w, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w, 4, 1),
        )

    def forward(self, x, h, grid, dem):
        bsz = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(bsz, 12, 17, 13)
        ang = 2 * np.pi * h / 24.0
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(bsz, 2, 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, grid.expand(bsz, -1, -1, -1), align_corners=True)
        f = torch.cat([f, dem.expand(bsz, -1, -1, -1), self.static.expand(bsz, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)


def build_physical_fallback_climatology(dem_np):
    clim = np.zeros((24, 70, 35, 4), dtype=np.float32)
    t_mean_k = 288.15 - 0.0065 * (dem_np - 2500.0)
    for h_utc in range(24):
        local_h = (h_utc - 5) % 24
        diurnal = np.sin(((local_h - 9.0) / 24.0) * 2.0 * np.pi)
        clim[h_utc, :, :, 0] = np.clip(68.0 - 12.0 * diurnal, 25.0, 95.0)
        clim[h_utc, :, :, 1] = t_mean_k + 4.5 * diurnal
        clim[h_utc, :, :, 2] = 0.0
        clim[h_utc, :, :, 3] = 0.0
    return clim


def load_norm_stats(dem_np, dev):
    if STATS_NPZ.exists():
        ns = np.load(STATS_NPZ)
        return (
            ns["mu_x"].astype(np.float32),
            ns["sd_x"].astype(np.float32),
            torch.tensor(ns["clim"], dtype=torch.float32, device=dev),
            torch.tensor(ns["anom_sd"], dtype=torch.float32, device=dev),
        )
    if TRAIN_NPZ.exists():
        tr = np.load(TRAIN_NPZ)
        Xtr, Ytr, ttr = tr["X"], tr["Y"], tr["times"].astype(str)
        trn = ttr < "2024061600"
        hours_trn = np.array([int(k[-2:]) for k in ttr[trn]])
        mu_x = Xtr[trn].mean((0, 1, 2)).astype(np.float32)
        sd_x = Xtr[trn].std((0, 1, 2)).astype(np.float32)
        clim_np = np.stack([Ytr[trn][hours_trn == k].mean(0) for k in range(24)]).astype(np.float32)
        anom_sd_np = (Ytr[trn] - clim_np[hours_trn]).std((0, 1, 2)).astype(np.float32)
        return (
            mu_x,
            sd_x,
            torch.tensor(clim_np, dtype=torch.float32, device=dev),
            torch.tensor(anom_sd_np, dtype=torch.float32, device=dev),
        )
    mu_x = np.array([68.0, 283.15, 0.0, 0.0], dtype=np.float32)
    sd_x = np.array([18.0, 6.0, 3.0, 3.0], dtype=np.float32)
    clim_np = build_physical_fallback_climatology(dem_np)
    asd = torch.tensor([12.0, 3.5, 2.0, 2.0], dtype=torch.float32, device=dev)
    return mu_x, sd_x, torch.tensor(clim_np, dtype=torch.float32, device=dev), asd


def run_starter_fallback(payload, dev):
    Xw = np.asarray(payload["Xw"], dtype=np.float32)
    times = payload["times"]
    hours = np.array([int(str(t)[-2:]) for t in times], dtype=np.int64)

    st = np.load(STATIC)
    dem_np = st["dem"].astype(np.float32)
    glat, glon = st["gfs_lats"], st["gfs_lons"]
    wlat, wlon = st["wrf_lats"], st["wrf_lons"]
    lat_g, lon_g = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (lat_g - glat[0]) / (glat[-1] - glat[0]) * 2.0 - 1.0
    gx = (lon_g - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0

    grid = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
    dem_t = torch.tensor((dem_np - dem_np.mean()) / (dem_np.std() + 1e-6), dtype=torch.float32, device=dev)[None, None]
    mu_x, sd_x, clim, asd = load_norm_stats(dem_np, dev)

    model = Net().to(dev)
    try:
        state = torch.load(PESOS, map_location=dev, weights_only=True)
    except TypeError:
        state = torch.load(PESOS, map_location=dev)
    model.load_state_dict(state)
    model.eval()

    x_norm = torch.tensor((Xw - mu_x) / (sd_x + 1e-6), dtype=torch.float32, device=dev)
    h_t = torch.tensor(hours, dtype=torch.float32, device=dev)
    with torch.no_grad():
        anom = model(x_norm, h_t, grid, dem_t)
        pred = (clim[hours] + anom * asd).cpu().numpy()
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    return pred, "pytorch_kaggle_weights", "Modelo PyTorch base (models/modelo.pt)"


# ---------------------------------------------------------------------------
# Arquitecturas exp.py para el ensamble v3
# ---------------------------------------------------------------------------
class ExpRes(nn.Module):
    def __init__(self, w, d=1):
        super().__init__()
        self.a = nn.Conv2d(w, w, 3, padding=d, dilation=d)
        self.b = nn.Conv2d(w, w, 3, padding=1)

    def forward(self, x):
        return x + self.b(F.gelu(self.a(F.gelu(x))))


class ExpNet(nn.Module):
    def __init__(self, cin, w, nb, stat, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("stat", stat)
        self.enc_in = nn.Conv2d(cin + 2, w, 3, padding=1)
        self.enc = nn.Sequential(*[ExpRes(w) for _ in range(nb)])
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        dnb = nb if cfg["dnb"] < 0 else cfg["dnb"]
        self.dec_in = nn.Conv2d(w + stat.shape[1] + 8 + 2 * cfg["hdec"], w, 3, padding=1)
        self.dec = nn.Sequential(*[ExpRes(w, [1, 2, 4][k % 3] if cfg["dil"] else 1) for k in range(dnb)])
        self.out = nn.Conv2d(w, 4, 1)

    def forward(self, x, h, grid):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        ang = 2 * np.pi * h / 24.0
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = self.enc(self.enc_in(torch.cat([x, hh], 1)))
        f = F.grid_sample(f, grid.expand(B, -1, -1, -1), align_corners=True)
        parts = [f, self.stat.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)]
        for k in range(1, self.cfg["hdec"] + 1):
            a = ang * k
            parts.append(torch.stack([torch.sin(a), torch.cos(a)], 1)[..., None, None].expand(B, 2, 70, 35))
        f = F.gelu(self.dec_in(torch.cat(parts, 1)))
        return self.out(self.dec(f))


class ExpBlk(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, padding=1)
        self.n1 = nn.GroupNorm(8, co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1)
        self.n2 = nn.GroupNorm(8, co)
        self.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x):
        return self.sk(x) + self.n2(self.c2(F.gelu(self.n1(self.c1(x)))))


class ExpUNet(nn.Module):
    def __init__(self, cin, w, stat):
        super().__init__()
        self.register_buffer("stat", stat)
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        c0 = cin + 6 + stat.shape[1] + 8
        self.e1 = ExpBlk(c0, w)
        self.e2 = ExpBlk(w, 2 * w)
        self.e3 = ExpBlk(2 * w, 4 * w)
        self.mid = ExpBlk(4 * w, 4 * w)
        self.d3 = ExpBlk(8 * w, 2 * w)
        self.d2 = ExpBlk(4 * w, w)
        self.d1 = ExpBlk(2 * w, w)
        self.out = nn.Conv2d(w, 4, 1)

    def forward(self, x, h, grid):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        x = F.grid_sample(x, grid.expand(B, -1, -1, -1), align_corners=True)
        ang = 2 * np.pi * h / 24.0
        harm = torch.cat(
            [torch.stack([torch.sin(k * ang), torch.cos(k * ang)], 1) for k in (1, 2, 3)], 1
        )[..., None, None].expand(B, 6, 70, 35)
        x = torch.cat([x, harm, self.stat.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        down = lambda t: F.avg_pool2d(t, 2, ceil_mode=True)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        e1 = self.e1(x)
        e2 = self.e2(down(e1))
        e3 = self.e3(down(e2))
        m = self.mid(down(e3))
        d3 = self.d3(torch.cat([up(m, e3), e3], 1))
        d2 = self.d2(torch.cat([up(d3, e2), e2], 1))
        d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
        return self.out(d1)


def extract_sequence_from_payload(payload):
    if "Xfull" in payload and "timesFull" in payload:
        X_full = np.asarray(payload["Xfull"], dtype=np.float32)
        t_full = np.asarray(payload["timesFull"], dtype=str)
        offset = int(payload.get("targetOffset", 0))
        target_len = int(payload.get("targetLen", len(t_full) - offset))
        return X_full, t_full, offset, target_len

    # Compatibilidad con payload legado (Xw: (H, 3, 17, 13, 4), times: (H,))
    Xw = np.asarray(payload["Xw"], dtype=np.float32)
    times = [str(t) for t in payload["times"]]
    t0 = pd.to_datetime(times[0], format="%Y%m%d%H")
    t_prev2 = (t0 - pd.Timedelta(hours=2)).strftime("%Y%m%d%H")
    t_prev1 = (t0 - pd.Timedelta(hours=1)).strftime("%Y%m%d%H")
    X_full = np.concatenate([Xw[0:1, 0], Xw[0:1, 1], Xw[:, 2]], axis=0).astype(np.float32)
    t_full = np.asarray([t_prev2, t_prev1, *times], dtype=str)
    return X_full, t_full, 2, len(times)


@torch.no_grad()
def run_ensemble_v3(payload, dev):
    train_dir = str(RAIZ / "train")
    v3_dir = str(RAIZ / "train" / "v3")
    for p in (train_dir, v3_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import diego_lib as D  # noqa: E402
    import wind_exp as WEXP  # noqa: E402
    import v3_common as C  # noqa: E402
    import v3_step3_thermo_unet as T  # noqa: E402

    b = torch.load(ENSEMBLE_V3, map_location="cpu", weights_only=False)
    X_full_n2s, t_full, offset, n_tgt = extract_sequence_from_payload(payload)
    t_tgt = t_full[offset : offset + n_tgt]
    hours = np.array([int(str(x)[-2:]) for x in t_tgt], dtype=np.int64)

    st = b["static"]
    glat_n2s, glat_s2n, glon = st["glat_n2s"], st["glat_s2n"], st["glon"]
    wlat, wlon = st["wlat"], st["wlon"]
    grid_n2s = torch.tensor(D.make_grid_sample_coords(glat_n2s, glon, wlat, wlon), dtype=torch.float32, device=dev)
    grid_s2n = torch.tensor(D.make_grid_sample_coords(glat_s2n, glon, wlat, wlon), dtype=torch.float32, device=dev)

    ts_full = pd.to_datetime(t_full, format="%Y%m%d%H")
    pos_full = {k: i for i, k in enumerate(ts_full)}

    # 1) Nuestras CNN / U-Net (orientacion GFS Norte->Sur)
    XG_full = torch.tensor(X_full_n2s, dtype=torch.float32, device=dev)
    IG_tgt = F.grid_sample(
        XG_full[offset : offset + n_tgt].permute(0, 3, 1, 2),
        grid_n2s.expand(n_tgt, -1, -1, -1),
        align_corners=True,
    )
    h_t = torch.tensor(hours, dtype=torch.float32, device=dev)
    nuestras_preds = {}
    for name, item in b["exp"].items():
        cfg = item["args"]
        lags = [int(x) for x in cfg["lagset"].split(",")] if cfg["lagset"] else list(range(-(cfg["lags"] - 1), 1))
        li = torch.tensor(
            [[pos_full.get(ts_full[i] + pd.Timedelta(hours=lag), i) for lag in lags] for i in range(offset, offset + n_tgt)],
            device=dev,
        )
        mu = torch.tensor(item["mu"], dtype=torch.float32, device=dev)
        sd = torch.tensor(item["sd"], dtype=torch.float32, device=dev)
        XN = (XG_full - mu) / sd
        stat_dummy = torch.zeros_like(item["state_dict"]["stat"], device=dev)
        if cfg["arch"] == "unet":
            m = ExpUNet(4 * len(lags), cfg["w"], stat_dummy).to(dev)
        else:
            m = ExpNet(4 * len(lags), cfg["w"], cfg["nb"], stat_dummy, cfg).to(dev)
        m.load_state_dict({k: v.float().to(dev) for k, v in item["state_dict"].items()})
        m.eval()
        off_t = torch.tensor(item["off"], dtype=torch.float32, device=dev)[hours]
        scale_t = torch.tensor(item["scale"], dtype=torch.float32, device=dev)
        ps = []
        for s in range(0, n_tgt, 64):
            idx = slice(s, s + 64)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                out = m(XN[li[idx]], h_t[idx], grid_n2s)
            ps.append((IG_tgt[idx] + off_t[idx] + out.float() * scale_t).permute(0, 2, 3, 1).cpu().numpy())
        nuestras_preds[name] = np.concatenate(ps, axis=0)
        del m
    N_pred = 0.5 * nuestras_preds["unet64"] + 0.5 * nuestras_preds["hl45_ema_f3_e45"]
    del XG_full, IG_tgt

    # 2) Ridge sobre PCA con horas futuras (GFS Norte->Sur)
    rg = b["ridge"]
    lags_r = rg["lags"]
    Fx_r = np.empty((n_tgt, len(lags_r)) + X_full_n2s.shape[1:], dtype=np.float32)
    for ii, i in enumerate(range(offset, offset + n_tgt)):
        for j, lag in enumerate(lags_r):
            Fx_r[ii, j] = X_full_n2s[pos_full.get(ts_full[i] + pd.Timedelta(hours=lag), i)]
    Fx_r = (Fx_r.reshape(n_tgt, -1) - rg["mu"]) / rg["sd"]
    Zr = (Fx_r @ rg["V"]) / rg["z_sd"]
    hh = hours.astype(np.float32) * 2.0 * np.pi / 24.0
    Z_aug = np.concatenate(
        [Zr] + [f(k * hh)[:, None] for k in (1, 2, 3) for f in (np.sin, np.cos)] + [np.ones((n_tgt, 1), np.float32)],
        axis=1,
    )
    R_pred = (Z_aug @ rg["Wt"].astype(np.float32)).reshape(n_tgt, 70, 35, 4) + rg["clim"][hours]

    # 3) Familias de Diego (GFS Sur->Norte)
    X_full_s2n = X_full_n2s[:, ::-1, :, :].copy()
    X_phys_all = D.add_gfs_phys_channels(X_full_s2n)
    W_all, M_all = D.build_windows_and_masks(X_phys_all, t_full)
    W_tgt = W_all[offset : offset + n_tgt]
    M_tgt = M_all[offset : offset + n_tgt]
    syn_tgt = D.compute_synoptic_17x13(X_full_s2n[offset : offset + n_tgt])
    Xw_tgt, w0_tgt, _, _ = D.prepare_wrf_compact_v2(
        W_tgt, M_tgt, syn_tgt, glat_s2n, glon, wlat, wlon,
        st["sx_8"], st["dz_dx"], st["dz_dy"], b["diego"]["mu_w"], b["diego"]["sd_w"],
    )
    yb_tgt = D.build_gfs_base_v2(w0_tgt, st["d_elev_gfs"])
    tf_tgt = D.build_time_features_compact(t_tgt, M_tgt)
    topo_d = torch.tensor(st["topo_bank"][None], dtype=torch.float32, device=dev)

    diego_preds = {}
    for key, item in b["diego"]["models"].items():
        m = D.build_model_by_family(
            item["family"],
            w=item["width"],
            topo_ch=st["topo_bank"].shape[0],
            wrf_ch=Xw_tgt.shape[1],
            gfs_ch=W_tgt.shape[-1],
            syn_ch=syn_tgt.shape[-1],
            time_ch=tf_tgt.shape[1],
            n_lags=W_tgt.shape[1],
        ).to(dev)
        m.load_state_dict({k: v.float().to(dev) for k, v in item["state_dict"].items()})
        m.eval()
        Xg_norm = ((W_tgt - item["mu_g"]) / item["sd_g"]).astype(np.float32)
        Syn_norm = ((np.transpose(syn_tgt, (0, 3, 1, 2)) - item["mu_s"]) / item["sd_s"]).astype(np.float32)
        ps = []
        for s in range(0, n_tgt, 64):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                out = m(
                    torch.tensor(Xg_norm[s : s + 64], device=dev),
                    torch.tensor(M_tgt[s : s + 64], device=dev),
                    torch.tensor(Syn_norm[s : s + 64], device=dev),
                    torch.tensor(Xw_tgt[s : s + 64], device=dev),
                    torch.tensor(yb_tgt[s : s + 64], device=dev),
                    torch.tensor(tf_tgt[s : s + 64], device=dev),
                    grid_s2n,
                    topo_d,
                )
            ps.append(out.float().cpu().numpy())
        arr = np.concatenate(ps, axis=0).astype(np.float32)
        arr[..., 0] = np.clip(arr[..., 0], 0.0, 100.0)
        diego_preds[key] = arr
        del m

    if b["diego"].get("ridge"):
        dr = b["diego"]["ridge"]
        c_idx = D.LAGS_V2.index(0)
        gfs_flat = W_tgt[:, [c_idx - 2, c_idx, c_idx + 2], :, :, :6].reshape(n_tgt, -1)
        gfs_z = (gfs_flat - dr["mu_glob"]) / dr["sd_glob"]
        pcs = ((gfs_z - dr["pca_mean"]) @ dr["pca_components"].T).astype(np.float32)
        inter_glob = (tf_tgt[:, :2, None] * pcs[:, None, :4]).reshape(n_tgt, -1)
        F_glob = np.concatenate([np.ones((n_tgt, 1), np.float32), tf_tgt, pcs, inter_glob], axis=1)
        idx_loc = list(range(0, 21)) + list(range(24, 28)) + list(range(36, 41))
        loc_raw = np.transpose(Xw_tgt[:, idx_loc], (0, 2, 3, 1)).reshape(n_tgt, 2450, len(idx_loc))
        loc_z = (loc_raw - dr["mu_loc"]) / dr["sd_loc"]
        inter_loc = (tf_tgt[:, :2, None, None] * loc_z[:, None, :, :4]).transpose(0, 2, 1, 3).reshape(n_tgt, 2450, 8)
        F_loc = np.concatenate([loc_z, inter_loc], axis=2).astype(np.float32)
        res_dr = np.empty((n_tgt, 2450, 4), dtype=np.float32)
        Fg_t, Fl_t = torch.from_numpy(F_glob), torch.from_numpy(F_loc)
        G_dim = F_glob.shape[1]
        for vk in range(4):
            Wk = dr["W_per_var"][vk].float()
            res_dr[:, :, vk] = (Fg_t @ Wk[:, :G_dim].T + torch.einsum("npl,pl->np", Fl_t, Wk[:, G_dim:])).numpy()
        dr_pred = yb_tgt + res_dr.reshape(n_tgt, 70, 35, 4)
        dr_pred[..., 0] = np.clip(dr_pred[..., 0], 0.0, 100.0)
        diego_preds["dridge"] = dr_pred

    if list(diego_preds.keys()) == ["resnet"]:
        D_pred = diego_preds["resnet"]
    else:
        WD = np.array(b["recipe"]["WD"], dtype=np.float32)
        keys_order = ["resnet", "cross", "gru", "dridge"]
        D_pred = np.stack(
            [
                sum(WD[v, j] * diego_preds[m][..., v] for j, m in enumerate(keys_order) if m in diego_preds)
                / sum(WD[v, j] for j, m in enumerate(keys_order) if m in diego_preds)
                for v in range(4)
            ],
            axis=-1,
        )

    # 4) AndesMultiDayThermoUNetV3 (GFS Sur->Norte)
    th_p = b["thermo"]
    ths = th_p["stats"]
    mday_gfs_all, cov_all = C.compute_multiday_gfs_features(X_phys_all, t_full)
    mday_wrf_tgt = D.bilinear_interp_s2n(
        mday_gfs_all[offset : offset + n_tgt][..., [0, 1, 4, 5, 6, 7, 8, 13, 14, 15]],
        glat_s2n,
        glon,
        wlat,
        wlon,
    )
    Xw_th, _, _ = WEXP.add_wind_extra(
        Xw_tgt,
        w0_tgt,
        X_full_s2n[offset : offset + n_tgt],
        st["sx_radii"],
        glat_s2n,
        glon,
        wlat,
        wlon,
        ths["mu_ex"],
        ths["sd_ex"],
    )
    _, dd_inv_tgt = T.build_hydrostatic_dd_base(w0_tgt, st["d_elev_gfs"])
    tf_th = np.concatenate([tf_tgt, cov_all[offset : offset + n_tgt]], axis=1).astype(np.float32)
    mg_tgt = ((np.transpose(mday_gfs_all[offset : offset + n_tgt], (0, 3, 1, 2)) - ths["mu_mg"]) / ths["sd_mg"]).astype(np.float32)
    mw_tgt = ((np.transpose(mday_wrf_tgt, (0, 3, 1, 2)) - ths["mu_mw"]) / ths["sd_mw"]).astype(np.float32)
    Xg_th = ((W_tgt - ths["mu_g"]) / ths["sd_g"]).astype(np.float32)
    Syn_th = ((np.transpose(syn_tgt, (0, 3, 1, 2)) - ths["mu_s"]) / ths["sd_s"]).astype(np.float32)

    m_th = T.AndesMultiDayThermoUNetV3(**th_p["dims"], w=th_p["width"]).to(dev)
    m_th.load_state_dict({k: v.float().to(dev) for k, v in th_p["state_dict"].items()})
    m_th.eval()
    topo_15 = torch.tensor(st["topo_bank15"][None], dtype=torch.float32, device=dev)
    th_ps = []
    for s in range(0, n_tgt, 64):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            p4, _ = m_th(
                torch.tensor(Xg_th[s : s + 64], device=dev),
                torch.tensor(M_tgt[s : s + 64], device=dev),
                torch.tensor(mg_tgt[s : s + 64], device=dev),
                torch.tensor(Syn_th[s : s + 64], device=dev),
                torch.tensor(Xw_th[s : s + 64], device=dev),
                torch.tensor(mw_tgt[s : s + 64], device=dev),
                torch.tensor(yb_tgt[s : s + 64], device=dev),
                torch.tensor(dd_inv_tgt[s : s + 64], device=dev),
                torch.tensor(tf_th[s : s + 64], device=dev),
                grid_s2n,
                topo_15,
            )
        th_ps.append(p4.float().cpu().numpy())
    Th_pred = np.concatenate(th_ps, axis=0).astype(np.float32)
    Th_pred[..., 0] = np.clip(Th_pred[..., 0], 0.0, 100.0)
    del m_th

    # Receta final (submission_notebook.ipynb celda 9: M = 0.4*K + 0.6*V)
    A_K = np.array(b["recipe"]["A_K"], dtype=np.float32)
    W_V = np.array(b["recipe"]["W_V"], dtype=np.float32)
    I = 0.65 * D_pred + 0.20 * N_pred + 0.15 * R_pred
    K = (1.0 - A_K) * I + A_K * Th_pred
    V = (0.65 - 0.75 * W_V) * D_pred + (0.20 - 0.25 * W_V) * N_pred + W_V * Th_pred + 0.15 * R_pred
    M = 0.4 * K + 0.6 * V
    M[..., 0] = np.clip(M[..., 0], 0.0, 100.0)

    if not np.isfinite(M).all():
        raise RuntimeError("NaN o Inf detectado en inferencia del ensamble v3")
    return M, "pytorch_ensemble_v3", "Ensamble IA v3 (submission_notebook.ipynb · ThermoUNetV3 + ResNetV2 + CNN/U-Net + Ridge)"


def main():
    if len(sys.argv) < 3:
        raise SystemExit("Uso: python infer_pytorch.py input.json output.json")

    in_path, out_path = sys.argv[1], sys.argv[2]
    with open(in_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if ENSEMBLE_V3.exists():
        pred, backend, label = run_ensemble_v3(payload, dev)
    elif PESOS.exists() and STATIC.exists():
        pred, backend, label = run_starter_fallback(payload, dev)
    else:
        raise SystemExit("Faltan models/ensemble_v3.pt o models/modelo.pt + data/static.npz")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "Y": np.round(pred, 2).tolist(),
                "backend": backend,
                "backendLabel": label,
                "device": dev,
            },
            f,
        )


if __name__ == "__main__":
    main()
