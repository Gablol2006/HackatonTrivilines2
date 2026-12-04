"""
Arquitecturas compactas y rapidas V2 — ChacraEscudo 3K
Disenadas para maxima generalizacion sobre 2,599-2,935 horas (~220K-300K params, ~3s/epoca):
  - V2MetricLoss (soporta 'v1_rmse' y 'ema_rmse')
  - AndesDilatedResNetV2 (evolucion directa de RegFastAndesNet + Winstral + cabezas termo/viento)
  - AndesCrossAttnNet (atencion cruzada directa 2,450 celdas 3km <- 221 columnas GFS)
  - AndesTemporalGRU (encoder conv compartido por lag + BiGRU + bloque ASPP multi-escala)
  - DirectGfsRidge (Ridge ponderado directo sobre residuo Y - y_base)
Entrenamiento: BatchNorm2d + Dropout2d(0.12) + OneCycleLR(2.8e-3) + EMA(0.986).
"""
import gc
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA

from v2_features import LAGS_V2, build_time_features_compact


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class V2MetricLoss(nn.Module):
    def __init__(self, clim_rmse, mode="v1_rmse"):
        super().__init__()
        self.mode = mode
        cr = torch.as_tensor(clim_rmse, dtype=torch.float32).clamp(min=1e-4)
        self.register_buffer("clim_rmse", cr)
        self.register_buffer("ema_rmse", (0.65 * cr).clone())
        self.register_buffer("grad_scale", torch.tensor([15.0, 5.0, 3.0, 3.0], dtype=torch.float32).view(1, 1, 1, 4))

    def forward(self, pred, yt, wb):
        sq = (pred.float() - yt) ** 2
        w_norm = wb / (wb.sum() + 1e-8)
        mse_var = (sq.mean(dim=(1, 2)) * w_norm[:, None]).sum(dim=0)

        if self.mode == "v1_rmse":
            loss_main = (torch.sqrt(mse_var + 1e-6) / self.clim_rmse).mean()
        elif self.mode == "ema_rmse":
            if self.training:
                with torch.no_grad():
                    b_rmse = torch.sqrt(mse_var.detach() + 1e-6)
                    self.ema_rmse.mul_(0.98).add_(b_rmse, alpha=0.02)
            ref = torch.clamp(self.ema_rmse, min=0.25 * self.clim_rmse, max=1.20 * self.clim_rmse)
            loss_main = (mse_var / (2.0 * self.clim_rmse * ref)).mean()
        else:
            raise ValueError(f"Modo loss desconocido: {self.mode}")

        diff_n = (pred.float() - yt) / self.grad_scale
        dy = torch.abs(diff_n[:, 1:, :, :] - diff_n[:, :-1, :, :]).mean()
        dx = torch.abs(diff_n[:, :, 1:, :] - diff_n[:, :, :-1, :]).mean()
        return loss_main + 0.025 * (dy + dx)


class SEBlock(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        mid = max(4, ch // r)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class DilatedBNResBlock(nn.Module):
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


class SpecializedHeads(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.head_thermo = nn.Sequential(DilatedBNResBlock(w, dilation=1, dropout=0.08), nn.Conv2d(w, 2, 1))
        self.head_wind = nn.Sequential(
            nn.Conv2d(w + 4, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            DilatedBNResBlock(w, dilation=2, dropout=0.10),
            nn.Conv2d(w, 2, 1),
        )
        self.register_buffer("phys_scale", torch.tensor([15.0, 5.0, 3.0, 3.0], dtype=torch.float32))

    def forward(self, h, tb, x_wrf, y_base):
        wind_ctx = torch.cat([h, tb[:, 5:7], x_wrf[:, -2:]], dim=1)
        delta = torch.cat([self.head_thermo(h), self.head_wind(wind_ctx)], dim=1).permute(0, 2, 3, 1)
        return y_base + delta * self.phys_scale


def _augment_inputs(training, x_gfs, m_valid, syn_17x13, x_wrf, center_idx=5):
    if not training:
        return x_gfs, m_valid, syn_17x13, x_wrf
    x_gfs = x_gfs + 0.018 * torch.randn_like(x_gfs)
    syn_17x13 = syn_17x13 + 0.018 * torch.randn_like(syn_17x13)
    x_wrf = x_wrf + 0.018 * torch.randn_like(x_wrf)
    return x_gfs, m_valid, syn_17x13, x_wrf


class AndesDilatedResNetV2(nn.Module):
    """Familia 1: Evolucion compacta de RegFastAndesNet con Winstral Sx, mascaras y cabezas especializadas."""

    def __init__(self, n_lags=11, gfs_ch=7, syn_ch=10, wrf_ch=41, topo_ch=14, time_ch=10, w=72):
        super().__init__()
        self.center_idx = LAGS_V2.index(0) if 0 in LAGS_V2 else n_lags // 2
        in_gfs = n_lags * gfs_ch + n_lags + syn_ch + time_ch
        self.enc_gfs = nn.Sequential(
            nn.Conv2d(in_gfs, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            DilatedBNResBlock(w, dilation=1, dropout=0.08),
            SynopticAttention(w, heads=4),
        )
        self.static_emb = nn.Parameter(torch.zeros(1, 6, 70, 35))
        self.hour_proj = nn.Linear(time_ch, 6)

        in_fine = w + wrf_ch + topo_ch + 6
        self.stem = nn.Sequential(nn.Conv2d(in_fine, w, 1, bias=False), nn.BatchNorm2d(w), nn.GELU())
        self.res1 = DilatedBNResBlock(w, dilation=1, dropout=0.12)
        self.res2 = DilatedBNResBlock(w, dilation=2, dropout=0.12)
        self.res3 = DilatedBNResBlock(w, dilation=4, dropout=0.12)
        self.res4 = DilatedBNResBlock(w, dilation=6, dropout=0.12)
        self.heads = SpecializedHeads(w)

    def forward(self, x_gfs, m_valid, syn_17x13, x_wrf, y_base, time_f, grid, topo_bank):
        B = x_gfs.shape[0]
        x_gfs, m_valid, syn_17x13, x_wrf = _augment_inputs(self.training, x_gfs, m_valid, syn_17x13, x_wrf, self.center_idx)

        xg = x_gfs.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        mv = m_valid[..., None, None].expand(B, m_valid.shape[1], 17, 13)
        tf = time_f[..., None, None].expand(B, time_f.shape[1], 17, 13)
        fg = self.enc_gfs(torch.cat([xg, mv, syn_17x13, tf], dim=1))
        f_up = F.grid_sample(fg, grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True)

        h_gate = torch.tanh(self.hour_proj(time_f))[..., None, None]
        st_mod = self.static_emb.expand(B, -1, -1, -1) * (1.0 + 0.5 * h_gate)
        tb = topo_bank.expand(B, -1, -1, -1)

        h = self.stem(torch.cat([f_up, x_wrf, tb, st_mod], dim=1))
        h = self.res4(self.res3(self.res2(self.res1(h))))
        return self.heads(h, tb, x_wrf, y_base)


class AndesCrossAttnNet(nn.Module):
    """Familia 2: Atencion cruzada directa de las 2,450 celdas 3 km hacia las 221 columnas GFS."""

    def __init__(self, n_lags=11, gfs_ch=7, syn_ch=10, wrf_ch=41, topo_ch=14, time_ch=10, w=72):
        super().__init__()
        self.center_idx = LAGS_V2.index(0) if 0 in LAGS_V2 else n_lags // 2
        in_gfs = n_lags * gfs_ch + n_lags + syn_ch + time_ch
        self.enc_gfs = nn.Sequential(
            nn.Conv2d(in_gfs, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            DilatedBNResBlock(w, dilation=1, dropout=0.08),
            SynopticAttention(w, heads=4),
        )
        self.kv_pos = nn.Parameter(torch.randn(1, 17 * 13, w) * 0.02)
        self.kv_norm = nn.LayerNorm(w)
        self.q_norm = nn.LayerNorm(w)
        self.cross_attn = nn.MultiheadAttention(w, num_heads=4, dropout=0.10, batch_first=True)
        self.ffn_norm = nn.LayerNorm(w)
        self.ffn = nn.Sequential(nn.Linear(w, w * 2), nn.GELU(), nn.Dropout(0.10), nn.Linear(w * 2, w))

        self.static_emb = nn.Parameter(torch.zeros(1, 6, 70, 35))
        self.hour_proj = nn.Linear(time_ch, 6)

        in_fine = w + wrf_ch + topo_ch + 6
        self.stem = nn.Sequential(nn.Conv2d(in_fine, w, 1, bias=False), nn.BatchNorm2d(w), nn.GELU())
        self.res1 = DilatedBNResBlock(w, dilation=1, dropout=0.12)
        self.res2 = DilatedBNResBlock(w, dilation=2, dropout=0.12)
        self.res3 = DilatedBNResBlock(w, dilation=4, dropout=0.12)
        self.heads = SpecializedHeads(w)

    def forward(self, x_gfs, m_valid, syn_17x13, x_wrf, y_base, time_f, grid, topo_bank):
        B = x_gfs.shape[0]
        x_gfs, m_valid, syn_17x13, x_wrf = _augment_inputs(self.training, x_gfs, m_valid, syn_17x13, x_wrf, self.center_idx)

        xg = x_gfs.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        mv = m_valid[..., None, None].expand(B, m_valid.shape[1], 17, 13)
        tf = time_f[..., None, None].expand(B, time_f.shape[1], 17, 13)
        fg = self.enc_gfs(torch.cat([xg, mv, syn_17x13, tf], dim=1))
        f_up = F.grid_sample(fg, grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True)

        h_gate = torch.tanh(self.hour_proj(time_f))[..., None, None]
        st_mod = self.static_emb.expand(B, -1, -1, -1) * (1.0 + 0.5 * h_gate)
        tb = topo_bank.expand(B, -1, -1, -1)

        q0 = self.stem(torch.cat([f_up, x_wrf, tb, st_mod], dim=1))
        q_tok = q0.flatten(2).transpose(1, 2)  # (B, 2450, w)
        kv_tok = self.kv_norm(fg.flatten(2).transpose(1, 2) + self.kv_pos)
        attn_out = self.cross_attn(self.q_norm(q_tok), kv_tok, kv_tok, need_weights=False)[0]
        q_tok = q_tok + attn_out
        q_tok = q_tok + self.ffn(self.ffn_norm(q_tok))
        h = q0 + q_tok.transpose(1, 2).reshape(B, -1, 70, 35)

        h = self.res3(self.res2(self.res1(h)))
        return self.heads(h, tb, x_wrf, y_base)


class ASPPBlock(nn.Module):
    def __init__(self, ch, dropout=0.12):
        super().__init__()
        b = max(8, ch // 4)
        self.b1 = nn.Sequential(nn.Conv2d(ch, b, 1, bias=False), nn.BatchNorm2d(b), nn.GELU())
        self.b2 = nn.Sequential(nn.Conv2d(ch, b, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(b), nn.GELU())
        self.b3 = nn.Sequential(nn.Conv2d(ch, b, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(b), nn.GELU())
        self.b4 = nn.Sequential(nn.Conv2d(ch, b, 3, padding=8, dilation=8, bias=False), nn.BatchNorm2d(b), nn.GELU())
        self.proj = nn.Sequential(
            nn.Conv2d(b * 4, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )

    def forward(self, x):
        cat = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return F.gelu(x + self.proj(cat))


class AndesTemporalGRU(nn.Module):
    """Familia 3: Conv2d compartida por lag + BiGRU ligero por celda 17x13 + bloque ASPP 70x35."""

    def __init__(self, n_lags=11, gfs_ch=7, syn_ch=10, wrf_ch=41, topo_ch=14, time_ch=10, w=72):
        super().__init__()
        self.center_idx = LAGS_V2.index(0) if 0 in LAGS_V2 else n_lags // 2
        self.lag_conv = nn.Sequential(
            nn.Conv2d(gfs_ch + 1, 36, 3, padding=1, bias=False),
            nn.BatchNorm2d(36),
            nn.GELU(),
        )
        self.gru = nn.GRU(36, 36, num_layers=1, bidirectional=True, batch_first=True)
        self.enc_gfs = nn.Sequential(
            nn.Conv2d(72 + syn_ch + time_ch, w, 1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            SynopticAttention(w, heads=4),
        )
        self.static_emb = nn.Parameter(torch.zeros(1, 6, 70, 35))
        self.hour_proj = nn.Linear(time_ch, 6)

        in_fine = w + wrf_ch + topo_ch + 6
        self.stem = nn.Sequential(nn.Conv2d(in_fine, w, 1, bias=False), nn.BatchNorm2d(w), nn.GELU())
        self.aspp = ASPPBlock(w, dropout=0.12)
        self.res1 = DilatedBNResBlock(w, dilation=1, dropout=0.12)
        self.res2 = DilatedBNResBlock(w, dilation=2, dropout=0.12)
        self.heads = SpecializedHeads(w)

    def forward(self, x_gfs, m_valid, syn_17x13, x_wrf, y_base, time_f, grid, topo_bank):
        B, L, H, W, C = x_gfs.shape
        x_gfs, m_valid, syn_17x13, x_wrf = _augment_inputs(self.training, x_gfs, m_valid, syn_17x13, x_wrf, self.center_idx)

        m_exp = m_valid.view(B, L, 1, 1, 1).expand(B, L, H, W, 1)
        lag_in = torch.cat([x_gfs, m_exp], dim=-1).permute(0, 1, 4, 2, 3).reshape(B * L, C + 1, H, W)
        lag_f = self.lag_conv(lag_in).reshape(B, L, 36, H, W)

        seq = lag_f.permute(0, 3, 4, 1, 2).reshape(B * H * W, L, 36)
        gru_out, _ = self.gru(seq)
        gru_feat = (gru_out[:, self.center_idx, :] + 0.5 * gru_out.mean(dim=1)).reshape(B, H, W, 72).permute(0, 3, 1, 2)

        tf = time_f[..., None, None].expand(B, time_f.shape[1], H, W)
        fg = self.enc_gfs(torch.cat([gru_feat, syn_17x13, tf], dim=1))
        f_up = F.grid_sample(fg, grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True)

        h_gate = torch.tanh(self.hour_proj(time_f))[..., None, None]
        st_mod = self.static_emb.expand(B, -1, -1, -1) * (1.0 + 0.5 * h_gate)
        tb = topo_bank.expand(B, -1, -1, -1)

        h = self.stem(torch.cat([f_up, x_wrf, tb, st_mod], dim=1))
        h = self.res2(self.res1(self.aspp(h)))
        return self.heads(h, tb, x_wrf, y_base)

class DirectGfsRidge:
    """Familia 4 (ML): Ridge ponderado directo sobre residuo fisico Y - y_base (sin fuga estacional)."""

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

    def _extract_features(self, W_gfs, M_valid, X_wrf, times, fit_stats=False):
        N = len(W_gfs)
        c_idx = LAGS_V2.index(0)
        W_sub = W_gfs[:, [c_idx - 2, c_idx, c_idx + 2], :, :, :6]
        gfs_flat = W_sub.reshape(N, -1)
        if fit_stats:
            self.mu_glob = gfs_flat.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            self.sd_glob = gfs_flat.std(axis=0, keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
            gfs_z = (gfs_flat - self.mu_glob) / self.sd_glob
            self.pca = PCA(n_components=min(self.n_pca, N - 1), random_state=42)
            pcs = self.pca.fit_transform(gfs_z).astype(np.float32)
        else:
            gfs_z = (gfs_flat - self.mu_glob) / self.sd_glob
            pcs = self.pca.transform(gfs_z).astype(np.float32)

        tf = build_time_features_compact(times, M_valid)
        inter_glob = (tf[:, :2, None] * pcs[:, None, :4]).reshape(N, -1)
        F_glob = np.concatenate([np.ones((N, 1), dtype=np.float32), tf, pcs, inter_glob], axis=1)

        # X_wrf (N, 41, 70, 35)
        idx_loc = list(range(0, 21)) + list(range(24, 28)) + list(range(36, 41))
        loc_raw = np.transpose(X_wrf[:, idx_loc], (0, 2, 3, 1)).reshape(N, 2450, len(idx_loc))
        if fit_stats:
            self.mu_loc = loc_raw.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            self.sd_loc = loc_raw.std(axis=0, keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
        loc_z = (loc_raw - self.mu_loc) / self.sd_loc
        inter_loc = (tf[:, :2, None, None] * loc_z[:, None, :, :4]).transpose(0, 2, 1, 3).reshape(N, 2450, 8)
        F_loc = np.concatenate([loc_z, inter_loc], axis=2).astype(np.float32)
        return F_glob, F_loc

    def _build_normal_eq(self, F_glob, F_loc, Y_res, sample_w):
        N, P, L = F_loc.shape
        G = F_glob.shape[1]
        D = G + L
        dev = "cuda" if torch.cuda.is_available() else "cpu"

        sqrt_w = torch.tensor(np.sqrt(sample_w), dtype=torch.float32, device=dev)
        Fg = torch.tensor(F_glob, dtype=torch.float32, device=dev) * sqrt_w[:, None]
        Fl = torch.tensor(F_loc, dtype=torch.float32, device=dev) * sqrt_w[:, None, None]
        Yt = torch.tensor(Y_res.reshape(N, P, 4), dtype=torch.float32, device=dev) * sqrt_w[:, None, None]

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

    def _solve(self, XtX, XtY, alpha_list):
        P, D, _ = XtX.shape
        eye = torch.eye(D, dtype=torch.float32, device=XtX.device)
        eye[0, 0] = 0.0
        ws = []
        for k in range(4):
            A = XtX + alpha_list[k] * eye.unsqueeze(0)
            W_k = torch.linalg.solve(A, XtY[:, :, k : k + 1]).squeeze(-1)
            ws.append(W_k.cpu())
        return ws

    def _predict_res(self, F_glob, F_loc, weights_by_var):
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
        return out.reshape(N, 70, 35, 4)

    def fit(self, W_gfs, M_valid, X_wrf, times, Y_true, y_base, sample_w):
        n = len(W_gfs)
        cut = int(n * 0.85)
        in_m = np.zeros(n, dtype=bool)
        in_m[:cut] = True
        iv_m = ~in_m
        Y_res = (Y_true - y_base).astype(np.float32)

        Fg_in, Fl_in = self._extract_features(W_gfs[in_m], M_valid[in_m], X_wrf[in_m], times[in_m], fit_stats=True)
        Fg_iv, Fl_iv = self._extract_features(W_gfs[iv_m], M_valid[iv_m], X_wrf[iv_m], times[iv_m], fit_stats=False)
        XtX_in, XtY_in = self._build_normal_eq(Fg_in, Fl_in, Y_res[in_m], sample_w[in_m])

        best_alphas = [self.alphas[0]] * 4
        best_rmses = [1e9] * 4
        for a in self.alphas:
            ws = self._solve(XtX_in, XtY_in, [a] * 4)
            pred_phys = y_base[iv_m] + self._predict_res(Fg_iv, Fl_iv, ws)
            for k in range(4):
                pk = np.clip(pred_phys[..., k], 0.0, 100.0) if k == 0 else pred_phys[..., k]
                rmse = float(np.sqrt(((pk.astype(np.float64) - Y_true[iv_m, ..., k].astype(np.float64)) ** 2).mean()))
                if rmse < best_rmses[k]:
                    best_rmses[k] = rmse
                    best_alphas[k] = a
        self.best_alphas = best_alphas

        Fg_all, Fl_all = self._extract_features(W_gfs, M_valid, X_wrf, times, fit_stats=True)
        XtX_all, XtY_all = self._build_normal_eq(Fg_all, Fl_all, Y_res, sample_w)
        self.W_per_var = self._solve(XtX_all, XtY_all, best_alphas)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def predict(self, W_gfs, M_valid, X_wrf, times, y_base):
        Fg, Fl = self._extract_features(W_gfs, M_valid, X_wrf, times, fit_stats=False)
        pred = y_base + self._predict_res(Fg, Fl, self.W_per_var)
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        return pred.astype(np.float32)


def build_model_by_family(family, w, topo_ch=14, wrf_ch=41, gfs_ch=7, syn_ch=10, time_ch=10, n_lags=11):
    if family == "resnet":
        return AndesDilatedResNetV2(n_lags=n_lags, gfs_ch=gfs_ch, syn_ch=syn_ch, wrf_ch=wrf_ch, topo_ch=topo_ch, time_ch=time_ch, w=w)
    if family == "cross":
        return AndesCrossAttnNet(n_lags=n_lags, gfs_ch=gfs_ch, syn_ch=syn_ch, wrf_ch=wrf_ch, topo_ch=topo_ch, time_ch=time_ch, w=w)
    if family == "gru":
        return AndesTemporalGRU(n_lags=n_lags, gfs_ch=gfs_ch, syn_ch=syn_ch, wrf_ch=wrf_ch, topo_ch=topo_ch, time_ch=time_ch, w=w)
    raise ValueError(f"Familia desconocida: {family}")


def train_v2_model(
    family,
    W_gfs_trn,
    M_valid_trn,
    syn_trn,
    X_wrf_trn,
    y_base_trn,
    time_f_trn,
    Y_trn,
    sample_w,
    clim_trn_rmse,
    grid_t,
    topo_t,
    loss_mode="v1_rmse",
    seed=42,
    epochs=28,
    width=72,
    batch_size=64,
):
    set_seed(seed)
    dev = grid_t.device
    use_amp = dev.type == "cuda"
    in_dtype = torch.float32

    mu_g = W_gfs_trn.mean(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_g = W_gfs_trn.std(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Xg_norm = ((W_gfs_trn - mu_g) / sd_g).astype(np.float32)

    syn_nchw = np.transpose(syn_trn, (0, 3, 1, 2)).astype(np.float32)
    mu_s = syn_nchw.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_s = syn_nchw.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Syn_norm = ((syn_nchw - mu_s) / sd_s).astype(np.float32)

    Xg_cpu = torch.from_numpy(Xg_norm)
    Mv_cpu = torch.from_numpy(M_valid_trn.astype(np.float32))
    Sy_cpu = torch.from_numpy(Syn_norm)
    Xw_cpu = torch.from_numpy(X_wrf_trn.astype(np.float32))
    Yb_cpu = torch.from_numpy(y_base_trn.astype(np.float32))
    Tf_cpu = torch.from_numpy(time_f_trn.astype(np.float32))
    Yt_cpu = torch.from_numpy(Y_trn.astype(np.float32))
    Wt_cpu = torch.from_numpy(sample_w.astype(np.float32))
    if use_amp:
        Xg_cpu = Xg_cpu.pin_memory()
        Mv_cpu = Mv_cpu.pin_memory()
        Sy_cpu = Sy_cpu.pin_memory()
        Xw_cpu = Xw_cpu.pin_memory()
        Yb_cpu = Yb_cpu.pin_memory()
        Tf_cpu = Tf_cpu.pin_memory()
        Yt_cpu = Yt_cpu.pin_memory()
        Wt_cpu = Wt_cpu.pin_memory()

    model = build_model_by_family(
        family,
        w=width,
        topo_ch=topo_t.shape[1],
        wrf_ch=X_wrf_trn.shape[1],
        gfs_ch=W_gfs_trn.shape[-1],
        syn_ch=syn_trn.shape[-1],
        time_ch=time_f_trn.shape[1],
        n_lags=W_gfs_trn.shape[1],
    ).to(dev)
    criterion = V2MetricLoss(clim_trn_rmse, mode=loss_mode).to(dev)

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.986

    opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=1e-3)
    N = len(Xg_cpu)
    steps_per_ep = int(np.ceil(N / batch_size))
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.8e-3, epochs=epochs, steps_per_epoch=steps_per_ep)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_amp)
    step_count = 0

    tag = f"{family}(w={width},s={seed},{loss_mode})"
    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        criterion.train()
        perm_cpu = torch.randperm(N)
        ep_loss = 0.0

        for s in range(0, N, batch_size):
            b = perm_cpu[s : s + batch_size]
            xg = Xg_cpu[b].to(dev, non_blocking=use_amp)
            mv = Mv_cpu[b].to(dev, non_blocking=use_amp)
            sy = Sy_cpu[b].to(dev, non_blocking=use_amp)
            xw = Xw_cpu[b].to(dev, non_blocking=use_amp)
            yb = Yb_cpu[b].to(dev, non_blocking=use_amp)
            tf = Tf_cpu[b].to(dev, non_blocking=use_amp)
            yt = Yt_cpu[b].to(dev, non_blocking=use_amp)
            wt = Wt_cpu[b].to(dev, non_blocking=use_amp)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(xg, mv, sy, xw, yb, tf, grid_t, topo_t)
                loss = criterion(pred, yt, wt)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale and step_count < total_steps:
                sched.step()
                step_count += 1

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
    del Xg_cpu, Mv_cpu, Sy_cpu, Xw_cpu, Yb_cpu, Tf_cpu, Yt_cpu, Wt_cpu, criterion
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()

    return model, {"mu_g": mu_g, "sd_g": sd_g, "mu_s": mu_s, "sd_s": sd_s}


@torch.no_grad()
def predict_v2_model(model, stats, W_gfs, M_valid, syn, X_wrf, y_base, time_f, grid_t, topo_t, bs=64):
    dev = grid_t.device
    use_amp = dev.type == "cuda"
    Xg_norm = ((W_gfs - stats["mu_g"]) / stats["sd_g"]).astype(np.float32)
    syn_nchw = np.transpose(syn, (0, 3, 1, 2)).astype(np.float32)
    Syn_norm = ((syn_nchw - stats["mu_s"]) / stats["sd_s"]).astype(np.float32)

    model.eval()
    preds = []
    for s in range(0, len(Xg_norm), bs):
        xg = torch.tensor(Xg_norm[s : s + bs], dtype=torch.float32, device=dev)
        mv = torch.tensor(M_valid[s : s + bs], dtype=torch.float32, device=dev)
        sy = torch.tensor(Syn_norm[s : s + bs], dtype=torch.float32, device=dev)
        xw = torch.tensor(X_wrf[s : s + bs], dtype=torch.float32, device=dev)
        yb = torch.tensor(y_base[s : s + bs], dtype=torch.float32, device=dev)
        tf = torch.tensor(time_f[s : s + bs], dtype=torch.float32, device=dev)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(xg, mv, sy, xw, yb, tf, grid_t, topo_t)
        preds.append(out.float().cpu().numpy())

    arr = np.concatenate(preds, axis=0)
    arr[..., 0] = np.clip(arr[..., 0], 0.0, 100.0)
    return arr.astype(np.float32)