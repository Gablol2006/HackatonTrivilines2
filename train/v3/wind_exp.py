"""
AndesWindNet (1 semilla, 30 epocas) — Modelo especializado SOLO en Viento (U, V):
  - Multi-radio Winstral Sx dinamico (6 km, 15 km, 30 km)
  - Hessiano del DEM (curvatura de valles) + contraste termico costa-sierra
  - Cross-Attention (2,450 celdas 3 km <- 221 columnas GFS) + bloque ASPP (dilataciones 1, 2, 4, 8)
  - Filtro estricto en bloques b2 y b3 (cada 3h UTC): solo entra si mejora U+V en AMBOS bloques.
"""
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, map_coordinates

torch.backends.cudnn.benchmark = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(TRAIN_DIR, ".."))
DATA = os.path.join(ROOT, "data")
CKPT = os.path.join(ROOT, "train", "checkpoints")
PREDS = os.path.join(ROOT, "train", "preds")
OOF = os.path.join(ROOT, "train", "oof")
OUT_DIR = HERE  # en esta PC: train/v3
os.makedirs(OUT_DIR, exist_ok=True)

if TRAIN_DIR not in sys.path:
    sys.path.insert(0, TRAIN_DIR)
import diego_lib as D  # noqa: E402

VARS = ["RH", "T", "U", "V"]
BLOCKS = {2: "2024-05-28", 3: "2024-06-16"}


def compute_sx_radii_and_d2xy(dem):
    H, W = dem.shape
    rr, cc = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    out = {}
    for rad in (2, 5):  # 6 km y 15 km (30 km = rad 10 ya viene en sx_8)
        sx_list = []
        for dr, dc in D.WINSTRAL_DIRS:
            step_m = 3000.0 * float(np.hypot(dr, dc))
            best = np.full((H, W), -1.0, dtype=np.float32)
            for d_pix in range(1, rad + 1):
                coords = np.stack([rr + d_pix * dr, cc + d_pix * dc], axis=0)
                dem_shift = map_coordinates(dem, coords, order=1, mode="nearest")
                ang = np.arctan((dem_shift - dem) / (d_pix * step_m)).astype(np.float32)
                best = np.maximum(best, ang)
            sx_list.append(best)
        out[rad] = np.stack(sx_list, axis=0).astype(np.float32)

    dem_s1 = gaussian_filter(dem.astype(np.float32), sigma=1.0).astype(np.float32)
    g_y, _ = np.gradient(dem_s1, 3000.0)
    _, d2xy = np.gradient(g_y, 3000.0)
    d2xy = (d2xy / (float(d2xy.std(dtype=np.float64)) + 1e-9)).astype(np.float32)
    return out, d2xy


class WindLoss(nn.Module):
    """ema_rmse puro sobre (U, V) + suavizado espacial suave que decae a 0 desde la epoca 18."""

    def __init__(self, clim_uv_rmse):
        super().__init__()
        cr = torch.as_tensor(clim_uv_rmse, dtype=torch.float32).clamp(min=1e-4)
        self.register_buffer("clim_rmse", cr)
        self.register_buffer("ema_rmse", (0.75 * cr).clone())

    def forward(self, pred_uv, true_uv, wb, grad_w=0.0):
        w_norm = wb / (wb.sum() + 1e-8)
        sq = (pred_uv.float() - true_uv) ** 2
        mse_uv = (sq.mean(dim=(1, 2)) * w_norm[:, None]).sum(dim=0)

        if self.training:
            with torch.no_grad():
                b_rmse = torch.sqrt(mse_uv.detach() + 1e-6)
                self.ema_rmse.mul_(0.98).add_(b_rmse, alpha=0.02)
        ref = torch.clamp(self.ema_rmse, min=0.25 * self.clim_rmse, max=1.25 * self.clim_rmse)
        loss_uv = (mse_uv / (2.0 * self.clim_rmse * ref)).mean()

        if grad_w > 0.0:
            dy = torch.abs((pred_uv.float()[:, 1:, :, :] - pred_uv.float()[:, :-1, :, :]) - (true_uv[:, 1:, :, :] - true_uv[:, :-1, :, :])).mean()
            dx = torch.abs((pred_uv.float()[:, :, 1:, :] - pred_uv.float()[:, :, :-1, :]) - (true_uv[:, :, 1:, :] - true_uv[:, :, :-1, :])).mean()
            return loss_uv + grad_w * (dy + dx)
        return loss_uv


class AndesWindNet(nn.Module):
    def __init__(self, n_lags=11, gfs_ch=7, syn_ch=10, wrf_ch=46, topo_ch=15, time_ch=10, w=72):
        super().__init__()
        in_gfs = n_lags * gfs_ch + n_lags + syn_ch + time_ch
        self.enc_gfs = nn.Sequential(
            nn.Conv2d(in_gfs, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            D.DilatedBNResBlock(w, dilation=1, dropout=0.08),
            D.SynopticAttention(w, heads=4),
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
        self.aspp = D.ASPPBlock(w, dropout=0.12)
        self.res1 = D.DilatedBNResBlock(w, dilation=1, dropout=0.12)
        self.res2 = D.DilatedBNResBlock(w, dilation=2, dropout=0.12)
        self.head_uv = nn.Sequential(D.DilatedBNResBlock(w, dilation=1, dropout=0.08), nn.Conv2d(w, 2, 1))
        self.register_buffer("uv_scale", torch.tensor([3.0, 3.0], dtype=torch.float32))

    def forward(self, x_gfs, m_valid, syn_17x13, x_wrf, yb_uv, time_f, grid, topo_bank):
        B = x_gfs.shape[0]
        if self.training:
            x_gfs = x_gfs + 0.018 * torch.randn_like(x_gfs)
            syn_17x13 = syn_17x13 + 0.018 * torch.randn_like(syn_17x13)
            x_wrf = x_wrf + 0.018 * torch.randn_like(x_wrf)

        xg = x_gfs.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        mv = m_valid[..., None, None].expand(B, m_valid.shape[1], 17, 13)
        tf = time_f[..., None, None].expand(B, time_f.shape[1], 17, 13)
        fg = self.enc_gfs(torch.cat([xg, mv, syn_17x13, tf], dim=1))
        f_up = F.grid_sample(fg, grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True)

        h_gate = torch.tanh(self.hour_proj(time_f))[..., None, None]
        st_mod = self.static_emb.expand(B, -1, -1, -1) * (1.0 + 0.5 * h_gate)
        tb = topo_bank.expand(B, -1, -1, -1)

        q0 = self.stem(torch.cat([f_up, x_wrf, tb, st_mod], dim=1))
        q_tok = q0.flatten(2).transpose(1, 2)
        kv_tok = self.kv_norm(fg.flatten(2).transpose(1, 2) + self.kv_pos)
        q_tok = q_tok + self.cross_attn(self.q_norm(q_tok), kv_tok, kv_tok, need_weights=False)[0]
        q_tok = q_tok + self.ffn(self.ffn_norm(q_tok))
        h = q0 + q_tok.transpose(1, 2).reshape(B, -1, 70, 35)

        h = self.res2(self.res1(self.aspp(h)))
        delta = self.head_uv(h).permute(0, 2, 3, 1)
        return yb_uv + delta * self.uv_scale


def add_wind_extra(Xw, w0, X_s2n, sx_radii, glat, glon, wlat, wlon, mu_ex=None, sd_ex=None):
    u0, v0, w_spd = w0[..., 2], w0[..., 3], w0[..., 4]
    u2, d2 = D.compute_dynamic_winstral(u0, v0, w_spd, sx_radii[2])
    u5, d5 = D.compute_dynamic_winstral(u0, v0, w_spd, sx_radii[5])
    t_anom_gfs = (X_s2n[..., 1:2] - X_s2n[..., 1:2].mean(axis=(1, 2), keepdims=True, dtype=np.float64)).astype(np.float32)
    t_contrast = D.bilinear_interp_s2n(t_anom_gfs, glat, glon, wlat, wlon)[..., 0]
    ex = np.stack([u2, d2, u5, d5, t_contrast], axis=1).astype(np.float32)
    if mu_ex is None:
        mu_ex = ex.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
        sd_ex = ex.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    ex_n = ((ex - mu_ex) / sd_ex).astype(np.float32)
    return np.concatenate([Xw, ex_n], axis=1).astype(np.float32), mu_ex, sd_ex


def train_and_eval_wind(X_trn, Y_trn, t_trn, X_ev, t_ev, glat, glon, wlat, wlon, topo_bank15, sx_8, sx_radii, dz_dx, dz_dy, d_elev_gfs, grid_t, topo_t, seed=42, epochs=30):
    D.set_seed(seed)
    dev = D.DEV
    use_amp = dev.type == "cuda"
    h_trn = D.hour_of(t_trn)
    clim_trn = D.climatology(Y_trn, t_trn)
    clim_uv_rmse = np.sqrt(((clim_trn[h_trn, ..., 2:].astype(np.float64) - Y_trn[..., 2:].astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)
    sw = D.make_sample_weights_v2(X_trn, X_ev, mode="gentle_cs")

    W_trn, M_trn = D.build_windows_and_masks(D.add_gfs_phys_channels(X_trn), t_trn)
    W_ev, M_ev = D.build_windows_and_masks(D.add_gfs_phys_channels(X_ev), t_ev)
    syn_trn, syn_ev = D.compute_synoptic_17x13(X_trn), D.compute_synoptic_17x13(X_ev)

    Xw_trn, w0_trn, mu_w, sd_w = D.prepare_wrf_compact_v2(W_trn, M_trn, syn_trn, glat, glon, wlat, wlon, sx_8, dz_dx, dz_dy)
    Xw_ev, w0_ev, _, _ = D.prepare_wrf_compact_v2(W_ev, M_ev, syn_ev, glat, glon, wlat, wlon, sx_8, dz_dx, dz_dy, mu_w, sd_w)
    Xw_trn, mu_ex, sd_ex = add_wind_extra(Xw_trn, w0_trn, X_trn, sx_radii, glat, glon, wlat, wlon)
    Xw_ev, _, _ = add_wind_extra(Xw_ev, w0_ev, X_ev, sx_radii, glat, glon, wlat, wlon, mu_ex, sd_ex)

    yb_trn = D.build_gfs_base_v2(w0_trn, d_elev_gfs)[..., 2:].astype(np.float32)
    yb_ev = D.build_gfs_base_v2(w0_ev, d_elev_gfs)[..., 2:].astype(np.float32)
    tf_trn = D.build_time_features_compact(t_trn, M_trn)
    tf_ev = D.build_time_features_compact(t_ev, M_ev)

    mu_g = W_trn.mean(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_g = W_trn.std(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Xg_norm = ((W_trn - mu_g) / sd_g).astype(np.float32)
    syn_nchw = np.transpose(syn_trn, (0, 3, 1, 2)).astype(np.float32)
    mu_s = syn_nchw.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_s = syn_nchw.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Syn_norm = ((syn_nchw - mu_s) / sd_s).astype(np.float32)

    Xg_cpu = torch.from_numpy(Xg_norm)
    Mv_cpu = torch.from_numpy(M_trn.astype(np.float32))
    Sy_cpu = torch.from_numpy(Syn_norm)
    Xw_cpu = torch.from_numpy(Xw_trn.astype(np.float32))
    Yb_cpu = torch.from_numpy(yb_trn)
    Tf_cpu = torch.from_numpy(tf_trn.astype(np.float32))
    Yt_cpu = torch.from_numpy(Y_trn[..., 2:].astype(np.float32))
    Wt_cpu = torch.from_numpy(sw.astype(np.float32))
    if use_amp:
        Xg_cpu, Mv_cpu, Sy_cpu, Xw_cpu = Xg_cpu.pin_memory(), Mv_cpu.pin_memory(), Sy_cpu.pin_memory(), Xw_cpu.pin_memory()
        Yb_cpu, Tf_cpu, Yt_cpu, Wt_cpu = Yb_cpu.pin_memory(), Tf_cpu.pin_memory(), Yt_cpu.pin_memory(), Wt_cpu.pin_memory()

    model = AndesWindNet(wrf_ch=Xw_trn.shape[1], topo_ch=topo_t.shape[1]).to(dev)
    criterion = WindLoss(clim_uv_rmse).to(dev)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    N = len(Xg_cpu)
    steps_ep = int(np.ceil(N / 64))
    total_steps = epochs * steps_ep
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, epochs=epochs, steps_per_epoch=steps_ep)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_amp)
    step_c = 0

    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        criterion.train()
        perm = torch.randperm(N)
        ep_loss = 0.0
        gw = 0.02 * max(0.0, 1.0 - ep / 18.0) if ep < 18 else 0.0

        for s in range(0, N, 64):
            b = perm[s : s + 64]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(
                    Xg_cpu[b].to(dev, non_blocking=use_amp),
                    Mv_cpu[b].to(dev, non_blocking=use_amp),
                    Sy_cpu[b].to(dev, non_blocking=use_amp),
                    Xw_cpu[b].to(dev, non_blocking=use_amp),
                    Yb_cpu[b].to(dev, non_blocking=use_amp),
                    Tf_cpu[b].to(dev, non_blocking=use_amp),
                    grid_t,
                    topo_t,
                )
                loss = criterion(pred, Yt_cpu[b].to(dev, non_blocking=use_amp), Wt_cpu[b].to(dev, non_blocking=use_amp), grad_w=gw)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            old_s = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_s and step_c < total_steps:
                sched.step()
                step_c += 1
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema_state[k].mul_(0.986).add_(v.detach(), alpha=0.014)
                    else:
                        ema_state[k].copy_(v)
            ep_loss += float(loss.item())
        if (ep + 1) in (1, 15, epochs):
            print(f"    [AndesWindNet(s={seed})] ep {ep+1:02d}/{epochs} · loss={ep_loss/steps_ep:.4f} ({time.time()-t_ep:.2f}s/ep)", flush=True)

    model.load_state_dict(ema_state)
    model.eval()
    Xg_ev = ((W_ev - mu_g) / sd_g).astype(np.float32)
    Syn_ev = ((np.transpose(syn_ev, (0, 3, 1, 2)).astype(np.float32) - mu_s) / sd_s).astype(np.float32)
    preds = []
    with torch.no_grad():
        for s in range(0, len(Xg_ev), 64):
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(
                    torch.tensor(Xg_ev[s : s + 64], device=dev),
                    torch.tensor(M_ev[s : s + 64], device=dev),
                    torch.tensor(Syn_ev[s : s + 64], device=dev),
                    torch.tensor(Xw_ev[s : s + 64], device=dev),
                    torch.tensor(yb_ev[s : s + 64], device=dev),
                    torch.tensor(tf_ev[s : s + 64], device=dev),
                    grid_t,
                    topo_t,
                )
            preds.append(out.float().cpu().numpy())
    del model, Xg_cpu, Mv_cpu, Sy_cpu, Xw_cpu, Yb_cpu, Tf_cpu, Yt_cpu, Wt_cpu
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()
    return np.concatenate(preds, axis=0).astype(np.float32)


def run_ridge_fut(Xall_n2s, Ytr_all, tall, tr_idx, ev_idx, center):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    lags = [-3, -2, -1, 0, 1, 2, 3]
    ts_all = pd.to_datetime(tall, format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts_all)}
    W = np.empty((len(Xall_n2s), len(lags)) + Xall_n2s.shape[1:], dtype=np.float32)
    for i, k in enumerate(ts_all):
        for j, lag in enumerate(lags):
            W[i, j] = Xall_n2s[pos.get(k + pd.Timedelta(hours=lag), i)]
    W = W.reshape(len(Xall_n2s), -1)

    w = 0.5 ** (np.abs((ts_all[tr_idx] - center).total_seconds().values) / 86400.0 / 45.0)
    w_t = torch.tensor(w / w.mean(), dtype=torch.float32, device=dev)

    h = np.array([int(k[-2:]) for k in tall])
    ht = torch.tensor(h, dtype=torch.long, device=dev)
    Yg = torch.tensor(Ytr_all[tr_idx], dtype=torch.float32, device=dev)
    tri = torch.tensor(tr_idx, dtype=torch.long, device=dev)
    clim = torch.stack([(Yg[ht[tri] == k] * w_t[ht[tri] == k][:, None, None, None]).sum(0) / w_t[ht[tri] == k].sum() for k in range(24)])

    Fx = torch.tensor(W, dtype=torch.float32, device=dev)
    mu, sd = Fx[tri].mean(0), Fx[tri].std(0) + 1e-6
    Fx = (Fx - mu) / sd
    _, _, V = torch.pca_lowrank(Fx[tri], q=128, center=False)
    Z = Fx @ V
    Z = Z / Z[tri].std(0)
    hh = ht.float() * 2.0 * np.pi / 24.0
    Z = torch.cat([Z] + [fn(k * hh)[:, None] for k in (1, 2, 3) for fn in (torch.sin, torch.cos)] + [torch.ones(len(Z), 1, device=dev)], dim=1)

    A = (Yg - clim[ht[tri]]).reshape(len(tr_idx), -1)
    del Yg
    sw = w_t.sqrt()[:, None]
    Zt = Z[tri] * sw
    Wt = torch.linalg.solve(Zt.T @ Zt + 300.0 * torch.eye(Z.shape[1], device=dev), Zt.T @ (A * sw))
    ev = torch.tensor(ev_idx, dtype=torch.long, device=dev)
    pred = ((Z[ev] @ Wt).reshape(-1, 70, 35, 4) + clim[ht[ev]]).cpu().numpy().astype(np.float32)
    return pred


def main():
    t0 = time.time()
    d = D.load_official_data(D.DATA_DIR)
    Xtr, Ytr, ttr = d["Xtr_s2n"], d["Ytr"], np.asarray(d["ttr"]).astype(str)
    Xte, tte = d["Xte_s2n"], np.asarray(d["tte"]).astype(str)
    glat, glon, wlat, wlon, dem = d["glat_s2n"], d["glon"], d["wlat"], d["wlon"], d["dem"]

    Xtr_raw = np.load(os.path.join(DATA, "train.npz"))["X"].astype(np.float32)
    Xte_raw = np.load(os.path.join(DATA, "test.npz"))["X"].astype(np.float32)
    Xall_raw = np.concatenate([Xtr_raw, Xte_raw], axis=0)
    tall = np.concatenate([ttr, tte], axis=0)

    topo_bank14, sx_8, dz_dx, dz_dy, d_elev_gfs = D.build_topo_bank_compact(wlat, wlon, dem)
    sx_radii, d2xy = compute_sx_radii_and_d2xy(dem)
    topo_bank15 = np.concatenate([topo_bank14, d2xy[None]], axis=0).astype(np.float32)
    grid_t = torch.tensor(D.make_grid_sample_coords(glat, glon, wlat, wlon), dtype=torch.float32, device=D.DEV)
    topo_t = torch.tensor(topo_bank15[None], dtype=torch.float32, device=D.DEV)

    ts = pd.to_datetime(ttr, format="%Y%m%d%H")
    h_all = D.hour_of(ttr)
    ours_fams = [("hl45_ema_f3_e45", [0, 1, 2]), ("hl45_ema_e45", [0, 1, 2, 3]), ("dec3dil_ema_e45", [0, 1]), ("unet64_e45", [0, 1])]
    gru_seeds = [202, 303, 404, 505, 606, 707, 808]

    val_uv, base_uv, B = {}, {}, {}
    for b, d_str in BLOCKS.items():
        s0 = pd.Timestamp(d_str)
        va_mask = (ts >= s0) & (ts < s0 + pd.Timedelta(days=14))
        gap_mask = (ts >= s0 - pd.Timedelta(days=2)) & (ts < s0 + pd.Timedelta(days=16))
        trm = ~gap_mask
        tr_idx = np.where(trm)[0]
        idx = np.where(va_mask)[0]
        m3 = (h_all[idx] % 3) == 0
        clim = np.stack([Ytr[trm][h_all[trm] == k].mean(axis=0, dtype=np.float64) for k in range(24)]).astype(np.float32)
        B[b] = {"Y": Ytr[idx][m3][..., 2:], "C": clim[h_all[idx]][m3][..., 2:]}

        print(f"\n[Bloque b{b}] Entrenando AndesWindNet (seed=42, 30 ep)...", flush=True)
        p_wind = train_and_eval_wind(
            Xtr[trm], Ytr[trm], ttr[trm], Xtr[va_mask], ttr[va_mask],
            glat, glon, wlat, wlon, topo_bank15, sx_8, sx_radii, dz_dx, dz_dy, d_elev_gfs, grid_t, topo_t, seed=42, epochs=30,
        )
        np.save(os.path.join(OUT_DIR, f"wind_s42_b{b}.npy"), p_wind)
        val_uv[b] = p_wind[m3]

        gru_b = np.mean([np.load(os.path.join(OOF, f"diego_gru_s{s}_b{b}.npy")).astype(np.float32) for s in gru_seeds], axis=0)[m3][..., 2:]
        ours_b = np.mean([np.mean([np.load(os.path.join(OOF, f"{n}_s{s}_b{b}.npy")).astype(np.float32) for s in ss], axis=0) for n, ss in ours_fams], axis=0)[m3][..., 2:]
        rfut_b = run_ridge_fut(Xall_raw, Ytr, tall, tr_idx, idx, s0 + pd.Timedelta(days=7))[m3][..., 2:]
        base_uv[b] = (0.65 * gru_b + 0.20 * ours_b + 0.15 * rfut_b).astype(np.float32)

    def uv_skills(P_uv, b):
        r = np.sqrt(((P_uv.astype(np.float64) - B[b]["Y"].astype(np.float64)) ** 2).mean(axis=(0, 1, 2)))
        c = np.sqrt(((B[b]["C"].astype(np.float64) - B[b]["Y"].astype(np.float64)) ** 2).mean(axis=(0, 1, 2)))
        return 1.0 - r / c

    print("\n=== Filtro de 2 Bloques (b2 + b3, cada 3h UTC) en Viento (U, V) ===", flush=True)
    for b in (2, 3):
        su, sv = uv_skills(val_uv[b], b)
        bu, bv = uv_skills(base_uv[b], b)
        print(f"  b{b}: Base(0.65*GRU30+0.20*CNNs+0.15*Ridge) U={bu:.4f}, V={bv:.4f} | AndesWindNet solo U={su:.4f}, V={sv:.4f}", flush=True)

    best_alpha = 0.0
    best_gain = 0.0
    for a in (0.04, 0.08, 0.12, 0.16, 0.20):
        g2 = (uv_skills((1.0 - a) * base_uv[2] + a * val_uv[2], 2) - uv_skills(base_uv[2], 2)).mean()
        g3 = (uv_skills((1.0 - a) * base_uv[3] + a * val_uv[3], 3) - uv_skills(base_uv[3], 3)).mean()
        print(f"  alpha_wind={a:.2f} -> delta b2={g2:+.4f}, delta b3={g3:+.4f}", flush=True)
        if g2 > 0 and g3 > 0 and (g2 + g3) > best_gain:
            best_gain = g2 + g3
            best_alpha = a

    use_wind = best_alpha > 0.0
    if use_wind:
        print(f"\n[APROBADO] AndesWindNet mejoro AMBOS bloques (alpha_wind={best_alpha:.2f}). Entrenando full...", flush=True)
        p_wind_full = train_and_eval_wind(
            Xtr, Ytr, ttr, Xte, tte,
            glat, glon, wlat, wlon, topo_bank15, sx_8, sx_radii, dz_dx, dz_dy, d_elev_gfs, grid_t, topo_t, seed=42, epochs=30,
        )
        np.save(os.path.join(OUT_DIR, "wind_s42_full.npy"), p_wind_full)
    else:
        print("\n[DESCARTADO] AndesWindNet no mejoro ambos bloques simultaneamente. Se conserva blend limpio GRU 30ep.", flush=True)
        p_wind_full = None

    def load_mean(paths):
        return np.mean([np.load(p).astype(np.float32) for p in paths], axis=0).astype(np.float32)

    F_resnet = load_mean([os.path.join(CKPT, f"pred_te_resnet_{s}.npy") for s in (42, 101, 202)])
    F_cross = load_mean([os.path.join(CKPT, f"pred_te_cross_{s}.npy") for s in (42, 101, 202)])
    F_gru30 = load_mean(
        [os.path.join(CKPT, f"pred_te_gru_{s}.npy") for s in (42, 101)]
        + [os.path.join(PREDS, f"diego_gru_s{s}.npy") for s in gru_seeds]
    )
    F_dridge = np.load(os.path.join(CKPT, "pred_te_ridge_0.npy")).astype(np.float32)
    WD = np.array([[0.20, 0.50, 0.30, 0.00], [0.35, 0.40, 0.25, 0.00], [0.40, 0.35, 0.15, 0.10], [0.35, 0.35, 0.20, 0.10]], dtype=np.float32)
    Diego_fijo = np.stack([sum(WD[v, j] * [F_resnet, F_cross, F_gru30, F_dridge][j][..., v] for j in range(4)) for v in range(4)], axis=-1).astype(np.float32)

    P_hl_f3 = load_mean([os.path.join(PREDS, f"hl45_ema_f3_e45_s{s}.npy") for s in (0, 1, 2, 3)])
    P_hl = load_mean([os.path.join(PREDS, f"hl45_ema_e45_s{s}.npy") for s in (0, 1)])
    P_dec = load_mean([os.path.join(PREDS, f"dec3dil_ema_e45_s{s}.npy") for s in (0, 1)])
    P_unet = load_mean([os.path.join(PREDS, f"unet64_e45_s{s}.npy") for s in (0, 1)])
    Nuestras_e45 = (0.25 * (P_hl_f3 + P_hl + P_dec + P_unet)).astype(np.float32)

    P_rfut = run_ridge_fut(Xall_raw, Ytr, tall, np.arange(len(ttr)), np.arange(len(ttr), len(tall)), pd.Timestamp("2024-07-02"))

    P = (0.65 * Diego_fijo + 0.20 * Nuestras_e45 + 0.15 * P_rfut).astype(np.float32)
    if use_wind and p_wind_full is not None:
        P[..., 2:] = (1.0 - best_alpha) * P[..., 2:] + best_alpha * p_wind_full
    P[..., 0] = np.clip(P[..., 0], 0.0, 100.0)
    assert np.isfinite(P).all(), "Hay NaN/Inf!"

    sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"))
    pos = {k: i for i, k in enumerate(tte)}
    parts = sample["id"].str.split("_", expand=True)
    ti, ri, ci = parts[0].map(pos).values.astype(int), parts[1].astype(int).values, parts[2].astype(int).values
    sub = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(VARS):
        sub[v] = P[ti, ri, ci, k].round(3)
    assert len(sub) == len(sample) and not sub.isna().any().any()

    prev = pd.read_csv(os.path.join(ROOT, "submission.csv"))
    print("\n=== Auditoria final vs submission.csv anterior (LB 0.51683) ===", flush=True)
    for v in VARS:
        a = prev[v].values.astype(np.float64)
        b = sub[v].values.astype(np.float64)
        corr = float(np.corrcoef(a, b)[0, 1])
        rms_diff = float(np.sqrt(((a - b) ** 2).mean()))
        print(f"  {v:2s}: corr={corr:.4f} | rms_diff={rms_diff:.4f}", flush=True)
        assert corr > 0.96, f"Correlacion baja en {v}: {corr:.4f}"

    out_csv = os.path.join(OUT_DIR, "submission_3080_blend.csv")
    sub.to_csv(out_csv, index=False)
    print(f"\nLISTO en {time.time() - t0:.1f} s -> {out_csv} (use_wind={use_wind}, alpha={best_alpha})", flush=True)


if __name__ == "__main__":
    main()