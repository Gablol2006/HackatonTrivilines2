"""
Step 3: Implementa las 3 tecnicas combinadas en una arquitectura nueva diversa:
  AndesMultiDayThermoUNetV3:
    1) Memoria Multi-Dia GFS (24h, 72h, 120h + amplitud diurna + anomalia vs 72h, gap-aware)
    2) Parametrizacion termodinamica Clausius-Clapeyron (T, dd=T-Td -> RH_cc + gate aprendido)
    3) Encoder BiGRU+SynopticAttn (17x13) -> U-Net multi-escala (70x35 -> 35x18 -> 18x9)
       con SpatialSelfAttention en el cuello y skip completo de relieve (Winstral 6/15/30 km + d_elev)
  Ademas entrena semilla extra s=101 de AndesWindNet (viento U, V).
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

torch.backends.cudnn.benchmark = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, TRAIN_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import diego_lib as D  # noqa: E402
import wind_exp as WEXP  # noqa: E402
import v3_common as C  # noqa: E402


def compute_dd_from_rh_t(rh, t_k):
    rh_s = np.clip(rh.astype(np.float32), 1.0, 100.0)
    tc = t_k.astype(np.float32) - 273.15
    denom = np.maximum(tc + 243.5, 50.0)
    gam = np.log(rh_s / 100.0) + 17.67 * tc / denom
    td_c = 243.5 * gam / np.maximum(17.67 - gam, 1e-3)
    return np.clip(tc - td_c, 0.0, 45.0).astype(np.float32)


def build_hydrostatic_dd_base(w0, d_elev_gfs):
    t_base_k = w0[..., 1] - 0.0065 * d_elev_gfs[None, :, :]
    tc_b = t_base_k - 273.15
    e_base = w0[..., 5] * np.exp(-d_elev_gfs[None, :, :] / 2200.0)
    es_b = 6.112 * np.exp(17.67 * tc_b / np.maximum(tc_b + 243.5, 50.0))
    rh_b = np.clip(100.0 * e_base / np.maximum(es_b, 1e-3), 1.0, 100.0)
    dd_b = compute_dd_from_rh_t(rh_b, t_base_k)
    # inv_softplus(dd_b) para inicializar exactamente en dd_b cuando delta=0
    dd_c = np.maximum(dd_b, 1e-3).astype(np.float64)
    inv_sp = np.where(dd_c > 12.0, dd_c, np.log(np.expm1(dd_c))).astype(np.float32)
    return dd_b, inv_sp


class ThermoV3Loss(nn.Module):
    def __init__(self, clim_rmse):
        super().__init__()
        self.main = D.V2MetricLoss(clim_rmse, mode="ema_rmse")
        self.register_buffer("ema_dd", torch.tensor(3.5, dtype=torch.float32))

    def forward(self, pred_4, dd_pred, yt_4, dd_true, wb):
        loss_4 = self.main(pred_4, yt_4, wb)
        w_norm = wb / (wb.sum() + 1e-8)
        mse_dd = (((dd_pred.float() - dd_true) ** 2).mean(dim=(1, 2)) * w_norm).sum()
        if self.training:
            with torch.no_grad():
                b_dd = torch.sqrt(mse_dd.detach() + 1e-6)
                self.ema_dd.mul_(0.98).add_(b_dd, alpha=0.02)
        ref_dd = torch.clamp(self.ema_dd, min=0.5, max=10.0)
        loss_dd = mse_dd / (2.0 * 5.0 * ref_dd)
        return loss_4 + 0.12 * loss_dd


class ThermoConsistentHeads(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.head_thermo = nn.Sequential(D.DilatedBNResBlock(w, dilation=1, dropout=0.08), nn.Conv2d(w, 4, 1))
        self.head_wind = nn.Sequential(
            nn.Conv2d(w + 8, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            D.DilatedBNResBlock(w, dilation=2, dropout=0.10),
            nn.Conv2d(w, 2, 1),
        )
        self.register_buffer("wind_scale", torch.tensor([3.0, 3.0], dtype=torch.float32))

    def forward(self, h, tb, x_wrf, y_base, dd_inv_base):
        wind_ctx = torch.cat([h, tb[:, 5:7], x_wrf[:, 39:45]], dim=1)
        th = self.head_thermo(h)
        uv = self.head_wind(wind_ctx)
        with torch.amp.autocast("cuda", enabled=False):
            th_f = th.float().permute(0, 2, 3, 1)
            uv_f = uv.float().permute(0, 2, 3, 1)
            yb = y_base.float()
            t_pred = yb[..., 1] + 5.0 * th_f[..., 1]
            rh_dir = yb[..., 0] + 15.0 * th_f[..., 0]
            dd_pred = F.softplus(dd_inv_base.float() + 6.0 * th_f[..., 2])
            tc_p = t_pred - 273.15
            td_p = tc_p - dd_pred
            log_rh = (
                17.67 * td_p / (td_p + 243.5).clamp(min=40.0)
                - 17.67 * tc_p / (tc_p + 243.5).clamp(min=40.0)
            )
            rh_cc = 100.0 * torch.exp(log_rh.clamp(min=-6.0, max=0.0))
            gate = torch.sigmoid(th_f[..., 3])
            rh_pred = gate * rh_dir + (1.0 - gate) * rh_cc
            u_pred = yb[..., 2] + 3.0 * uv_f[..., 0]
            v_pred = yb[..., 3] + 3.0 * uv_f[..., 1]
            pred_4 = torch.stack([rh_pred, t_pred, u_pred, v_pred], dim=-1)
        return pred_4, dd_pred


class SpatialBottleneckAttn(nn.Module):
    def __init__(self, dim=128, h=18, w=9, heads=4):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, h * w, dim) * 0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=0.10, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(0.10), nn.Linear(dim * 2, dim))

    def forward(self, x):
        B, C, H, W = x.shape
        tok = x.flatten(2).transpose(1, 2) + self.pos
        hn = self.norm1(tok)
        tok = tok + self.attn(hn, hn, hn, need_weights=False)[0]
        tok = tok + self.ffn(self.norm2(tok))
        return tok.transpose(1, 2).reshape(B, C, H, W)


class AndesMultiDayThermoUNetV3(nn.Module):
    def __init__(self, n_lags=11, gfs_ch=7, mday_gfs_ch=19, syn_ch=10, wrf_ch=46, mday_wrf_ch=10, topo_ch=15, time_ch=13, w=72):
        super().__init__()
        self.center_idx = D.LAGS_V2.index(0) if 0 in D.LAGS_V2 else n_lags // 2
        self.lag_conv = nn.Sequential(
            nn.Conv2d(gfs_ch + 1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.gru = nn.GRU(32, 32, num_layers=1, bidirectional=True, batch_first=True)
        self.enc_gfs = nn.Sequential(
            nn.Conv2d(64 + mday_gfs_ch + syn_ch + time_ch, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            D.DilatedBNResBlock(w, dilation=1, dropout=0.08),
            D.SynopticAttention(w, heads=4),
        )

        self.static_emb = nn.Parameter(torch.zeros(1, 6, 70, 35))
        self.hour_proj = nn.Linear(time_ch, 6)

        in_fine = w + wrf_ch + mday_wrf_ch + topo_ch + 6
        self.e1_stem = nn.Sequential(nn.Conv2d(in_fine, w, 1, bias=False), nn.BatchNorm2d(w), nn.GELU())
        self.e1 = nn.Sequential(D.DilatedBNResBlock(w, dilation=1, dropout=0.12), D.DilatedBNResBlock(w, dilation=1, dropout=0.12))

        self.e2_stem = nn.Sequential(nn.Conv2d(w, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.GELU())
        self.e2 = nn.Sequential(D.DilatedBNResBlock(96, dilation=1, dropout=0.12), D.DilatedBNResBlock(96, dilation=1, dropout=0.12))

        self.bot_stem = nn.Sequential(nn.Conv2d(96, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.bot = nn.Sequential(D.DilatedBNResBlock(128, dilation=2, dropout=0.12), SpatialBottleneckAttn(128, 18, 9, heads=4))

        self.d2_stem = nn.Sequential(nn.Conv2d(128 + 96, 96, 1, bias=False), nn.BatchNorm2d(96), nn.GELU())
        self.d2 = D.DilatedBNResBlock(96, dilation=1, dropout=0.12)

        self.d1_stem = nn.Sequential(nn.Conv2d(96 + w + topo_ch, w, 1, bias=False), nn.BatchNorm2d(w), nn.GELU())
        self.d1 = nn.Sequential(D.DilatedBNResBlock(w, dilation=1, dropout=0.10), D.DilatedBNResBlock(w, dilation=2, dropout=0.10))

        self.heads = ThermoConsistentHeads(w)

    def forward(self, x_gfs, m_valid, mday_gfs, syn_17x13, x_wrf, mday_wrf, y_base, dd_inv_base, time_f, grid, topo_bank):
        B, L, H, W, C_g = x_gfs.shape
        if self.training:
            x_gfs = x_gfs + 0.018 * torch.randn_like(x_gfs)
            mday_gfs = mday_gfs + 0.018 * torch.randn_like(mday_gfs)
            syn_17x13 = syn_17x13 + 0.018 * torch.randn_like(syn_17x13)
            x_wrf = x_wrf + 0.018 * torch.randn_like(x_wrf)
            mday_wrf = mday_wrf + 0.018 * torch.randn_like(mday_wrf)

        m_exp = m_valid.view(B, L, 1, 1, 1).expand(B, L, H, W, 1)
        lag_in = torch.cat([x_gfs, m_exp], dim=-1).permute(0, 1, 4, 2, 3).reshape(B * L, C_g + 1, H, W)
        lag_f = self.lag_conv(lag_in).reshape(B, L, 32, H, W)
        seq = lag_f.permute(0, 3, 4, 1, 2).reshape(B * H * W, L, 32)
        gru_out, _ = self.gru(seq)
        gru_feat = (gru_out[:, self.center_idx, :] + 0.5 * gru_out.mean(dim=1)).reshape(B, H, W, 64).permute(0, 3, 1, 2)

        tf = time_f[..., None, None].expand(B, time_f.shape[1], H, W)
        fg = self.enc_gfs(torch.cat([gru_feat, mday_gfs, syn_17x13, tf], dim=1))
        f_up = F.grid_sample(fg, grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True)

        h_gate = torch.tanh(self.hour_proj(time_f))[..., None, None]
        st_mod = self.static_emb.expand(B, -1, -1, -1) * (1.0 + 0.5 * h_gate)
        tb = topo_bank.expand(B, -1, -1, -1)

        e1 = self.e1(self.e1_stem(torch.cat([f_up, x_wrf, mday_wrf, tb, st_mod], dim=1)))
        e2 = self.e2(self.e2_stem(F.avg_pool2d(e1, 2, ceil_mode=True)))
        bot = self.bot(self.bot_stem(F.avg_pool2d(e2, 2, ceil_mode=True)))

        u2 = F.interpolate(bot, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.d2(self.d2_stem(torch.cat([u2, e2], dim=1)))

        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.d1(self.d1_stem(torch.cat([u1, e1, tb], dim=1)))

        return self.heads(d1, tb, x_wrf, y_base, dd_inv_base)


def prepare_v3_split(d_off, mday_gfs_all, mday_wrf_all, cov_all, tr_idx, ev_idx, tr_mask, X_ev, t_ev, sx_radii, topo_bank15, sx_8, dz_dx, dz_dy, d_elev_gfs, grid_t, topo_t):
    Xtr, Ytr, ttr = d_off["Xtr_s2n"], d_off["Ytr"], np.asarray(d_off["ttr"]).astype(str)
    glat, glon, wlat, wlon = d_off["glat_s2n"], d_off["glon"], d_off["wlat"], d_off["wlon"]
    X_trn, Y_trn, t_trn = Xtr[tr_mask], Ytr[tr_mask], ttr[tr_mask]

    h_trn = D.hour_of(t_trn)
    clim_trn = D.climatology(Y_trn, t_trn)
    clim_rmse_trn = np.sqrt(((clim_trn[h_trn].astype(np.float64) - Y_trn.astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)
    sw = D.make_sample_weights_v2(X_trn, X_ev, mode="gentle_cs")

    W_trn, M_trn = D.build_windows_and_masks(D.add_gfs_phys_channels(X_trn), t_trn)
    W_ev, M_ev = D.build_windows_and_masks(D.add_gfs_phys_channels(X_ev), t_ev)
    syn_trn, syn_ev = D.compute_synoptic_17x13(X_trn), D.compute_synoptic_17x13(X_ev)

    Xw_trn, w0_trn, mu_w, sd_w = D.prepare_wrf_compact_v2(W_trn, M_trn, syn_trn, glat, glon, wlat, wlon, sx_8, dz_dx, dz_dy)
    Xw_ev, w0_ev, _, _ = D.prepare_wrf_compact_v2(W_ev, M_ev, syn_ev, glat, glon, wlat, wlon, sx_8, dz_dx, dz_dy, mu_w, sd_w)
    Xw_trn, mu_ex, sd_ex = WEXP.add_wind_extra(Xw_trn, w0_trn, X_trn, sx_radii, glat, glon, wlat, wlon)
    Xw_ev, _, _ = WEXP.add_wind_extra(Xw_ev, w0_ev, X_ev, sx_radii, glat, glon, wlat, wlon, mu_ex, sd_ex)

    yb_trn = D.build_gfs_base_v2(w0_trn, d_elev_gfs)
    yb_ev = D.build_gfs_base_v2(w0_ev, d_elev_gfs)
    _, dd_inv_trn = build_hydrostatic_dd_base(w0_trn, d_elev_gfs)
    _, dd_inv_ev = build_hydrostatic_dd_base(w0_ev, d_elev_gfs)
    dd_true_trn = compute_dd_from_rh_t(Y_trn[..., 0], Y_trn[..., 1])

    tf_trn = np.concatenate([D.build_time_features_compact(t_trn, M_trn), cov_all[tr_idx]], axis=1).astype(np.float32)
    tf_ev = np.concatenate([D.build_time_features_compact(t_ev, M_ev), cov_all[ev_idx]], axis=1).astype(np.float32)

    mg_trn_raw = np.transpose(mday_gfs_all[tr_idx], (0, 3, 1, 2)).astype(np.float32)
    mg_ev_raw = np.transpose(mday_gfs_all[ev_idx], (0, 3, 1, 2)).astype(np.float32)
    mu_mg = mg_trn_raw.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_mg = mg_trn_raw.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    mg_trn = ((mg_trn_raw - mu_mg) / sd_mg).astype(np.float32)
    mg_ev = ((mg_ev_raw - mu_mg) / sd_mg).astype(np.float32)

    mw_trn_raw = np.transpose(mday_wrf_all[tr_idx], (0, 3, 1, 2)).astype(np.float32)
    mw_ev_raw = np.transpose(mday_wrf_all[ev_idx], (0, 3, 1, 2)).astype(np.float32)
    mu_mw = mw_trn_raw.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_mw = mw_trn_raw.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    mw_trn = ((mw_trn_raw - mu_mw) / sd_mw).astype(np.float32)
    mw_ev = ((mw_ev_raw - mu_mw) / sd_mw).astype(np.float32)

    mu_g = W_trn.mean(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_g = W_trn.std(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Xg_trn = ((W_trn - mu_g) / sd_g).astype(np.float32)
    Xg_ev = ((W_ev - mu_g) / sd_g).astype(np.float32)

    syn_trn_n = np.transpose(syn_trn, (0, 3, 1, 2)).astype(np.float32)
    syn_ev_n = np.transpose(syn_ev, (0, 3, 1, 2)).astype(np.float32)
    mu_s = syn_trn_n.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_s = syn_trn_n.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Syn_trn = ((syn_trn_n - mu_s) / sd_s).astype(np.float32)
    Syn_ev = ((syn_ev_n - mu_s) / sd_s).astype(np.float32)

    return dict(
        Xg_trn=Xg_trn, M_trn=M_trn, mg_trn=mg_trn, Syn_trn=Syn_trn, Xw_trn=Xw_trn, mw_trn=mw_trn,
        yb_trn=yb_trn, dd_inv_trn=dd_inv_trn, tf_trn=tf_trn, Y_trn=Y_trn, dd_true_trn=dd_true_trn,
        sw=sw, clim_rmse_trn=clim_rmse_trn,
        Xg_ev=Xg_ev, M_ev=M_ev, mg_ev=mg_ev, Syn_ev=Syn_ev, Xw_ev=Xw_ev, mw_ev=mw_ev,
        yb_ev=yb_ev, dd_inv_ev=dd_inv_ev, tf_ev=tf_ev,
        grid_t=grid_t, topo_t=topo_t,
    )


def train_and_eval_v3(pack, seed=42, epochs=35):
    D.set_seed(seed)
    dev = D.DEV
    use_amp = dev.type == "cuda"

    tensors_trn = [
        torch.from_numpy(pack[k]) for k in (
            "Xg_trn", "M_trn", "mg_trn", "Syn_trn", "Xw_trn", "mw_trn",
            "yb_trn", "dd_inv_trn", "tf_trn", "Y_trn", "dd_true_trn", "sw"
        )
    ]
    if use_amp:
        tensors_trn = [t.to(dev) for t in tensors_trn]  # en esta PC: datos en VRAM (poca RAM libre)
    (Xg_c, M_c, mg_c, Sy_c, Xw_c, mw_c, yb_c, ddi_c, tf_c, Y_c, ddt_c, Wt_c) = tensors_trn

    model = AndesMultiDayThermoUNetV3(
        n_lags=pack["Xg_trn"].shape[1], gfs_ch=pack["Xg_trn"].shape[-1],
        mday_gfs_ch=pack["mg_trn"].shape[1], syn_ch=pack["Syn_trn"].shape[1],
        wrf_ch=pack["Xw_trn"].shape[1], mday_wrf_ch=pack["mw_trn"].shape[1],
        topo_ch=pack["topo_t"].shape[1], time_ch=pack["tf_trn"].shape[1], w=72,
    ).to(dev)
    criterion = ThermoV3Loss(pack["clim_rmse_trn"]).to(dev)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=2.6e-3, weight_decay=1e-3)
    N = len(Xg_c)
    steps_ep = int(np.ceil(N / 64))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.6e-3, epochs=epochs, steps_per_epoch=steps_ep)

    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        criterion.train()
        perm = torch.randperm(N, device=dev)
        ep_loss = 0.0
        for s in range(0, N, 64):
            b = perm[s : s + 64]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred_4, dd_pred = model(
                    Xg_c[b].to(dev, non_blocking=use_amp),
                    M_c[b].to(dev, non_blocking=use_amp),
                    mg_c[b].to(dev, non_blocking=use_amp),
                    Sy_c[b].to(dev, non_blocking=use_amp),
                    Xw_c[b].to(dev, non_blocking=use_amp),
                    mw_c[b].to(dev, non_blocking=use_amp),
                    yb_c[b].to(dev, non_blocking=use_amp),
                    ddi_c[b].to(dev, non_blocking=use_amp),
                    tf_c[b].to(dev, non_blocking=use_amp),
                    pack["grid_t"],
                    pack["topo_t"],
                )
            loss = criterion(
                pred_4, dd_pred,
                Y_c[b].to(dev, non_blocking=use_amp),
                ddt_c[b].to(dev, non_blocking=use_amp),
                Wt_c[b].to(dev, non_blocking=use_amp),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema_state[k].mul_(0.986).add_(v.detach(), alpha=0.014)
                    else:
                        ema_state[k].copy_(v)
            ep_loss += float(loss.item())
        if (ep + 1) in (1, 15, epochs):
            print(f"    [ThermoUNetV3(s={seed})] ep {ep+1:02d}/{epochs} | loss={ep_loss/steps_ep:.4f} ({time.time()-t_ep:.2f}s/ep)", flush=True)

    model.load_state_dict(ema_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(pack["Xg_ev"]), 64):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                p4, _ = model(
                    torch.tensor(pack["Xg_ev"][s : s + 64], device=dev),
                    torch.tensor(pack["M_ev"][s : s + 64], device=dev),
                    torch.tensor(pack["mg_ev"][s : s + 64], device=dev),
                    torch.tensor(pack["Syn_ev"][s : s + 64], device=dev),
                    torch.tensor(pack["Xw_ev"][s : s + 64], device=dev),
                    torch.tensor(pack["mw_ev"][s : s + 64], device=dev),
                    torch.tensor(pack["yb_ev"][s : s + 64], device=dev),
                    torch.tensor(pack["dd_inv_ev"][s : s + 64], device=dev),
                    torch.tensor(pack["tf_ev"][s : s + 64], device=dev),
                    pack["grid_t"],
                    pack["topo_t"],
                )
            preds.append(p4.float().cpu().numpy())

    out = np.concatenate(preds, axis=0).astype(np.float32)
    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    assert np.isfinite(out).all(), "NaN/Inf en ThermoUNetV3!"

    del model, ema_state, opt, sched, criterion, tensors_trn
    del Xg_c, M_c, mg_c, Sy_c, Xw_c, mw_c, yb_c, ddi_c, tf_c, Y_c, ddt_c, Wt_c
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()
    return out


def main():
    t0 = time.time()
    d_off = D.load_official_data(C.DATA)
    Xtr, Ytr, ttr = d_off["Xtr_s2n"], d_off["Ytr"], np.asarray(d_off["ttr"]).astype(str)
    Xte, tte = d_off["Xte_s2n"], np.asarray(d_off["tte"]).astype(str)
    glat, glon, wlat, wlon, dem = d_off["glat_s2n"], d_off["glon"], d_off["wlat"], d_off["wlon"], d_off["dem"]
    B = C.build_eval_blocks(Ytr, ttr)

    topo_bank, sx_8, dz_dx, dz_dy, d_elev_gfs = D.build_topo_bank_compact(wlat, wlon, dem)
    sx_radii, d2xy = WEXP.compute_sx_radii_and_d2xy(dem)
    topo_bank15 = np.concatenate([topo_bank, d2xy[None]], axis=0).astype(np.float32)
    grid_t = torch.tensor(D.make_grid_sample_coords(glat, glon, wlat, wlon), dtype=torch.float32, device=D.DEV)
    topo_t = torch.tensor(topo_bank15[None], dtype=torch.float32, device=D.DEV)

    print("=== [Step 3A] Calculando memoria multi-dia GFS (24h, 72h, 120h) ===", flush=True)
    X_phys_all = D.add_gfs_phys_channels(np.concatenate([Xtr, Xte], axis=0))
    t_all = np.concatenate([ttr, tte], axis=0)
    mday_gfs_all, cov_all = C.compute_multiday_gfs_features(X_phys_all, t_all)
    # Canales finos 70x35: m24[RH,T,e,dd] (0,1,4,5), m72[RH,T,e] (6,7,8), m120[e] (13), amp24[T,RH] (14,15) -> 10 ch
    mday_wrf_all = D.bilinear_interp_s2n(mday_gfs_all[..., [0, 1, 4, 5, 6, 7, 8, 13, 14, 15]], glat, glon, wlat, wlon)
    ntr = len(Xtr)

    val_seeds = [42, 101, 202]
    for k in (2, 3):
        print(f"\n=== [Step 3B] AndesMultiDayThermoUNetV3 bloque b{k} ===", flush=True)
        need = [s for s in val_seeds if not os.path.exists(os.path.join(C.OUT_OOF, f"thermo_unet_v3_s{s}_b{k}.npy"))]
        if need:
            tr_idx = np.where(B[k]["tr_mask"])[0]
            ev_idx = B[k]["idx"]
            pack = prepare_v3_split(
                d_off, mday_gfs_all, mday_wrf_all, cov_all, tr_idx, ev_idx, B[k]["tr_mask"],
                Xtr[B[k]["va_mask"]], ttr[B[k]["va_mask"]], sx_radii, topo_bank15, sx_8, dz_dx, dz_dy, d_elev_gfs, grid_t, topo_t
            )
            for s in need:
                p = train_and_eval_v3(pack, seed=s, epochs=35)
                out_p = os.path.join(C.OUT_OOF, f"thermo_unet_v3_s{s}_b{k}.npy")
                np.save(out_p, p)
                sc, pv = C.eval_3h(p, B[k])
                print(f"  >> ThermoUNetV3 s{s} b{k} (3h): {sc:.4f} | " + " ".join(f"{v}={x:.3f}" for v, x in zip(C.VARS, pv)), flush=True)
            del pack
            gc.collect()
        ens = np.mean([np.load(os.path.join(C.OUT_OOF, f"thermo_unet_v3_s{s}_b{k}.npy")) for s in val_seeds], axis=0)
        sc, pv = C.eval_3h(ens, B[k])
        print(f"  >> Ensemble ThermoUNetV3 (3 seeds) b{k}: {sc:.4f} | " + " ".join(f"{v}={x:.3f}" for v, x in zip(C.VARS, pv)), flush=True)

    full_seeds = [42, 101, 202, 303]
    print("\n=== [Step 3C] AndesMultiDayThermoUNetV3 FULL test (4 seeds) ===", flush=True)
    need_f = [s for s in full_seeds if not os.path.exists(os.path.join(C.OUT_PREDS, f"thermo_unet_v3_s{s}.npy"))]
    if need_f:
        tr_idx = np.arange(ntr)
        ev_idx = np.arange(ntr, len(t_all))
        pack_f = prepare_v3_split(
            d_off, mday_gfs_all, mday_wrf_all, cov_all, tr_idx, ev_idx, np.ones(ntr, dtype=bool),
            Xte, tte, sx_radii, topo_bank15, sx_8, dz_dx, dz_dy, d_elev_gfs, grid_t, topo_t
        )
        for s in need_f:
            p = train_and_eval_v3(pack_f, seed=s, epochs=35)
            np.save(os.path.join(C.OUT_PREDS, f"thermo_unet_v3_s{s}.npy"), p)
            print(f"  >> FULL ThermoUNetV3 s{s} guardado {p.shape}", flush=True)
        del pack_f
        gc.collect()

    print("\n=== [Step 3D] Segunda semilla AndesWindNet (s=101) ===", flush=True)
    for k in (2, 3):
        wf = os.path.join(C.OUT_OOF, f"wind_s101_b{k}.npy")
        if not os.path.exists(wf):
            trm = B[k]["tr_mask"]
            vam = B[k]["va_mask"]
            uv = WEXP.train_and_eval_wind(
                Xtr[trm], Ytr[trm], ttr[trm], Xtr[vam], ttr[vam],
                glat, glon, wlat, wlon, topo_bank15, sx_8, sx_radii, dz_dx, dz_dy, d_elev_gfs, grid_t, topo_t, seed=101, epochs=30
            )
            np.save(wf, uv)
    wfull = os.path.join(C.OUT_PREDS, "wind_s101.npy")
    if not os.path.exists(wfull):
        uv_f = WEXP.train_and_eval_wind(
            Xtr, Ytr, ttr, Xte, tte,
            glat, glon, wlat, wlon, topo_bank15, sx_8, sx_radii, dz_dx, dz_dy, d_elev_gfs, grid_t, topo_t, seed=101, epochs=30
        )
        np.save(wfull, uv_f)
        print(f"  >> FULL wind_s101 guardado {uv_f.shape}", flush=True)

    print(f"\nStep 3 terminado en {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()