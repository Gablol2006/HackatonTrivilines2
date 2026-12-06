"""
Step 1: Regenerar Nuestras 25-epocas (sin overfit de e45) + r_fut + r_multiday_thermo.
Todo se guarda en C:\Temp\chacra_3080\v3\{oof,preds}\ sin tocar train/runs_v2.csv.
"""
import gc
import os
import sys
import time
from types import SimpleNamespace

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
import v3_common as C  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- Carga para exp.py (N->S nativo igual que exp.py) ----------
_tr = np.load(os.path.join(C.DATA, "train.npz"))
_te = np.load(os.path.join(C.DATA, "test.npz"))
st = np.load(os.path.join(C.DATA, "static.npz"))

ttr = _tr["times"].astype(str)
tte = _te["times"].astype(str)
NTR = len(ttr)
tall = np.concatenate([ttr, tte])
Xtr_raw = _tr["X"].astype(np.float32)
Xte_raw = _te["X"].astype(np.float32)
Ytr_raw = _tr["Y"].astype(np.float32)

XG = torch.tensor(np.concatenate([Xtr_raw, Xte_raw]), dtype=torch.float32, device=dev)
YG = torch.tensor(Ytr_raw, dtype=torch.float32, device=dev).permute(0, 3, 1, 2).contiguous()
dem = st["dem"].astype(np.float32)
glat, glon, wlat, wlon = st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"]
del _tr, _te
gc.collect()

TSALL = pd.to_datetime(tall, format="%Y%m%d%H")
HALL = np.array([int(k[-2:]) for k in tall])
HG = torch.tensor(HALL, device=dev)

LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
IG = F.grid_sample(XG.permute(0, 3, 1, 2), GRID.expand(len(XG), -1, -1, -1), align_corners=True)


def make_static(dem_arr, full):
    d = torch.tensor(dem_arr)[None, None]
    z = (d - d.mean()) / d.std()
    dy, dx = torch.gradient(z[0, 0], dim=(0, 1))
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)[None, None]
    lap = F.conv2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), k)[0, 0]
    relief = (z - F.avg_pool2d(F.pad(z, (2, 2, 2, 2), mode="replicate"), 5, 1))[0, 0]
    ch = [z[0, 0], dx, dy, lap, relief, (dx ** 2 + dy ** 2).sqrt()] if full else [z[0, 0]]
    s = torch.stack(ch)[None]
    return ((s - s.mean((0, 2, 3), keepdim=True)) / (s.std((0, 2, 3), keepdim=True) + 1e-6)).to(dev)


STAT_FULL = make_static(dem, 1)


def lag_list(cfg):
    return [int(x) for x in cfg.lagset.split(",")] if cfg.lagset else list(range(-(cfg.lags - 1), 1))


def lag_index(lags):
    pos = {k: i for i, k in enumerate(TSALL)}
    return torch.tensor(
        [[pos.get(k + pd.Timedelta(hours=lag), i) for lag in lags] for i, k in enumerate(TSALL)],
        device=dev,
    )


class Res(nn.Module):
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
        self.enc = nn.Sequential(*[Res(w) for _ in range(nb)])
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        dnb = nb if cfg.dnb < 0 else cfg.dnb
        self.dec_in = nn.Conv2d(w + stat.shape[1] + 8 + 2 * cfg.hdec, w, 3, padding=1)
        self.dec = nn.Sequential(*[Res(w, [1, 2, 4][k % 3] if cfg.dil else 1) for k in range(dnb)])
        self.out = nn.Conv2d(w, 4, 1)

    def forward(self, x, h, g=None):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = self.enc(self.enc_in(torch.cat([x, hh], 1)))
        f = F.grid_sample(f, GRID.expand(B, -1, -1, -1), align_corners=True)
        parts = [f, self.stat.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)]
        f = F.gelu(self.dec_in(torch.cat(parts, 1)))
        return self.out(self.dec(f))


class Blk(nn.Module):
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
    def __init__(self, cin, w, nb, stat, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("stat", stat)
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        c0 = cin + 6 + stat.shape[1] + 8
        self.e1 = Blk(c0, w)
        self.e2 = Blk(w, 2 * w)
        self.e3 = Blk(2 * w, 4 * w)
        self.mid = Blk(4 * w, 4 * w)
        self.d3 = Blk(8 * w, 2 * w)
        self.d2 = Blk(4 * w, w)
        self.d1 = Blk(2 * w, w)
        self.out = nn.Conv2d(w, 4, 1)

    def forward(self, x, h, g=None):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        x = F.grid_sample(x, GRID.expand(B, -1, -1, -1), align_corners=True)
        ang = 2 * np.pi * h / 24
        harm = torch.cat([torch.stack([torch.sin(k * ang), torch.cos(k * ang)], 1) for k in (1, 2, 3)], 1)[..., None, None].expand(B, 6, 70, 35)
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


def run_exp_fold(cfg, tr_idx, ev_idx, center):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    tri = torch.tensor(tr_idx, device=dev)
    LAGS = lag_list(cfg)
    LI = lag_index(LAGS)
    mu = XG[tri].mean((0, 1, 2))
    sd = XG[tri].std((0, 1, 2))
    XN = (XG - mu) / sd
    dd = np.abs((TSALL[tr_idx] - center).total_seconds().values) / 86400.0
    wts = torch.tensor(0.5 ** (dd / cfg.hl), dtype=torch.float32, device=dev)
    wfull = torch.zeros(len(XG), device=dev)
    wfull[tri] = wts / wts.mean()

    Htr = HG[tri]
    out_off = []
    T_diff = YG[tri] - IG[tri]
    for k in range(24):
        m = Htr == k
        ww = wfull[tri][m].view(-1, 1, 1, 1)
        out_off.append((T_diff[m] * ww).sum(0) / ww.sum())
    off = torch.stack(out_off)
    base = lambda i: IG[i] + off[HG[i]]
    scale = ((YG[tri] - base(tri)) ** 2).mean((0, 2, 3)).sqrt().view(1, 4, 1, 1)

    model = (ExpUNet if cfg.arch == "unet" else ExpNet)(4 * len(LAGS), cfg.w, cfg.nb, STAT_FULL, cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    steps = cfg.epochs * (len(tr_idx) // cfg.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=steps, pct_start=0.1)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg.ema))
    net = model

    for ep in range(cfg.epochs):
        model.train()
        perm = tri[torch.randperm(len(tri), device=dev)]
        for b in range(len(tri) // cfg.bs):
            i = perm[b * cfg.bs : (b + 1) * cfg.bs]
            with torch.autocast(dev, dtype=torch.bfloat16):
                out = net(XN[LI[i]], HG[i].float())
            err = ((out.float() - (YG[i] - base(i)) / scale) ** 2).mean((1, 2, 3))
            loss = (err * wfull[i]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update_parameters(model)

    model = ema.module
    model.eval()
    preds = []
    with torch.no_grad():
        idx = torch.tensor(ev_idx, device=dev)
        for b in range(0, len(idx), 256):
            i = idx[b : b + 256]
            with torch.autocast(dev, dtype=torch.bfloat16):
                out = model(XN[LI[i]], HG[i].float())
            preds.append((base(i) + out.float() * scale).permute(0, 2, 3, 1).cpu().numpy().astype(np.float32))
    pred_np = np.concatenate(preds, axis=0)
    del model, ema, opt, sched, XN
    torch.cuda.empty_cache()
    return pred_np


def main():
    t0 = time.time()
    B = C.build_eval_blocks(Ytr_raw, ttr)
    te_idx = np.arange(NTR, len(tall))

    print("=== [Step 1A] Regenerando Nuestras_e25 (25 epocas, sin overfit) ===", flush=True)
    specs = [
        ("hl45_ema_f3", [0, 1, 2, 3], dict(w=96, nb=2, dnb=-1, dil=0, lagset="-3,-2,-1,0,1,2,3", lags=3, arch="cnn")),
        ("hl45_ema", [0, 1, 2, 3], dict(w=96, nb=2, dnb=-1, dil=0, lagset="", lags=3, arch="cnn")),
        ("dec3dil_ema", [0, 1, 2], dict(w=96, nb=2, dnb=3, dil=1, lagset="", lags=3, arch="cnn")),
        ("unet64", [0, 1, 2], dict(w=64, nb=1, dnb=-1, dil=0, lagset="", lags=3, arch="unet")),
    ]

    for name, seeds, kw in specs:
        for seed in seeds:
            cfg = SimpleNamespace(
                name=name, seed=seed, epochs=25, ema=0.995, hl=45.0,
                bs=64, lr=2e-3, wd=1e-4, hdec=0, **kw
            )
            for k in (2, 3):
                out_oof = os.path.join(C.OUT_OOF, f"{name}_s{seed}_b{k}.npy")
                if os.path.exists(out_oof):
                    continue
                tr_idx = np.where(B[k]["tr_mask"])[0]
                va_idx = B[k]["idx"]
                center = B[k]["s0"] + pd.Timedelta(days=7)
                pred = run_exp_fold(cfg, tr_idx, va_idx, center)
                np.save(out_oof, pred)
                sc, _ = C.eval_3h(pred, B[k])
                print(f"  OOF {name} s{seed} b{k} (3h): {sc:.4f}", flush=True)

            out_full = os.path.join(C.OUT_PREDS, f"{name}_s{seed}.npy")
            if not os.path.exists(out_full):
                pred_f = run_exp_fold(cfg, np.arange(NTR), te_idx, C.TEST_START)
                np.save(out_full, pred_f)
                print(f"  FULL {name} s{seed} guardado {pred_f.shape}", flush=True)

    # Comparar Nuestras_e25 vs Nuestras_e45
    e25_b = {k: np.mean([np.mean([np.load(os.path.join(C.OUT_OOF, f"{n}_s{s}_b{k}.npy")) for s in ss], 0) for n, ss, _ in specs], 0) for k in (2, 3)}
    e45_specs = [("hl45_ema_f3_e45", [0, 1, 2]), ("hl45_ema_e45", [0, 1, 2, 3]), ("dec3dil_ema_e45", [0, 1]), ("unet64_e45", [0, 1])]
    e45_b = {k: np.mean([np.mean([np.load(os.path.join(C.OOF, f"{n}_s{s}_b{k}.npy")).astype(np.float32) for s in ss], 0) for n, ss in e45_specs], 0) for k in (2, 3)}
    for tag_n, dd in [("Nuestras_e45 (viejo blend 0.52185)", e45_b), ("Nuestras_e25 (corregido 25ep)", e25_b)]:
        s2, pv2 = C.eval_3h(dd[2], B[2])
        s3, pv3 = C.eval_3h(dd[3], B[3])
        pvm = 0.5 * (pv2 + pv3)
        print(f"  >> {tag_n:36s}: b2={s2:.4f} | b3={s3:.4f} | media={(s2+s3)/2:.4f} | " + " ".join(f"{v}={x:.3f}" for v, x in zip(C.VARS, pvm)), flush=True)

    print("\n=== [Step 1B] Ridge r_fut vs r_multiday_thermo (Tecnica 1+2 lineal) ===", flush=True)
    # Preparar datos S->N para fisica + multi-day
    d_off = D.load_official_data(C.DATA)
    X_s2n_all = np.concatenate([d_off["Xtr_s2n"], d_off["Xte_s2n"]], axis=0)
    t_all = np.concatenate([d_off["ttr"], d_off["tte"]], axis=0)
    X_phys_all = D.add_gfs_phys_channels(X_s2n_all)  # (Nall, 17, 13, 7)
    mday_gfs, cov_flags = C.compute_multiday_gfs_features(X_phys_all, t_all)  # (Nall, 17, 13, 19), (Nall, 3)

    # Ventana -3..+3 sobre [RH, T, U, V, e_vap, dd] (6 ch) y sobre raw 4 ch (para r_fut exacto)
    pos_t = {k: i for i, k in enumerate(TSALL)}
    lags_r = [-3, -2, -1, 0, 1, 2, 3]
    W_raw = np.empty((len(tall), len(lags_r), 17, 13, 4), dtype=np.float32)
    W_phys = np.empty((len(tall), len(lags_r), 17, 13, 6), dtype=np.float32)
    X_raw_all = np.concatenate([Xtr_raw, Xte_raw], axis=0)
    for i, k in enumerate(TSALL):
        for j, lag in enumerate(lags_r):
            idx_l = pos_t.get(k + pd.Timedelta(hours=lag), i)
            W_raw[i, j] = X_raw_all[idx_l]
            W_phys[i, j] = X_phys_all[idx_l][:, :, [0, 1, 2, 3, 5, 6]]

    Fx_rfut = W_raw.reshape(len(tall), -1)
    # Multi-day + Thermo features: ventana phys (7*17*13*6) + mday (17*13*19)
    # Escalamos cada bloque antes de concatenar en PCA para balancear varianza
    Fx_short = W_phys.reshape(len(tall), -1)
    Fx_mday = mday_gfs.reshape(len(tall), -1)

    def fit_ridge_variant(feat_blocks, pcs, lam, hl, tr_idx, ev_idx, center, extra_glob=None):
        torch.manual_seed(0)
        w = 0.5 ** (np.abs((TSALL[tr_idx] - center).total_seconds().values) / 86400.0 / hl)
        wt = torch.tensor(w / w.mean(), dtype=torch.float32, device=dev)
        tri = torch.tensor(tr_idx, dtype=torch.long, device=dev)
        ht = torch.tensor(HALL, dtype=torch.long, device=dev)
        Yg = torch.tensor(Ytr_raw[tr_idx], dtype=torch.float32, device=dev)
        clim = torch.stack([(Yg[ht[tri] == k] * wt[ht[tri] == k][:, None, None, None]).sum(0) / wt[ht[tri] == k].sum() for k in range(24)])

        zs = []
        for fb in feat_blocks:
            Fx = torch.tensor(fb, dtype=torch.float32, device=dev)
            mu = Fx[tri].mean(0)
            sd = Fx[tri].std(0) + 1e-6
            Fx = (Fx - mu) / sd
            # Normalizar energia por sqrt(dim) para balancear bloques short vs multiday
            zs.append(Fx / np.sqrt(float(Fx.shape[1])))
        Fx_cat = torch.cat(zs, dim=1)
        _, _, V = torch.pca_lowrank(Fx_cat[tri], q=pcs, center=False)
        Z = Fx_cat @ V
        Z = Z / (Z[tri].std(0) + 1e-6)
        hh = ht.float() * 2.0 * np.pi / 24.0
        parts = [Z] + [fn(k * hh)[:, None] for k in (1, 2, 3) for fn in (torch.sin, torch.cos)]
        if extra_glob is not None:
            eg = torch.tensor(extra_glob, dtype=torch.float32, device=dev)
            parts.append(eg)
        parts.append(torch.ones(len(Z), 1, device=dev))
        Z = torch.cat(parts, dim=1)

        A = (Yg - clim[ht[tri]]).reshape(len(tr_idx), -1)
        del Yg
        sw = wt.sqrt()[:, None]
        Zt = Z[tri] * sw
        Wt = torch.linalg.solve(Zt.T @ Zt + lam * torch.eye(Z.shape[1], device=dev), Zt.T @ (A * sw))
        ev = torch.tensor(ev_idx, dtype=torch.long, device=dev)
        out = ((Z[ev] @ Wt).reshape(-1, 70, 35, 4) + clim[ht[ev]]).cpu().numpy().astype(np.float32)
        del Fx_cat, Z, Wt, clim
        torch.cuda.empty_cache()
        return out

    for rname, blocks, pcs, lam, ex in [
        ("r_fut", [Fx_rfut], 128, 300.0, None),
        ("r_multiday_thermo", [Fx_short, Fx_mday], 160, 400.0, cov_flags),
    ]:
        s_list = []
        for k in (2, 3):
            out_oof = os.path.join(C.OUT_OOF, f"{rname}_s0_b{k}.npy")
            if not os.path.exists(out_oof):
                pred = fit_ridge_variant(blocks, pcs, lam, 45.0, np.where(B[k]["tr_mask"])[0], B[k]["idx"], B[k]["s0"] + pd.Timedelta(days=7), ex)
                np.save(out_oof, pred)
            else:
                pred = np.load(out_oof)
            sc, pv = C.eval_3h(pred, B[k])
            s_list.append((sc, pv))
        out_full = os.path.join(C.OUT_PREDS, f"{rname}_s0.npy")
        if not os.path.exists(out_full):
            pred_f = fit_ridge_variant(blocks, pcs, lam, 45.0, np.arange(NTR), te_idx, C.TEST_START, ex)
            np.save(out_full, pred_f)
        pvm = 0.5 * (s_list[0][1] + s_list[1][1])
        print(f"  >> {rname:22s}: b2={s_list[0][0]:.4f} | b3={s_list[1][0]:.4f} | media={(s_list[0][0]+s_list[1][0])/2:.4f} | " + " ".join(f"{v}={x:.3f}" for v, x in zip(C.VARS, pvm)), flush=True)

    # Check 50/50 blend of r_fut + r_multiday_thermo
    r50 = []
    for k in (2, 3):
        p1 = np.load(os.path.join(C.OUT_OOF, f"r_fut_s0_b{k}.npy"))
        p2 = np.load(os.path.join(C.OUT_OOF, f"r_multiday_thermo_s0_b{k}.npy"))
        sc, pv = C.eval_3h(0.5 * p1 + 0.5 * p2, B[k])
        r50.append((sc, pv))
    print(f"  >> {'r_50/50':22s}: b2={r50[0][0]:.4f} | b3={r50[1][0]:.4f} | media={(r50[0][0]+r50[1][0])/2:.4f}", flush=True)
    print(f"\nStep 1 terminado en {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()