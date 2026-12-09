"""
Exportador reproducible del ensamble de train/submission_notebook.ipynb
para inferencia en vivo de Amachay (app/infer_pytorch.py).

Exporta las 4 familias diversas del ensamble (con cache por familia en
%TEMP%/amachay_export/parts/):
  1) ridge_fut (r_fut__3__2__1_0_1_2_3)
  2) exp CNN + U-Net (hl45_ema_f3_e45 y unet64)
  3) diego_resnet_e45 (AndesDilatedResNetV2, 45 epocas, seed 42)
  4) thermo_unet_v3 (AndesMultiDayThermoUNetV3, 35 epocas, seed 42)

Uso:
  python train/export_app_model.py
"""
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "train"
V3_DIR = TRAIN_DIR / "v3"
DATA_DIR = ROOT / "data"
OUT_DIR = Path(os.environ.get("EXPORT_OUT_DIR", tempfile.gettempdir())) / "amachay_export"
PARTS_DIR = OUT_DIR / "parts"

for p in (str(TRAIN_DIR), str(V3_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import diego_lib as D  # noqa: E402
import wind_exp as WEXP  # noqa: E402
import v3_common as C  # noqa: E402
import v3_step3_thermo_unet as T  # noqa: E402

RECIPE = {
    "WD": [
        [0.20, 0.50, 0.30, 0.00],
        [0.35, 0.40, 0.25, 0.00],
        [0.40, 0.35, 0.15, 0.10],
        [0.35, 0.35, 0.20, 0.10],
    ],
    "A_K": [0.35, 0.10, 0.05, 0.05],
    "W_V": [0.20, 0.20, 0.10, 0.10],
}


def state_to_cpu_fp32(sd):
    return {
        k: (v.detach().cpu().float() if v.dtype.is_floating_point else v.detach().cpu())
        for k, v in sd.items()
    }


def export_static_dem(st):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    dem_path = OUT_DIR / "static_dem.json"
    out = {
        "dem": np.round(st["dem"].astype(np.float64), 2).tolist(),
        "wrf_lats": np.round(st["wrf_lats"].astype(np.float64), 4).tolist(),
        "wrf_lons": np.round(st["wrf_lons"].astype(np.float64), 4).tolist(),
    }
    with open(dem_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"[1/6] static_dem.json guardado en {dem_path} ({dem_path.stat().st_size / 1024:.1f} KB)", flush=True)


def train_ridge_fut():
    part_path = PARTS_DIR / "part_ridge.pt"
    if part_path.exists():
        print("\n[2/6] Cargando part_ridge.pt desde cache...", flush=True)
        return torch.load(part_path, map_location="cpu", weights_only=False)

    print("\n[2/6] Ajustando Ridge futuro (r_fut__3__2__1_0_1_2_3)...", flush=True)
    t1 = time.time()
    torch.manual_seed(0)
    tr = np.load(DATA_DIR / "train.npz")
    Xtr = tr["X"].astype(np.float32)  # N->S
    Ytr = tr["Y"].astype(np.float32)
    ttr = tr["times"].astype(str)

    lags = [-3, -2, -1, 0, 1, 2, 3]
    pcs = 128
    lam = 300.0
    hl = 45.0
    center = pd.Timestamp("2024-07-02")

    ts = pd.to_datetime(ttr, format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    n = len(Xtr)
    Fx_np = np.empty((n, len(lags)) + Xtr.shape[1:], dtype=np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            Fx_np[i, j] = Xtr[pos.get(k + pd.Timedelta(hours=lag), i)]
    Fx_np = Fx_np.reshape(n, -1)

    h = np.array([int(k[-2:]) for k in ttr], dtype=np.int64)
    w_np = 0.5 ** (np.abs((ts - center).total_seconds().values) / 86400.0 / hl)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w = torch.tensor(w_np / w_np.mean(), dtype=torch.float32, device=dev)
    Yg = torch.tensor(Ytr, dtype=torch.float32, device=dev)
    ht = torch.tensor(h, dtype=torch.int64, device=dev)
    clim = torch.stack([
        (Yg[ht == k] * w[ht == k][:, None, None, None]).sum(0) / w[ht == k].sum()
        for k in range(24)
    ])

    Fx = torch.tensor(Fx_np, dtype=torch.float32, device=dev)
    mu = Fx.mean(0)
    sd = Fx.std(0) + 1e-6
    Fx = (Fx - mu) / sd
    _, _, V = torch.pca_lowrank(Fx, q=pcs, center=False)
    Z = Fx @ V
    z_sd = Z.std(0)
    Z = Z / z_sd
    hh = ht.float() * 2.0 * np.pi / 24.0
    Z_aug = torch.cat(
        [Z]
        + [f(k * hh)[:, None] for k in (1, 2, 3) for f in (torch.sin, torch.cos)]
        + [torch.ones(n, 1, device=dev)],
        dim=1,
    )
    A = (Yg - clim[ht]).reshape(n, -1)
    sw = w.sqrt()[:, None]
    Zt = Z_aug * sw
    Wt = torch.linalg.solve(
        Zt.T @ Zt + lam * torch.eye(Z_aug.shape[1], device=dev),
        Zt.T @ (A * sw),
    )

    ridge_pack = {
        "lags": lags,
        "mu": mu.cpu().float().numpy(),
        "sd": sd.cpu().float().numpy(),
        "V": V.cpu().float().numpy(),
        "z_sd": z_sd.cpu().float().numpy(),
        "Wt": Wt.cpu().float().numpy(),
        "clim": clim.cpu().float().numpy(),
    }
    torch.save(ridge_pack, part_path)
    del Yg, Fx, V, Z, Z_aug, A, Zt, Wt, clim, tr
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  -> ridge_fut listo en {time.time() - t1:.1f}s", flush=True)
    return ridge_pack


# --- Clases y helpers identicos a train/exp.py ---
class _ExpRes(nn.Module):
    def __init__(self, w, d=1):
        super().__init__()
        self.a = nn.Conv2d(w, w, 3, padding=d, dilation=d)
        self.b = nn.Conv2d(w, w, 3, padding=1)

    def forward(self, x):
        return x + self.b(F.gelu(self.a(F.gelu(x))))


class _ExpNet(nn.Module):
    def __init__(self, cin, w, nb, stat, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("stat", stat)
        self.enc_in = nn.Conv2d(cin + 2, w, 3, padding=1)
        self.enc = nn.Sequential(*[_ExpRes(w) for _ in range(nb)])
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        dnb = nb if cfg["dnb"] < 0 else cfg["dnb"]
        self.dec_in = nn.Conv2d(w + stat.shape[1] + 8 + 2 * cfg["hdec"], w, 3, padding=1)
        self.dec = nn.Sequential(*[_ExpRes(w, [1, 2, 4][k % 3] if cfg["dil"] else 1) for k in range(dnb)])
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


class _ExpBlk(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, padding=1)
        self.n1 = nn.GroupNorm(8, co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1)
        self.n2 = nn.GroupNorm(8, co)
        self.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x):
        return self.sk(x) + self.n2(self.c2(F.gelu(self.n1(self.c1(x)))))


class _ExpUNet(nn.Module):
    def __init__(self, cin, w, stat):
        super().__init__()
        self.register_buffer("stat", stat)
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        c0 = cin + 6 + stat.shape[1] + 8
        self.e1 = _ExpBlk(c0, w)
        self.e2 = _ExpBlk(w, 2 * w)
        self.e3 = _ExpBlk(2 * w, 4 * w)
        self.mid = _ExpBlk(4 * w, 4 * w)
        self.d3 = _ExpBlk(8 * w, 2 * w)
        self.d2 = _ExpBlk(4 * w, w)
        self.d1 = _ExpBlk(2 * w, w)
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


def _make_exp_static(dem, dev):
    d = torch.tensor(dem, dtype=torch.float32)[None, None]
    z = (d - d.mean()) / d.std()
    dy, dx = torch.gradient(z[0, 0], dim=(0, 1))
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)[None, None]
    lap = F.conv2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), k)[0, 0]
    relief = (z - F.avg_pool2d(F.pad(z, (2, 2, 2, 2), mode="replicate"), 5, 1))[0, 0]
    ch = [z[0, 0], dx, dy, lap, relief, (dx ** 2 + dy ** 2).sqrt()]
    s = torch.stack(ch)[None]
    return ((s - s.mean((0, 2, 3), keepdim=True)) / (s.std((0, 2, 3), keepdim=True) + 1e-6)).to(dev)


def train_exp_family():
    part_path = PARTS_DIR / "part_exp.pt"
    if part_path.exists():
        print("\n[3/6] Cargando part_exp.pt desde cache...", flush=True)
        return torch.load(part_path, map_location="cpu", weights_only=False)

    print("\n[3/6] Entrenando nuestras CNN/U-Net (hl45_ema_f3_e45 y unet64)...", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = dev == "cuda"
    tr, te, st = (np.load(DATA_DIR / f) for f in ("train.npz", "test.npz", "static.npz"))
    ttr, tte = tr["times"].astype(str), te["times"].astype(str)
    NTR = len(ttr)
    tall = np.concatenate([ttr, tte])
    XG = torch.tensor(np.concatenate([tr["X"], te["X"]], axis=0), dtype=torch.float32, device=dev)
    YG = torch.tensor(tr["Y"], dtype=torch.float32, device=dev).permute(0, 3, 1, 2).contiguous()
    dem = st["dem"].astype(np.float32)
    glat, glon, wlat, wlon = st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"]
    del tr, te
    gc.collect()

    TSALL = pd.to_datetime(tall, format="%Y%m%d%H")
    HALL = np.array([int(k[-2:]) for k in tall])
    HG = torch.tensor(HALL, device=dev)
    pos = {k: i for i, k in enumerate(TSALL)}
    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2.0 - 1.0
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0
    GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
    IG = F.grid_sample(XG.permute(0, 3, 1, 2), GRID.expand(len(XG), -1, -1, -1), align_corners=True)
    stat_t = _make_exp_static(dem, dev)
    tri = torch.tensor(np.arange(NTR), device=dev)

    configs = [
        {
            "name": "hl45_ema_f3_e45",
            "arch": "cnn",
            "w": 96,
            "nb": 2,
            "dnb": -1,
            "dil": 0,
            "hdec": 0,
            "hl": 45.0,
            "ema": 0.995,
            "lags": 3,
            "lagset": "-3,-2,-1,0,1,2,3",
            "epochs": 45,
            "lr": 2e-3,
            "wd": 1e-4,
            "bs": 64,
            "seed": 0,
            "stat": 1,
            "base": "bias",
        },
        {
            "name": "unet64",
            "arch": "unet",
            "w": 64,
            "nb": 1,
            "dnb": -1,
            "dil": 0,
            "hdec": 0,
            "hl": 45.0,
            "ema": 0.995,
            "lags": 3,
            "lagset": "",
            "epochs": 25,
            "lr": 2e-3,
            "wd": 1e-4,
            "bs": 64,
            "seed": 0,
            "stat": 1,
            "base": "bias",
        },
    ]

    exp_pack = {}
    for cfg in configs:
        t1 = time.time()
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        LAGS = [int(x) for x in cfg["lagset"].split(",")] if cfg["lagset"] else list(range(-(cfg["lags"] - 1), 1))
        LI = torch.tensor(
            [[pos.get(k + pd.Timedelta(hours=lag), i) for lag in LAGS] for i, k in enumerate(TSALL)],
            device=dev,
        )
        mu = XG[tri].mean((0, 1, 2))
        sd = XG[tri].std((0, 1, 2))
        XN = (XG - mu) / sd
        dd = np.abs((TSALL[np.arange(NTR)] - pd.Timestamp("2024-07-02")).total_seconds().values) / 86400.0
        wts = torch.tensor(0.5 ** (dd / cfg["hl"]), dtype=torch.float32, device=dev)
        wfull = torch.zeros(len(XG), device=dev)
        wfull[tri] = wts / wts.mean()
        Htr = HG[tri]
        off = torch.stack([
            ((YG[tri] - IG[tri])[Htr == k] * wfull[tri][Htr == k].view(-1, 1, 1, 1)).sum(0)
            / wfull[tri][Htr == k].sum()
            for k in range(24)
        ])
        base = lambda i: IG[i] + off[HG[i]]
        scale = ((YG[tri] - base(tri)) ** 2).mean((0, 2, 3)).sqrt().view(1, 4, 1, 1)

        if cfg["arch"] == "unet":
            model = _ExpUNet(4 * len(LAGS), cfg["w"], stat_t).to(dev)
        else:
            model = _ExpNet(4 * len(LAGS), cfg["w"], cfg["nb"], stat_t, cfg).to(dev)

        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        steps = cfg["epochs"] * (NTR // cfg["bs"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps, pct_start=0.1)
        ema = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg["ema"])
        )

        for ep in range(cfg["epochs"]):
            model.train()
            perm = tri[torch.randperm(len(tri), device=dev)]
            for b in range(len(tri) // cfg["bs"]):
                i = perm[b * cfg["bs"] : (b + 1) * cfg["bs"]]
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=use_amp):
                    out = model(XN[LI[i]], HG[i].float(), GRID)
                err = ((out.float() - (YG[i] - base(i)) / scale) ** 2).mean((1, 2, 3))
                loss = (err * wfull[i]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ema.update_parameters(model)

        exp_pack[cfg["name"]] = {
            "state_dict": state_to_cpu_fp32(ema.module.state_dict()),
            "args": cfg,
            "mu": mu.detach().cpu().numpy().astype(np.float32),
            "sd": sd.detach().cpu().numpy().astype(np.float32),
            "off": off.detach().cpu().numpy().astype(np.float32),
            "scale": scale.detach().cpu().numpy().astype(np.float32),
            "base": cfg["base"],
        }
        del model, ema, opt, sched, XN, LI, off, scale, wfull
        gc.collect()
        if use_amp:
            torch.cuda.empty_cache()
        print(f"  -> {cfg['name']} listo en {time.time() - t1:.1f}s", flush=True)

    torch.save(exp_pack, part_path)
    del XG, YG, IG, HG, stat_t, GRID, tri
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()
    return exp_pack


def train_diego_resnet(d_off, topo_bank, sx_8, dz_dx, dz_dy, d_elev_gfs, grid_t):
    part_path = PARTS_DIR / "part_resnet.pt"
    if part_path.exists():
        print("\n[4/6] Cargando part_resnet.pt desde cache...", flush=True)
        return torch.load(part_path, map_location="cpu", weights_only=False)

    print("\n[4/6] Entrenando diego_resnet_e45 en VRAM directa (45 epocas, seed=42)...", flush=True)
    t1 = time.time()
    Xtr, Ytr, ttr = d_off["Xtr_s2n"], d_off["Ytr"], np.asarray(d_off["ttr"]).astype(str)
    Xte = d_off["Xte_s2n"]
    glat, glon, wlat, wlon = d_off["glat_s2n"], d_off["glon"], d_off["wlat"], d_off["wlon"]

    h_trn = D.hour_of(ttr)
    clim_trn = D.climatology(Ytr, ttr)
    clim_rmse_trn = np.sqrt(
        ((clim_trn[h_trn].astype(np.float64) - Ytr.astype(np.float64)) ** 2).mean(axis=(0, 1, 2))
    ).astype(np.float32)
    sw = D.make_sample_weights_v2(Xtr, Xte, mode="gentle_cs")

    W_trn, M_trn = D.build_windows_and_masks(D.add_gfs_phys_channels(Xtr), ttr)
    syn_trn = D.compute_synoptic_17x13(Xtr)
    Xw_trn, w0_trn, mu_w, sd_w = D.prepare_wrf_compact_v2(
        W_trn, M_trn, syn_trn, glat, glon, wlat, wlon, sx_8, dz_dx, dz_dy
    )
    yb_trn = D.build_gfs_base_v2(w0_trn, d_elev_gfs)
    tf_trn = D.build_time_features_compact(ttr, M_trn)

    mu_g = W_trn.mean(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_g = W_trn.std(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Xg_norm = ((W_trn - mu_g) / sd_g).astype(np.float32)

    syn_nchw = np.transpose(syn_trn, (0, 3, 1, 2)).astype(np.float32)
    mu_s = syn_nchw.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_s = syn_nchw.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Syn_norm = ((syn_nchw - mu_s) / sd_s).astype(np.float32)

    del W_trn, syn_trn, syn_nchw, w0_trn
    gc.collect()

    D.set_seed(42)
    dev = D.DEV
    use_amp = dev.type == "cuda"
    epochs = 45
    bs = 64

    Xg_c = torch.from_numpy(Xg_norm).to(dev)
    Mv_c = torch.from_numpy(M_trn.astype(np.float32)).to(dev)
    Sy_c = torch.from_numpy(Syn_norm).to(dev)
    Xw_c = torch.from_numpy(Xw_trn.astype(np.float32)).to(dev)
    Yb_c = torch.from_numpy(yb_trn.astype(np.float32)).to(dev)
    Tf_c = torch.from_numpy(tf_trn.astype(np.float32)).to(dev)
    Yt_c = torch.from_numpy(Ytr.astype(np.float32)).to(dev)
    Wt_c = torch.from_numpy(sw.astype(np.float32)).to(dev)
    topo_t = torch.tensor(topo_bank[None], dtype=torch.float32, device=dev)

    model = D.build_model_by_family(
        "resnet",
        w=72,
        topo_ch=topo_t.shape[1],
        wrf_ch=Xw_trn.shape[1],
        gfs_ch=Xg_norm.shape[-1],
        syn_ch=Syn_norm.shape[1],
        time_ch=tf_trn.shape[1],
        n_lags=Xg_norm.shape[1],
    ).to(dev)
    criterion = D.V2MetricLoss(clim_rmse_trn, mode="ema_rmse").to(dev)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=1e-3)
    n_samples = len(Xg_c)
    steps_ep = int(np.ceil(n_samples / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.8e-3, epochs=epochs, steps_per_epoch=steps_ep)

    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        criterion.train()
        perm = torch.randperm(n_samples, device=dev)
        ep_loss = 0.0
        for s in range(0, n_samples, bs):
            b = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model(Xg_c[b], Mv_c[b], Sy_c[b], Xw_c[b], Yb_c[b], Tf_c[b], grid_t, topo_t)
            loss = criterion(pred, Yt_c[b], Wt_c[b])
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
        if (ep + 1) in (1, 22, epochs):
            print(
                f"    [resnet_e45(s=42)] ep {ep+1:02d}/{epochs} | loss={ep_loss/steps_ep:.4f} ({time.time()-t_ep:.2f}s/ep)",
                flush=True,
            )

    diego_pack = {
        "mu_w": mu_w.astype(np.float32),
        "sd_w": sd_w.astype(np.float32),
        "models": {
            "resnet": {
                "family": "resnet",
                "epochs": epochs,
                "width": 72,
                "state_dict": state_to_cpu_fp32(ema_state),
                "mu_g": mu_g.astype(np.float32),
                "sd_g": sd_g.astype(np.float32),
                "mu_s": mu_s.astype(np.float32),
                "sd_s": sd_s.astype(np.float32),
            }
        },
        "ridge": None,
    }
    torch.save(diego_pack, part_path)

    del model, ema_state, opt, sched, criterion, topo_t
    del Xg_c, Mv_c, Sy_c, Xw_c, Yb_c, Tf_c, Yt_c, Wt_c
    del Xg_norm, M_trn, Syn_norm, Xw_trn, yb_trn, tf_trn, sw
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()
    print(f"  -> diego_resnet_e45 listo en {time.time() - t1:.1f}s", flush=True)
    return diego_pack


def train_thermo_v3(d_off, sx_radii, topo_bank15, sx_8, dz_dx, dz_dy, d_elev_gfs, grid_t):
    part_path = PARTS_DIR / "part_thermo.pt"
    if part_path.exists():
        print("\n[5/6] Cargando part_thermo.pt desde cache...", flush=True)
        return torch.load(part_path, map_location="cpu", weights_only=False)

    print("\n[5/6] Entrenando AndesMultiDayThermoUNetV3 (seed=42, epochs=35)...", flush=True)
    t1 = time.time()
    Xtr, Ytr, ttr = d_off["Xtr_s2n"], d_off["Ytr"], np.asarray(d_off["ttr"]).astype(str)
    Xte, tte = d_off["Xte_s2n"], np.asarray(d_off["tte"]).astype(str)
    glat, glon, wlat, wlon = d_off["glat_s2n"], d_off["glon"], d_off["wlat"], d_off["wlon"]

    X_phys_all = D.add_gfs_phys_channels(np.concatenate([Xtr, Xte], axis=0))
    t_all = np.concatenate([ttr, tte], axis=0)
    mday_gfs_all, cov_all = C.compute_multiday_gfs_features(X_phys_all, t_all)
    mday_wrf_all = D.bilinear_interp_s2n(
        mday_gfs_all[..., [0, 1, 4, 5, 6, 7, 8, 13, 14, 15]], glat, glon, wlat, wlon
    )
    del X_phys_all
    gc.collect()

    ntr = len(Xtr)
    tr_idx = np.arange(ntr)

    h_trn = D.hour_of(ttr)
    clim_trn = D.climatology(Ytr, ttr)
    clim_rmse_trn = np.sqrt(
        ((clim_trn[h_trn].astype(np.float64) - Ytr.astype(np.float64)) ** 2).mean(axis=(0, 1, 2))
    ).astype(np.float32)
    sw = D.make_sample_weights_v2(Xtr, Xte, mode="gentle_cs")

    W_trn, M_trn = D.build_windows_and_masks(D.add_gfs_phys_channels(Xtr), ttr)
    syn_trn = D.compute_synoptic_17x13(Xtr)

    Xw_trn, w0_trn, mu_w, sd_w = D.prepare_wrf_compact_v2(
        W_trn, M_trn, syn_trn, glat, glon, wlat, wlon, sx_8, dz_dx, dz_dy
    )
    Xw_trn, mu_ex, sd_ex = WEXP.add_wind_extra(Xw_trn, w0_trn, Xtr, sx_radii, glat, glon, wlat, wlon)
    yb_trn = D.build_gfs_base_v2(w0_trn, d_elev_gfs)
    _, dd_inv_trn = T.build_hydrostatic_dd_base(w0_trn, d_elev_gfs)
    dd_true_trn = T.compute_dd_from_rh_t(Ytr[..., 0], Ytr[..., 1])
    tf_trn = np.concatenate([D.build_time_features_compact(ttr, M_trn), cov_all[tr_idx]], axis=1).astype(np.float32)

    mg_trn_raw = np.transpose(mday_gfs_all[tr_idx], (0, 3, 1, 2)).astype(np.float32)
    mu_mg = mg_trn_raw.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_mg = mg_trn_raw.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    mg_trn = ((mg_trn_raw - mu_mg) / sd_mg).astype(np.float32)

    mw_trn_raw = np.transpose(mday_wrf_all[tr_idx], (0, 3, 1, 2)).astype(np.float32)
    mu_mw = mw_trn_raw.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_mw = mw_trn_raw.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    mw_trn = ((mw_trn_raw - mu_mw) / sd_mw).astype(np.float32)

    mu_g = W_trn.mean(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_g = W_trn.std(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Xg_trn = ((W_trn - mu_g) / sd_g).astype(np.float32)

    syn_trn_n = np.transpose(syn_trn, (0, 3, 1, 2)).astype(np.float32)
    mu_s = syn_trn_n.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_s = syn_trn_n.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Syn_trn = ((syn_trn_n - mu_s) / sd_s).astype(np.float32)

    del mg_trn_raw, mw_trn_raw, syn_trn_n, syn_trn, W_trn, w0_trn, mday_gfs_all, mday_wrf_all, cov_all
    gc.collect()

    seed = 42
    epochs = 35
    D.set_seed(seed)
    dev = D.DEV
    use_amp = dev.type == "cuda"

    tensors_trn = [
        torch.from_numpy(arr)
        for arr in (
            Xg_trn, M_trn, mg_trn, Syn_trn, Xw_trn, mw_trn,
            yb_trn, dd_inv_trn, tf_trn, Ytr, dd_true_trn, sw,
        )
    ]
    if use_amp:
        tensors_trn = [t.to(dev) for t in tensors_trn]
    (Xg_c, M_c, mg_c, Sy_c, Xw_c, mw_c, yb_c, ddi_c, tf_c, Y_c, ddt_c, Wt_c) = tensors_trn

    topo_t = torch.tensor(topo_bank15[None], dtype=torch.float32, device=dev)
    model = T.AndesMultiDayThermoUNetV3(
        n_lags=Xg_trn.shape[1],
        gfs_ch=Xg_trn.shape[-1],
        mday_gfs_ch=mg_trn.shape[1],
        syn_ch=Syn_trn.shape[1],
        wrf_ch=Xw_trn.shape[1],
        mday_wrf_ch=mw_trn.shape[1],
        topo_ch=topo_t.shape[1],
        time_ch=tf_trn.shape[1],
        w=72,
    ).to(dev)

    criterion = T.ThermoV3Loss(clim_rmse_trn).to(dev)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=2.6e-3, weight_decay=1e-3)
    n_samples = len(Xg_c)
    steps_ep = int(np.ceil(n_samples / 64))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.6e-3, epochs=epochs, steps_per_epoch=steps_ep)

    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        criterion.train()
        perm = torch.randperm(n_samples, device=dev)
        ep_loss = 0.0
        for s in range(0, n_samples, 64):
            b = perm[s : s + 64]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred_4, dd_pred = model(
                    Xg_c[b], M_c[b], mg_c[b], Sy_c[b], Xw_c[b], mw_c[b],
                    yb_c[b], ddi_c[b], tf_c[b], grid_t, topo_t,
                )
            loss = criterion(pred_4, dd_pred, Y_c[b], ddt_c[b], Wt_c[b])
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
            print(
                f"    [ThermoUNetV3(s={seed})] ep {ep+1:02d}/{epochs} | loss={ep_loss/steps_ep:.4f} ({time.time()-t_ep:.2f}s/ep)",
                flush=True,
            )

    thermo_pack = {
        "seed": seed,
        "epochs": epochs,
        "width": 72,
        "dims": {
            "n_lags": int(Xg_trn.shape[1]),
            "gfs_ch": int(Xg_trn.shape[-1]),
            "mday_gfs_ch": int(mg_trn.shape[1]),
            "syn_ch": int(Syn_trn.shape[1]),
            "wrf_ch": int(Xw_trn.shape[1]),
            "mday_wrf_ch": int(mw_trn.shape[1]),
            "topo_ch": int(topo_t.shape[1]),
            "time_ch": int(tf_trn.shape[1]),
        },
        "state_dict": state_to_cpu_fp32(ema_state),
        "stats": {
            "mu_w": mu_w.astype(np.float32),
            "sd_w": sd_w.astype(np.float32),
            "mu_ex": mu_ex.astype(np.float32),
            "sd_ex": sd_ex.astype(np.float32),
            "mu_mg": mu_mg.astype(np.float32),
            "sd_mg": sd_mg.astype(np.float32),
            "mu_mw": mu_mw.astype(np.float32),
            "sd_mw": sd_mw.astype(np.float32),
            "mu_g": mu_g.astype(np.float32),
            "sd_g": sd_g.astype(np.float32),
            "mu_s": mu_s.astype(np.float32),
            "sd_s": sd_s.astype(np.float32),
        },
    }
    torch.save(thermo_pack, part_path)

    del model, ema_state, opt, sched, criterion, tensors_trn, topo_t
    del Xg_c, M_c, mg_c, Sy_c, Xw_c, mw_c, yb_c, ddi_c, tf_c, Y_c, ddt_c, Wt_c
    del Xg_trn, M_trn, mg_trn, Syn_trn, Xw_trn, mw_trn, yb_trn, dd_inv_trn, tf_trn, dd_true_trn, sw
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()
    print(f"  -> thermo_unet_v3 listo en {time.time() - t1:.1f}s", flush=True)
    return thermo_pack


@torch.no_grad()
def self_validate_on_test(bundle_path):
    print("\n[6/6] Validando bundle ensemble_v3.pt sobre data/test.npz...", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    b = torch.load(bundle_path, map_location="cpu", weights_only=False)
    tr = np.load(DATA_DIR / "train.npz")
    te = np.load(DATA_DIR / "test.npz")
    X_full_n2s = np.concatenate([tr["X"][-120:], te["X"]], axis=0).astype(np.float32)
    t_full = np.concatenate([tr["times"].astype(str)[-120:], te["times"].astype(str)], axis=0)
    offset = 120
    n_te = len(te["X"])
    t_te = t_full[offset : offset + n_te]
    hours = np.array([int(str(x)[-2:]) for x in t_te], dtype=np.int64)

    st = b["static"]
    glat_n2s, glat_s2n, glon = st["glat_n2s"], st["glat_s2n"], st["glon"]
    wlat, wlon = st["wlat"], st["wlon"]
    grid_n2s = torch.tensor(D.make_grid_sample_coords(glat_n2s, glon, wlat, wlon), dtype=torch.float32, device=dev)
    grid_s2n = torch.tensor(D.make_grid_sample_coords(glat_s2n, glon, wlat, wlon), dtype=torch.float32, device=dev)

    ts_full = pd.to_datetime(t_full, format="%Y%m%d%H")
    pos_full = {k: i for i, k in enumerate(ts_full)}
    XG_full = torch.tensor(X_full_n2s, dtype=torch.float32, device=dev)
    IG_te = F.grid_sample(XG_full[offset:].permute(0, 3, 1, 2), grid_n2s.expand(n_te, -1, -1, -1), align_corners=True)
    h_t = torch.tensor(hours, dtype=torch.float32, device=dev)
    nuestras_preds = {}
    for name, item in b["exp"].items():
        cfg = item["args"]
        lags = [int(x) for x in cfg["lagset"].split(",")] if cfg["lagset"] else list(range(-(cfg["lags"] - 1), 1))
        li = torch.tensor(
            [[pos_full.get(ts_full[i] + pd.Timedelta(hours=lag), i) for lag in lags] for i in range(offset, offset + n_te)],
            device=dev,
        )
        mu = torch.tensor(item["mu"], dtype=torch.float32, device=dev)
        sd = torch.tensor(item["sd"], dtype=torch.float32, device=dev)
        XN = (XG_full - mu) / sd
        stat_dummy = torch.zeros_like(item["state_dict"]["stat"], device=dev)
        if cfg["arch"] == "unet":
            m = _ExpUNet(4 * len(lags), cfg["w"], stat_dummy).to(dev)
        else:
            m = _ExpNet(4 * len(lags), cfg["w"], cfg["nb"], stat_dummy, cfg).to(dev)
        m.load_state_dict({k: v.float().to(dev) for k, v in item["state_dict"].items()})
        m.eval()
        off_t = torch.tensor(item["off"], dtype=torch.float32, device=dev)[hours]
        scale_t = torch.tensor(item["scale"], dtype=torch.float32, device=dev)
        ps = []
        for s in range(0, n_te, 128):
            idx = slice(s, s + 128)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                out = m(XN[li[idx]], h_t[idx], grid_n2s)
            ps.append((IG_te[idx] + off_t[idx] + out.float() * scale_t).permute(0, 2, 3, 1).cpu().numpy())
        nuestras_preds[name] = np.concatenate(ps, axis=0)
        del m
    N_pred = 0.5 * nuestras_preds["unet64"] + 0.5 * nuestras_preds["hl45_ema_f3_e45"]
    del XG_full, IG_te

    rg = b["ridge"]
    lags_r = rg["lags"]
    Fx_r = np.empty((n_te, len(lags_r)) + X_full_n2s.shape[1:], dtype=np.float32)
    for ii, i in enumerate(range(offset, offset + n_te)):
        for j, lag in enumerate(lags_r):
            Fx_r[ii, j] = X_full_n2s[pos_full.get(ts_full[i] + pd.Timedelta(hours=lag), i)]
    Fx_r = (Fx_r.reshape(n_te, -1) - rg["mu"]) / rg["sd"]
    Zr = (Fx_r @ rg["V"]) / rg["z_sd"]
    hh = hours.astype(np.float32) * 2.0 * np.pi / 24.0
    Z_aug = np.concatenate(
        [Zr] + [f(k * hh)[:, None] for k in (1, 2, 3) for f in (np.sin, np.cos)] + [np.ones((n_te, 1), np.float32)],
        axis=1,
    )
    R_pred = (Z_aug @ rg["Wt"].astype(np.float32)).reshape(n_te, 70, 35, 4) + rg["clim"][hours]

    X_full_s2n = X_full_n2s[:, ::-1, :, :].copy()
    X_phys_all = D.add_gfs_phys_channels(X_full_s2n)
    W_all, M_all = D.build_windows_and_masks(X_phys_all, t_full)
    W_te = W_all[offset : offset + n_te]
    M_te = M_all[offset : offset + n_te]
    syn_te = D.compute_synoptic_17x13(X_full_s2n[offset : offset + n_te])
    Xw_te, w0_te, _, _ = D.prepare_wrf_compact_v2(
        W_te, M_te, syn_te, glat_s2n, glon, wlat, wlon, st["sx_8"], st["dz_dx"], st["dz_dy"],
        b["diego"]["mu_w"], b["diego"]["sd_w"],
    )
    yb_te = D.build_gfs_base_v2(w0_te, st["d_elev_gfs"])
    tf_te = D.build_time_features_compact(t_te, M_te)
    topo_d = torch.tensor(st["topo_bank"][None], dtype=torch.float32, device=dev)

    diego_preds = {}
    for key, item in b["diego"]["models"].items():
        m = D.build_model_by_family(
            item["family"], w=item["width"], topo_ch=st["topo_bank"].shape[0],
            wrf_ch=Xw_te.shape[1], gfs_ch=W_te.shape[-1], syn_ch=syn_te.shape[-1],
            time_ch=tf_te.shape[1], n_lags=W_te.shape[1],
        ).to(dev)
        m.load_state_dict({k: v.float().to(dev) for k, v in item["state_dict"].items()})
        diego_preds[key] = D.predict_v2_model(
            m,
            {"mu_g": item["mu_g"], "sd_g": item["sd_g"], "mu_s": item["mu_s"], "sd_s": item["sd_s"]},
            W_te, M_te, syn_te, Xw_te, yb_te, tf_te, grid_s2n, topo_d,
        )
        del m

    if b["diego"].get("ridge"):
        dr = b["diego"]["ridge"]
        c_idx = D.LAGS_V2.index(0)
        gfs_flat = W_te[:, [c_idx - 2, c_idx, c_idx + 2], :, :, :6].reshape(n_te, -1)
        gfs_z = (gfs_flat - dr["mu_glob"]) / dr["sd_glob"]
        pcs = ((gfs_z - dr["pca_mean"]) @ dr["pca_components"].T).astype(np.float32)
        inter_glob = (tf_te[:, :2, None] * pcs[:, None, :4]).reshape(n_te, -1)
        F_glob = np.concatenate([np.ones((n_te, 1), np.float32), tf_te, pcs, inter_glob], axis=1)
        idx_loc = list(range(0, 21)) + list(range(24, 28)) + list(range(36, 41))
        loc_raw = np.transpose(Xw_te[:, idx_loc], (0, 2, 3, 1)).reshape(n_te, 2450, len(idx_loc))
        loc_z = (loc_raw - dr["mu_loc"]) / dr["sd_loc"]
        inter_loc = (tf_te[:, :2, None, None] * loc_z[:, None, :, :4]).transpose(0, 2, 1, 3).reshape(n_te, 2450, 8)
        F_loc = np.concatenate([loc_z, inter_loc], axis=2).astype(np.float32)
        res_dr = np.empty((n_te, 2450, 4), dtype=np.float32)
        Fg_t, Fl_t = torch.from_numpy(F_glob), torch.from_numpy(F_loc)
        G_dim = F_glob.shape[1]
        for vk in range(4):
            Wk = dr["W_per_var"][vk].float()
            res_dr[:, :, vk] = (Fg_t @ Wk[:, :G_dim].T + torch.einsum("npl,pl->np", Fl_t, Wk[:, G_dim:])).numpy()
        dr_pred = yb_te + res_dr.reshape(n_te, 70, 35, 4)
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

    th_p = b["thermo"]
    ths = th_p["stats"]
    mday_gfs_all, cov_all = C.compute_multiday_gfs_features(X_phys_all, t_full)
    mday_wrf_te = D.bilinear_interp_s2n(
        mday_gfs_all[offset : offset + n_te][..., [0, 1, 4, 5, 6, 7, 8, 13, 14, 15]], glat_s2n, glon, wlat, wlon
    )
    Xw_th, _, _ = WEXP.add_wind_extra(
        Xw_te, w0_te, X_full_s2n[offset : offset + n_te], st["sx_radii"], glat_s2n, glon, wlat, wlon,
        ths["mu_ex"], ths["sd_ex"],
    )
    _, dd_inv_te = T.build_hydrostatic_dd_base(w0_te, st["d_elev_gfs"])
    tf_th = np.concatenate([tf_te, cov_all[offset : offset + n_te]], axis=1).astype(np.float32)
    mg_te = ((np.transpose(mday_gfs_all[offset : offset + n_te], (0, 3, 1, 2)) - ths["mu_mg"]) / ths["sd_mg"]).astype(np.float32)
    mw_te = ((np.transpose(mday_wrf_te, (0, 3, 1, 2)) - ths["mu_mw"]) / ths["sd_mw"]).astype(np.float32)
    Xg_th = ((W_te - ths["mu_g"]) / ths["sd_g"]).astype(np.float32)
    Syn_th = ((np.transpose(syn_te, (0, 3, 1, 2)) - ths["mu_s"]) / ths["sd_s"]).astype(np.float32)

    m_th = T.AndesMultiDayThermoUNetV3(**th_p["dims"], w=th_p["width"]).to(dev)
    m_th.load_state_dict({k: v.float().to(dev) for k, v in th_p["state_dict"].items()})
    m_th.eval()
    topo_15 = torch.tensor(st["topo_bank15"][None], dtype=torch.float32, device=dev)
    th_ps = []
    for s in range(0, n_te, 64):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            p4, _ = m_th(
                torch.tensor(Xg_th[s : s + 64], device=dev),
                torch.tensor(M_te[s : s + 64], device=dev),
                torch.tensor(mg_te[s : s + 64], device=dev),
                torch.tensor(Syn_th[s : s + 64], device=dev),
                torch.tensor(Xw_th[s : s + 64], device=dev),
                torch.tensor(mw_te[s : s + 64], device=dev),
                torch.tensor(yb_te[s : s + 64], device=dev),
                torch.tensor(dd_inv_te[s : s + 64], device=dev),
                torch.tensor(tf_th[s : s + 64], device=dev),
                grid_s2n,
                topo_15,
            )
        th_ps.append(p4.float().cpu().numpy())
    Th_pred = np.concatenate(th_ps, axis=0).astype(np.float32)
    Th_pred[..., 0] = np.clip(Th_pred[..., 0], 0.0, 100.0)

    A_K = np.array(b["recipe"]["A_K"], dtype=np.float32)
    W_V = np.array(b["recipe"]["W_V"], dtype=np.float32)
    I = 0.65 * D_pred + 0.20 * N_pred + 0.15 * R_pred
    K = (1.0 - A_K) * I + A_K * Th_pred
    V = (0.65 - 0.75 * W_V) * D_pred + (0.20 - 0.25 * W_V) * N_pred + W_V * Th_pred + 0.15 * R_pred
    M = 0.4 * K + 0.6 * V
    M[..., 0] = np.clip(M[..., 0], 0.0, 100.0)

    assert M.shape == (792, 70, 35, 4), f"Shape inesperado: {M.shape}"
    assert np.isfinite(M).all(), "NaN o Inf detectado en la validacion!"
    means = {v: round(float(M[..., i].mean()), 3) for i, v in enumerate(["RH", "T", "U", "V"])}
    print(f"  [VALIDACION TEST OK] shape={M.shape} | medias={means}", flush=True)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    st = np.load(DATA_DIR / "static.npz")
    export_static_dem(st)

    ridge_pack = train_ridge_fut()
    exp_pack = train_exp_family()

    d_off = D.load_official_data(DATA_DIR)
    glat_s2n, glon = d_off["glat_s2n"], d_off["glon"]
    wlat, wlon, dem = d_off["wlat"], d_off["wlon"], d_off["dem"]
    glat_n2s = st["gfs_lats"].astype(np.float32).copy()

    topo_bank, sx_8, dz_dx, dz_dy, d_elev_gfs = D.build_topo_bank_compact(wlat, wlon, dem)
    sx_radii, d2xy = WEXP.compute_sx_radii_and_d2xy(dem)
    topo_bank15 = np.concatenate([topo_bank, d2xy[None]], axis=0).astype(np.float32)
    grid_t = torch.tensor(D.make_grid_sample_coords(glat_s2n, glon, wlat, wlon), dtype=torch.float32, device=D.DEV)

    diego_pack = train_diego_resnet(d_off, topo_bank, sx_8, dz_dx, dz_dy, d_elev_gfs, grid_t)
    thermo_pack = train_thermo_v3(d_off, sx_radii, topo_bank15, sx_8, dz_dx, dz_dy, d_elev_gfs, grid_t)

    bundle = {
        "version": 3,
        "recipe": RECIPE,
        "static": {
            "glat_n2s": glat_n2s,
            "glat_s2n": glat_s2n,
            "glon": glon,
            "wlat": wlat,
            "wlon": wlon,
            "dem": dem,
            "topo_bank": topo_bank,
            "topo_bank15": topo_bank15,
            "sx_8": sx_8,
            "sx_radii": {2: sx_radii[2], 5: sx_radii[5]},
            "dz_dx": dz_dx,
            "dz_dy": dz_dy,
            "d_elev_gfs": d_elev_gfs,
        },
        "diego": diego_pack,
        "exp": exp_pack,
        "ridge": ridge_pack,
        "thermo": thermo_pack,
    }

    out_path = OUT_DIR / "ensemble_v3.pt"
    torch.save(bundle, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\n[OK] Guardado {out_path} ({size_mb:.2f} MB) en {time.time() - t0:.1f}s", flush=True)

    if size_mb > 95.0:
        print("[WARN] Supera 95 MB; convirtiendo pesos de state_dict/Wt a float16...", flush=True)
        for m in bundle["diego"]["models"].values():
            m["state_dict"] = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in m["state_dict"].items()}
        for m in bundle["exp"].values():
            m["state_dict"] = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in m["state_dict"].items()}
        bundle["thermo"]["state_dict"] = {
            k: (v.half() if v.dtype == torch.float32 else v) for k, v in bundle["thermo"]["state_dict"].items()
        }
        bundle["ridge"]["Wt"] = bundle["ridge"]["Wt"].astype(np.float16)
        torch.save(bundle, out_path)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[OK] Re-guardado en float16: {out_path} ({size_mb:.2f} MB)", flush=True)

    self_validate_on_test(out_path)


if __name__ == "__main__":
    main()
