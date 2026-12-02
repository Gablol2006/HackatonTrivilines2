"""
Puente de inferencia PyTorch para ChacraEscudo 3K.
Carga los mismos pesos entrenados en Kaggle (models/modelo.pt) y data/static.npz
siguiendo la arquitectura Net de train/starter_notebook.ipynb.

Uso interno desde app/engine/downscaler.js:
    python app/infer_pytorch.py <input.json> <output.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parent.parent
PESOS = RAIZ / "models" / "modelo.pt"
STATIC = RAIZ / "data" / "static.npz"
TRAIN_NPZ = RAIZ / "data" / "train.npz"
STATS_NPZ = RAIZ / "models" / "norm_stats.npz"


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
    """
    Climatología física de respaldo en unidades reales (RH %, T K, U m/s, V m/s)
    para evitar jamás sumar anomalías sobre 0 K (-273.15 °C).
    """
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
        STATS_NPZ.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(STATS_NPZ, mu_x=mu_x, sd_x=sd_x, clim=clim_np, anom_sd=anom_sd_np)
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


def main():
    if len(sys.argv) < 3:
        raise SystemExit("Uso: python infer_pytorch.py input.json output.json")

    in_path, out_path = sys.argv[1], sys.argv[2]
    if not PESOS.exists() or not STATIC.exists():
        raise SystemExit("Faltan models/modelo.pt o data/static.npz")

    with open(in_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    Xw = np.asarray(payload["Xw"], dtype=np.float32)  # (H, 3, 17, 13, 4)
    times = payload["times"]
    hours = np.array([int(str(t)[-2:]) for t in times], dtype=np.int64)

    st = np.load(STATIC)
    dem_np = st["dem"].astype(np.float32)
    glat, glon = st["gfs_lats"], st["gfs_lons"]
    wlat, wlon = st["wrf_lats"], st["wrf_lons"]
    lat_g, lon_g = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (lat_g - glat[0]) / (glat[-1] - glat[0]) * 2.0 - 1.0
    gx = (lon_g - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0

    dev = "cuda" if torch.cuda.is_available() else "cpu"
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

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"Y": np.round(pred, 2).tolist()}, f)


if __name__ == "__main__":
    main()