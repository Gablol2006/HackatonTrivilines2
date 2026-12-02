"""
Puente de inferencia PyTorch para ChacraEscudo 3K.
Carga los mismos pesos entrenados en Kaggle (models/modelo.pt) y data/static.npz
siguiendo exactamente la arquitectura Net de train/starter_notebook.ipynb.

Uso interno desde app/engine/downscaler.js:
    python app/infer_pytorch.py <input.json> <output.json>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parent.parent
PESOS = RAIZ / "models" / "modelo.pt"
STATIC = RAIZ / "data" / "static.npz"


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

    # Estadísticas físicas de respaldo si no se adjunta stats.npz junto al modelo
    stats_path = RAIZ / "models" / "norm_stats.npz"
    if stats_path.exists():
        ns = np.load(stats_path)
        mu_x, sd_x = ns["mu_x"], ns["sd_x"]
        clim = torch.tensor(ns["clim"], dtype=torch.float32, device=dev)
        asd = torch.tensor(ns["anom_sd"], dtype=torch.float32, device=dev)
    else:
        mu_x = np.array([68.0, 283.0, 0.0, 0.0], dtype=np.float32)
        sd_x = np.array([18.0, 6.0, 3.0, 3.0], dtype=np.float32)
        clim = torch.zeros((24, 70, 35, 4), dtype=torch.float32, device=dev)
        asd = torch.tensor([15.0, 5.0, 2.5, 2.5], dtype=torch.float32, device=dev)

    model = Net().to(dev)
    state = torch.load(PESOS, map_location=dev)
    model.load_state_dict(state)
    model.eval()

    x_norm = torch.tensor((Xw - mu_x) / sd_x, dtype=torch.float32, device=dev)
    h_t = torch.tensor(hours, dtype=torch.float32, device=dev)
    with torch.no_grad():
        anom = model(x_norm, h_t, grid, dem_t)
        pred = (clim[hours] + anom * asd).cpu().numpy()

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"Y": np.round(pred, 2).tolist()}, f)


if __name__ == "__main__":
    main()