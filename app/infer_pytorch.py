"""
Puente de inferencia PyTorch V2 para ChacraEscudo 3K.
Carga los pesos oficiales de Kaggle (models/modelo.pt + models/norm_stats.npz)
con la arquitectura AndesDilatedResNetV2 y data/static.npz.

Uso interno desde app/engine/downscaler.js:
    python app/infer_pytorch.py <input.json> <output.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
TRAIN_DIR = RAIZ / "train"
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from v2_features import (
    add_gfs_phys_channels,
    build_gfs_base_v2,
    build_time_features_compact,
    build_topo_bank_compact,
    build_windows_and_masks,
    compute_synoptic_17x13,
    make_grid_sample_coords,
    prepare_wrf_compact_v2,
)
from v2_models import AndesDilatedResNetV2, predict_v2_model

PESOS = RAIZ / "models" / "modelo.pt"
STATS = RAIZ / "models" / "norm_stats.npz"
STATIC = RAIZ / "data" / "static.npz"


def main():
    if len(sys.argv) < 3:
        raise SystemExit("Uso: python infer_pytorch.py input.json output.json")

    in_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    if out_path.exists():
        out_path.unlink()

    if not PESOS.exists() or not STATS.exists() or not STATIC.exists():
        raise SystemExit("Faltan models/modelo.pt, models/norm_stats.npz o data/static.npz")

    ns = np.load(STATS)
    for req_key in ("mu_g", "sd_g", "mu_s", "sd_s", "mu_w", "sd_w"):
        if req_key not in ns:
            raise SystemExit(f"norm_stats.npz incompatible (falta {req_key})")

    with open(in_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    Xw = np.asarray(payload["Xw"], dtype=np.float32)  # (H, 3, 17, 13, 4), fila 0 = norte
    times = [str(t) for t in payload["times"]]
    X_n2s = Xw[:, 2]  # instante t=0 (H, 17, 13, 4)
    X_s2n = X_n2s[:, ::-1, :, :].copy()

    st = np.load(STATIC)
    glat_s2n = st["gfs_lats"][::-1].astype(np.float32).copy()
    glon = st["gfs_lons"].astype(np.float32).copy()
    wlat = st["wrf_lats"].astype(np.float32).copy()
    wlon = st["wrf_lons"].astype(np.float32).copy()
    dem = st["dem"].astype(np.float32).copy()

    Xp = add_gfs_phys_channels(X_s2n)
    W_gfs, M_valid = build_windows_and_masks(Xp, times)
    syn = compute_synoptic_17x13(X_s2n)

    topo_bank, sx_8, dz_dx, dz_dy, d_elev_gfs = build_topo_bank_compact(wlat, wlon, dem)
    X_wrf, wrf_t0, _, _ = prepare_wrf_compact_v2(
        W_gfs, M_valid, syn, glat_s2n, glon, wlat, wlon, sx_8, dz_dx, dz_dy,
        mu_w=ns["mu_w"].astype(np.float32),
        sd_w=ns["sd_w"].astype(np.float32),
    )
    y_base = build_gfs_base_v2(wrf_t0, d_elev_gfs)
    time_f = build_time_features_compact(times, M_valid)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grid_t = torch.tensor(make_grid_sample_coords(glat_s2n, glon, wlat, wlon), dtype=torch.float32, device=dev)
    topo_t = torch.tensor(topo_bank[None], dtype=torch.float32, device=dev)

    width = int(ns["width"][0]) if "width" in ns else 72
    model = AndesDilatedResNetV2(
        n_lags=W_gfs.shape[1],
        gfs_ch=W_gfs.shape[-1],
        syn_ch=syn.shape[-1],
        wrf_ch=X_wrf.shape[1],
        topo_ch=topo_bank.shape[0],
        time_ch=time_f.shape[1],
        w=width,
    ).to(dev)

    state = torch.load(PESOS, map_location=dev, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    stats = {
        "mu_g": ns["mu_g"].astype(np.float32),
        "sd_g": ns["sd_g"].astype(np.float32),
        "mu_s": ns["mu_s"].astype(np.float32),
        "sd_s": ns["sd_s"].astype(np.float32),
    }
    pred = predict_v2_model(model, stats, W_gfs, M_valid, syn, X_wrf, y_base, time_f, grid_t, topo_t)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"Y": np.round(pred, 2).tolist()}, f)


if __name__ == "__main__":
    main()