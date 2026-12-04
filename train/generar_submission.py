"""
Generador rapido de submission.csv y models/modelo.pt — ChacraEscudo 3K
Entrena 2 modelos diversos de RegDirectGFSNet sobre el 100% de train.npz (2,935 h)
en RTX 3080 (~2.5 min), predice test.npz (792 h), valida y guarda:
  - submission.csv (en la raiz del repositorio)
  - models/modelo.pt (pesos state_dict)
  - models/norm_stats.npz
"""
import csv
import time
from pathlib import Path

import numpy as np
import torch

from experimento_alto_puntaje import (
    DATA_DIR,
    RAIZ,
    VARS,
    add_physical_channels,
    bilinear_interp_gfs_to_wrf,
    build_gfs_base_wrf,
    build_symmetric_windows,
    build_topo_bank,
    climatology,
    gfs_spatial_gradients,
    harmonic_features,
    hour_of,
    make_temporal_weights,
    predict_reg_net,
    prepare_wrf_tensors,
    set_seed,
    train_reg_net,
)

MODELS_DIR = RAIZ / "models"
SUB_PATH = RAIZ / "submission.csv"


def main():
    t0 = time.time()
    set_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Generando submission.csv en {dev} ===", flush=True)

    tr = np.load(DATA_DIR / "train.npz")
    te = np.load(DATA_DIR / "test.npz")
    st = np.load(DATA_DIR / "static.npz")

    Xtr, Ytr, ttr = tr["X"], tr["Y"], tr["times"].astype(str)
    Xte, tte = te["X"], te["times"].astype(str)

    clim_all = climatology(Ytr, ttr)
    h_tr = hour_of(ttr)
    anom_sd = (Ytr - clim_all[h_tr]).std(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    clim_rmse_tr = np.sqrt(((clim_all[h_tr].astype(np.float64) - Ytr.astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)

    Xp_tr = add_physical_channels(Xtr)
    Xp_te = add_physical_channels(Xte)
    W_gfs_tr = build_symmetric_windows(Xp_tr, ttr)
    W_gfs_te = build_symmetric_windows(Xp_te, tte)

    glat, glon = st["gfs_lats"], st["gfs_lons"]
    wlat, wlon = st["wrf_lats"], st["wrf_lons"]
    W_wrf_tr = bilinear_interp_gfs_to_wrf(W_gfs_tr, glat, glon, wlat, wlon)
    W_wrf_te = bilinear_interp_gfs_to_wrf(W_gfs_te, glat, glon, wlat, wlon)

    G_wrf_tr = bilinear_interp_gfs_to_wrf(gfs_spatial_gradients(W_gfs_tr)[:, None], glat, glon, wlat, wlon)[:, 0]
    G_wrf_te = bilinear_interp_gfs_to_wrf(gfs_spatial_gradients(W_gfs_te)[:, None], glat, glon, wlat, wlon)[:, 0]

    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2.0 - 1.0
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0
    grid_t = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
    topo_np, dz_dx, dz_dy, d_elev9 = build_topo_bank(st)
    topo_t = torch.tensor(topo_np[None], dtype=torch.float32, device=dev)

    X_wrf_tr, mu_w, sd_w = prepare_wrf_tensors(W_wrf_tr, G_wrf_tr, dz_dx, dz_dy)
    X_wrf_te, _, _ = prepare_wrf_tensors(W_wrf_te, G_wrf_te, dz_dx, dz_dy, mu_w, sd_w)
    harm_tr = harmonic_features(ttr)
    harm_te = harmonic_features(tte)
    y_base_tr = build_gfs_base_wrf(W_wrf_tr, d_elev9)
    y_base_te = build_gfs_base_wrf(W_wrf_te, d_elev9)
    sw_tr = make_temporal_weights(len(Xtr))

    preds_te = []
    first_model = None
    first_norm = None
    for idx, (seed, width) in enumerate([(42, 64), (101, 72)]):
        m, mg, sg, li = train_reg_net(
            True,
            W_gfs_tr,
            X_wrf_tr,
            harm_tr,
            Ytr,
            y_base_tr,
            sw_tr,
            clim_rmse_tr,
            anom_sd,
            grid_t,
            topo_t,
            None,
            seed=seed,
            epochs=24,
            width=width,
        )
        p_te = predict_reg_net(m, mg, sg, li, W_gfs_te, X_wrf_te, y_base_te, harm_te, grid_t, topo_t, clim_all[hour_of(tte)], anom_sd)
        preds_te.append(p_te)
        if idx == 0:
            first_model = m
            first_norm = (mg, sg)

    P = 0.5 * (preds_te[0] + preds_te[1])
    P[..., 0] = np.clip(P[..., 0], 0.0, 100.0)
    assert not np.isnan(P).any(), "Hay NaNs en la prediccion!"

    # Guardar pesos del modelo y estadisticas de normalizacion
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = MODELS_DIR / "modelo.pt"
    torch.save(first_model.state_dict(), weights_path)
    np.savez_compressed(
        MODELS_DIR / "norm_stats.npz",
        mu_g=first_norm[0],
        sd_g=first_norm[1],
        mu_w=mu_w,
        sd_w=sd_w,
        clim=clim_all,
        anom_sd=anom_sd,
    )

    # Escribir submission.csv siguiendo exactamente sample_submission.csv
    pos = {k: i for i, k in enumerate(tte)}
    sample_path = DATA_DIR / "sample_submission.csv"
    rows_written = 0
    with open(sample_path, "r", encoding="utf-8", newline="") as fin, open(SUB_PATH, "w", encoding="utf-8", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        header = next(reader)
        writer.writerow(header)
        for row in reader:
            sid = row[0]
            t_str, r_str, c_str = sid.split("_")
            ti = pos[t_str]
            ri = int(r_str)
            ci = int(c_str)
            vals = P[ti, ri, ci]
            writer.writerow([sid, f"{vals[0]:.3f}", f"{vals[1]:.3f}", f"{vals[2]:.3f}", f"{vals[3]:.3f}"])
            rows_written += 1

    print(f"\nLISTO en {time.time() - t0:.1f} s!", flush=True)
    print(f"  -> submission.csv guardado en: {SUB_PATH} ({rows_written} filas, {SUB_PATH.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(f"  -> Pesos guardados en: {weights_path} ({weights_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()