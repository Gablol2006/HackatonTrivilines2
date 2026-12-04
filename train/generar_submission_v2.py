"""
Generador Final V2 (Ensamble de 9 Modelos Diversos sobre 100% train.npz) — ChacraEscudo 3K
100% basado exclusivamente en los archivos oficiales de Kaggle.
Guarda:
  - submission.csv (646,801 lineas, en la raiz del repositorio)
  - models/modelo.pt (pesos AndesDilatedResNetV2 seed=42, w=72)
  - models/norm_stats.npz (estadisticas mu_g, sd_g, mu_s, sd_s, mu_w, sd_w)
  - train/checkpoints/pred_te_<fam>_<seed>.npy (respaldo individual reanudable)
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from v2_features import (
    DATA_DIR,
    RAIZ,
    VARS,
    add_gfs_phys_channels,
    build_gfs_base_v2,
    build_time_features_compact,
    build_topo_bank_compact,
    build_windows_and_masks,
    climatology,
    compute_synoptic_17x13,
    hour_of,
    load_official_data,
    make_grid_sample_coords,
    make_sample_weights_v2,
    prepare_wrf_compact_v2,
)
from v2_models import DirectGfsRidge, predict_v2_model, set_seed, train_v2_model

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
MODELS_DIR = RAIZ / "models"
SUB_PATH = RAIZ / "submission.csv"
V1_SUB_PATH = CKPT_DIR / "submission_v1_0.50369.csv"


def verify_against_v1(P, tte):
    assert P.shape == (792, 70, 35, 4), f"Shape inesperado: {P.shape}"
    assert not np.isnan(P).any(), "Hay NaNs en P!"
    assert not np.isinf(P).any(), "Hay Infs en P!"
    assert P[..., 1].min() >= 250.0 and P[..., 1].max() <= 315.0, f"T fuera de rango: {P[...,1].min()}..{P[...,1].max()}"
    assert np.abs(P[..., 2]).max() <= 35.0 and np.abs(P[..., 3]).max() <= 35.0, "Viento fuera de rango"

    if not V1_SUB_PATH.exists():
        print("  [Aviso] No se encontro submission_v1_0.50369.csv para comparar.", flush=True)
        return

    pos = {k: i for i, k in enumerate(tte)}
    v1_arr = np.empty((264, 70, 35, 4), dtype=np.float64)
    v1_t_order = []
    seen_t = {}
    with open(V1_SUB_PATH, "r", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            t_str, rr, cc = row[0].split("_")
            if t_str not in seen_t:
                seen_t[t_str] = len(v1_t_order)
                v1_t_order.append(t_str)
            ti = seen_t[t_str]
            v1_arr[ti, int(rr), int(cc)] = [float(row[1]), float(row[2]), float(row[3]), float(row[4])]

    idx_te = np.array([pos[t] for t in v1_t_order], dtype=np.int64)
    v2_arr = P[idx_te].astype(np.float64)

    print("\n=== Auditoria V2 vs V1 (LB 0.50369) en las 264 horas evaluadas ===", flush=True)
    corrs = {}
    for k, name in enumerate(VARS):
        a = v1_arr[..., k].ravel()
        b = v2_arr[..., k].ravel()
        corr = float(np.corrcoef(a, b)[0, 1])
        corrs[name] = corr
        print(
            f"  {name:2s} -> V1 mean={a.mean():7.3f} (sd={a.std():6.3f}) | V2 mean={b.mean():7.3f} (sd={b.std():6.3f}) | corr={corr:.4f}",
            flush=True,
        )
        assert corr > 0.92, f"Correlacion sospechosamente baja en {name}: {corr:.4f}"
    print("  Auditoria fisica y de correlacion APROBADA.", flush=True)


def main():
    t0 = time.time()
    set_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg_path = CKPT_DIR / "v2_blend_weights.json"
    assert cfg_path.exists(), f"Falta {cfg_path}. Ejecuta validar_v2.py primero."
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    sw_mode = cfg["sw_mode"]
    loss_mode = cfg["loss_mode"]
    weights_by_var = cfg["weights_by_var"]
    use_ridge = any(w[3] > 1e-6 for w in weights_by_var)

    print(f"=== Generador Final V2 ({dev}, sw={sw_mode}, loss={loss_mode}, use_ridge={use_ridge}) ===", flush=True)
    print(f"Pesos calibrados (ResNet, Cross, GRU, Ridge): {weights_by_var}", flush=True)

    d = load_official_data()
    Xtr_s2n, Ytr, ttr = d["Xtr_s2n"], d["Ytr"], d["ttr"]
    Xte_s2n, tte = d["Xte_s2n"], d["tte"]
    glat_s2n, glon, wlat, wlon, dem = d["glat_s2n"], d["glon"], d["wlat"], d["wlon"], d["dem"]

    h_tr = hour_of(ttr)
    clim_all = climatology(Ytr, ttr)
    clim_rmse_tr = np.sqrt(((clim_all[h_tr].astype(np.float64) - Ytr.astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)

    sw_tr = make_sample_weights_v2(Xtr_s2n, Xte_s2n, mode=sw_mode)

    Xp_tr = add_gfs_phys_channels(Xtr_s2n)
    Xp_te = add_gfs_phys_channels(Xte_s2n)
    W_gfs_tr, M_tr = build_windows_and_masks(Xp_tr, ttr)
    W_gfs_te, M_te = build_windows_and_masks(Xp_te, tte)
    syn_tr = compute_synoptic_17x13(Xtr_s2n)
    syn_te = compute_synoptic_17x13(Xte_s2n)

    topo_bank, sx_8, dz_dx, dz_dy, d_elev_gfs = build_topo_bank_compact(wlat, wlon, dem)
    X_wrf_tr, wrf_t0_tr, mu_w, sd_w = prepare_wrf_compact_v2(
        W_gfs_tr, M_tr, syn_tr, glat_s2n, glon, wlat, wlon, sx_8, dz_dx, dz_dy
    )
    X_wrf_te, wrf_t0_te, _, _ = prepare_wrf_compact_v2(
        W_gfs_te, M_te, syn_te, glat_s2n, glon, wlat, wlon, sx_8, dz_dx, dz_dy, mu_w, sd_w
    )
    y_base_tr = build_gfs_base_v2(wrf_t0_tr, d_elev_gfs)
    y_base_te = build_gfs_base_v2(wrf_t0_te, d_elev_gfs)
    tf_tr = build_time_features_compact(ttr, M_tr)
    tf_te = build_time_features_compact(tte, M_te)

    grid_t = torch.tensor(make_grid_sample_coords(glat_s2n, glon, wlat, wlon), dtype=torch.float32, device=dev)
    topo_t = torch.tensor(topo_bank[None], dtype=torch.float32, device=dev)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if use_ridge:
        r_path = CKPT_DIR / "pred_te_ridge_0.npy"
        if r_path.exists():
            print(f"  [Cache] Cargando {r_path.name}", flush=True)
            pred_ridge = np.load(r_path)
        else:
            print("  Entrenando DirectGfsRidge al 100%...", flush=True)
            ridge = DirectGfsRidge(n_pca=16)
            ridge.fit(W_gfs_tr, M_tr, X_wrf_tr, ttr, Ytr, y_base_tr, sw_tr)
            pred_ridge = ridge.predict(W_gfs_te, M_te, X_wrf_te, tte, y_base_te)
            np.save(r_path, pred_ridge)
    else:
        pred_ridge = np.zeros((len(Xte_s2n), 70, 35, 4), dtype=np.float32)

    specs = [
        ("resnet", 42, 72),
        ("resnet", 101, 68),
        ("resnet", 202, 72),
        ("cross", 42, 72),
        ("cross", 101, 68),
        ("cross", 202, 72),
        ("gru", 42, 72),
        ("gru", 101, 68),
    ]
    preds_by_fam = {"resnet": [], "cross": [], "gru": []}
    total_dl = len(specs)
    for idx_m, (fam, seed, width) in enumerate(specs, start=1):
        ckpt_npy = CKPT_DIR / f"pred_te_{fam}_{seed}.npy"
        need_export = (fam == "resnet" and seed == 42) and not (MODELS_DIR / "modelo.pt").exists()
        if ckpt_npy.exists() and not need_export:
            print(f"  [{idx_m}/{total_dl}] [Cache] Cargando {ckpt_npy.name}", flush=True)
            preds_by_fam[fam].append(np.load(ckpt_npy))
            continue

        m, st_m = train_v2_model(
            fam, W_gfs_tr, M_tr, syn_tr, X_wrf_tr, y_base_tr, tf_tr, Ytr,
            sw_tr, clim_rmse_tr, grid_t, topo_t, loss_mode=loss_mode, seed=seed, epochs=30, width=width,
        )
        pte = predict_v2_model(m, st_m, W_gfs_te, M_te, syn_te, X_wrf_te, y_base_te, tf_te, grid_t, topo_t)
        np.save(ckpt_npy, pte)
        preds_by_fam[fam].append(pte)

        if need_export:
            torch.save(m.state_dict(), MODELS_DIR / "modelo.pt")
            np.savez_compressed(
                MODELS_DIR / "norm_stats.npz",
                mu_g=st_m["mu_g"],
                sd_g=st_m["sd_g"],
                mu_s=st_m["mu_s"],
                sd_s=st_m["sd_s"],
                mu_w=mu_w,
                sd_w=sd_w,
                clim=clim_all,
                width=np.array([width], dtype=np.int32),
            )
            print(f"  -> Exportado models/modelo.pt ({(MODELS_DIR / 'modelo.pt').stat().st_size / 1e6:.2f} MB) y norm_stats.npz", flush=True)

        print(f"  [{idx_m}/{total_dl}] completado: {fam} (s={seed}, w={width})", flush=True)
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    p_res = sum(preds_by_fam["resnet"]) / len(preds_by_fam["resnet"])
    p_cross = sum(preds_by_fam["cross"]) / len(preds_by_fam["cross"])
    p_gru = sum(preds_by_fam["gru"]) / len(preds_by_fam["gru"])
    fam_all = [p_res, p_cross, p_gru, pred_ridge]

    P = np.empty_like(p_res)
    for k in range(4):
        w1, w2, w3, w4 = weights_by_var[k]
        P[..., k] = w1 * fam_all[0][..., k] + w2 * fam_all[1][..., k] + w3 * fam_all[2][..., k] + w4 * fam_all[3][..., k]
    P[..., 0] = np.clip(P[..., 0], 0.0, 100.0)

    verify_against_v1(P, tte)

    pos = {k: i for i, k in enumerate(tte)}
    sample_path = DATA_DIR / "sample_submission.csv"
    rows_written = 0
    with open(sample_path, "r", encoding="utf-8", newline="") as fin, open(SUB_PATH, "w", encoding="utf-8", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        writer.writerow(next(reader))
        for row in reader:
            sid = row[0]
            t_str, r_str, c_str = sid.split("_")
            vals = P[pos[t_str], int(r_str), int(c_str)]
            writer.writerow([sid, f"{vals[0]:.3f}", f"{vals[1]:.3f}", f"{vals[2]:.3f}", f"{vals[3]:.3f}"])
            rows_written += 1

    print(f"\nLISTO V2 en {time.time() - t0:.1f} s!", flush=True)
    print(f"  -> submission.csv: {SUB_PATH} ({rows_written} filas + header, {SUB_PATH.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()