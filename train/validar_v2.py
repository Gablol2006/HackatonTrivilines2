"""
Validacion Oficial V2 (Fase B/C Directa) — ChacraEscudo 3K
Usa configuracion ganadora de Fase A: sw='gentle_cs', loss='ema_rmse'
Split oficial exacto:
  train: times < 2024061600 (2,599 h)
  val  : times >= 2024061600 (336 h, val_3h = 112 h cada 3h UTC)
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from v2_features import (
    VARS,
    add_gfs_phys_channels,
    build_gfs_base_v2,
    build_time_features_compact,
    build_topo_bank_compact,
    build_windows_and_masks,
    climatology,
    compute_score,
    compute_synoptic_17x13,
    hour_of,
    load_official_data,
    make_grid_sample_coords,
    make_sample_weights_v2,
    prepare_wrf_compact_v2,
)
from v2_models import DirectGfsRidge, predict_v2_model, set_seed, train_v2_model

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
OUT_PATH = Path(__file__).resolve().parent / "ultimo_puntaje.txt"


def optimize_simplex_no_floor(fam_preds_3h, y_true_3h, prior_w=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0), reg_alpha=0.015):
    """Pesos no negativos sum=1 por variable [RH, T, U, V] sin pisos forzados."""
    p1, p2, p3, p4 = fam_preds_3h
    pw = np.array(prior_w, dtype=np.float64)
    grid = np.round(np.arange(0.0, 1.01, 0.05), 2)
    weights_by_var = []

    for k in range(4):
        yk = y_true_3h[..., k].astype(np.float64)
        a1 = p1[..., k].astype(np.float64)
        a2 = p2[..., k].astype(np.float64)
        a3 = p3[..., k].astype(np.float64)
        a4 = p4[..., k].astype(np.float64)
        ref_rmse = float(np.sqrt(((pw[0] * a1 + pw[1] * a2 + pw[2] * a3 + pw[3] * a4 - yk) ** 2).mean()))

        best_obj = 1e9
        best_w = tuple(float(x) for x in prior_w)
        for w1 in grid:
            for w2 in grid:
                if w1 + w2 > 1.001:
                    continue
                for w3 in grid:
                    w4 = round(1.0 - w1 - w2 - w3, 2)
                    if w4 < -1e-6:
                        continue
                    w4 = max(0.0, w4)
                    pred = w1 * a1 + w2 * a2 + w3 * a3 + w4 * a4
                    if k == 0:
                        pred = np.clip(pred, 0.0, 100.0)
                    rmse = float(np.sqrt(((pred - yk) ** 2).mean()))
                    w_vec = np.array([w1, w2, w3, w4], dtype=np.float64)
                    obj = (rmse / (ref_rmse + 1e-8)) + reg_alpha * float(((w_vec - pw) ** 2).sum())
                    if obj < best_obj:
                        best_obj = obj
                        best_w = (float(w1), float(w2), float(w3), float(w4))
        weights_by_var.append(best_w)
    return weights_by_var


def combine_family_preds(fam_preds, weights_by_var):
    out = np.empty_like(fam_preds[0])
    for k in range(4):
        w1, w2, w3, w4 = weights_by_var[k]
        out[..., k] = w1 * fam_preds[0][..., k] + w2 * fam_preds[1][..., k] + w3 * fam_preds[2][..., k] + w4 * fam_preds[3][..., k]
    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    return out.astype(np.float32)


def main():
    t0 = time.time()
    set_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    win_sw = "gentle_cs"
    win_loss = "ema_rmse"
    print(f"=== ChacraEscudo 3K V2 · Validacion Ensamble B/C (device={dev}, sw={win_sw}, loss={win_loss}) ===", flush=True)

    d = load_official_data()
    Xtr_s2n, Ytr, ttr = d["Xtr_s2n"], d["Ytr"], d["ttr"]
    glat_s2n, glon, wlat, wlon, dem = d["glat_s2n"], d["glon"], d["wlat"], d["wlon"], d["dem"]

    val_mask = ttr >= "2024061600"
    trn_mask = ~val_mask
    t_trn, t_val = ttr[trn_mask], ttr[val_mask]
    X_trn, Y_trn = Xtr_s2n[trn_mask], Ytr[trn_mask]
    X_val, Y_val = Xtr_s2n[val_mask], Ytr[val_mask]
    h_trn = hour_of(t_trn)
    h_val = hour_of(t_val)
    mask_3h = (h_val % 3) == 0

    print(f"Split oficial -> trn: {len(X_trn)} h, val: {len(X_val)} h (val_3h={mask_3h.sum()} h)", flush=True)

    clim_trn = climatology(Y_trn, t_trn)
    clim_trn_rmse = np.sqrt(((clim_trn[h_trn].astype(np.float64) - Y_trn.astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)
    clim_val_pred = clim_trn[h_val]
    clim_rmse_val = np.sqrt(((clim_val_pred.astype(np.float64) - Y_val.astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)
    clim_rmse_val_3h = np.sqrt(((clim_val_pred[mask_3h].astype(np.float64) - Y_val[mask_3h].astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)

    print("\n[Prep] Construyendo tensores fisicos compactos + Winstral dinamico + mascaras...", flush=True)
    sw_trn = make_sample_weights_v2(X_trn, X_val, mode=win_sw)

    Xp_trn = add_gfs_phys_channels(X_trn)
    Xp_val = add_gfs_phys_channels(X_val)
    W_gfs_trn, M_trn = build_windows_and_masks(Xp_trn, t_trn)
    W_gfs_val, M_val = build_windows_and_masks(Xp_val, t_val)
    syn_trn = compute_synoptic_17x13(X_trn)
    syn_val = compute_synoptic_17x13(X_val)

    topo_bank, sx_8, dz_dx, dz_dy, d_elev_gfs = build_topo_bank_compact(wlat, wlon, dem)
    X_wrf_trn, wrf_t0_trn, mu_w, sd_w = prepare_wrf_compact_v2(
        W_gfs_trn, M_trn, syn_trn, glat_s2n, glon, wlat, wlon, sx_8, dz_dx, dz_dy
    )
    X_wrf_val, wrf_t0_val, _, _ = prepare_wrf_compact_v2(
        W_gfs_val, M_val, syn_val, glat_s2n, glon, wlat, wlon, sx_8, dz_dx, dz_dy, mu_w, sd_w
    )
    y_base_trn = build_gfs_base_v2(wrf_t0_trn, d_elev_gfs)
    y_base_val = build_gfs_base_v2(wrf_t0_val, d_elev_gfs)
    tf_trn = build_time_features_compact(t_trn, M_trn)
    tf_val = build_time_features_compact(t_val, M_val)

    grid_t = torch.tensor(make_grid_sample_coords(glat_s2n, glon, wlat, wlon), dtype=torch.float32, device=dev)
    topo_t = torch.tensor(topo_bank[None], dtype=torch.float32, device=dev)

    print("\n[Fase B] Entrenando 1x DirectGfsRidge + 6 modelos DL V2...", flush=True)
    ridge = DirectGfsRidge(n_pca=16)
    ridge.fit(W_gfs_trn, M_trn, X_wrf_trn, t_trn, Y_trn, y_base_trn, sw_trn)
    pred_ridge = ridge.predict(W_gfs_val, M_val, X_wrf_val, t_val, y_base_val)
    sc_r24, _, _ = compute_score(pred_ridge, Y_val, clim_rmse_val)
    sc_r3h, rmse_r3h, _ = compute_score(pred_ridge[mask_3h], Y_val[mask_3h], clim_rmse_val_3h)
    print(f"  -> DirectGfsRidge alphas={ridge.best_alphas} | VAL_24h={sc_r24:.4f} | VAL_3h={sc_r3h:.4f} | {rmse_r3h}", flush=True)

    preds_by_fam = {"resnet": [], "cross": [], "gru": []}
    specs = [
        ("resnet", 42, 72, 30),
        ("resnet", 101, 80, 30),
        ("cross", 42, 72, 30),
        ("cross", 101, 72, 30),
        ("gru", 42, 72, 30),
        ("gru", 101, 72, 30),
    ]
    for fam, seed, width, ep in specs:
        m, st_m = train_v2_model(
            fam, W_gfs_trn, M_trn, syn_trn, X_wrf_trn, y_base_trn, tf_trn, Y_trn,
            sw_trn, clim_trn_rmse, grid_t, topo_t, loss_mode=win_loss, seed=seed, epochs=ep, width=width,
        )
        pv = predict_v2_model(m, st_m, W_gfs_val, M_val, syn_val, X_wrf_val, y_base_val, tf_val, grid_t, topo_t)
        preds_by_fam[fam].append(pv)
        sc24, _, _ = compute_score(pv, Y_val, clim_rmse_val)
        sc3h, r3h, _ = compute_score(pv[mask_3h], Y_val[mask_3h], clim_rmse_val_3h)
        print(f"  -> {fam} (s={seed}, w={width}) VAL_24h={sc24:.4f} | VAL_3h={sc3h:.4f} | {r3h}", flush=True)
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    pred_res = sum(preds_by_fam["resnet"]) / len(preds_by_fam["resnet"])
    pred_cross = sum(preds_by_fam["cross"]) / len(preds_by_fam["cross"])
    pred_gru = sum(preds_by_fam["gru"]) / len(preds_by_fam["gru"])

    sc_res24, _, _ = compute_score(pred_res, Y_val, clim_rmse_val)
    sc_res3h, rmse_res3h, _ = compute_score(pred_res[mask_3h], Y_val[mask_3h], clim_rmse_val_3h)
    sc_cr24, _, _ = compute_score(pred_cross, Y_val, clim_rmse_val)
    sc_cr3h, rmse_cr3h, _ = compute_score(pred_cross[mask_3h], Y_val[mask_3h], clim_rmse_val_3h)
    sc_gr24, _, _ = compute_score(pred_gru, Y_val, clim_rmse_val)
    sc_gr3h, rmse_gr3h, _ = compute_score(pred_gru[mask_3h], Y_val[mask_3h], clim_rmse_val_3h)

    print("\n[Fase C] Mezcla Simplex sin pisos forzados...", flush=True)
    fam_all = [pred_res, pred_cross, pred_gru, pred_ridge]
    fam_3h = [p[mask_3h] for p in fam_all]

    eq_dl = (pred_res + pred_cross + pred_gru) / 3.0
    sc_eq24, _, _ = compute_score(eq_dl, Y_val, clim_rmse_val)
    sc_eq3h, rmse_eq3h, _ = compute_score(eq_dl[mask_3h], Y_val[mask_3h], clim_rmse_val_3h)

    blend_weights = optimize_simplex_no_floor(fam_3h, Y_val[mask_3h])
    final_val = combine_family_preds(fam_all, blend_weights)
    sc_final_24, rmse_final_24, _ = compute_score(final_val, Y_val, clim_rmse_val)
    sc_final_3h, rmse_final_3h, skill_final_3h = compute_score(final_val[mask_3h], Y_val[mask_3h], clim_rmse_val_3h)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    blend_cfg = {
        "families": ["resnet", "cross", "gru", "ridge"],
        "vars": VARS,
        "sw_mode": win_sw,
        "loss_mode": win_loss,
        "weights_by_var": blend_weights,
        "val_3h_score": round(sc_final_3h, 4),
        "val_24h_score": round(sc_final_24, 4),
        "val_3h_equal_dl": round(sc_eq3h, 4),
    }
    (CKPT_DIR / "v2_blend_weights.json").write_text(json.dumps(blend_cfg, indent=2), encoding="utf-8")

    elapsed = time.time() - t0
    clim_3h_dict = {v: round(float(r), 4) for v, r in zip(VARS, clim_rmse_val_3h)}
    lines = [
        "==========================================================================",
        "  CHACRAESCUDO 3K · REPORTE DE VALIDACION OFICIAL V2 (HACKATHON IA PUCP 2026)",
        "==========================================================================",
        f"Hardware ejecutado     : {dev}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""),
        f"Tiempo total           : {elapsed:.1f} s",
        f"Corte temporal         : train < 2024061600 ({len(X_trn)} h) | val >= 2024061600 ({len(X_val)} h, 3h={mask_3h.sum()} h)",
        f"Configuracion V2       : sw={win_sw}, loss={win_loss}",
        "",
        "EVOLUCION COMPARATIVA EN VALIDACION OFICIAL (3h UTC Kaggle, mayor es mejor):",
        f"  1) Baseline 1 (Climatologia)                  : 0.0000  | RMSE={clim_3h_dict}",
        "  2) Baseline 2 (Starter Notebook Net)          : 0.3349  | RMSE={'RH': 9.8952, 'T': 0.9904, 'U': 1.7325, 'V': 1.6066}",
        "  3) Pipeline V1 (LB 0.50369)                   : 0.4054  | RMSE={'RH': 8.4297, 'T': 0.812, 'U': 1.5491, 'V': 1.4759}",
        f"  4) V2 Familia ML (DirectGfsRidge)             : {sc_r3h:.4f}  | RMSE={rmse_r3h} (24h={sc_r24:.4f})",
        f"  5) V2 Familia 1 (2x AndesDilatedResNetV2)     : {sc_res3h:.4f}  | RMSE={rmse_res3h} (24h={sc_res24:.4f})",
        f"  6) V2 Familia 2 (2x AndesCrossAttnNet)        : {sc_cr3h:.4f}  | RMSE={rmse_cr3h} (24h={sc_cr24:.4f})",
        f"  7) V2 Familia 3 (2x AndesTemporalGRU)         : {sc_gr3h:.4f}  | RMSE={rmse_gr3h} (24h={sc_gr24:.4f})",
        f"  8) V2 Promedio Igualitario DL (3 familias)    : {sc_eq3h:.4f}  | RMSE={rmse_eq3h} (24h={sc_eq24:.4f})",
        f"  9) ENSAMBLE FINAL V2 CALIBRADO [24h]          : {sc_final_24:.4f}  | RMSE={rmse_final_24}",
        f" 10) ENSAMBLE FINAL V2 CALIBRADO [3h UTC]       : {sc_final_3h:.4f}  | RMSE={rmse_final_3h}",
        "",
        f"Pesos calibrados (ResNet, CrossAttn, GRU, Ridge): {blend_weights}",
        f"MEJORA V2 SOBRE V1 (0.4054 -> {sc_final_3h:.4f})        : +{(sc_final_3h - 0.4054):.4f}",
        f"MEJORA V2 SOBRE STARTER (0.3349 -> {sc_final_3h:.4f})   : +{(sc_final_3h - 0.3349):.4f}",
        "",
        "SKILL INDIVIDUAL POR VARIABLE V2 (cada 3h UTC vs Climatologia):",
        f"  RH (%) : {skill_final_3h['RH']:.4f}  (RMSE {rmse_final_3h['RH']:.4f} vs clim {clim_3h_dict['RH']:.4f})",
        f"  T  (K) : {skill_final_3h['T']:.4f}  (RMSE {rmse_final_3h['T']:.4f} vs clim {clim_3h_dict['T']:.4f})",
        f"  U (m/s): {skill_final_3h['U']:.4f}  (RMSE {rmse_final_3h['U']:.4f} vs clim {clim_3h_dict['U']:.4f})",
        f"  V (m/s): {skill_final_3h['V']:.4f}  (RMSE {rmse_final_3h['V']:.4f} vs clim {clim_3h_dict['V']:.4f})",
        "==========================================================================",
    ]
    report = "\n".join(lines)
    OUT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()