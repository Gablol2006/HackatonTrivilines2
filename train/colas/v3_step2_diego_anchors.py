"""
Step 2: Completar OOFs b2+b3 faltantes de Diego (ridge, resnet, cross) y entrenar
anclas de 45 epocas (diego_resnet_e45 y diego_cross_e45) recomendadas en ESTADO.md.
Precomputa features una sola vez por split (b2, b3, full) para maxima velocidad.
"""
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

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


def prepare_split(d_off, tr_mask, X_ev, t_ev):
    Xtr, Ytr, ttr = d_off["Xtr_s2n"], d_off["Ytr"], np.asarray(d_off["ttr"]).astype(str)
    glat, glon, wlat, wlon, dem = d_off["glat_s2n"], d_off["glon"], d_off["wlat"], d_off["wlon"], d_off["dem"]
    X_trn, Y_trn, t_trn = Xtr[tr_mask], Ytr[tr_mask], ttr[tr_mask]

    h_trn = D.hour_of(t_trn)
    clim_trn = D.climatology(Y_trn, t_trn)
    clim_rmse_trn = np.sqrt(((clim_trn[h_trn].astype(np.float64) - Y_trn.astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)
    sw = D.make_sample_weights_v2(X_trn, X_ev, mode="gentle_cs")

    W_trn, M_trn = D.build_windows_and_masks(D.add_gfs_phys_channels(X_trn), t_trn)
    W_ev, M_ev = D.build_windows_and_masks(D.add_gfs_phys_channels(X_ev), t_ev)
    syn_trn, syn_ev = D.compute_synoptic_17x13(X_trn), D.compute_synoptic_17x13(X_ev)
    topo_bank, sx_8, dz_dx, dz_dy, d_elev_gfs = D.build_topo_bank_compact(wlat, wlon, dem)
    Xw_trn, w0_trn, mu_w, sd_w = D.prepare_wrf_compact_v2(W_trn, M_trn, syn_trn, glat, glon, wlat, wlon, sx_8, dz_dx, dz_dy)
    Xw_ev, w0_ev, _, _ = D.prepare_wrf_compact_v2(W_ev, M_ev, syn_ev, glat, glon, wlat, wlon, sx_8, dz_dx, dz_dy, mu_w, sd_w)
    yb_trn, yb_ev = D.build_gfs_base_v2(w0_trn, d_elev_gfs), D.build_gfs_base_v2(w0_ev, d_elev_gfs)
    tf_trn, tf_ev = D.build_time_features_compact(t_trn, M_trn), D.build_time_features_compact(t_ev, M_ev)
    grid_t = torch.tensor(D.make_grid_sample_coords(glat, glon, wlat, wlon), dtype=torch.float32, device=D.DEV)
    topo_t = torch.tensor(topo_bank[None], dtype=torch.float32, device=D.DEV)

    return dict(
        W_trn=W_trn, M_trn=M_trn, syn_trn=syn_trn, Xw_trn=Xw_trn, yb_trn=yb_trn, tf_trn=tf_trn,
        Y_trn=Y_trn, t_trn=t_trn, sw=sw, clim_rmse_trn=clim_rmse_trn,
        W_ev=W_ev, M_ev=M_ev, syn_ev=syn_ev, Xw_ev=Xw_ev, yb_ev=yb_ev, tf_ev=tf_ev, t_ev=t_ev,
        grid_t=grid_t, topo_t=topo_t,
    )


def run_job(pack, fam, epochs, seed, out_path, b_dict=None):
    if os.path.exists(out_path):
        print(f"  [skip existe] {os.path.basename(out_path)}", flush=True)
        return
    t0 = time.time()
    if fam == "ridge":
        pred = D.DirectGfsRidge(n_pca=16).fit(
            pack["W_trn"], pack["M_trn"], pack["Xw_trn"], pack["t_trn"], pack["Y_trn"], pack["yb_trn"], pack["sw"]
        ).predict(pack["W_ev"], pack["M_ev"], pack["Xw_ev"], pack["t_ev"], pack["yb_ev"])
    else:
        D.set_seed(seed)
        m, st_m = D.train_v2_model(
            fam, pack["W_trn"], pack["M_trn"], pack["syn_trn"], pack["Xw_trn"], pack["yb_trn"],
            pack["tf_trn"], pack["Y_trn"], pack["sw"], pack["clim_rmse_trn"],
            pack["grid_t"], pack["topo_t"], loss_mode="ema_rmse", seed=seed, epochs=epochs, width=72, batch_size=64,
        )
        pred = D.predict_v2_model(m, st_m, pack["W_ev"], pack["M_ev"], pack["syn_ev"], pack["Xw_ev"], pack["yb_ev"], pack["tf_ev"], pack["grid_t"], pack["topo_t"])
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pred = np.asarray(pred, dtype=np.float32)
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    np.save(out_path, pred)
    if b_dict is not None:
        sc, pv = C.eval_3h(pred, b_dict)
        print(f"  >> {os.path.basename(out_path):30s}: {sc:.4f} | " + " ".join(f"{v}={x:.3f}" for v, x in zip(C.VARS, pv)) + f" ({time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"  >> {os.path.basename(out_path):30s}: test {pred.shape} ({time.time()-t0:.1f}s)", flush=True)


def main():
    t0 = time.time()
    d_off = D.load_official_data(C.DATA)
    B = C.build_eval_blocks(d_off["Ytr"], d_off["ttr"])
    ttr = np.asarray(d_off["ttr"]).astype(str)
    tte = np.asarray(d_off["tte"]).astype(str)

    val_jobs = [
        ("ridge", 0, 0, "diego_ridge_s0"),
        ("resnet", 30, 42, "diego_resnet_s42"),
        ("resnet", 30, 101, "diego_resnet_s101"),
        ("resnet", 45, 42, "diego_resnet_e45_s42"),
        ("resnet", 45, 101, "diego_resnet_e45_s101"),
        ("resnet", 45, 202, "diego_resnet_e45_s202"),
        ("cross", 30, 42, "diego_cross_s42"),
        ("cross", 30, 101, "diego_cross_s101"),
        ("cross", 45, 42, "diego_cross_e45_s42"),
        ("cross", 45, 101, "diego_cross_e45_s101"),
    ]

    for k in (2, 3):
        print(f"\n=== [Step 2] OOF bloque b{k} ===", flush=True)
        # Check if all exist first
        if all(os.path.exists(os.path.join(C.OUT_OOF, f"{tag}_b{k}.npy")) for _, _, _, tag in val_jobs):
            print(f"  Todos los OOF b{k} ya existen, saltando.", flush=True)
            continue
        pack = prepare_split(d_off, B[k]["tr_mask"], d_off["Xtr_s2n"][B[k]["va_mask"]], ttr[B[k]["va_mask"]])
        for fam, ep, seed, tag in val_jobs:
            run_job(pack, fam, ep, seed, os.path.join(C.OUT_OOF, f"{tag}_b{k}.npy"), B[k])
        del pack
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    full_jobs = [
        ("resnet", 45, 42, "diego_resnet_e45_s42"),
        ("resnet", 45, 101, "diego_resnet_e45_s101"),
        ("resnet", 45, 202, "diego_resnet_e45_s202"),
        ("resnet", 45, 303, "diego_resnet_e45_s303"),
        ("cross", 45, 42, "diego_cross_e45_s42"),
        ("cross", 45, 101, "diego_cross_e45_s101"),
        ("cross", 45, 202, "diego_cross_e45_s202"),
    ]
    print("\n=== [Step 2] FULL test (anclas e45) ===", flush=True)
    if not all(os.path.exists(os.path.join(C.OUT_PREDS, f"{tag}.npy")) for _, _, _, tag in full_jobs):
        pack_f = prepare_split(d_off, np.ones(len(ttr), dtype=bool), d_off["Xte_s2n"], tte)
        for fam, ep, seed, tag in full_jobs:
            run_job(pack_f, fam, ep, seed, os.path.join(C.OUT_PREDS, f"{tag}.npy"))
        del pack_f
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nStep 2 terminado en {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()