"""
Batch runner equivalente 1:1 a las 36 llamadas de train/diego_train.py en tarea_3080.ps1,
optimizado sin reducir parametros ni epocas:
  - Carga data/ y precomputa topo_bank + Winstral Sx una sola vez.
  - Habilita cudnn.benchmark + TF32 TensorCores en RTX 3080.
  - Reutiliza salidas ya existentes en train/preds/ y train/oof/.
"""
import csv
import gc
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

torch.backends.cudnn.benchmark = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.abspath(os.path.join(HERE, ".."))
if TRAIN_DIR not in sys.path:
    sys.path.insert(0, TRAIN_DIR)

import diego_lib as D  # noqa: E402

BLOCKS = ["2024-04-02", "2024-04-30", "2024-05-28", "2024-06-16"]
VARS = ["RH", "T", "U", "V"]


def main():
    OUT_DIR = r"C:\Temp\chacra_3080"
    os.makedirs(os.path.join(OUT_DIR, "preds"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "oof"), exist_ok=True)

    d = D.load_official_data(D.DATA_DIR)
    Xtr, Ytr, ttr = d["Xtr_s2n"], d["Ytr"], np.asarray(d["ttr"]).astype(str)
    Xte, tte = d["Xte_s2n"], np.asarray(d["tte"]).astype(str)
    glat, glon, wlat, wlon, dem = d["glat_s2n"], d["glon"], d["wlat"], d["wlon"], d["dem"]

    # Precomputar topografia y grilla una sola vez
    topo_bank, sx_8, dz_dx, dz_dy, d_elev_gfs = D.build_topo_bank_compact(wlat, wlon, dem)
    grid_t = torch.tensor(D.make_grid_sample_coords(glat, glon, wlat, wlon), dtype=torch.float32, device=D.DEV)
    topo_t = torch.tensor(topo_bank[None], dtype=torch.float32, device=D.DEV)

    # Precomputar fisicas GFS completas una sola vez
    Xp_tr_all = D.add_gfs_phys_channels(Xtr)
    Xp_te_all = D.add_gfs_phys_channels(Xte)
    W_te_full, M_te_full = D.build_windows_and_masks(Xp_te_all, tte)
    syn_te_full = D.compute_synoptic_17x13(Xte)

    ts = pd.to_datetime(ttr, format="%Y%m%d%H")
    h_all = D.hour_of(ttr)

    # Cache por split ('full', 'b2', 'b3')
    split_cache = {}

    def get_split(mode, block):
        key = "full" if mode == "full" else f"b{block}"
        if key in split_cache:
            return split_cache[key]

        if mode == "full":
            trm = np.ones(len(ttr), dtype=bool)
            X_ev, t_ev = Xte, tte
            W_ev, M_ev, syn_ev = W_te_full, M_te_full, syn_te_full
        else:
            s0 = pd.Timestamp(BLOCKS[block])
            va = (ts >= s0) & (ts < s0 + pd.Timedelta(days=14))
            trm = ~((ts >= s0 - pd.Timedelta(days=2)) & (ts < s0 + pd.Timedelta(days=16)))
            X_ev, t_ev = Xtr[va], ttr[va]
            W_ev, M_ev = D.build_windows_and_masks(D.add_gfs_phys_channels(X_ev), t_ev)
            syn_ev = D.compute_synoptic_17x13(X_ev)

        X_trn, Y_trn, t_trn = Xtr[trm], Ytr[trm], ttr[trm]
        h_trn = D.hour_of(t_trn)
        clim_trn = D.climatology(Y_trn, t_trn)
        clim_rmse_trn = np.sqrt(
            ((clim_trn[h_trn].astype(np.float64) - Y_trn.astype(np.float64)) ** 2).mean(axis=(0, 1, 2))
        ).astype(np.float32)
        sw = D.make_sample_weights_v2(X_trn, X_ev, mode="gentle_cs")
        W_trn, M_trn = D.build_windows_and_masks(D.add_gfs_phys_channels(X_trn), t_trn)
        syn_trn = D.compute_synoptic_17x13(X_trn)
        Xw_trn, w0_trn, mu_w, sd_w = D.prepare_wrf_compact_v2(
            W_trn, M_trn, syn_trn, glat, glon, wlat, wlon, sx_8, dz_dx, dz_dy
        )
        Xw_ev, w0_ev, _, _ = D.prepare_wrf_compact_v2(
            W_ev, M_ev, syn_ev, glat, glon, wlat, wlon, sx_8, dz_dx, dz_dy, mu_w, sd_w
        )
        yb_trn = D.build_gfs_base_v2(w0_trn, d_elev_gfs)
        yb_ev = D.build_gfs_base_v2(w0_ev, d_elev_gfs)
        tf_trn = D.build_time_features_compact(t_trn, M_trn)
        tf_ev = D.build_time_features_compact(t_ev, M_ev)

        split_cache[key] = (
            trm, X_trn, Y_trn, t_trn, t_ev, clim_rmse_trn, sw,
            W_trn, M_trn, syn_trn, Xw_trn, yb_trn, tf_trn,
            W_ev, M_ev, syn_ev, Xw_ev, yb_ev, tf_ev,
        )
        return split_cache[key]

    jobs = []
    # 1) GRU base, semillas nuevas
    for s in (202, 303, 404, 505, 606, 707, 808):
        jobs.append(("gru", s, "full", 3, 30, ""))
        for b in (2, 3):
            jobs.append(("gru", s, "val", b, 30, ""))
    # 2) GRU con 45 epocas
    for s in (42, 101, 202):
        for b in (2, 3):
            jobs.append(("gru", s, "val", b, 45, "_e45"))
    for s in (42, 101, 202, 303, 404, 505, 606, 707, 808):
        jobs.append(("gru", s, "full", 3, 45, "_e45"))

    total = len(jobs)
    for idx, (fam, seed, mode, block, epochs, tag) in enumerate(jobs, start=1):
        name = f"diego_{fam}{tag}_s{seed}"
        out_file = (
            os.path.join(OUT_DIR, "preds", f"{name}.npy")
            if mode == "full"
            else os.path.join(OUT_DIR, "oof", f"{name}_b{block}.npy")
        )
        if os.path.exists(out_file):
            print(f"[{idx}/{total}] [Cache] {os.path.basename(out_file)} ya existe", flush=True)
            continue

        t0 = time.time()
        print(f"[{idx}/{total}] {name} mode={mode} block={block} ep={epochs}", flush=True)
        (
            trm, X_trn, Y_trn, t_trn, t_ev, clim_rmse_trn, sw,
            W_trn, M_trn, syn_trn, Xw_trn, yb_trn, tf_trn,
            W_ev, M_ev, syn_ev, Xw_ev, yb_ev, tf_ev,
        ) = get_split(mode, block)

        torch.manual_seed(seed)
        np.random.seed(seed)
        m, st_m = D.train_v2_model(
            fam, W_trn, M_trn, syn_trn, Xw_trn, yb_trn, tf_trn, Y_trn, sw, clim_rmse_trn,
            grid_t, topo_t, loss_mode="ema_rmse", seed=seed, epochs=epochs, width=72, batch_size=64,
        )
        pred = D.predict_v2_model(m, st_m, W_ev, M_ev, syn_ev, Xw_ev, yb_ev, tf_ev, grid_t, topo_t)
        pred = np.asarray(pred, dtype=np.float32)
        pred[..., 0] = np.clip(pred[..., 0], 0, 100)

        if mode == "full":
            np.save(out_file, pred)
            print(f"== {name} full: test {pred.shape} | {time.time() - t0:.0f}s", flush=True)
        else:
            np.save(out_file, pred)
            clim = np.stack([Ytr[trm][h_all[trm] == k].mean(0) for k in range(24)])
            Yv = Ytr[np.isin(ttr, t_ev)]
            hv = D.hour_of(t_ev)
            r = np.sqrt(((pred - Yv) ** 2).mean((0, 1, 2)))
            c = np.sqrt(((clim[hv] - Yv) ** 2).mean((0, 1, 2)))
            sc = 1 - (r / c).mean()
            m3 = hv % 3 == 0
            r3 = np.sqrt(((pred[m3] - Yv[m3]) ** 2).mean((0, 1, 2)))
            c3 = np.sqrt(((clim[hv[m3]] - Yv[m3]) ** 2).mean((0, 1, 2)))
            print(
                f"== {name} bloque {block}: {sc:.4f} (3h: {1 - (r3 / c3).mean():.4f}) | "
                + " ".join(f"{v}={1 - x:.3f}" for v, x in zip(VARS, r / c))
                + f" | {time.time() - t0:.0f}s",
                flush=True,
            )
            args_dict = vars(SimpleNamespace(fam=fam, seed=seed, width=72, mode=mode, block=block, epochs=epochs, bs=64, hl=0, tag=tag))
            with open(os.path.join(OUT_DIR, "runs_v2.csv"), "a", newline="") as fh:
                csv.writer(fh).writerow(
                    [f"diego_{fam}{tag}", seed, "", "", "", "", round(sc, 4) if block == 2 else "", round(sc, 4) if block == 3 else ""]
                    + [round(1 - x, 4) for x in r / c]
                    + [str(args_dict)]
                )

        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()