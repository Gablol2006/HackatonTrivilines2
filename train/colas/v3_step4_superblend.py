"""
Step 4: Escalera estricta de validacion en 2 bloques (b2 y b3, cada 3h UTC) y armado
del Super-Blend final -> C:\Temp\chacra_3080\v3\submission_v3_superblend.csv.

Incluye Ridge multi-dia limpio con regularizacion diferencial (r_mday_clean) y seleccion
estricta donde cada mejora solo entra si supera en AMBOS bloques (b2 y b3).
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, TRAIN_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import diego_lib as D  # noqa: E402
import v3_common as C  # noqa: E402

WD = np.array([
    [0.20, 0.50, 0.30, 0.00],
    [0.35, 0.40, 0.25, 0.00],
    [0.40, 0.35, 0.15, 0.10],
    [0.35, 0.35, 0.20, 0.10],
], dtype=np.float32)


def load_mean(paths):
    arrs = []
    for fp in paths:
        assert os.path.exists(fp), f"Falta archivo: {fp}"
        a = np.load(fp).astype(np.float32)
        assert np.isfinite(a).all(), f"NaN/Inf en {fp}"
        arrs.append(a)
    return np.mean(arrs, axis=0).astype(np.float32)


def diego_mix(f_res, f_cro, f_gru, f_rdg):
    fams = [f_res, f_cro, f_gru, f_rdg]
    return np.stack([sum(WD[v, j] * fams[j][..., v] for j in range(4)) for v in range(4)], axis=-1).astype(np.float32)


def ensure_r_mday_clean(B, Ytr, ttr, tte):
    out_paths = [
        os.path.join(C.OUT_OOF, "r_mday_clean_s0_b2.npy"),
        os.path.join(C.OUT_OOF, "r_mday_clean_s0_b3.npy"),
        os.path.join(C.OUT_PREDS, "r_mday_clean_s0.npy"),
    ]
    if all(os.path.exists(p) for p in out_paths):
        return

    print("=== Calculando Ridge multi-dia con regularizacion diferencial (r_mday_clean) ===", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d_off = D.load_official_data(C.DATA)
    X_s2n_all = np.concatenate([d_off["Xtr_s2n"], d_off["Xte_s2n"]], axis=0)
    tall = np.concatenate([ttr, tte], axis=0)
    ts_all = pd.to_datetime(tall, format="%Y%m%d%H")
    hall = np.array([int(k[-2:]) for k in tall], dtype=np.int64)
    X_phys_all = D.add_gfs_phys_channels(X_s2n_all)
    mday_gfs, _ = C.compute_multiday_gfs_features(X_phys_all, tall)

    pos_t = {k: i for i, k in enumerate(ts_all)}
    lags_r = [-3, -2, -1, 0, 1, 2, 3]
    W_phys = np.empty((len(tall), len(lags_r), 17, 13, 6), dtype=np.float32)
    for i, k in enumerate(ts_all):
        for j, lag in enumerate(lags_r):
            idx_l = pos_t.get(k + pd.Timedelta(hours=lag), i)
            W_phys[i, j] = X_phys_all[idx_l][:, :, [0, 1, 2, 3, 5, 6]]

    Fx_short = W_phys.reshape(len(tall), -1)
    Fx_mday = mday_gfs.reshape(len(tall), -1)
    ntr = len(Ytr)

    def _fit_diff(tr_idx, ev_idx, center):
        torch.manual_seed(0)
        w = 0.5 ** (np.abs((ts_all[tr_idx] - center).total_seconds().values) / 86400.0 / 45.0)
        wt = torch.tensor(w / w.mean(), dtype=torch.float32, device=dev)
        tri = torch.tensor(tr_idx, dtype=torch.long, device=dev)
        ht = torch.tensor(hall, dtype=torch.long, device=dev)
        Yg = torch.tensor(Ytr[tr_idx], dtype=torch.float32, device=dev)
        clim = torch.stack([(Yg[ht[tri] == k] * wt[ht[tri] == k][:, None, None, None]).sum(0) / wt[ht[tri] == k].sum() for k in range(24)])

        Fs = torch.tensor(Fx_short, dtype=torch.float32, device=dev)
        Fs = (Fs - Fs[tri].mean(0)) / (Fs[tri].std(0) + 1e-6)
        _, _, Vs = torch.pca_lowrank(Fs[tri], q=128, center=False)
        Zs = Fs @ Vs
        Zs = Zs / (Zs[tri].std(0) + 1e-6)

        Fm = torch.tensor(Fx_mday, dtype=torch.float32, device=dev)
        Fm = (Fm - Fm[tri].mean(0)) / (Fm[tri].std(0) + 1e-6)
        _, _, Vm = torch.pca_lowrank(Fm[tri], q=16, center=False)
        Zm = Fm @ Vm
        Zm = Zm / (Zm[tri].std(0) + 1e-6)

        hh = ht.float() * 2.0 * np.pi / 24.0
        harm = torch.cat([fn(k * hh)[:, None] for k in (1, 2, 3) for fn in (torch.sin, torch.cos)], dim=1)
        Z = torch.cat([Zs, Zm, harm, torch.ones(len(Zs), 1, device=dev)], dim=1)

        diag_pen = torch.tensor([300.0] * 128 + [1500.0] * 16 + [300.0] * 6 + [0.0], dtype=torch.float32, device=dev)
        A = (Yg - clim[ht[tri]]).reshape(len(tr_idx), -1)
        del Yg, Fs, Fm
        sw = wt.sqrt()[:, None]
        Zt = Z[tri] * sw
        Wt = torch.linalg.solve(Zt.T @ Zt + torch.diag(diag_pen), Zt.T @ (A * sw))
        ev = torch.tensor(ev_idx, dtype=torch.long, device=dev)
        out = ((Z[ev] @ Wt).reshape(-1, 70, 35, 4) + clim[ht[ev]]).cpu().numpy().astype(np.float32)
        del Z, Wt, clim
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out

    for k in (2, 3):
        p_oof = _fit_diff(np.where(B[k]["tr_mask"])[0], B[k]["idx"], B[k]["s0"] + pd.Timedelta(days=7))
        np.save(os.path.join(C.OUT_OOF, f"r_mday_clean_s0_b{k}.npy"), p_oof)
        sc, _ = C.eval_3h(p_oof, B[k])
        print(f"  r_mday_clean b{k} (3h): {sc:.4f}", flush=True)
    p_full = _fit_diff(np.arange(ntr), np.arange(ntr, len(tall)), C.TEST_START)
    np.save(os.path.join(C.OUT_PREDS, "r_mday_clean_s0.npy"), p_full)


def main():
    t0 = time.time()
    tr = np.load(os.path.join(C.DATA, "train.npz"))
    Ytr = tr["Y"].astype(np.float32)
    ttr = tr["times"].astype(str)
    tte = np.load(os.path.join(C.DATA, "test.npz"))["times"].astype(str)
    B = C.build_eval_blocks(Ytr, ttr)
    ensure_r_mday_clean(B, Ytr, ttr, tte)

    O = {k: {} for k in (2, 3)}
    for k in (2, 3):
        O[k]["res30"] = load_mean([os.path.join(C.OUT_OOF, f"diego_resnet_s{s}_b{k}.npy") for s in (42, 101)])
        O[k]["res45"] = load_mean([os.path.join(C.OUT_OOF, f"diego_resnet_e45_s{s}_b{k}.npy") for s in (42, 101, 202)])
        O[k]["res45_2s"] = load_mean([os.path.join(C.OUT_OOF, f"diego_resnet_e45_s{s}_b{k}.npy") for s in (42, 101)])
        O[k]["cro30"] = load_mean([os.path.join(C.OUT_OOF, f"diego_cross_s{s}_b{k}.npy") for s in (42, 101)])
        O[k]["cro45"] = load_mean([os.path.join(C.OUT_OOF, f"diego_cross_e45_s{s}_b{k}.npy") for s in (42, 101)])
        O[k]["gru30"] = load_mean([os.path.join(C.OOF, f"diego_gru_s{s}_b{k}.npy") for s in (202, 303, 404, 505, 606, 707, 808)])
        O[k]["drdg"] = load_mean([os.path.join(C.OUT_OOF, f"diego_ridge_s0_b{k}.npy")])

        O[k]["ours_e45"] = np.mean([
            load_mean([os.path.join(C.OOF, f"hl45_ema_f3_e45_s{s}_b{k}.npy") for s in (0, 1, 2)]),
            load_mean([os.path.join(C.OOF, f"hl45_ema_e45_s{s}_b{k}.npy") for s in (0, 1, 2, 3)]),
            load_mean([os.path.join(C.OOF, f"dec3dil_ema_e45_s{s}_b{k}.npy") for s in (0, 1)]),
            load_mean([os.path.join(C.OOF, f"unet64_e45_s{s}_b{k}.npy") for s in (0, 1)]),
        ], axis=0).astype(np.float32)

        O[k]["ours_e25"] = np.mean([
            load_mean([os.path.join(C.OUT_OOF, f"hl45_ema_f3_s{s}_b{k}.npy") for s in (0, 1, 2, 3)]),
            load_mean([os.path.join(C.OUT_OOF, f"hl45_ema_s{s}_b{k}.npy") for s in (0, 1, 2, 3)]),
            load_mean([os.path.join(C.OUT_OOF, f"dec3dil_ema_s{s}_b{k}.npy") for s in (0, 1, 2)]),
            load_mean([os.path.join(C.OUT_OOF, f"unet64_s{s}_b{k}.npy") for s in (0, 1, 2)]),
        ], axis=0).astype(np.float32)
        O[k]["ours_mix"] = (0.5 * O[k]["ours_e25"] + 0.5 * O[k]["ours_e45"]).astype(np.float32)

        O[k]["rfut"] = load_mean([os.path.join(C.OUT_OOF, f"r_fut_s0_b{k}.npy")])
        O[k]["rmclean"] = load_mean([os.path.join(C.OUT_OOF, f"r_mday_clean_s0_b{k}.npy")])
        O[k]["unet_v3"] = load_mean([os.path.join(C.OUT_OOF, f"thermo_unet_v3_s{s}_b{k}.npy") for s in (42, 101, 202)])
        O[k]["wind1"] = load_mean([os.path.join(r"C:\Temp\chacra_3080", f"wind_s42_b{k}.npy")])
        O[k]["wind2"] = load_mean([
            os.path.join(r"C:\Temp\chacra_3080", f"wind_s42_b{k}.npy"),
            os.path.join(C.OUT_OOF, f"wind_s101_b{k}.npy"),
        ])

    def score_pair(fn):
        s2, pv2 = C.eval_3h(fn(2), B[2])
        s3, pv3 = C.eval_3h(fn(3), B[3])
        return s2, s3, 0.5 * (s2 + s3), 0.5 * (pv2 + pv3), pv2, pv3

    def show_step(label, res, ref=None):
        s2, s3, sm, pvm, _, _ = res
        d_str = "" if ref is None else f" | delta=(b2 {s2-ref[0]:+.4f}, b3 {s3-ref[1]:+.4f}, mean {sm-ref[2]:+.4f})"
        print(f"  {label:44s}: b2={s2:.4f} b3={s3:.4f} media={sm:.4f} | " + " ".join(f"{v}={x:.3f}" for v, x in zip(C.VARS, pvm)) + d_str, flush=True)

    print("\n=== [Step 4A] Escalera de Validacion Estricta (b2 + b3, cada 3h UTC) ===", flush=True)
    r0 = score_pair(lambda k: np.concatenate([
        (0.65 * diego_mix(O[k]["res30"], O[k]["cro30"], O[k]["gru30"], O[k]["drdg"]) + 0.20 * O[k]["ours_e45"] + 0.15 * O[k]["rfut"])[..., :2],
        0.96 * (0.65 * diego_mix(O[k]["res30"], O[k]["cro30"], O[k]["gru30"], O[k]["drdg"]) + 0.20 * O[k]["ours_e45"] + 0.15 * O[k]["rfut"])[..., 2:] + 0.04 * O[k]["wind1"],
    ], axis=-1))
    show_step("0) Baseline 0.52185 (proxy OOF)", r0)

    O_ours_key = "ours_e45"
    cur_res = r0
    for otag, okey in [("e25 (25 ep)", "ours_e25"), ("50/50 e25+e45", "ours_mix")]:
        def _b_o(k, ok=okey):
            D0 = diego_mix(O[k]["res30"], O[k]["cro30"], O[k]["gru30"], O[k]["drdg"])
            P = 0.65 * D0 + 0.20 * O[k][ok] + 0.15 * O[k]["rfut"]
            P[..., 2:] = 0.96 * P[..., 2:] + 0.04 * O[k]["wind1"]
            return P
        rr = score_pair(_b_o)
        show_step(f"   try Nuestras {otag}", rr, r0)
        if rr[0] > cur_res[0] and rr[1] > cur_res[1] and rr[2] > cur_res[2]:
            O_ours_key, cur_res = okey, rr
    print(f"  [OK Step 1] Nuestras={O_ours_key}", flush=True)

    cand_diego = [
        ("res=50/50, cro=50/50", lambda d: (0.5 * d["res30"] + 0.5 * d["res45_2s"], 0.5 * d["cro30"] + 0.5 * d["cro45"])),
        ("res=e45, cro=50/50", lambda d: (d["res45"], 0.5 * d["cro30"] + 0.5 * d["cro45"])),
        ("res=e45, cro=e45", lambda d: (d["res45"], d["cro45"])),
    ]
    best_d_tag, best_d_fn, best_d_res = "30ep", (lambda d: (d["res30"], d["cro30"])), cur_res
    for dtag, dfn in cand_diego:
        def _b_d(k, fn=dfn):
            fr, fc = fn(O[k])
            D1 = diego_mix(fr, fc, O[k]["gru30"], O[k]["drdg"])
            P = 0.65 * D1 + 0.20 * O[k][O_ours_key] + 0.15 * O[k]["rfut"]
            P[..., 2:] = 0.96 * P[..., 2:] + 0.04 * O[k]["wind1"]
            return P
        rr = score_pair(_b_d)
        show_step(f"   try Diego {dtag}", rr, cur_res)
        if rr[0] > cur_res[0] and rr[1] > cur_res[1] and rr[2] > best_d_res[2]:
            best_d_tag, best_d_fn, best_d_res = dtag, dfn, rr
    cur_res = best_d_res
    print(f"  [OK Step 2] Diego={best_d_tag}", flush=True)

    cand_ridge = [
        ("50/50 r_fut + r_mday_clean", lambda d: 0.5 * d["rfut"] + 0.5 * d["rmclean"]),
        ("100% r_mday_clean", lambda d: d["rmclean"]),
    ]
    best_r_tag, best_r_fn, best_r_res = "r_fut", (lambda d: d["rfut"]), cur_res
    for rtag, rfn in cand_ridge:
        def _b_r(k, fn=rfn):
            fr, fc = best_d_fn(O[k])
            D1 = diego_mix(fr, fc, O[k]["gru30"], O[k]["drdg"])
            P = 0.65 * D1 + 0.20 * O[k][O_ours_key] + 0.15 * fn(O[k])
            P[..., 2:] = 0.96 * P[..., 2:] + 0.04 * O[k]["wind1"]
            return P
        rr = score_pair(_b_r)
        show_step(f"   try Ridge {rtag}", rr, cur_res)
        if rr[0] > cur_res[0] and rr[1] > cur_res[1] and rr[2] > best_r_res[2]:
            best_r_tag, best_r_fn, best_r_res = rtag, rfn, rr
    cur_res = best_r_res
    print(f"  [OK Step 3] Ridge={best_r_tag}", flush=True)

    show_step("Standalone AndesMultiDayThermoUNetV3", score_pair(lambda k: O[k]["unet_v3"]))

    def base_before_v3(k):
        fr, fc = best_d_fn(O[k])
        D1 = diego_mix(fr, fc, O[k]["gru30"], O[k]["drdg"])
        return D1, O[k][O_ours_key], best_r_fn(O[k])

    # Step 4: Uniform y 2-grupos (termo RH/T vs viento U/V) bajo regla estricta ambos bloques
    cands_v3 = [(w, w) for w in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)] + [
        (0.15, 0.10), (0.20, 0.10), (0.20, 0.15), (0.25, 0.15), (0.15, 0.05)
    ]
    best_v3_pair, best_v3_res = (0.0, 0.0), cur_res
    for wt, ww in cands_v3:
        wvec = np.array([wt, wt, ww, ww], dtype=np.float32).reshape(1, 1, 1, 4)
        def _b_v3(k, wv=wvec):
            D1, Ou, Rd = base_before_v3(k)
            P = (0.65 - 0.75 * wv) * D1 + (0.20 - 0.25 * wv) * Ou + wv * O[k]["unet_v3"] + 0.15 * Rd
            P[..., 2:] = 0.96 * P[..., 2:] + 0.04 * O[k]["wind1"]
            return P
        rr = score_pair(_b_v3)
        show_step(f"   try ThermoV3 w=({wt:.2f},{ww:.2f})", rr, cur_res)
        if rr[0] > cur_res[0] and rr[1] > cur_res[1] and rr[2] > best_v3_res[2]:
            best_v3_pair, best_v3_res = (wt, ww), rr
    per_var_w = np.array([best_v3_pair[0], best_v3_pair[0], best_v3_pair[1], best_v3_pair[1]], dtype=np.float32)
    cur_res = best_v3_res
    print(f"  [OK Step 4] ThermoUNetV3 w=(termo={best_v3_pair[0]:.2f}, viento={best_v3_pair[1]:.2f})", flush=True)

    def mix_with_v3(D1, Ou, Rd, V3, Wnd, alpha_wnd):
        w = per_var_w.reshape(1, 1, 1, 4)
        P = (0.65 - 0.75 * w) * D1 + (0.20 - 0.25 * w) * Ou + w * V3 + 0.15 * Rd
        if alpha_wnd > 0.0:
            P[..., 2:] = (1.0 - alpha_wnd) * P[..., 2:] + alpha_wnd * Wnd
        return P.astype(np.float32)

    # Step 5: Evaluar WindNet (wind1 vs wind2, comparando contra alpha=0.00 sin WindNet)
    r_nowind = score_pair(lambda k: mix_with_v3(*base_before_v3(k), O[k]["unet_v3"], O[k]["wind2"], 0.0))
    show_step("5) Base sin WindNet (alpha=0.00)", r_nowind, cur_res)
    best_w_key, best_aw, best_w_res = "wind2", 0.0, r_nowind
    for wkey in ("wind1", "wind2"):
        for aw in (0.02, 0.04, 0.06, 0.08):
            rr = score_pair(lambda k, wk=wkey, a=aw: mix_with_v3(*base_before_v3(k), O[k]["unet_v3"], O[k][wk], a))
            show_step(f"   try {wkey} alpha={aw:.2f}", rr, r_nowind)
            if rr[0] >= r_nowind[0] - 1e-4 and rr[1] >= r_nowind[1] - 1e-4 and (rr[0] + rr[1]) > (r_nowind[0] + r_nowind[1]) and rr[2] > best_w_res[2]:
                best_w_key, best_aw, best_w_res = wkey, aw, rr
    print(f"\n[GANADOR FINAL] Wind={best_w_key} (alpha={best_aw:.2f}) | b2={best_w_res[0]:.4f} | b3={best_w_res[1]:.4f} | media={best_w_res[2]:.4f} | delta total vs 0.52185=(b2 {best_w_res[0]-r0[0]:+.4f}, b3 {best_w_res[1]-r0[1]:+.4f}, mean {best_w_res[2]-r0[2]:+.4f})", flush=True)

    # ---------- Prediccion TEST final ----------
    F_res30 = load_mean([os.path.join(C.CKPT, f"pred_te_resnet_{s}.npy") for s in (42, 101, 202)])
    F_res45 = load_mean([os.path.join(C.OUT_PREDS, f"diego_resnet_e45_s{s}.npy") for s in (42, 101, 202, 303)])
    F_cro30 = load_mean([os.path.join(C.CKPT, f"pred_te_cross_{s}.npy") for s in (42, 101, 202)])
    F_cro45 = load_mean([os.path.join(C.OUT_PREDS, f"diego_cross_e45_s{s}.npy") for s in (42, 101, 202)])
    F_gru30 = load_mean(
        [os.path.join(C.CKPT, f"pred_te_gru_{s}.npy") for s in (42, 101)]
        + [os.path.join(C.PREDS, f"diego_gru_s{s}.npy") for s in (202, 303, 404, 505, 606, 707, 808)]
    )
    F_drdg = load_mean([os.path.join(C.CKPT, "pred_te_ridge_0.npy")])

    F_res = 0.5 * F_res30 + 0.5 * F_res45 if "res=50/50" in best_d_tag else (F_res45 if "res=e45" in best_d_tag else F_res30)
    F_cro = 0.5 * F_cro30 + 0.5 * F_cro45 if "cro=50/50" in best_d_tag else (F_cro45 if "cro=e45" in best_d_tag else F_cro30)
    D_test = diego_mix(F_res, F_cro, F_gru30, F_drdg)

    Ours_e25_test = np.mean([
        load_mean([os.path.join(C.OUT_PREDS, f"hl45_ema_f3_s{s}.npy") for s in (0, 1, 2, 3)]),
        load_mean([os.path.join(C.OUT_PREDS, f"hl45_ema_s{s}.npy") for s in (0, 1, 2, 3)]),
        load_mean([os.path.join(C.OUT_PREDS, f"dec3dil_ema_s{s}.npy") for s in (0, 1, 2)]),
        load_mean([os.path.join(C.OUT_PREDS, f"unet64_s{s}.npy") for s in (0, 1, 2)]),
    ], axis=0).astype(np.float32)
    Ours_e45_test = np.mean([
        load_mean([os.path.join(C.PREDS, f"hl45_ema_f3_e45_s{s}.npy") for s in (0, 1, 2, 3)]),
        load_mean([os.path.join(C.PREDS, f"hl45_ema_e45_s{s}.npy") for s in (0, 1)]),
        load_mean([os.path.join(C.PREDS, f"dec3dil_ema_e45_s{s}.npy") for s in (0, 1)]),
        load_mean([os.path.join(C.PREDS, f"unet64_e45_s{s}.npy") for s in (0, 1)]),
    ], axis=0).astype(np.float32)
    Ours_test = Ours_e25_test if O_ours_key == "ours_e25" else ((0.5 * Ours_e25_test + 0.5 * Ours_e45_test).astype(np.float32) if O_ours_key == "ours_mix" else Ours_e45_test)

    F_rfut = load_mean([os.path.join(C.OUT_PREDS, "r_fut_s0.npy")])
    F_rmclean = load_mean([os.path.join(C.OUT_PREDS, "r_mday_clean_s0.npy")])
    Rd_test = 0.5 * F_rfut + 0.5 * F_rmclean if "50/50" in best_r_tag else (F_rmclean if "clean" in best_r_tag else F_rfut)

    V3_test = load_mean([os.path.join(C.OUT_PREDS, f"thermo_unet_v3_s{s}.npy") for s in (42, 101, 202, 303)])
    Wnd_test = load_mean([os.path.join(r"C:\Temp\chacra_3080", "wind_s42_full.npy")]) if best_w_key == "wind1" else load_mean([
        os.path.join(r"C:\Temp\chacra_3080", "wind_s42_full.npy"),
        os.path.join(C.OUT_PREDS, "wind_s101.npy"),
    ])

    P_test = mix_with_v3(D_test, Ours_test, Rd_test, V3_test, Wnd_test, best_aw)
    P_test[..., 0] = np.clip(P_test[..., 0], 0.0, 100.0)
    assert np.isfinite(P_test).all(), "NaN/Inf en P_test!"

    sample = pd.read_csv(os.path.join(C.DATA, "sample_submission.csv"))
    pos = {k: i for i, k in enumerate(tte)}
    parts = sample["id"].str.split("_", expand=True)
    ti, ri, ci = parts[0].map(pos).values.astype(int), parts[1].astype(int).values, parts[2].astype(int).values

    sub = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(C.VARS):
        sub[v] = P_test[ti, ri, ci, k].round(3)

    assert len(sub) == len(sample) == 646800, f"Filas inesperadas: {len(sub)}"
    assert (sub["id"].values == sample["id"].values).all(), "IDs desalineados!"
    assert not sub.isna().any().any(), "Hay nulos en submission!"
    assert (sub["RH"].min() >= 0.0) and (sub["RH"].max() <= 100.0), "RH fuera de [0, 100]!"

    for ref_name in ("submission_Wind_blend.csv", "submission.csv"):
        ref_path = os.path.join(C.ROOT, ref_name)
        if os.path.exists(ref_path):
            prev = pd.read_csv(ref_path)
            print(f"\n=== Auditoria vs {ref_name} ===", flush=True)
            for v in C.VARS:
                a = prev[v].values.astype(np.float64)
                b = sub[v].values.astype(np.float64)
                corr = float(np.corrcoef(a, b)[0, 1])
                rms_diff = float(np.sqrt(((a - b) ** 2).mean()))
                print(f"  {v:2s}: corr={corr:.4f} | rms_diff={rms_diff:.4f} | mean={b.mean():7.3f} [min={b.min():7.3f}, max={b.max():7.3f}]", flush=True)
                assert corr > 0.96, f"Correlacion baja vs {ref_name} en {v}: {corr:.4f}"

    out_csv = os.path.join(C.OUT_V3, "submission_v3_superblend.csv")
    sub.to_csv(out_csv, index=False)
    print(f"\nLISTO en {time.time() - t0:.1f}s -> {out_csv} ({os.path.getsize(out_csv):,} bytes)", flush=True)


if __name__ == "__main__":
    main()