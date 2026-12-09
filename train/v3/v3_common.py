import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(TRAIN_DIR, ".."))
DATA = os.path.join(ROOT, "data")
CKPT = os.path.join(ROOT, "train", "checkpoints")
PREDS = os.path.join(ROOT, "train", "preds")
OOF = os.path.join(ROOT, "train", "oof")

OUT_V3 = TRAIN_DIR  # en esta PC: train/oof y train/preds
OUT_OOF = os.path.join(OUT_V3, "oof")
OUT_PREDS = os.path.join(OUT_V3, "preds")
os.makedirs(OUT_OOF, exist_ok=True)
os.makedirs(OUT_PREDS, exist_ok=True)

VARS = ["RH", "T", "U", "V"]
BLOCKS = {2: "2024-05-28", 3: "2024-06-16"}
TEST_START = pd.Timestamp("2024-07-02")


def build_eval_blocks(Ytr, ttr):
    ts = pd.to_datetime(np.asarray(ttr).astype(str), format="%Y%m%d%H")
    h_all = np.array([int(str(k)[-2:]) for k in ttr], dtype=np.int64)
    B = {}
    for k, d_str in BLOCKS.items():
        s0 = pd.Timestamp(d_str)
        va = (ts >= s0) & (ts < s0 + pd.Timedelta(days=14))
        idx = np.where(va)[0]
        gap = (ts >= s0 - pd.Timedelta(days=2)) & (ts < s0 + pd.Timedelta(days=16))
        clim = np.stack(
            [Ytr[~gap][h_all[~gap] == j].mean(axis=0, dtype=np.float64) for j in range(24)],
            axis=0,
        ).astype(np.float32)
        m3 = (h_all[idx] % 3) == 0
        c_eval = clim[h_all[idx]][m3].astype(np.float64)
        y_eval = Ytr[idx][m3].astype(np.float64)
        c_rmse = np.sqrt(((c_eval - y_eval) ** 2).mean(axis=(0, 1, 2)))
        B[k] = {
            "va_mask": va,
            "tr_mask": ~gap,
            "idx": idx,
            "m3": m3,
            "Y": y_eval,
            "C": c_eval,
            "c_rmse": c_rmse,
            "s0": s0,
        }
    return B


def eval_3h(pred_blk, b_dict):
    P = pred_blk[b_dict["m3"]].astype(np.float64).copy()
    P[..., 0] = np.clip(P[..., 0], 0.0, 100.0)
    r = np.sqrt(((P - b_dict["Y"]) ** 2).mean(axis=(0, 1, 2)))
    pv = 1.0 - r / b_dict["c_rmse"]
    return float(pv.mean()), pv


def compute_multiday_gfs_features(X_phys_all, times_all):
    """
    Gap-aware causal antecedent GFS summaries over chronological (train + test) inputs.
    X_phys_all: (Nall, 17, 13, 7) [RH, T, U, V, W, e_vap, dd]
    Returns:
      mday_gfs: (Nall, 17, 13, 19) float32
      cov_flags: (Nall, 3) float32 [cov_24h, cov_72h, cov_120h]
    """
    ts = pd.to_datetime(np.asarray(times_all).astype(str), format="%Y%m%d%H")
    hr = np.round((ts - ts.min()).total_seconds().values / 3600.0).astype(np.int64)
    n_all = len(X_phys_all)
    t_len = int(hr.max()) + 1

    # Map hour -> row index (-1 if missing)
    hr_to_idx = np.full(t_len, -1, dtype=np.int64)
    hr_to_idx[hr] = np.arange(n_all, dtype=np.int64)

    present = np.zeros(t_len, dtype=np.float64)
    present[hr] = 1.0
    dense = np.zeros((t_len, 17, 13, 7), dtype=np.float64)
    dense[hr] = X_phys_all.astype(np.float64)

    cp = np.zeros(t_len + 1, dtype=np.float64)
    cp[1:] = np.cumsum(present)
    cs = np.zeros((t_len + 1, 17, 13, 7), dtype=np.float64)
    cs[1:] = np.cumsum(dense, axis=0)

    def _causal_mean(win_h):
        out = np.empty((n_all, 17, 13, 7), dtype=np.float32)
        cov = np.empty(n_all, dtype=np.float32)
        for i, h in enumerate(hr):
            lo = max(0, int(h) - win_h)
            hi = int(h)  # exclusive: [h - win_h, h - 1]
            cnt = cp[hi] - cp[lo]
            if cnt >= 1.0:
                out[i] = ((cs[hi] - cs[lo]) / cnt).astype(np.float32)
            else:
                out[i] = X_phys_all[i]
            cov[i] = np.float32(cnt / float(win_h))
        return out, cov

    m24, cov24 = _causal_mean(24)
    m72, cov72 = _causal_mean(72)
    m120, cov120 = _causal_mean(120)

    # Diurnal amplitude [max - min] over [h-23 .. h] for T (ch 1) and RH (ch 0)
    amp24 = np.zeros((n_all, 17, 13, 2), dtype=np.float32)
    for i, h in enumerate(hr):
        lo = max(0, int(h) - 23)
        idxs = hr_to_idx[lo : int(h) + 1]
        idxs = idxs[idxs >= 0]
        if len(idxs) >= 2:
            sub = X_phys_all[idxs]
            amp24[i, ..., 0] = sub[..., 1].max(axis=0) - sub[..., 1].min(axis=0)
            amp24[i, ..., 1] = sub[..., 0].max(axis=0) - sub[..., 0].min(axis=0)

    anom72 = (X_phys_all[..., [0, 1, 5]] - m72[..., [0, 1, 5]]).astype(np.float32)

    mday_gfs = np.concatenate(
        [
            m24[..., [0, 1, 2, 3, 5, 6]],  # 6 ch
            m72[..., [0, 1, 5, 6, 4]],     # 5 ch
            m120[..., [0, 1, 5]],          # 3 ch
            amp24,                         # 2 ch
            anom72,                        # 3 ch
        ],
        axis=-1,
    ).astype(np.float32)
    cov_flags = np.stack([cov24, cov72, cov120], axis=1).astype(np.float32)
    return mday_gfs, cov_flags