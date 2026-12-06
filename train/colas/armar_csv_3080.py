import os
import time
import numpy as np
import pandas as pd
import torch

t0 = time.time()
ROOT = r"c:\Users\diego\Documents\Documentos\Hackathon Pucp"
DATA = os.path.join(ROOT, "data")
CKPT = os.path.join(ROOT, "train", "checkpoints")
PREDS = os.path.join(ROOT, "train", "preds")
OOF = os.path.join(ROOT, "train", "oof")
OUT_CSV = r"C:\Temp\chacra_3080\submission_3080_blend.csv"
VARS = ["RH", "T", "U", "V"]

tr = np.load(os.path.join(DATA, "train.npz"))
te = np.load(os.path.join(DATA, "test.npz"))
Xtr, Ytr, ttr = tr["X"].astype(np.float32), tr["Y"].astype(np.float32), tr["times"].astype(str)
Xte, tte = te["X"].astype(np.float32), te["times"].astype(str)
ts = pd.to_datetime(ttr, format="%Y%m%d%H")
h_all = np.array([int(k[-2:]) for k in ttr])

BLOCKS = {2: "2024-05-28", 3: "2024-06-16"}
B = {}
for k, d_str in BLOCKS.items():
    s0 = pd.Timestamp(d_str)
    idx = np.where((ts >= s0) & (ts < s0 + pd.Timedelta(days=14)))[0]
    gap = (ts >= s0 - pd.Timedelta(days=2)) & (ts < s0 + pd.Timedelta(days=16))
    clim = np.stack([Ytr[~gap][h_all[~gap] == j].mean(axis=0, dtype=np.float64) for j in range(24)]).astype(np.float32)
    m3 = (h_all[idx] % 3) == 0
    B[k] = {"Y": Ytr[idx][m3], "C": clim[h_all[idx]][m3], "m3": m3}

def oof_avg(prefix, seeds, b):
    arrs = []
    for s in seeds:
        fp = os.path.join(OOF, f"{prefix}_s{s}_b{b}.npy")
        assert os.path.exists(fp), f"Falta OOF: {fp}"
        arrs.append(np.load(fp).astype(np.float32))
    return np.mean(arrs, axis=0)

def oof_score_3h(P_full_blk, k):
    P = P_full_blk[B[k]["m3"]].copy()
    P[..., 0] = np.clip(P[..., 0], 0.0, 100.0)
    b = B[k]
    r = np.sqrt(((P.astype(np.float64) - b["Y"].astype(np.float64)) ** 2).mean(axis=(0, 1, 2)))
    c = np.sqrt(((b["C"].astype(np.float64) - b["Y"].astype(np.float64)) ** 2).mean(axis=(0, 1, 2)))
    return float(1.0 - (r / c).mean()), (1.0 - r / c)

gru30_seeds_val = [202, 303, 404, 505, 606, 707, 808]
gru45_seeds_val = [42, 101, 202]
ours_fams = [
    ("hl45_ema_f3_e45", [0, 1, 2]),
    ("hl45_ema_e45", [0, 1, 2, 3]),
    ("dec3dil_ema_e45", [0, 1]),
    ("unet64_e45", [0, 1]),
]

print("=== Validacion OOF (bloques b2 + b3, cada 3h UTC) ===", flush=True)
for tag_name, fn in [
    ("diego_gru (30ep, 7 seeds)", lambda b: oof_avg("diego_gru", gru30_seeds_val, b)),
    ("diego_gru_e45 (45ep, 3 seeds)", lambda b: oof_avg("diego_gru_e45", gru45_seeds_val, b)),
    ("GRU 50/50 (30ep + 45ep)", lambda b: 0.5 * oof_avg("diego_gru", gru30_seeds_val, b) + 0.5 * oof_avg("diego_gru_e45", gru45_seeds_val, b)),
    ("Nuestras_e45 (4 fams CNN/UNet)", lambda b: np.mean([oof_avg(n, ss, b) for n, ss in ours_fams], axis=0)),
]:
    scs = {}
    pvs = []
    for b in (2, 3):
        sc, pv = oof_score_3h(fn(b), b)
        scs[b] = sc
        pvs.append(pv)
    pv_m = np.mean(pvs, axis=0)
    print(f"  {tag_name:32s}: b2={scs[2]:.4f} | b3={scs[3]:.4f} | media={(scs[2]+scs[3])/2:.4f} | " + " ".join(f"{v}={x:.3f}" for v, x in zip(VARS, pv_m)), flush=True)

def load_test_list(paths):
    out = []
    for fp in paths:
        assert os.path.exists(fp), f"Falta archivo de test: {fp}"
        a = np.load(fp).astype(np.float32)
        assert a.shape == (792, 70, 35, 4), f"Shape invalido en {fp}: {a.shape}"
        assert np.isfinite(a).all(), f"NaN o Inf en {fp}"
        out.append(a)
    return np.mean(out, axis=0).astype(np.float32)

F_resnet = load_test_list([os.path.join(CKPT, f"pred_te_resnet_{s}.npy") for s in (42, 101, 202)])
F_cross = load_test_list([os.path.join(CKPT, f"pred_te_cross_{s}.npy") for s in (42, 101, 202)])
F_gru_30 = load_test_list(
    [os.path.join(CKPT, f"pred_te_gru_{s}.npy") for s in (42, 101)]
    + [os.path.join(PREDS, f"diego_gru_s{s}.npy") for s in (202, 303, 404, 505, 606, 707, 808)]
)
F_gru_45 = load_test_list([os.path.join(PREDS, f"diego_gru_e45_s{s}.npy") for s in (42, 101, 202, 303, 404, 505, 606, 707, 808)])
F_gru = (0.5 * F_gru_30 + 0.5 * F_gru_45).astype(np.float32)
F_dridge = load_test_list([os.path.join(CKPT, "pred_te_ridge_0.npy")])

WD = np.array([
    [0.20, 0.50, 0.30, 0.00],
    [0.35, 0.40, 0.25, 0.00],
    [0.40, 0.35, 0.15, 0.10],
    [0.35, 0.35, 0.20, 0.10],
], dtype=np.float32)
FAMS = [F_resnet, F_cross, F_gru, F_dridge]
Diego_fijo = np.stack([sum(WD[v, j] * FAMS[j][..., v] for j in range(4)) for v in range(4)], axis=-1).astype(np.float32)

P_hl_f3 = load_test_list([os.path.join(PREDS, f"hl45_ema_f3_e45_s{s}.npy") for s in (0, 1, 2, 3)])
P_hl = load_test_list([os.path.join(PREDS, f"hl45_ema_e45_s{s}.npy") for s in (0, 1)])
P_dec = load_test_list([os.path.join(PREDS, f"dec3dil_ema_e45_s{s}.npy") for s in (0, 1)])
P_unet = load_test_list([os.path.join(PREDS, f"unet64_e45_s{s}.npy") for s in (0, 1)])
Nuestras_e45 = (0.25 * (P_hl_f3 + P_hl + P_dec + P_unet)).astype(np.float32)

def run_ridge_fut(Xtr, Ytr, ttr, Xte, tte):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    lags = [-3, -2, -1, 0, 1, 2, 3]
    Xall = np.concatenate([Xtr, Xte], axis=0)
    tall = np.concatenate([ttr, tte], axis=0)
    ts_all = pd.to_datetime(tall, format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts_all)}
    W = np.empty((len(Xall), len(lags)) + Xall.shape[1:], dtype=np.float32)
    for i, k in enumerate(ts_all):
        for j, lag in enumerate(lags):
            W[i, j] = Xall[pos.get(k + pd.Timedelta(hours=lag), i)]
    W = W.reshape(len(Xall), -1)

    ntr = len(Xtr)
    tr_idx = np.arange(ntr)
    ev_idx = np.arange(ntr, len(Xall))
    center = pd.Timestamp("2024-07-02")
    w = 0.5 ** (np.abs((ts_all[tr_idx] - center).total_seconds().values) / 86400.0 / 45.0)
    w_t = torch.tensor(w / w.mean(), dtype=torch.float32, device=dev)

    h = np.array([int(k[-2:]) for k in tall])
    ht = torch.tensor(h, dtype=torch.long, device=dev)
    Yg = torch.tensor(Ytr, dtype=torch.float32, device=dev)
    tri = torch.tensor(tr_idx, dtype=torch.long, device=dev)
    clim = torch.stack([(Yg[ht[tri] == k] * w_t[ht[tri] == k][:, None, None, None]).sum(0) / w_t[ht[tri] == k].sum() for k in range(24)])

    Fx = torch.tensor(W, dtype=torch.float32, device=dev)
    mu, sd = Fx[tri].mean(0), Fx[tri].std(0) + 1e-6
    Fx = (Fx - mu) / sd
    _, _, V = torch.pca_lowrank(Fx[tri], q=128, center=False)
    Z = Fx @ V
    Z = Z / Z[tri].std(0)
    hh = ht.float() * 2.0 * np.pi / 24.0
    Z = torch.cat([Z] + [fn(k * hh)[:, None] for k in (1, 2, 3) for fn in (torch.sin, torch.cos)] + [torch.ones(len(Z), 1, device=dev)], dim=1)

    A = (Yg - clim[ht[tri]]).reshape(ntr, -1)
    del Yg
    sw = w_t.sqrt()[:, None]
    Zt = Z[tri] * sw
    Wt = torch.linalg.solve(Zt.T @ Zt + 300.0 * torch.eye(Z.shape[1], device=dev), Zt.T @ (A * sw))
    ev = torch.tensor(ev_idx, dtype=torch.long, device=dev)
    pred = ((Z[ev] @ Wt).reshape(-1, 70, 35, 4) + clim[ht[ev]]).cpu().numpy().astype(np.float32)
    return pred

P_rfut = run_ridge_fut(Xtr, Ytr, ttr, Xte, tte)
assert P_rfut.shape == (792, 70, 35, 4) and np.isfinite(P_rfut).all(), "Ridge invalido"

P = (0.65 * Diego_fijo + 0.20 * Nuestras_e45 + 0.15 * P_rfut).astype(np.float32)
P[..., 0] = np.clip(P[..., 0], 0.0, 100.0)
assert np.isfinite(P).all(), "Hay NaN/Inf en P!"

sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"))
pos = {k: i for i, k in enumerate(tte)}
parts = sample["id"].str.split("_", expand=True)
ti = parts[0].map(pos).values.astype(int)
ri = parts[1].astype(int).values
ci = parts[2].astype(int).values

sub = pd.DataFrame({"id": sample["id"]})
for k, v in enumerate(VARS):
    sub[v] = P[ti, ri, ci, k].round(3)
assert len(sub) == len(sample) and not sub.isna().any().any(), "Submission con nulos o tamano incorrecto"

prev_path = os.path.join(ROOT, "submission.csv")
if os.path.exists(prev_path):
    prev = pd.read_csv(prev_path)
    print("\n=== Auditoria cand_G (36 modelos) vs submission.csv anterior (LB 0.51683) ===", flush=True)
    for v in VARS:
        a = prev[v].values.astype(np.float64)
        b = sub[v].values.astype(np.float64)
        corr = float(np.corrcoef(a, b)[0, 1])
        rms_diff = float(np.sqrt(((a - b) ** 2).mean()))
        print(f"  {v:2s}: corr={corr:.4f} | rms_diff={rms_diff:.4f} | prev_mean={a.mean():7.3f} -> new_mean={b.mean():7.3f}", flush=True)
        assert corr > 0.96, f"Correlacion baja en {v}: {corr:.4f}"

os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
sub.to_csv(OUT_CSV, index=False)
print(f"\nEscrito {OUT_CSV} ({len(sub)} filas) en {time.time() - t0:.1f} s", flush=True)