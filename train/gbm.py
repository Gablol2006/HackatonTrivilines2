"""Familia nueva: gradient boosting POR PÍXEL (estilo MOS), para diversificar el blend.

Cada fila = (hora, píxel WRF). Features: GFS interpolado al píxel en varias horas (pasado y futuro), anomalía del GFS respecto
a su ciclo horario, climatología horaria del objetivo en ese píxel, relieve, hora del día y componentes principales del campo
GFS completo (contexto sinóptico). Objetivo: anomalía Y - climatología horaria (ponderada por recencia), un modelo por variable.
Usa HistGradientBoostingRegressor de scikit-learn (CPU, todos los núcleos). Mismos bloques y formato de salida que exp.py.

Uso:  .venv\\Scripts\\python train/gbm.py --name gbm --folds 2,3        (validación)
      .venv\\Scripts\\python train/gbm.py --name gbm --folds full       (entrena con todo y predice test)
"""
import argparse, csv, os, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')
BLOCKS = ['2024-04-02', '2024-04-30', '2024-05-28', '2024-06-16']; TEST_START = pd.Timestamp('2024-07-02')
VARS = ['RH', 'T', 'U', 'V']
p = argparse.ArgumentParser()
p.add_argument('--name', default='gbm'); p.add_argument('--folds', default='2,3'); p.add_argument('--seed', type=int, default=0)
p.add_argument('--lagset', default='-3,-1,0,1,3'); p.add_argument('--pcs', type=int, default=32); p.add_argument('--hl', type=float, default=45)
p.add_argument('--nbr', type=int, default=1, help='1 = agrega la vecindad 3x3 del GFS alrededor del nodo más cercano')
p.add_argument('--px', type=int, default=400, help='píxeles muestreados por hora de entrenamiento')
p.add_argument('--iters', type=int, default=400); p.add_argument('--lr', type=float, default=0.08)
p.add_argument('--leaves', type=int, default=63); p.add_argument('--min_leaf', type=int, default=100); p.add_argument('--l2', type=float, default=1.0)
args = p.parse_args()
t0 = time.time(); rng = np.random.default_rng(args.seed)

tr, te, st = np.load(os.path.join(DATA, 'train.npz')), np.load(os.path.join(DATA, 'test.npz')), np.load(os.path.join(DATA, 'static.npz'))
Ytr, ttr = tr['Y'].astype(np.float32), tr['times'].astype(str)
Xall = np.concatenate([tr['X'], te['X']]).astype(np.float32); tall = np.concatenate([ttr, te['times'].astype(str)])
NTR, NALL = len(ttr), len(tall)
TS = pd.to_datetime(tall, format='%Y%m%d%H'); H = np.array([int(k[-2:]) for k in tall])
dem = st['dem'].astype(np.float32); glat, glon, wlat, wlon = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons']

# GFS interpolado bilinealmente a la grilla WRF (igual que exp.py)
LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1; gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
grid = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)
IG = torch.cat([F.grid_sample(torch.tensor(Xall[i:i + 256]).permute(0, 3, 1, 2), grid.expand(len(Xall[i:i + 256]), -1, -1, -1), align_corners=True)
                for i in range(0, NALL, 256)]).permute(0, 2, 3, 1).numpy().reshape(NALL, -1, 4)        # (Nall, 2450, 4)
LAGS = [int(x) for x in args.lagset.split(',')]
pos = {k: i for i, k in enumerate(TS)}
LAGIDX = np.array([[pos.get(k + pd.Timedelta(hours=l), i) for l in LAGS] for i, k in enumerate(TS)])  # si falta la hora, repite t

# estáticos por píxel
z = dem; dy, dx = np.gradient(z)
pad = np.pad(z, 2, mode='edge'); relief = z - np.mean([pad[i:i + 70, j:j + 35] for i in range(5) for j in range(5)], 0)
STATIC = np.stack([z, LAT, LON, dx, dy, np.hypot(dx, dy), relief], -1).reshape(-1, 7).astype(np.float32)   # (2450, 7)
NPX = STATIC.shape[0]
# nodo GFS más cercano a cada píxel y su vecindad 3x3 (índices planos en la grilla 17x13)
gi = np.clip(np.abs(LAT.ravel()[:, None] - glat[None]).argmin(1), 1, len(glat) - 2)
gj = np.clip(np.abs(LON.ravel()[:, None] - glon[None]).argmin(1), 1, len(glon) - 2)
NBR = np.stack([(gi + a) * len(glon) + (gj + b) for a in (-1, 0, 1) for b in (-1, 0, 1)], 1)          # (2450, 9)
XF = Xall.reshape(NALL, -1, 4)                                                                         # (Nall, 221, 4)
I_TEND = (LAGS.index(-3), LAGS.index(3)) if -3 in LAGS and 3 in LAGS else None

def fit_predict(tr_idx, ev_idx, center):
    """tr_idx: horas de train (índices < NTR); ev_idx: horas a predecir (índices en todo el arreglo). Devuelve (len(ev), 70, 35, 4)."""
    w_h = 0.5 ** (np.abs((TS[tr_idx] - center).total_seconds().values) / 86400 / args.hl) if args.hl > 0 else np.ones(len(tr_idx))
    w_h = (w_h / w_h.mean()).astype(np.float32)
    ht = H[tr_idx]; Yt, It = Ytr[tr_idx], IG[tr_idx]
    clim = np.stack([np.average(Yt[ht == k], axis=0, weights=w_h[ht == k]) for k in range(24)]).reshape(24, NPX, 4).astype(np.float32)
    gclim = np.stack([It[ht == k].mean(0) for k in range(24)]).astype(np.float32)                         # (24, 2450, 4)
    del Yt, It
    G = Xall.reshape(NALL, -1); mu, sd = G[tr_idx].mean(0), G[tr_idx].std(0) + 1e-6; Gz = (G - mu) / sd
    _, _, Vt = np.linalg.svd(Gz[tr_idx], full_matrices=False); PC = Gz @ Vt[:args.pcs].T; PC = (PC / PC[tr_idx].std(0)).astype(np.float32)

    def feats(t, px):   # t: índices de hora (todo el arreglo), px: índices de píxel
        h = H[t]; ang = 2 * np.pi * h / 24
        lagv = IG[LAGIDX[t][:, :, None], px[:, None, None], np.arange(4)[None, None]].reshape(len(t), -1)   # (N, lags*4)
        g0 = IG[t, px]
        cols = [lagv, g0 - gclim[h, px], clim[h, px], np.hypot(g0[:, 2], g0[:, 3])[:, None], STATIC[px],
                np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], 1), PC[t]]
        if args.nbr: cols.append(XF[t[:, None], NBR[px]].reshape(len(t), -1))                       # (N, 9*4)
        if I_TEND: cols.append(PC[LAGIDX[t, I_TEND[1]], :8] - PC[LAGIDX[t, I_TEND[0]], :8])             # tendencia sinóptica ±3 h
        return np.concatenate(cols, 1).astype(np.float32)

    # muestra de entrenamiento: píxeles al azar por hora, en cantidad proporcional al peso de recencia
    # (equivale a ponderar; sample_weight en HistGradientBoosting es ~18x más lento)
    nh = np.minimum(NPX, np.round(args.px * w_h)).astype(int)
    rt = np.repeat(tr_idx, nh); rp = np.concatenate([rng.choice(NPX, n, replace=False) for n in nh])
    Xf = feats(rt, rp)
    Yres = Ytr.reshape(NTR, NPX, 4)[rt, rp] - clim[H[rt], rp]
    models = []
    for v in range(4):
        m = HistGradientBoostingRegressor(max_iter=args.iters, learning_rate=args.lr, max_leaf_nodes=args.leaves,
                                          min_samples_leaf=args.min_leaf, l2_regularization=args.l2, early_stopping=False,
                                          random_state=args.seed)
        m.fit(Xf, Yres[:, v]); models.append(m)
        print(f'    {VARS[v]} ajustado ({len(rt)} filas, {Xf.shape[1]} features) {time.time() - t0:.0f}s', flush=True)
    del Xf, Yres
    out = np.empty((len(ev_idx), NPX, 4), np.float32)
    for i in range(0, len(ev_idx), 48):
        t = np.repeat(ev_idx[i:i + 48], NPX); px = np.tile(np.arange(NPX), len(ev_idx[i:i + 48]))
        Xe = feats(t, px)
        for v in range(4): out[i:i + 48, :, v] = models[v].predict(Xe).reshape(-1, NPX) + clim[H[ev_idx[i:i + 48]], :, v]
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out.reshape(len(ev_idx), 70, 35, 4)

if args.folds == 'full':
    pred = fit_predict(np.arange(NTR), np.arange(NTR, NALL), TEST_START)
    os.makedirs(os.path.join(HERE, 'preds'), exist_ok=True)
    np.save(os.path.join(HERE, 'preds', f'{args.name}_s{args.seed}.npy'), pred)
    print(f'== {args.name} s{args.seed}: test guardado {pred.shape} | {time.time() - t0:.0f}s'); raise SystemExit

ts = TS[:NTR]; h = H[:NTR]; res = {}
os.makedirs(os.path.join(HERE, 'oof'), exist_ok=True)
for f in [int(k) for k in args.folds.split(',')]:
    s0 = pd.Timestamp(BLOCKS[f]); va = (ts >= s0) & (ts < s0 + pd.Timedelta(days=14))
    gap = (ts >= s0 - pd.Timedelta(days=2)) & (ts < s0 + pd.Timedelta(days=16))
    tr_idx, va_idx = np.where(~gap)[0], np.where(va)[0]
    pred = fit_predict(tr_idx, va_idx, s0 + pd.Timedelta(days=7))
    np.save(os.path.join(HERE, 'oof', f'{args.name}_s{args.seed}_b{f}.npy'), pred.astype(np.float16))
    clim = np.stack([Ytr[tr_idx][h[tr_idx] == k].mean(0) for k in range(24)]); yv = Ytr[va_idx]; cv = clim[h[va_idx]]
    r = np.sqrt(((pred - yv) ** 2).mean((0, 1, 2))) / np.sqrt(((cv - yv) ** 2).mean((0, 1, 2)))
    m3 = h[va_idx] % 3 == 0
    r3 = np.sqrt(((pred[m3] - yv[m3]) ** 2).mean((0, 1, 2))) / np.sqrt(((cv[m3] - yv[m3]) ** 2).mean((0, 1, 2)))
    res[f] = (1 - r.mean(), r)
    print(f'== {args.name} s{args.seed} bloque {f}: {1 - r.mean():.4f} (3h: {1 - r3.mean():.4f}) | '
          + ' '.join(f'{v}={1 - x:.3f}' for v, x in zip(VARS, r)) + f' | {time.time() - t0:.0f}s', flush=True)
path = os.path.join(HERE, 'runs_v2.csv')
with open(path, 'a', newline='') as fh:
    csv.writer(fh).writerow([args.name, args.seed, '', round(float(np.mean([x[0] for x in res.values()])), 4) if set(res) == {2, 3} else '']
                            + [round(res[f][0], 4) if f in res else '' for f in range(4)]
                            + [round(1 - x, 4) for x in np.mean([x[1] for x in res.values()], 0)] + [str(vars(args))])
