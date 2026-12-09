"""Blend con pesos ajustados en los bloques 2 y 3 (validación honesta) y test SOLO de modelos entrenados con todo el train.

Cada miembro <m> (nuestros o de Diego, mismo formato):
  validación: train/oof/<m>_s<seed>_b<k>.npy   (promedio de semillas)  k = 2, 3
  test:       train/preds/<m>_s<seed>.npy       (solo modelos full, promedio de semillas)
Pesos por variable con selección greedy con reemplazo (Caruana), objetivo = media de RMSE/RMSE_clim en los bloques.
--check: ajusta en un bloque y evalúa en el otro (ambos sentidos) contra referencias simples; no escribe CSV.

Uso:  .venv\\Scripts\\python train/blend2.py --members diego_resnet diego_cross diego_gru diego_ridge hl45_ema_f3 unet64 --out train/cand_X.csv
"""
import argparse, glob, os, re
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')
VARS = ['RH', 'T', 'U', 'V']
BLOCKS = {2: '2024-05-28', 3: '2024-06-16'}
p = argparse.ArgumentParser()
p.add_argument('--members', nargs='+', required=True)
p.add_argument('--blocks', nargs='+', type=int, default=[2, 3])
p.add_argument('--steps', type=int, default=30)
p.add_argument('--check', action='store_true')
p.add_argument('--out', default=None)
args = p.parse_args()

tr = np.load(os.path.join(DATA, 'train.npz')); Y, t = tr['Y'].astype(np.float32), tr['times'].astype(str)
ts = pd.to_datetime(t, format='%Y%m%d%H'); h = np.array([int(k[-2:]) for k in t])
B = {}
for k in args.blocks:
    s0 = pd.Timestamp(BLOCKS[k]); idx = np.where((ts >= s0) & (ts < s0 + pd.Timedelta(days=14)))[0]
    gap = (ts >= s0 - pd.Timedelta(days=2)) & (ts < s0 + pd.Timedelta(days=16))
    clim = np.stack([Y[~gap][h[~gap] == j].mean(0) for j in range(24)])          # misma referencia que exp.py
    B[k] = dict(Y=Y[idx], C=clim[h[idx]], h3=(h[idx] % 3) == 0)

def seeds_of(m, folder, suffix):
    rx = re.compile(rf'^{re.escape(m)}_s(\d+){suffix}\.npy$')
    return sorted(f for f in os.listdir(os.path.join(HERE, folder)) if rx.match(f))

members, V, T = [], {k: [] for k in args.blocks}, []
for m in args.members:
    tf = seeds_of(m, 'preds', '')
    vf = {k: seeds_of(m, 'oof', f'_b{k}') for k in args.blocks}
    if not tf or not all(vf.values()): print(f'  !! {m}: falta test full o validación, lo salto'); continue
    members.append(m)
    for k in args.blocks: V[k].append(np.mean([np.load(os.path.join(HERE, 'oof', f)).astype(np.float32) for f in vf[k]], 0))
    T.append(np.mean([np.load(os.path.join(HERE, 'preds', f)).astype(np.float32) for f in tf], 0))
    print(f'  {m:>24}: val ' + ' '.join(f'b{k}={len(vf[k])}' for k in args.blocks) + f' semillas | test full {len(tf)}')
V = {k: np.stack(V[k]) for k in args.blocks}; T = np.stack(T); K = len(members)

def ratios(P, k, h3=False):   # RMSE/RMSE_clim por variable en el bloque k
    b = B[k]; m = b['h3'] if h3 else slice(None)
    return np.sqrt(((P[m] - b['Y'][m]) ** 2).mean((0, 1, 2))) / np.sqrt(((b['C'][m] - b['Y'][m]) ** 2).mean((0, 1, 2)))

def fit(blocks, idx=None):
    idx = list(range(K)) if idx is None else idx
    W = np.zeros((K, 4))
    for v in range(4):
        cref = {k: np.sqrt(((B[k]['C'][..., v] - B[k]['Y'][..., v]) ** 2).mean()) for k in blocks}
        cnt = np.zeros(K); cur = {k: 0 for k in blocks}
        for _ in range(args.steps):
            n = cnt.sum() + 1
            errs = [np.mean([np.sqrt((((cur[k] * (n - 1) + V[k][j][..., v]) / n - B[k]['Y'][..., v]) ** 2).mean()) / cref[k] for k in blocks])
                    if j in idx else np.inf for j in range(K)]
            j = int(np.argmin(errs)); cnt[j] += 1
            for k in blocks: cur[k] = (cur[k] * (n - 1) + V[k][j][..., v]) / n
        W[:, v] = cnt / cnt.sum()
    return W

def apply(W, S):
    P = np.einsum('kv,knijv->nijv', W, S); P[..., 0] = np.clip(P[..., 0], 0, 100); return P

def sc(W, k, h3=True): return 1 - ratios(apply(W, V[k]), k, h3).mean()

die = [j for j, m in enumerate(members) if m.startswith('diego_')]
def diego_fixed():   # pesos originales de Diego (resnet, cross, gru, ridge) si están los 4
    names = ['diego_resnet', 'diego_cross', 'diego_gru', 'diego_ridge']
    if not all(n in members for n in names): return None
    Wd = np.array([[0.2, 0.5, 0.3, 0], [0.35, 0.4, 0.25, 0], [0.4, 0.35, 0.15, 0.1], [0.35, 0.35, 0.2, 0.1]]).T  # (familia, var)
    W = np.zeros((K, 4))
    for i, n in enumerate(names): W[members.index(n)] = Wd[i]
    return W

print('\nscore por miembro (cada 3h):  ' + '  '.join(f'b{k}' for k in args.blocks))
for j, m in enumerate(members):
    print(f'  {m:>24}: ' + '  '.join(f'{1 - ratios(V[k][j], k, True).mean():.4f}' for k in args.blocks))

if args.check:
    assert len(args.blocks) == 2
    Wdf = diego_fixed()
    for a, b in [(args.blocks[0], args.blocks[1]), (args.blocks[1], args.blocks[0])]:
        line = f'ajusto b{a} -> evalúo b{b}: '
        if Wdf is not None: line += f'Diego fijo {sc(Wdf, b):.4f} | '
        if die: line += f'Caruana solo Diego {sc(fit([a], die), b):.4f} | '
        line += f'Caruana todos {sc(fit([a]), b):.4f}'
        print(line)
    raise SystemExit

W = fit(args.blocks)
print('\npesos por variable:'); print(pd.DataFrame(W, index=members, columns=VARS).round(3)[W.sum(1) > 0])
for k in args.blocks:
    r = ratios(apply(W, V[k]), k, True)
    print(f'  BLEND b{k} (3h): {1 - r.mean():.4f}  por var: ' + ' '.join(f'{x}={1 - y:.3f}' for x, y in zip(VARS, r)))
print(f'  BLEND media b{"+".join(map(str, args.blocks))} (3h): {np.mean([sc(W, k) for k in args.blocks]):.4f}  (en muestra, optimista)')

if args.out:
    P = apply(W, T)
    tte = np.load(os.path.join(DATA, 'test.npz'))['times'].astype(str)
    sample = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'))
    pos = {k: i for i, k in enumerate(tte)}
    parts = sample['id'].str.split('_', expand=True)
    ti = parts[0].map(pos).values.astype(int); r = parts[1].astype(int).values; c = parts[2].astype(int).values
    sub = pd.DataFrame({'id': sample['id']})
    for k, v in enumerate(VARS): sub[v] = P[ti, r, c, k].round(3)
    assert len(sub) == len(sample) and not sub.isna().any().any()
    sub.to_csv(args.out, index=False)
    print('escrito', args.out, sub.shape, '| RH en [', sub.RH.min(), ',', sub.RH.max(), ']')
