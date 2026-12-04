"""Blend de modelos + submission.csv.

1. Para cada modelo promedia sus semillas (train/oof/<name>_s*_b<f>.npy) y evalúa en los bloques.
2. Busca pesos por variable (no negativos, suman 1) que maximizan el score en los bloques elegidos (--fit).
3. Si existen train/preds/<name>_s*.npy, aplica esos pesos al test y escribe el CSV con el formato de sample_submission.

Uso:  .venv\\Scripts\\python train/make_submission.py --models hl30 ridge --fit late --out train/submission_blend.csv
"""
import argparse, glob, itertools, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')
BLOCKS = ['2024-04-02', '2024-04-30', '2024-05-28', '2024-06-16']; VARS = ['RH', 'T', 'U', 'V']
p = argparse.ArgumentParser()
p.add_argument('--models', nargs='+', required=True)
p.add_argument('--fit', default='late', choices=['late', 'all'])
p.add_argument('--weights', default='', help='pesos fijos "0.7,0.3" (iguales para las 4 variables) en vez de buscarlos')
p.add_argument('--test_from', default='late', choices=['full', 'late', 'all'], help='qué modelos promediar para test')
p.add_argument('--out', default=os.path.join(HERE, 'submission_blend.csv'))
args = p.parse_args()

tr = np.load(os.path.join(DATA, 'train.npz')); Y, t = tr['Y'].astype(np.float32), tr['times'].astype(str)
ts = pd.to_datetime(t, format='%Y%m%d%H'); h = np.array([int(k[-2:]) for k in t])
fit_blocks = [2, 3] if args.fit == 'late' else [0, 1, 2, 3]

# --- predicciones fuera de pliegue (promedio de semillas) ---
oof, true, cref = {}, {}, {}
for f in range(4):
    s0 = pd.Timestamp(BLOCKS[f]); va = (ts >= s0) & (ts < s0 + pd.Timedelta(days=14))
    gap = (ts >= s0 - pd.Timedelta(days=2)) & (ts < s0 + pd.Timedelta(days=16))
    clim = np.stack([Y[~gap][h[~gap] == k].mean(0) for k in range(24)])
    preds = []
    for m in args.models:
        fs = sorted(glob.glob(os.path.join(HERE, 'oof', f'{m}_s*_b{f}.npy')))
        if not fs: break
        preds.append(np.mean([np.load(x).astype(np.float32) for x in fs], 0))
    if len(preds) == len(args.models):
        oof[f] = np.stack(preds); true[f] = Y[va]
        cref[f] = np.sqrt(((clim[h[va]] - Y[va]) ** 2).mean((0, 1, 2)))
fit_blocks = [f for f in fit_blocks if f in oof]
assert fit_blocks, 'faltan OOF de los bloques pedidos para todos los modelos'

def rel_rmse(P, f):   # (4,) RMSE / RMSE climatología
    return np.sqrt(((P - true[f]) ** 2).mean((0, 1, 2))) / cref[f]

K = len(args.models)
if args.weights:
    W = np.tile(np.array([float(x) for x in args.weights.split(',')])[:, None], (1, 4))
elif K <= 3:
    grid = [np.array(c) / 20 for c in itertools.product(range(21), repeat=K) if sum(c) == 20]
    W = np.zeros((K, 4))
    for v in range(4):
        W[:, v] = min(grid, key=lambda w: np.mean([rel_rmse(np.tensordot(w, oof[f], 1), f)[v] for f in fit_blocks]))
else:
    # selección greedy con reemplazo (Caruana): en cada paso suma el modelo que más mejora, por variable
    W = np.zeros((K, 4))
    for v in range(4):
        cnt = np.zeros(K); cur = {f: 0 for f in fit_blocks}
        for it in range(40):
            def err_if(k):
                n = cnt.sum() + 1
                return np.mean([np.sqrt((((cur[f] * (n - 1) + oof[f][k][..., v]) / n - true[f][..., v]) ** 2).mean()) / cref[f][v] for f in fit_blocks])
            k = min(range(K), key=err_if); n = cnt.sum() + 1
            cur = {f: (cur[f] * (n - 1) + oof[f][k][..., v]) / n for f in fit_blocks}; cnt[k] += 1
        W[:, v] = cnt / cnt.sum()

def blend(stack):   # promedio ponderado por variable + recorte físico de RH a [0, 100] %
    P = np.einsum('kv,knijv->nijv', W, stack)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P

print('pesos por variable (filas = modelos):'); print(pd.DataFrame(W, index=args.models, columns=VARS).round(2))
for name, stack in [(m, oof_k) for m, oof_k in zip(args.models, [None] * K)] + [('BLEND', None)]:
    sc = {}
    for f in oof:
        P = blend(oof[f]) if name == 'BLEND' else oof[f][args.models.index(name)]
        sc[f] = 1 - rel_rmse(P, f).mean()
    late = np.mean([sc[f] for f in (2, 3) if f in sc]) if any(f in sc for f in (2, 3)) else np.nan
    print(f'{name:>14}: media {np.mean(list(sc.values())):.4f} | late {late:.4f} | ' + ' '.join(f'b{f}={s:.3f}' for f, s in sc.items()))

# --- test ---
def test_files(m):   # full = modelos entrenados con todo; late = + modelos de los pliegues 2-3; all = + todos los pliegues
    fs = sorted(glob.glob(os.path.join(HERE, 'preds', f'{m}_s*.npy')))
    full = [x for x in fs if '_f' not in os.path.basename(x)[len(m):]]
    fold = {k: [x for x in fs if os.path.basename(x).endswith(f'_f{k}.npy')] for k in range(4)}
    if args.test_from == 'full': return full
    if args.test_from == 'late': return full + fold[2] + fold[3]
    return full + sum(fold.values(), [])
tests = [test_files(m) for m in args.models]
if not all(tests):
    print('sin predicciones de test para:', [m for m, x in zip(args.models, tests) if not x], '-> no escribo CSV'); raise SystemExit
P = blend(np.stack([np.mean([np.load(x).astype(np.float32) for x in fs], 0) for fs in tests]))
tte = np.load(os.path.join(DATA, 'test.npz'))['times'].astype(str)
sample = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'))
pos = {k: i for i, k in enumerate(tte)}
parts = sample['id'].str.split('_', expand=True)
ti = parts[0].map(pos).values; r = parts[1].astype(int).values; c = parts[2].astype(int).values
assert not np.isnan(ti.astype(float)).any(), 'hay ids del sample que no están en test.npz'
sub = pd.DataFrame({'id': sample['id']})
for k, v in enumerate(VARS):
    sub[v] = P[ti.astype(int), r, c, k].round(3)
assert list(sub.columns) == list(sample.columns) and len(sub) == len(sample) and not sub.isna().any().any()
sub.to_csv(args.out, index=False)
print('escrito', args.out, sub.shape, '| semillas por modelo:', [len(x) for x in tests])
