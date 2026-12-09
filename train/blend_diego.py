"""Blend final: nuestras familias + las familias de Diego, pesos por variable optimizados en la validación común.

Validación común: horas del bloque 3 (16-29 jun) que también están en la validación de Diego (>= 2024061600).
- Nuestras predicciones: train/oof/<name>_s*_b3.npy (promedio de semillas)   | test: train/preds/<name>_s*[_f2|_f3].npy
- Diego: diego_run/exports/families_preds.npz (val_<fam>, test_<fam>, val_times, test_times)
Pesos: selección greedy con reemplazo (Caruana) por variable; se evalúa también en horas cada 3h (como Kaggle).

Uso:  .venv\\Scripts\\python train/blend_diego.py --ours hl45_ema_f3 hl45_ema unet64 ... --out train/submission_final.csv
"""
import argparse, glob, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); DATA = os.path.join(ROOT, 'data')
VARS = ['RH', 'T', 'U', 'V']
p = argparse.ArgumentParser()
p.add_argument('--ours', nargs='+', required=True)
p.add_argument('--diego', default=os.path.join(ROOT, 'diego_run', 'exports', 'families_preds.npz'))
p.add_argument('--diego_fams', nargs='+', default=['resnet', 'cross', 'gru', 'ridge'])
p.add_argument('--steps', type=int, default=40)
p.add_argument('--check', action='store_true', help='ajusta pesos en días pares y evalúa en impares (y al revés) para medir sobreajuste; no escribe CSV')
p.add_argument('--out', default=os.path.join(HERE, 'submission_final.csv'))
args = p.parse_args()

tr = np.load(os.path.join(DATA, 'train.npz')); Y, t = tr['Y'].astype(np.float32), tr['times'].astype(str)
ts = pd.to_datetime(t, format='%Y%m%d%H'); h = np.array([int(k[-2:]) for k in t])
s0 = pd.Timestamp('2024-06-16'); b3 = np.where((ts >= s0) & (ts < s0 + pd.Timedelta(days=14)))[0]
gap = (ts >= s0 - pd.Timedelta(days=2)) & (ts < s0 + pd.Timedelta(days=16))
clim = np.stack([Y[~gap][h[~gap] == k].mean(0) for k in range(24)])            # misma referencia que exp.py

D = np.load(args.diego, allow_pickle=False)
dv_times = D['val_times'].astype(str); dt_times = D['test_times'].astype(str)
common = sorted(set(t[b3]) & set(dv_times))
ib3 = [list(t[b3]).index(k) for k in common]; idg = [list(dv_times).index(k) for k in common]
iY = b3[ib3]
print(f'horas comunes de validación: {len(common)} ({common[0]} .. {common[-1]})')

members, val, test = [], [], []
tte = np.load(os.path.join(DATA, 'test.npz'))['times'].astype(str)
for m in args.ours:
    fs = sorted(glob.glob(os.path.join(HERE, 'oof', f'{m}_s*_b3.npy')))
    tf = [x for x in sorted(glob.glob(os.path.join(HERE, 'preds', f'{m}_s*.npy')))
          if '_f' not in os.path.basename(x)[len(m):] or x.endswith(('_f2.npy', '_f3.npy'))]
    if not fs or not tf: print(f'  !! {m}: sin OOF o sin test, lo salto'); continue
    members.append(m)
    val.append(np.mean([np.load(x).astype(np.float32) for x in fs], 0)[ib3])
    test.append(np.mean([np.load(x).astype(np.float32) for x in tf], 0))
    print(f'  {m}: {len(fs)} semillas OOF, {len(tf)} modelos de test')
assert (dt_times == tte).all(), 'el orden de test de Diego no coincide con test.npz'
for f in args.diego_fams:
    members.append(f'diego_{f}')
    val.append(D[f'val_{f}'].astype(np.float32)[idg]); test.append(D[f'test_{f}'].astype(np.float32))
V = np.stack(val); T = np.stack(test); Yv = Y[iY]; Cv = clim[h[iY]]
h3 = (h[iY] % 3) == 0
K = len(members)

def score(P, mask=None):  # noqa
    m = np.ones(len(P), bool) if mask is None else mask
    r = np.sqrt(((P[m] - Yv[m]) ** 2).mean((0, 1, 2))); c = np.sqrt(((Cv[m] - Yv[m]) ** 2).mean((0, 1, 2)))
    return 1 - (r / c).mean(), 1 - r / c

def fit_weights(sel):
    Wf = np.zeros((K, 4))
    for v in range(4):
        cref = np.sqrt(((Cv[sel][..., v] - Yv[sel][..., v]) ** 2).mean())
        cnt = np.zeros(K); cur = 0
        for it in range(args.steps):
            n = cnt.sum() + 1
            errs = [np.sqrt((((cur * (n - 1) + V[k][sel][..., v]) / n - Yv[sel][..., v]) ** 2).mean()) / cref for k in range(K)]
            k = int(np.argmin(errs)); cur = (cur * (n - 1) + V[k][sel][..., v]) / n; cnt[k] += 1
        Wf[:, v] = cnt / cnt.sum()
    return Wf

if args.check:
    day = np.array([int(k[6:8]) for k in np.array(common)])
    Wd_ = np.array([[0.2, 0.5, 0.3, 0], [0.35, 0.4, 0.25, 0], [0.4, 0.35, 0.15, 0.1], [0.35, 0.35, 0.2, 0.1]])
    die = [k for k, m in enumerate(members) if m.startswith('diego_')]
    for name, fit_sel in [('pares->impares', day % 2 == 0), ('impares->pares', day % 2 == 1)]:
        ev = ~fit_sel; Wf = fit_weights(fit_sel)
        Pb = np.einsum('kv,knijv->nijv', Wf, V); Pb[..., 0] = np.clip(Pb[..., 0], 0, 100)
        Pd = np.stack([sum(Wd_[v, j] * V[die[j]][..., v] for j in range(4)) for v in range(4)], -1); Pd[..., 0] = np.clip(Pd[..., 0], 0, 100)
        sb, _ = score(Pb, ev & h3); sd, _ = score(Pd, ev & h3)
        print(f'{name}: Diego {sd:.4f} | blend {sb:.4f} | ganancia fuera de muestra {sb - sd:+.4f}')
    raise SystemExit

W = np.zeros((K, 4))
for v in range(4):
    cref = np.sqrt(((Cv[..., v] - Yv[..., v]) ** 2).mean())
    cnt = np.zeros(K); cur = 0
    for it in range(args.steps):
        n = cnt.sum() + 1
        errs = [np.sqrt((((cur * (n - 1) + V[k][..., v]) / n - Yv[..., v]) ** 2).mean()) / cref for k in range(K)]
        k = int(np.argmin(errs)); cur = (cur * (n - 1) + V[k][..., v]) / n; cnt[k] += 1
    W[:, v] = cnt / cnt.sum()

def blend(S):
    P = np.einsum('kv,knijv->nijv', W, S); P[..., 0] = np.clip(P[..., 0], 0, 100); return P

print('\npesos por variable:'); print(pd.DataFrame(W, index=members, columns=VARS).round(3))
print('\nscore en validación común (todas las horas | cada 3h como Kaggle):')
for k, m in enumerate(members):
    a, _ = score(V[k]); b, _ = score(V[k], h3); print(f'  {m:>16}: {a:.4f} | {b:.4f}')
ours_idx = [k for k, m in enumerate(members) if not m.startswith('diego_')]
die_idx = [k for k, m in enumerate(members) if m.startswith('diego_')]
Wd = np.array([[0.2, 0.5, 0.3, 0], [0.35, 0.4, 0.25, 0], [0.4, 0.35, 0.15, 0.1], [0.35, 0.35, 0.2, 0.1]])  # pesos de Diego (fila = variable)
Pd = np.stack([sum(Wd[v, j] * V[die_idx[j]][..., v] for j in range(4)) for v in range(4)], -1); Pd[..., 0] = np.clip(Pd[..., 0], 0, 100)
for name, P in [('Diego (sus pesos)', Pd), ('BLEND FINAL', blend(V))]:
    a, pv = score(P); b, _ = score(P, h3)
    print(f'  {name:>16}: {a:.4f} | {b:.4f}   por var: ' + ' '.join(f'{x}={y:.3f}' for x, y in zip(VARS, pv)))

P = blend(T)
sample = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'))
pos = {k: i for i, k in enumerate(tte)}
parts = sample['id'].str.split('_', expand=True)
ti = parts[0].map(pos).values.astype(int); r = parts[1].astype(int).values; c = parts[2].astype(int).values
sub = pd.DataFrame({'id': sample['id']})
for k, v in enumerate(VARS): sub[v] = P[ti, r, c, k].round(3)
assert len(sub) == len(sample) and not sub.isna().any().any()
sub.to_csv(args.out, index=False)
print('\nescrito', args.out, sub.shape, '| RH en [', sub.RH.min(), ',', sub.RH.max(), ']')
