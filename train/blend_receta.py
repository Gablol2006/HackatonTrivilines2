"""Receta robusta (pocos grados de libertad): P = (1 - a_v) * Diego_fijo + a_v * Nuestros

Diego_fijo = sus 4 familias (promedio de todas las semillas) con SUS pesos por variable.
Nuestros   = promedio simple de --ours (cada uno promedio de semillas).
a_v: --alpha fijo (uno o cuatro valores RH T U V) o, si se omite, se ajusta por variable en la media de los bloques 2 y 3.
Validación: train/oof/<m>_s*_b{2,3}.npy ; test: solo modelos full train/preds/<m>_s*.npy

Uso:  .venv\\Scripts\\python train/blend_receta.py --alpha 0.25 --out train/cand_A.csv
"""
import argparse, os, re
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')
VARS = ['RH', 'T', 'U', 'V']; FAMS = ['diego_resnet', 'diego_cross', 'diego_gru', 'diego_ridge']
WD = np.array([[0.2, 0.5, 0.3, 0], [0.35, 0.4, 0.25, 0], [0.4, 0.35, 0.15, 0.1], [0.35, 0.35, 0.2, 0.1]])  # fila = variable
p = argparse.ArgumentParser()
p.add_argument('--ours', nargs='*', default=['hl45_ema_f3', 'hl45_ema', 'dec3dil_ema', 'unet64'])
p.add_argument('--alpha', nargs='*', type=float, default=None)
p.add_argument('--extra', default='r_fut__3__2__1_0_1_2_3', help='tercer componente (nuestro ridge con horas futuras)')
p.add_argument('--w_extra', type=float, default=0.0, help='peso fijo del tercer componente (se resta a Diego)')
p.add_argument('--resnet', nargs='+', default=['diego_resnet'], help='nombres que forman la familia resnet (promedio simple), p. ej. diego_resnet_e45')
p.add_argument('--cross', nargs='+', default=['diego_cross'], help='ídem para cross')
p.add_argument('--dir', default=HERE, help='carpeta que contiene preds/ y oof/ (por defecto train/; o el paquete de empaquetar.py)')
p.add_argument('--out', default=None)
args = p.parse_args()
FAM_NAMES = {'diego_resnet': args.resnet, 'diego_cross': args.cross, 'diego_gru': ['diego_gru'], 'diego_ridge': ['diego_ridge']}

tr = np.load(os.path.join(DATA, 'train.npz')); Y, t = tr['Y'].astype(np.float32), tr['times'].astype(str)
ts = pd.to_datetime(t, format='%Y%m%d%H'); h = np.array([int(k[-2:]) for k in t])
B = {}
for k, d in {2: '2024-05-28', 3: '2024-06-16'}.items():
    s0 = pd.Timestamp(d); idx = np.where((ts >= s0) & (ts < s0 + pd.Timedelta(days=14)))[0]
    gap = (ts >= s0 - pd.Timedelta(days=2)) & (ts < s0 + pd.Timedelta(days=16))
    clim = np.stack([Y[~gap][h[~gap] == j].mean(0) for j in range(24)]); m3 = h[idx] % 3 == 0   # evaluación cada 3h
    B[k] = dict(Y=Y[idx][m3], C=clim[h[idx]][m3], m3=m3)

def files(m, folder, suf):
    rx = re.compile(rf'^{re.escape(m)}_s(\d+){suf}\.npy$')
    fs = sorted(f for f in os.listdir(os.path.join(args.dir, folder)) if rx.match(f))
    assert fs, f'faltan archivos {folder}/{m}_s*{suf}.npy'
    return [os.path.join(args.dir, folder, f) for f in fs]
def avg(fs): return np.mean([np.load(f).astype(np.float32) for f in fs], 0)
def combo(get):   # -> (Diego_fijo, Nuestros, Extra)
    F = {m: np.mean([get(n) for n in FAM_NAMES[m]], 0) for m in FAMS}
    D = np.stack([sum(WD[v, j] * F[m][..., v] for j, m in enumerate(FAMS)) for v in range(4)], -1)
    O = np.mean([get(m) for m in args.ours], 0) if args.ours else D
    E = get(args.extra) if args.w_extra > 0 else D
    return D, O, E
VD = {k: combo(lambda m: avg(files(m, 'oof', f'_b{k}'))[B[k]['m3']]) for k in B}

def ratios(P, k):
    P = P.copy(); P[..., 0] = np.clip(P[..., 0], 0, 100); b = B[k]
    return np.sqrt(((P - b['Y']) ** 2).mean((0, 1, 2))) / np.sqrt(((b['C'] - b['Y']) ** 2).mean((0, 1, 2)))
def mix(D, O, E, a): return D * (1 - a - args.w_extra) + O * a + E * args.w_extra   # a con forma (4,) va por variable

if args.alpha is None:
    grid = np.round(np.arange(0, 0.61, 0.05), 2)
    R = np.array([np.mean([ratios(mix(*VD[k], np.full(4, g)), k) for k in B], 0) for g in grid])   # (grid, var)
    a = grid[R.argmin(0)]
else:
    a = np.array(args.alpha * 4 if len(args.alpha) == 1 else args.alpha, dtype=float)
print('alpha por variable:', dict(zip(VARS, a)))
for k in B:
    rD, rB = ratios(VD[k][0], k), ratios(mix(*VD[k], a), k)
    print(f'  b{k} (3h): Diego fijo {1 - rD.mean():.4f} -> receta {1 - rB.mean():.4f} | ' + ' '.join(f'{v}={1 - x:.3f}' for v, x in zip(VARS, rB)))
print(f'  media b2+b3: {np.mean([1 - ratios(mix(*VD[k], a), k).mean() for k in B]):.4f}')

if args.out:
    D, O, E = combo(lambda m: avg(files(m, 'preds', '')))
    for m in sum(FAM_NAMES.values(), []) + args.ours + ([args.extra] if args.w_extra > 0 else []): print(f'    test {m}: {len(files(m, "preds", ""))} modelos full')
    P = mix(D, O, E, a); P[..., 0] = np.clip(P[..., 0], 0, 100)
    tte = np.load(os.path.join(DATA, 'test.npz'))['times'].astype(str)
    sample = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'))
    pos = {k: i for i, k in enumerate(tte)}; parts = sample['id'].str.split('_', expand=True)
    ti = parts[0].map(pos).values.astype(int); r = parts[1].astype(int).values; c = parts[2].astype(int).values
    sub = pd.DataFrame({'id': sample['id']})
    for k, v in enumerate(VARS): sub[v] = P[ti, r, c, k].round(3)
    assert len(sub) == len(sample) and not sub.isna().any().any()
    sub.to_csv(args.out, index=False)
    print('escrito', args.out, sub.shape, '| RH en [', sub.RH.min(), ',', sub.RH.max(), ']')
