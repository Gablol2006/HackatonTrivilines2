"""Modelo lineal (PCA del campo GFS completo + ridge por píxel) sobre la anomalía de la climatología horaria.
Corre en CPU. Mismos bloques de validación que exp.py; guarda OOF en train/oof/ y test en train/preds/.

Uso:  .venv\\Scripts\\python train/ridge.py --name ridge --pcs 64 --lam 100
"""
import argparse, csv, os, time
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')
BLOCKS = ['2024-04-02', '2024-04-30', '2024-05-28', '2024-06-16']; TEST_START = pd.Timestamp('2024-07-02')
VARS = ['RH', 'T', 'U', 'V']
p = argparse.ArgumentParser()
p.add_argument('--name', default='ridge'); p.add_argument('--pcs', type=int, default=64); p.add_argument('--lam', type=float, default=100)
p.add_argument('--lags', type=int, default=3); p.add_argument('--lagset', default='', help='horas relativas a t (positivas = futuro); reemplaza a --lags'); p.add_argument('--hl', type=float, default=0); p.add_argument('--since', default='')
p.add_argument('--threads', type=int, default=8); p.add_argument('--dev', default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--folds', default='0,1,2,3')
args = p.parse_args()
torch.set_num_threads(args.threads); torch.manual_seed(0)

tr, te = np.load(os.path.join(DATA, 'train.npz')), np.load(os.path.join(DATA, 'test.npz'))
Xtr, Ytr, ttr = tr['X'].astype(np.float32), tr['Y'].astype(np.float32), tr['times'].astype(str)
Xte, tte = te['X'].astype(np.float32), te['times'].astype(str)

def windows(X, t, L):
    lags = [int(x) for x in args.lagset.split(',')] if args.lagset else list(range(-(L - 1), 1))
    ts = pd.to_datetime(t, format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            out[i, j] = X[pos.get(k + pd.Timedelta(hours=lag), i)]
    return out.reshape(len(X), -1)
hour = lambda t: np.array([int(k[-2:]) for k in t])

def fit_predict(tr_idx, ev_idx, Xall, Yall, tall, center):
    ts = pd.to_datetime(tall, format='%Y%m%d%H'); h = hour(tall)
    if args.since: tr_idx = tr_idx[ts[tr_idx] >= pd.Timestamp(args.since)]
    w = 0.5 ** (np.abs((ts[tr_idx] - center).total_seconds().values) / 86400 / args.hl) if args.hl > 0 else np.ones(len(tr_idx))
    d = args.dev
    w = torch.tensor(w / w.mean(), dtype=torch.float32, device=d)
    Yg = torch.tensor(Yall[tr_idx], device=d); ht = torch.tensor(h, device=d); tri = torch.tensor(tr_idx, device=d)
    clim = torch.stack([(Yg[ht[tri] == k] * w[ht[tri] == k][:, None, None, None]).sum(0) / w[ht[tri] == k].sum() for k in range(24)])
    Fx = torch.tensor(windows(Xall, tall, args.lags), device=d)
    mu, sd = Fx[tr_idx].mean(0), Fx[tr_idx].std(0) + 1e-6; Fx = (Fx - mu) / sd
    _, _, V = torch.pca_lowrank(Fx[tr_idx], q=args.pcs, center=False)
    Z = Fx @ V; Z = Z / Z[tr_idx].std(0)
    hh = ht.float() * 2 * np.pi / 24
    Z = torch.cat([Z] + [f(k * hh)[:, None] for k in (1, 2, 3) for f in (torch.sin, torch.cos)] + [torch.ones(len(Z), 1, device=d)], 1)
    A = (Yg - clim[ht[tri]]).reshape(len(tr_idx), -1); del Yg
    sw = w.sqrt()[:, None]; Zt = Z[tri] * sw
    Wt = torch.linalg.solve(Zt.T @ Zt + args.lam * torch.eye(Z.shape[1], device=d), Zt.T @ (A * sw))
    ev = torch.tensor(ev_idx, device=d)
    return ((Z[ev] @ Wt).reshape(-1, 70, 35, 4) + clim[ht[ev]]).cpu().numpy()

def score(pred, true, clim_pred):
    cr = np.sqrt(((clim_pred - true) ** 2).mean((0, 1, 2))); r = np.sqrt(((pred - true) ** 2).mean((0, 1, 2)))
    return 1 - (r / cr).mean(), r / cr

if args.folds == 'full':
    Xall = np.concatenate([Xtr, Xte]); tall = np.concatenate([ttr, tte])
    Yall = np.concatenate([Ytr, np.zeros((len(Xte),) + Ytr.shape[1:], np.float32)])
    pred = fit_predict(np.arange(len(Xtr)), np.arange(len(Xtr), len(Xall)), Xall, Yall, tall, TEST_START)
    os.makedirs(os.path.join(HERE, 'preds'), exist_ok=True)
    np.save(os.path.join(HERE, 'preds', f'{args.name}_s0.npy'), pred.astype(np.float32)); print('guardado', pred.shape); raise SystemExit

ts = pd.to_datetime(ttr, format='%Y%m%d%H'); h = hour(ttr); res = {}; t0 = time.time()
os.makedirs(os.path.join(HERE, 'oof'), exist_ok=True)
for f in [int(k) for k in args.folds.split(',')]:
    s0 = pd.Timestamp(BLOCKS[f]); va = (ts >= s0) & (ts < s0 + pd.Timedelta(days=14))
    gap = (ts >= s0 - pd.Timedelta(days=2)) & (ts < s0 + pd.Timedelta(days=16))
    tr_idx, va_idx = np.where(~gap)[0], np.where(va)[0]
    XA = np.concatenate([Xtr, Xte]); TA = np.concatenate([ttr, tte])   # el modelo de cada pliegue también predice test
    YA = np.concatenate([Ytr, np.zeros((len(Xte),) + Ytr.shape[1:], np.float32)])
    pall = fit_predict(tr_idx, np.concatenate([va_idx, np.arange(len(Xtr), len(XA))]), XA, YA, TA, s0 + pd.Timedelta(days=7))
    pred = pall[:len(va_idx)]; del YA
    os.makedirs(os.path.join(HERE, 'preds'), exist_ok=True)
    np.save(os.path.join(HERE, 'preds', f'{args.name}_s0_f{f}.npy'), pall[len(va_idx):].astype(np.float32)); del pall
    np.save(os.path.join(HERE, 'oof', f'{args.name}_s0_b{f}.npy'), pred.astype(np.float16))
    clim = np.stack([Ytr[tr_idx][h[tr_idx] == k].mean(0) for k in range(24)])
    res[f] = score(pred, Ytr[va_idx], clim[h[va_idx]])
m = float(np.mean([r[0] for r in res.values()])); late = float(np.mean([res[f][0] for f in (2, 3) if f in res]))
pv = 1 - np.mean([r[1] for r in res.values()], 0)
print(f'== {args.name}: media {m:.4f} | late {late:.4f} | ' + ' '.join(f'{v}={x:.3f}' for v, x in zip(VARS, pv)) + f' | {time.time() - t0:.0f}s', flush=True)
path = os.path.join(HERE, 'runs_v2.csv'); new = not os.path.exists(path)
with open(path, 'a', newline='') as fh:
    wr = csv.writer(fh)
    if new: wr.writerow(['name', 'seed', 'mean', 'late', 'b0', 'b1', 'b2', 'b3', 'RH', 'T', 'U', 'V', 'config'])
    wr.writerow([args.name, 0, round(m, 4), round(late, 4)] + [round(res[f][0], 4) if f in res else '' for f in range(4)]
                + [round(x, 4) for x in pv] + [str(vars(args))])
