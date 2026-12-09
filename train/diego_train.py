"""Entrena UNA familia de Diego (resnet | cross | gru | ridge) con una semilla, usando su código tal cual (diego_lib.py).

Modos:
  --mode full          entrena con todo train.npz y predice test  -> train/preds/diego_<fam>_s<seed>.npy
  --mode val --block k entrena sin el bloque k (y su margen de 2 días, igual que exp.py) y predice el bloque
                       -> train/oof/diego_<fam>_s<seed>_b<k>.npy   (mismo formato que nuestros OOF)
Uso:  .venv\\Scripts\\python train/diego_train.py --fam resnet --seed 303 --mode full
"""
import argparse, csv, os, sys, time
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import diego_lib as D   # noqa: E402

BLOCKS = ['2024-04-02', '2024-04-30', '2024-05-28', '2024-06-16']
VARS = ['RH', 'T', 'U', 'V']
p = argparse.ArgumentParser()
p.add_argument('--fam', required=True, choices=['resnet', 'cross', 'gru', 'ridge'])
p.add_argument('--seed', type=int, default=42); p.add_argument('--width', type=int, default=72)
p.add_argument('--mode', default='full', choices=['full', 'val']); p.add_argument('--block', type=int, default=3)
p.add_argument('--epochs', type=int, default=D.EPOCHS); p.add_argument('--bs', type=int, default=64)
p.add_argument('--hl', type=float, default=0, help='>0: multiplica sus pesos por recencia 0.5**(|t-centro|/hl días)')
p.add_argument('--tag', default='', help='sufijo del nombre para variantes, p. ej. _hl45')
p.add_argument('--w00', type=float, default=1, help='multiplica el peso de las muestras de las 00 UTC (especialista para esa hora)')
p.add_argument('--mday', type=int, default=0, help='1 = agrega la memoria multi-día del GFS de ThermoUNetV3 (19 canales GFS a los sinópticos, '
               '10 en la malla WRF y 3 de cobertura a las variables de tiempo)')
args = p.parse_args()
t0 = time.time()

d = D.load_official_data(D.DATA_DIR)
Xtr, Ytr, ttr = d['Xtr_s2n'], d['Ytr'], np.asarray(d['ttr']).astype(str)
Xte, tte = d['Xte_s2n'], np.asarray(d['tte']).astype(str)
glat, glon, wlat, wlon, dem = d['glat_s2n'], d['glon'], d['wlat'], d['wlon'], d['dem']

if args.mode == 'full':
    trm = np.ones(len(ttr), bool); X_ev, t_ev = Xte, tte
else:
    ts = pd.to_datetime(ttr, format='%Y%m%d%H'); s0 = pd.Timestamp(BLOCKS[args.block])
    va = (ts >= s0) & (ts < s0 + pd.Timedelta(days=14))
    trm = ~((ts >= s0 - pd.Timedelta(days=2)) & (ts < s0 + pd.Timedelta(days=16)))
    X_ev, t_ev = Xtr[va], ttr[va]
X_trn, Y_trn, t_trn = Xtr[trm], Ytr[trm], ttr[trm]

# --- mismo pipeline que su celda 12 (validación) / celda 10 (final) ---
h_trn = D.hour_of(t_trn)
clim_trn = D.climatology(Y_trn, t_trn)
clim_rmse_trn = np.sqrt(((clim_trn[h_trn].astype(np.float64) - Y_trn.astype(np.float64)) ** 2).mean(axis=(0, 1, 2))).astype(np.float32)
sw = D.make_sample_weights_v2(X_trn, X_ev, mode='gentle_cs')
if args.hl > 0:   # recencia como en exp.py: centro = inicio del test (full) o mitad del bloque (val)
    center = pd.Timestamp('2024-07-02') if args.mode == 'full' else pd.Timestamp(BLOCKS[args.block]) + pd.Timedelta(days=7)
    dd = np.abs((pd.to_datetime(t_trn, format='%Y%m%d%H') - center).total_seconds().values) / 86400
    sw = sw * 0.5 ** (dd / args.hl); sw = (sw / sw.mean()).astype(np.float32)
if args.w00 != 1:
    assert args.tag, 'usa --tag para no mezclar con las semillas normales'
    sw = (sw * np.where(h_trn == 0, args.w00, 1.0)).astype(np.float32)
    print(f'[w00] 00 UTC x{args.w00}: {100 * sw[h_trn == 0].sum() / sw.sum():.1f} % del peso', flush=True)
W_trn, M_trn = D.build_windows_and_masks(D.add_gfs_phys_channels(X_trn), t_trn)
W_ev, M_ev = D.build_windows_and_masks(D.add_gfs_phys_channels(X_ev), t_ev)
syn_trn, syn_ev = D.compute_synoptic_17x13(X_trn), D.compute_synoptic_17x13(X_ev)
topo_bank, sx_8, dz_dx, dz_dy, d_elev_gfs = D.build_topo_bank_compact(wlat, wlon, dem)
Xw_trn, w0_trn, mu_w, sd_w = D.prepare_wrf_compact_v2(W_trn, M_trn, syn_trn, glat, glon, wlat, wlon, sx_8, dz_dx, dz_dy)
Xw_ev, w0_ev, _, _ = D.prepare_wrf_compact_v2(W_ev, M_ev, syn_ev, glat, glon, wlat, wlon, sx_8, dz_dx, dz_dy, mu_w, sd_w)
yb_trn, yb_ev = D.build_gfs_base_v2(w0_trn, d_elev_gfs), D.build_gfs_base_v2(w0_ev, d_elev_gfs)
tf_trn, tf_ev = D.build_time_features_compact(t_trn, M_trn), D.build_time_features_compact(t_ev, M_ev)
if args.mday:   # memoria multi-día de ThermoUNetV3 (causal, calculada sobre train + test en orden temporal)
    assert args.tag, 'usa --tag para no mezclar con las semillas normales'
    sys.path.insert(0, os.path.join(HERE, 'v3')); import v3_common as C3   # noqa: E402
    t_all = np.concatenate([ttr, tte]); mg_all, cov_all = C3.compute_multiday_gfs_features(D.add_gfs_phys_channels(np.concatenate([Xtr, Xte], 0)), t_all)
    mw_all = np.transpose(D.bilinear_interp_s2n(mg_all[..., [0, 1, 4, 5, 6, 7, 8, 13, 14, 15]], glat, glon, wlat, wlon), (0, 3, 1, 2)).astype(np.float32)
    i_trn = np.where(trm)[0]; i_ev = len(ttr) + np.arange(len(tte)) if args.mode == 'full' else np.where(va)[0]
    mu = mw_all[i_trn].mean((0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32); sd = mw_all[i_trn].std((0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Xw_trn = np.concatenate([Xw_trn, (mw_all[i_trn] - mu) / sd], 1).astype(np.float32); Xw_ev = np.concatenate([Xw_ev, (mw_all[i_ev] - mu) / sd], 1).astype(np.float32)
    syn_trn = np.concatenate([syn_trn, mg_all[i_trn]], -1).astype(np.float32); syn_ev = np.concatenate([syn_ev, mg_all[i_ev]], -1).astype(np.float32)
    tf_trn = np.concatenate([tf_trn, cov_all[i_trn]], 1).astype(np.float32); tf_ev = np.concatenate([tf_ev, cov_all[i_ev]], 1).astype(np.float32)
    del mw_all, mg_all
    print(f'[mday] Xw {Xw_trn.shape[1]} canales | syn {syn_trn.shape[-1]} | tiempo {tf_trn.shape[1]}', flush=True)
grid_t = torch.tensor(D.make_grid_sample_coords(glat, glon, wlat, wlon), dtype=torch.float32, device=D.DEV)
topo_t = torch.tensor(topo_bank[None], dtype=torch.float32, device=D.DEV)

if args.fam == 'ridge':
    pred = D.DirectGfsRidge(n_pca=16).fit(W_trn, M_trn, Xw_trn, t_trn, Y_trn, yb_trn, sw).predict(W_ev, M_ev, Xw_ev, t_ev, yb_ev)
else:
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    m, st_m = D.train_v2_model(args.fam, W_trn, M_trn, syn_trn, Xw_trn, yb_trn, tf_trn, Y_trn, sw, clim_rmse_trn,
                               grid_t, topo_t, loss_mode='ema_rmse', seed=args.seed, epochs=args.epochs, width=args.width,
                               batch_size=args.bs)
    pred = D.predict_v2_model(m, st_m, W_ev, M_ev, syn_ev, Xw_ev, yb_ev, tf_ev, grid_t, topo_t)
pred = np.asarray(pred, dtype=np.float32)
pred[..., 0] = np.clip(pred[..., 0], 0, 100)
name = f'diego_{args.fam}{args.tag}_s{args.seed}'

if args.mode == 'full':
    os.makedirs(os.path.join(HERE, 'preds'), exist_ok=True)
    np.save(os.path.join(HERE, 'preds', f'{name}.npy'), pred)
    print(f'== {name} full: test {pred.shape} | {time.time() - t0:.0f}s', flush=True)
else:
    os.makedirs(os.path.join(HERE, 'oof'), exist_ok=True)
    np.save(os.path.join(HERE, 'oof', f'{name}_b{args.block}.npy'), pred)
    h = D.hour_of(ttr); clim = np.stack([Ytr[trm][h[trm] == k].mean(0) for k in range(24)])   # misma referencia que exp.py
    Yv = Ytr[np.isin(ttr, t_ev)]   # t_ev está en el mismo orden que ttr
    hv = D.hour_of(t_ev)
    r = np.sqrt(((pred - Yv) ** 2).mean((0, 1, 2))); c = np.sqrt(((clim[hv] - Yv) ** 2).mean((0, 1, 2)))
    sc = 1 - (r / c).mean(); m3 = hv % 3 == 0
    r3 = np.sqrt(((pred[m3] - Yv[m3]) ** 2).mean((0, 1, 2))); c3 = np.sqrt(((clim[hv[m3]] - Yv[m3]) ** 2).mean((0, 1, 2)))
    print(f'== {name} bloque {args.block}: {sc:.4f} (3h: {1 - (r3 / c3).mean():.4f}) | '
          + ' '.join(f'{v}={1 - x:.3f}' for v, x in zip(VARS, r / c)) + f' | {time.time() - t0:.0f}s', flush=True)
    path = os.path.join(HERE, 'runs_v2.csv')
    with open(path, 'a', newline='') as fh:
        csv.writer(fh).writerow([f'diego_{args.fam}{args.tag}', args.seed, '', '', '', '', round(sc, 4) if args.block == 2 else '',
                                 round(sc, 4) if args.block == 3 else ''] + [round(1 - x, 4) for x in r / c] + [str(vars(args))])
