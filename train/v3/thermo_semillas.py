"""Semillas extra de AndesMultiDayThermoUNetV3 de Diego (train/v3/v3_step3_thermo_unet.py, modelo sin cambios).

Uso:  .venv/Scripts/python.exe train/v3/thermo_semillas.py --val 303 404 505 --full 404 505 606 707 808
Guarda train/oof/thermo_unet_v3_s{s}_b{k}.npy (validación, bloques 2 y 3) y train/preds/thermo_unet_v3_s{s}.npy (todo el train);
salta las semillas que ya existen. Mismo protocolo de validación que v3_common.py.
"""
import argparse, gc, os, re, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v3_step3_thermo_unet as T  # noqa: E402
C, D, WEXP = T.C, T.D, T.WEXP

p = argparse.ArgumentParser()
p.add_argument('--val', type=int, nargs='*', default=[])
p.add_argument('--full', type=int, nargs='*', default=[])
p.add_argument('--blocks', type=int, nargs='*', default=[3, 2])
p.add_argument('--epochs', type=int, default=35)
p.add_argument('--tag', default='', help='sufijo del nombre para variantes de entrenamiento, p. ej. _e50')
p.add_argument('--cs', default='gentle', choices=['gentle', 'strong'], help='strong = pesos por parecido al periodo a predecir más fuertes que los de Diego')
p.add_argument('--wvar', type=float, nargs=4, default=[1, 1, 1, 1], help='peso de RH, T, U, V en la pérdida (0 0 1 1 = solo viento)')
p.add_argument('--ddw', type=float, default=0.12, choices=[0, 0.12], help='peso de la pérdida del punto de rocío (0 = sin ella)')
p.add_argument('--m240', type=int, default=0, help='1 = agrega memoria de 10 días del GFS (media causal de 240 h de RH, T, e, dd y anomalía de RH y T)')
p.add_argument('--pseudo', type=float, default=0, help='>0 = agrega las horas a predecir (múltiplo de 3) con la predicción del blend como etiqueta '
               '(train/pseudo/teacher_b{k}.npy en validación, teacher_test.npy en full); valor = peso por muestra relativo al peso medio del train')
p.add_argument('--w00', type=float, default=1, help='multiplica el peso de las muestras de la hora --hora del train (especialista para esa hora)')
p.add_argument('--hora', type=int, default=0, help='hora UTC que pondera --w00 (por defecto 00)')
a = p.parse_args()
NM = 'thermo_unet_v3' + a.tag
assert not (a.pseudo or a.w00 != 1) or a.tag, 'usa --tag para no mezclar con las semillas normales'


def peso_00(pack, t_trn):
    hh = np.array([int(x[-2:]) for x in t_trn]); assert len(hh) == len(pack['sw'])
    pack['sw'] = (pack['sw'] * np.where(hh == a.hora, a.w00, 1.0)).astype(np.float32)
    print(f'  [w00] muestras de las {a.hora:02d} UTC x{a.w00}: {100 * pack["sw"][hh == a.hora].sum() / pack["sw"].sum():.1f} % del peso', flush=True)
PSEUDO = os.path.join(os.path.dirname(HERE), 'pseudo')


def add_pseudo(pack, Yp, sel, wrel):
    """Pseudo-etiquetas: suma al entrenamiento las muestras a predecir sel con etiqueta Yp (predicción del blend)."""
    assert int(sel.sum()) == len(Yp), (int(sel.sum()), Yp.shape)
    for kk in ('Xg', 'M', 'mg', 'Syn', 'Xw', 'mw', 'yb', 'dd_inv', 'tf'):   # de a una para no duplicar toda la RAM
        pack[kk + '_trn'] = np.concatenate([pack[kk + '_trn'], pack[kk + '_ev'][sel]], 0); gc.collect()
    Yp = Yp.astype(np.float32).copy(); Yp[..., 0] = np.clip(Yp[..., 0], 0, 100)
    n0 = len(pack['Y_trn'])
    pack['dd_true_trn'] = np.concatenate([pack['dd_true_trn'], T.compute_dd_from_rh_t(Yp[..., 0], Yp[..., 1])], 0)
    pack['Y_trn'] = np.concatenate([pack['Y_trn'], Yp], 0)
    pack['sw'] = np.concatenate([pack['sw'], np.full(len(Yp), wrel * pack['sw'].mean(), np.float32)], 0).astype(np.float32)
    print(f'  [pseudo] {n0} muestras reales + {len(Yp)} pseudo (peso {wrel} x medio; '
          f'{100 * pack["sw"][n0:].sum() / pack["sw"].sum():.1f} % del peso total)', flush=True)
oof = lambda s, k: os.path.join(C.OUT_OOF, f'{NM}_s{s}_b{k}.npy')
full = lambda s: os.path.join(C.OUT_PREDS, f'{NM}_s{s}.npy')

# ---- variantes de entrenamiento (el modelo de Diego no cambia) ----
if a.cs == 'strong':
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    def _pesos_fuertes(X_src, X_tgt, mode='strong'):   # como gentle_cs de Diego, pero potencia 0.5, rango [0.4, 2.5] y 70 % del peso
        f = lambda X: X[..., [0, 2, 3]].mean(axis=(1, 2), dtype=np.float64)
        Fs, Ft = f(X_src), f(X_tgt); Fz = StandardScaler().fit_transform(np.vstack([Fs, Ft]))
        clf = LogisticRegression(C=0.05, max_iter=500, random_state=42).fit(Fz, np.r_[np.zeros(len(Fs)), np.ones(len(Ft))])
        pr = np.clip(clf.predict_proba(Fz[:len(Fs)])[:, 1], 1e-3, 1 - 1e-3)
        wcs = np.clip((pr / (1 - pr) * len(Fs) / len(Ft)) ** 0.5, 0.4, 2.5); wcs /= wcs.mean()
        wl = np.linspace(0.55, 1.45, len(Fs)); wl /= wl.mean()
        w = 0.7 * wcs + 0.3 * wl; w /= w.mean()
        print(f'  [strong_cs] pesos min={w.min():.2f} p50={np.median(w):.2f} max={w.max():.2f} ESS={w.sum() ** 2 / (w ** 2).sum() / len(w) * 100:.1f}%', flush=True)
        return w.astype(np.float32)
    D.make_sample_weights_v2 = _pesos_fuertes
if a.wvar != [1, 1, 1, 1] or a.ddw != 0.12:
    WV = torch.tensor(a.wvar, dtype=torch.float32)
    class _MetricW(D.V2MetricLoss):   # misma pérdida de Diego, con peso por variable
        def __init__(s, clim_rmse, mode='ema_rmse'):
            super().__init__(clim_rmse, mode); s.register_buffer('wv', WV.clone())
        def forward(s, pred, yt, wb):
            sq = (pred.float() - yt) ** 2; wn = wb / (wb.sum() + 1e-8)
            mse = (sq.mean(dim=(1, 2)) * wn[:, None]).sum(dim=0)
            if s.training:
                with torch.no_grad(): s.ema_rmse.mul_(0.98).add_(torch.sqrt(mse.detach() + 1e-6), alpha=0.02)
            ref = torch.clamp(s.ema_rmse, min=0.25 * s.clim_rmse, max=1.20 * s.clim_rmse)
            main = (s.wv * mse / (2.0 * s.clim_rmse * ref)).sum() / s.wv.sum()
            on = (s.wv > 0).float(); dn = (pred.float() - yt) / s.grad_scale * on.view(1, 1, 1, 4); kk = 4.0 / float(on.sum())
            return main + 0.025 * kk * ((dn[:, 1:] - dn[:, :-1]).abs().mean() + (dn[:, :, 1:] - dn[:, :, :-1]).abs().mean())
    class _ThermoLossW(T.ThermoV3Loss):
        def __init__(s, clim_rmse):
            super().__init__(clim_rmse); s.main = _MetricW(clim_rmse)
        def forward(s, pred_4, dd_pred, yt_4, dd_true, wb):
            return s.main(pred_4, yt_4, wb) if a.ddw == 0 else super().forward(pred_4, dd_pred, yt_4, dd_true, wb)
    T.ThermoV3Loss = _ThermoLossW
print(f'variante: {NM} | cs={a.cs} | wvar={a.wvar} | ddw={a.ddw} | épocas={a.epochs} | pseudo={a.pseudo} | w00={a.w00} hora={a.hora}', flush=True)

t0 = time.time()
d_off = D.load_official_data(C.DATA)
Xtr, Ytr, ttr = d_off['Xtr_s2n'], d_off['Ytr'], np.asarray(d_off['ttr']).astype(str)
Xte, tte = d_off['Xte_s2n'], np.asarray(d_off['tte']).astype(str)
glat, glon, wlat, wlon, dem = d_off['glat_s2n'], d_off['glon'], d_off['wlat'], d_off['wlon'], d_off['dem']
B = C.build_eval_blocks(Ytr, ttr)
topo_bank, sx_8, dz_dx, dz_dy, d_elev_gfs = D.build_topo_bank_compact(wlat, wlon, dem)
sx_radii, d2xy = WEXP.compute_sx_radii_and_d2xy(dem)
topo_bank15 = np.concatenate([topo_bank, d2xy[None]], axis=0).astype(np.float32)
grid_t = torch.tensor(D.make_grid_sample_coords(glat, glon, wlat, wlon), dtype=torch.float32, device=D.DEV)
topo_t = torch.tensor(topo_bank15[None], dtype=torch.float32, device=D.DEV)
X_phys_all = D.add_gfs_phys_channels(np.concatenate([Xtr, Xte], axis=0))
t_all = np.concatenate([ttr, tte], axis=0)
mday_gfs_all, cov_all = C.compute_multiday_gfs_features(X_phys_all, t_all)
mday_wrf_all = D.bilinear_interp_s2n(mday_gfs_all[..., [0, 1, 4, 5, 6, 7, 8, 13, 14, 15]], glat, glon, wlat, wlon)
if a.m240:   # 6 canales extra al final de la memoria multi-día (los índices que usa el resto del modelo no cambian)
    import pandas as pd
    tsa = pd.to_datetime(np.asarray(t_all).astype(str), format='%Y%m%d%H'); hr = np.round((tsa - tsa.min()).total_seconds().values / 3600).astype(np.int64)
    Xs = X_phys_all[..., [0, 1, 5, 6]].astype(np.float64); dense = np.zeros((hr.max() + 1,) + Xs.shape[1:]); pres = np.zeros(hr.max() + 1)
    dense[hr] = Xs; pres[hr] = 1
    cs_ = np.concatenate([np.zeros((1,) + Xs.shape[1:]), np.cumsum(dense, 0)]); cp_ = np.r_[0.0, np.cumsum(pres)]
    lo = np.maximum(0, hr - 240); cnt = cp_[hr] - cp_[lo]
    m240 = (cs_[hr] - cs_[lo]) / np.maximum(cnt, 1)[:, None, None, None]; m240[cnt < 1] = Xs[cnt < 1]
    extra = np.concatenate([m240, Xs[..., :2] - m240[..., :2]], -1).astype(np.float32)
    mday_gfs_all = np.concatenate([mday_gfs_all, extra], -1); print('memoria 10 días: mday_gfs', mday_gfs_all.shape, flush=True)
del X_phys_all; gc.collect()
ntr = len(Xtr)
print(f'features listas en {time.time() - t0:.0f}s', flush=True)

for k in a.blocks:
    need = [s for s in a.val if not os.path.exists(oof(s, k))]
    if not need: continue
    pack = T.prepare_v3_split(d_off, mday_gfs_all, mday_wrf_all, cov_all, np.where(B[k]['tr_mask'])[0], B[k]['idx'], B[k]['tr_mask'],
                              Xtr[B[k]['va_mask']], ttr[B[k]['va_mask']], sx_radii, topo_bank15, sx_8, dz_dx, dz_dy, d_elev_gfs, grid_t, topo_t)
    if a.w00 != 1: peso_00(pack, ttr[B[k]['tr_mask']])
    if a.pseudo: add_pseudo(pack, np.load(os.path.join(PSEUDO, f'teacher_b{k}.npy')), B[k]['m3'], a.pseudo)
    for s in need:
        t1 = time.time()
        pr = T.train_and_eval_v3(pack, seed=s, epochs=a.epochs)
        np.save(oof(s, k), pr)
        sc, pv = C.eval_3h(pr, B[k])
        print(f'== {NM}_s{s} bloque {k}: {sc:.4f} | ' + ' '.join(f'{v}={x:.3f}' for v, x in zip(C.VARS, pv)) + f' | {time.time() - t1:.0f}s', flush=True)
    del pack; gc.collect(); torch.cuda.empty_cache()
    have = sorted(int(m.group(1)) for m in (re.fullmatch(rf'{NM}_s(\d+)_b{k}\.npy', f) for f in os.listdir(C.OUT_OOF)) if m)
    sc, pv = C.eval_3h(np.mean([np.load(oof(s, k)) for s in have], 0), B[k])
    print(f'== promedio {NM} b{k} ({len(have)} semillas {have}): {sc:.4f} | ' + ' '.join(f'{v}={x:.3f}' for v, x in zip(C.VARS, pv)), flush=True)

need_f = [s for s in a.full if not os.path.exists(full(s))]
if need_f:
    pack_f = T.prepare_v3_split(d_off, mday_gfs_all, mday_wrf_all, cov_all, np.arange(ntr), np.arange(ntr, len(t_all)), np.ones(ntr, dtype=bool),
                                Xte, tte, sx_radii, topo_bank15, sx_8, dz_dx, dz_dy, d_elev_gfs, grid_t, topo_t)
    if a.w00 != 1: peso_00(pack_f, ttr)
    if a.pseudo: add_pseudo(pack_f, np.load(os.path.join(PSEUDO, 'teacher_test.npy')), np.array([int(x[-2:]) % 3 == 0 for x in tte]), a.pseudo)
    for s in need_f:
        t1 = time.time()
        pr = T.train_and_eval_v3(pack_f, seed=s, epochs=a.epochs)
        np.save(full(s), pr)
        print(f'== {NM}_s{s} full: test {pr.shape} | {time.time() - t1:.0f}s', flush=True)
print(f'fin en {time.time() - t0:.0f}s', flush=True)
