"""Arnés de experimentos: GFS (17x13) -> WRF (70x35). Solo data oficial, solo horas pasadas del GFS.

Toda la data vive en la VRAM (se carga una vez); la RAM solo guarda índices y tiempos.

Uso (desde la raíz):
  .venv\\Scripts\\python train/exp.py --name base --base bias
  .venv\\Scripts\\python train/exp.py --queue train/colas/q1.txt     (una config por línea, un solo proceso)
- Valida con 4 bloques temporales de 14 días (margen de 2 días). "late" = media de los bloques 2 y 3
  (fin de mayo y junio, los más parecidos al test de jul-ago).
- Guarda el resumen en train/runs_v2.csv y las predicciones fuera de pliegue en train/oof/ (para el blend).
- Con --folds full entrena con todo el train y guarda la predicción de test en train/preds/<name>_s<seed>.npy
"""
import argparse, csv, gc, os, shlex, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
VARS = ['RH', 'T', 'U', 'V']
BLOCKS = ['2024-04-02', '2024-04-30', '2024-05-28', '2024-06-16']   # inicio de cada bloque de validación (14 días)
TEST_START = pd.Timestamp('2024-07-02')

p = argparse.ArgumentParser()
p.add_argument('--queue', default='', help='archivo con una configuración por línea (se corren en este mismo proceso)')
p.add_argument('--name', default='run'); p.add_argument('--base', default='bias', choices=['clim', 'bias'])
p.add_argument('--lags', type=int, default=3); p.add_argument('--lagset', default='', help='horas relativas a t, p. ej. "-6,-3,-2,-1,0,1,2,3,6" (positivas = horas futuras del GFS); reemplaza a --lags'); p.add_argument('--w', type=int, default=64)
p.add_argument('--nb', type=int, default=1); p.add_argument('--dnb', type=int, default=-1, help='bloques del decodificador (-1 = igual a nb)')
p.add_argument('--dil', type=int, default=0); p.add_argument('--hdec', type=int, default=0, help='armónicos de la hora en el decodificador')
p.add_argument('--glob', type=int, default=0, help='componentes PCA del campo GFS completo que modulan el decodificador (FiLM); 0 = sin rama global')
p.add_argument('--hl', type=float, default=0, help='vida media (días) del peso por cercanía temporal al bloque evaluado; 0 = sin pesos')
p.add_argument('--since', default='', help='descarta muestras de entrenamiento anteriores a esta fecha (YYYY-MM-DD)')
p.add_argument('--epochs', type=int, default=25)
p.add_argument('--arch', default='cnn', choices=['cnn', 'unet'], help='cnn = codificador en la grilla GFS; unet = U-Net en la grilla de 3 km')
p.add_argument('--ema', type=float, default=0, help='decaimiento del promedio exponencial de pesos (p. ej. 0.995); 0 = sin EMA')
p.add_argument('--lr', type=float, default=2e-3); p.add_argument('--wd', type=float, default=1e-4)
p.add_argument('--bs', type=int, default=64); p.add_argument('--seed', type=int, default=0)
p.add_argument('--stat', type=int, default=1, help='1 = relieve derivado (pendiente, rugosidad...)')
p.add_argument('--folds', default='0,1,2,3', help='índices de bloques, o "full" para entrenar con todo y predecir test')
p.add_argument('--save_weights', default='', help='con --folds full: ruta donde guardar state_dict y estadísticas')
args = p.parse_args()

# ---------- datos: train + test concatenados, todo en la GPU ----------
_tr, _te, st = (np.load(os.path.join(DATA, f)) for f in ['train.npz', 'test.npz', 'static.npz'])
ttr, tte = _tr['times'].astype(str), _te['times'].astype(str)
NTR = len(ttr); tall = np.concatenate([ttr, tte])
XG = torch.tensor(np.concatenate([_tr['X'], _te['X']]), dtype=torch.float32, device=dev)   # (Nall,17,13,4)
YG = torch.tensor(_tr['Y'], dtype=torch.float32, device=dev).permute(0, 3, 1, 2).contiguous()   # (Ntr,4,70,35)
dem = st['dem'].astype(np.float32)
glat, glon, wlat, wlon = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons']
del _tr, _te; gc.collect()

TSALL = pd.to_datetime(tall, format='%Y%m%d%H')
HALL = np.array([int(k[-2:]) for k in tall]); HG = torch.tensor(HALL, device=dev)

def lag_list(cfg):   # horas relativas a t (negativas = pasado, positivas = futuro)
    return [int(x) for x in cfg.lagset.split(',')] if cfg.lagset else list(range(-(cfg.lags - 1), 1))

def lag_index(lags):   # (Nall, len(lags)) índices de t+lag; si falta una hora se repite la actual
    pos = {k: i for i, k in enumerate(TSALL)}
    return torch.tensor([[pos.get(k + pd.Timedelta(hours=lag), i) for lag in lags]
                         for i, k in enumerate(TSALL)], device=dev)

LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
IG = F.grid_sample(XG.permute(0, 3, 1, 2), GRID.expand(len(XG), -1, -1, -1), align_corners=True)  # GFS interpolado (Nall,4,70,35)

def make_static(dem, full):
    d = torch.tensor(dem)[None, None]
    z = (d - d.mean()) / d.std()
    dy, dx = torch.gradient(z[0, 0], dim=(0, 1))
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)[None, None]
    lap = F.conv2d(F.pad(z, (1, 1, 1, 1), mode='replicate'), k)[0, 0]
    relief = (z - F.avg_pool2d(F.pad(z, (2, 2, 2, 2), mode='replicate'), 5, 1))[0, 0]
    ch = [z[0, 0], dx, dy, lap, relief, (dx ** 2 + dy ** 2).sqrt()] if full else [z[0, 0]]
    s = torch.stack(ch)[None]
    return ((s - s.mean((0, 2, 3), keepdim=True)) / (s.std((0, 2, 3), keepdim=True) + 1e-6)).to(dev)

# ---------- modelo ----------
class Res(nn.Module):
    def __init__(s, w, d=1): super().__init__(); s.a = nn.Conv2d(w, w, 3, padding=d, dilation=d); s.b = nn.Conv2d(w, w, 3, padding=1)
    def forward(s, x): return x + s.b(F.gelu(s.a(F.gelu(x))))

class Net(nn.Module):
    def __init__(s, cin, w, nb, stat, cfg):
        super().__init__()
        s.cfg = cfg; s.register_buffer('stat', stat)
        s.enc_in = nn.Conv2d(cin + 2, w, 3, padding=1); s.enc = nn.Sequential(*[Res(w) for _ in range(nb)])
        s.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        dnb = nb if cfg.dnb < 0 else cfg.dnb
        s.dec_in = nn.Conv2d(w + stat.shape[1] + 8 + 2 * cfg.hdec, w, 3, padding=1)
        s.dec = nn.Sequential(*[Res(w, [1, 2, 4][k % 3] if cfg.dil else 1) for k in range(dnb)])
        s.out = nn.Conv2d(w, 4, 1)
        if cfg.glob:   # FiLM: el estado global del GFS (+ hora) escala y desplaza los canales del decodificador
            s.film = nn.Sequential(nn.Linear(cfg.glob + 6, 128), nn.GELU(), nn.Linear(128, 2 * w))
            nn.init.zeros_(s.film[-1].weight); nn.init.zeros_(s.film[-1].bias)
    def forward(s, x, h, g=None):
        B = x.shape[0]; x = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = s.enc(s.enc_in(torch.cat([x, hh], 1)))
        f = F.grid_sample(f, GRID.expand(B, -1, -1, -1), align_corners=True)
        parts = [f, s.stat.expand(B, -1, -1, -1), s.static.expand(B, -1, -1, -1)]
        for k in range(1, s.cfg.hdec + 1):
            a = ang * k; parts.append(torch.stack([torch.sin(a), torch.cos(a)], 1)[..., None, None].expand(B, 2, 70, 35))
        f = F.gelu(s.dec_in(torch.cat(parts, 1)))
        if s.cfg.glob:
            harm = torch.cat([torch.stack([torch.sin(k * ang), torch.cos(k * ang)], 1) for k in (1, 2, 3)], 1)
            gam, bet = s.film(torch.cat([g, harm], 1)).chunk(2, 1)
            f = f * (1 + gam[..., None, None]) + bet[..., None, None]
        return s.out(s.dec(f))

# U-Net en la grilla de 3 km: el GFS (todas las horas de la ventana) se interpola a 70x35 y se procesa a alta resolución
class Blk(nn.Module):
    def __init__(s, ci, co):
        super().__init__()
        s.c1 = nn.Conv2d(ci, co, 3, padding=1); s.n1 = nn.GroupNorm(8, co)
        s.c2 = nn.Conv2d(co, co, 3, padding=1); s.n2 = nn.GroupNorm(8, co)
        s.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()
    def forward(s, x): return s.sk(x) + s.n2(s.c2(F.gelu(s.n1(s.c1(x)))))

class UNet(nn.Module):
    def __init__(s, cin, w, nb, stat, cfg):
        super().__init__()
        s.cfg = cfg; s.register_buffer('stat', stat)
        s.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        c0 = cin + 6 + stat.shape[1] + 8
        s.e1 = Blk(c0, w); s.e2 = Blk(w, 2 * w); s.e3 = Blk(2 * w, 4 * w); s.mid = Blk(4 * w, 4 * w)
        s.d3 = Blk(8 * w, 2 * w); s.d2 = Blk(4 * w, w); s.d1 = Blk(2 * w, w)
        s.out = nn.Conv2d(w, 4, 1)
    def forward(s, x, h, g=None):
        B = x.shape[0]; x = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        x = F.grid_sample(x, GRID.expand(B, -1, -1, -1), align_corners=True)
        ang = 2 * np.pi * h / 24
        harm = torch.cat([torch.stack([torch.sin(k * ang), torch.cos(k * ang)], 1) for k in (1, 2, 3)], 1)[..., None, None].expand(B, 6, 70, 35)
        x = torch.cat([x, harm, s.stat.expand(B, -1, -1, -1), s.static.expand(B, -1, -1, -1)], 1)
        down = lambda t: F.avg_pool2d(t, 2, ceil_mode=True)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode='bilinear', align_corners=False)
        e1 = s.e1(x); e2 = s.e2(down(e1)); e3 = s.e3(down(e2)); m = s.mid(down(e3))
        d3 = s.d3(torch.cat([up(m, e3), e3], 1)); d2 = s.d2(torch.cat([up(d3, e2), e2], 1)); d1 = s.d1(torch.cat([up(d2, e1), e1], 1))
        return s.out(d1)

# ---------- entrenamiento de un pliegue (índices sobre train+test concatenados) ----------
def run(cfg, tr_idx, ev_idx, center):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    if cfg.since:
        tr_idx = tr_idx[TSALL[tr_idx] >= pd.Timestamp(cfg.since)]
    tri = torch.tensor(tr_idx, device=dev)
    LAGS = lag_list(cfg); LI = lag_index(LAGS)
    mu = XG[tri].mean((0, 1, 2)); sd = XG[tri].std((0, 1, 2))
    XN = (XG - mu) / sd                                                              # se indexa por lotes: W = XN[LI[i]]
    if cfg.hl > 0:
        dd = np.abs((TSALL[tr_idx] - center).total_seconds().values) / 86400
        wts = torch.tensor(0.5 ** (dd / cfg.hl), dtype=torch.float32, device=dev)
    else:
        wts = torch.ones(len(tr_idx), device=dev)
    wfull = torch.zeros(len(XG), device=dev); wfull[tri] = wts / wts.mean()
    G = None; gstats = None
    if cfg.glob:   # PCA del campo GFS (ventana completa) ajustado solo con train
        flat = XN[LI].reshape(len(XN), -1)
        gm = flat[tri].mean(0)
        _, _, V = torch.pca_lowrank(flat[tri] - gm, q=cfg.glob, center=False)
        G = (flat - gm) @ V; gs = G[tri].std(0); G = G / gs; del flat
        gstats = (gm, V, gs)
    Htr = HG[tri]
    def wmean_by_hour(T):
        out = []
        for k in range(24):
            m = Htr == k; ww = wfull[tri][m].view(-1, 1, 1, 1)
            out.append((T[m] * ww).sum(0) / ww.sum())
        return torch.stack(out)
    if cfg.base == 'clim':
        off = wmean_by_hour(YG[tri]); base = lambda i: off[HG[i]]
    else:
        off = wmean_by_hour(YG[tri] - IG[tri]); base = lambda i: IG[i] + off[HG[i]]
    scale = ((YG[tri] - base(tri)) ** 2).mean((0, 2, 3)).sqrt().view(1, 4, 1, 1)   # RMSE por variable
    model = (UNet if cfg.arch == 'unet' else Net)(4 * len(LAGS), cfg.w, cfg.nb, make_static(dem, cfg.stat), cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    steps = cfg.epochs * (len(tr_idx) // cfg.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=steps, pct_start=0.1)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg.ema)) if cfg.ema > 0 else None
    net = model
    fwd = lambda i: net(XN[LI[i]], HG[i].float(), G[i] if G is not None else None)
    for ep in range(cfg.epochs):
        model.train(); perm = tri[torch.randperm(len(tri), device=dev)]
        for b in range(len(tri) // cfg.bs):
            i = perm[b * cfg.bs:(b + 1) * cfg.bs]
            with torch.autocast(dev, dtype=torch.bfloat16):
                out = fwd(i)
            err = ((out.float() - (YG[i] - base(i)) / scale) ** 2).mean((1, 2, 3))
            loss = (err * wfull[i]).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            if ema is not None: ema.update_parameters(model)
    if ema is not None: model = net = ema.module
    model.eval(); preds = []
    with torch.no_grad():
        idx = torch.tensor(ev_idx, device=dev)
        for b in range(0, len(idx), 256):
            i = idx[b:b + 256]
            with torch.autocast(dev, dtype=torch.bfloat16):
                out = fwd(i)
            preds.append(base(i) + out.float() * scale)
    extra = dict(mu=mu.cpu().numpy(), sd=sd.cpu().numpy(), off=off.cpu().numpy(), scale=scale.cpu().numpy(), base=cfg.base)
    if gstats is not None:
        extra.update(gm=gstats[0].cpu().numpy(), gV=gstats[1].cpu().numpy(), gs=gstats[2].cpu().numpy())
    return torch.cat(preds), model, extra          # (n,4,70,35) en la GPU

def score_gpu(pred, ytrue, cpred):   # todos (n,4,70,35)
    cr = ((cpred - ytrue) ** 2).mean((0, 2, 3)).sqrt(); r = ((pred - ytrue) ** 2).mean((0, 2, 3)).sqrt()
    rr = (r / cr).cpu().numpy(); return 1 - rr.mean(), rr

def main(cfg):
    if cfg.folds == 'full':
        pred, model, extra = run(cfg, np.arange(NTR), np.arange(NTR, len(tall)), TEST_START)
        os.makedirs(os.path.join(HERE, 'preds'), exist_ok=True)
        np.save(os.path.join(HERE, 'preds', f'{cfg.name}_s{cfg.seed}.npy'), pred.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32))
        if cfg.save_weights:
            torch.save({'state_dict': model.state_dict(), 'args': vars(cfg), **extra}, cfg.save_weights)
        print(f'== {cfg.name} s{cfg.seed}: test guardado {tuple(pred.shape)}', flush=True); return
    ts = TSALL[:NTR]; res = {}; t0 = time.time()
    os.makedirs(os.path.join(HERE, 'oof'), exist_ok=True)
    for f in [int(k) for k in cfg.folds.split(',')]:
        s0 = pd.Timestamp(BLOCKS[f]); va = (ts >= s0) & (ts < s0 + pd.Timedelta(days=14))
        gap = (ts >= s0 - pd.Timedelta(days=2)) & (ts < s0 + pd.Timedelta(days=16))
        tr_idx, va_idx = np.where(~gap)[0], np.where(va)[0]
        te_idx = np.arange(NTR, len(tall))   # el modelo de cada pliegue también predice test (se promedia luego)
        pall, model, _ = run(cfg, tr_idx, np.concatenate([va_idx, te_idx]), s0 + pd.Timedelta(days=7)); del model
        pred = pall[:len(va_idx)]
        os.makedirs(os.path.join(HERE, 'preds'), exist_ok=True)
        np.save(os.path.join(HERE, 'preds', f'{cfg.name}_s{cfg.seed}_f{f}.npy'), pall[len(va_idx):].permute(0, 2, 3, 1).cpu().numpy().astype(np.float32))
        del pall
        np.save(os.path.join(HERE, 'oof', f'{cfg.name}_s{cfg.seed}_b{f}.npy'), pred.permute(0, 2, 3, 1).cpu().numpy().astype(np.float16))
        tri = torch.tensor(tr_idx, device=dev); vai = torch.tensor(va_idx, device=dev)
        clim = torch.stack([YG[tri][HG[tri] == k].mean(0) for k in range(24)])      # referencia fija de la métrica
        res[f] = score_gpu(pred, YG[vai], clim[HG[vai]])
        print(f'{cfg.name} bloque {f} ({BLOCKS[f]}): {res[f][0]:.4f}  ' + ' '.join(f'{v}={1 - x:.3f}' for v, x in zip(VARS, res[f][1])), flush=True)
        del pred; torch.cuda.empty_cache()
    m = float(np.mean([r[0] for r in res.values()]))
    late = float(np.mean([res[f][0] for f in (2, 3) if f in res])) if any(f in res for f in (2, 3)) else float('nan')
    pv = 1 - np.mean([r[1] for r in res.values()], 0)
    print(f'== {cfg.name} s{cfg.seed}: media {m:.4f} | late {late:.4f} | ' + ' '.join(f'{v}={x:.3f}' for v, x in zip(VARS, pv)) + f' | {time.time() - t0:.0f}s', flush=True)
    path = os.path.join(HERE, 'runs_v2.csv'); new = not os.path.exists(path)
    with open(path, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new: w.writerow(['name', 'seed', 'mean', 'late', 'b0', 'b1', 'b2', 'b3', 'RH', 'T', 'U', 'V', 'config'])
        w.writerow([cfg.name, cfg.seed, round(m, 4), round(late, 4)] + [round(res[f][0], 4) if f in res else '' for f in range(4)]
                   + [round(x, 4) for x in pv] + [str({k: v for k, v in vars(cfg).items() if k != 'queue'})])

if __name__ == '__main__':
    if args.queue:
        lines = [l.strip() for l in open(args.queue, encoding='utf8') if l.strip() and not l.startswith('#')]
        for l in lines:
            cfg = p.parse_args(shlex.split(l))
            try:
                main(cfg)
            except Exception as e:   # una config rota no detiene la cola
                print(f'!! {cfg.name} falló: {type(e).__name__}: {e}', flush=True)
            torch.cuda.empty_cache()
    else:
        main(args)
