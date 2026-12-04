"""Código de Diego (submission_notebook.ipynb, celdas 2, 4 y 6) como módulo importable.
No modificar la lógica: se usa tal cual para entrenar sus familias con otras semillas y bloques.
"""
import csv, gc, glob, json, os, time
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def find_file(name):
    hits = (
        glob.glob(f'/kaggle/input/**/{name}', recursive=True)
        + glob.glob(f'../data/**/{name}', recursive=True)
        + glob.glob(f'data/**/{name}', recursive=True)
        + glob.glob(f'**/{name}', recursive=True)
    )
    assert hits, f'No se encontro {name}'
    return Path(hits[0])

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
QUICK = os.environ.get('QUICK') == '1'
EPOCHS = 2 if QUICK else 30


"""
Ingenieria de datos y fisica atmosferica V2 (Compacta y Sin Fuga Estacional) — ChacraEscudo 3K
100% basado exclusivamente en los archivos oficiales de Kaggle:
  - data/train.npz
  - data/test.npz
  - data/static.npz
Prohibido usar datasets externos, APIs externas, priors sobre Y o flips espaciales.
"""
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent  # train/ -> raíz del repo
DATA_DIR = RAIZ / "data"
VARS = ["RH", "T", "U", "V"]
LAGS_V2 = (-9, -6, -3, -2, -1, 0, 1, 2, 3, 6, 9)
WINSTRAL_DIRS = [
    (1, 0),    # N
    (1, 1),    # NE
    (0, 1),    # E
    (-1, 1),   # SE
    (-1, 0),   # S
    (-1, -1),  # SW
    (0, -1),   # W
    (1, -1),   # NW
]


def hour_of(times):
    return np.array([int(str(k)[-2:]) for k in times], dtype=np.int64)


def load_official_data(data_dir=DATA_DIR):
    """Carga archivos oficiales y alinea GFS estrictamente Sur->Norte como WRF."""
    tr = np.load(Path(data_dir) / "train.npz")
    te = np.load(Path(data_dir) / "test.npz")
    st = np.load(Path(data_dir) / "static.npz")

    glat_s2n = st["gfs_lats"][::-1].astype(np.float32).copy()
    glon = st["gfs_lons"].astype(np.float32).copy()
    wlat = st["wrf_lats"].astype(np.float32).copy()
    wlon = st["wrf_lons"].astype(np.float32).copy()
    dem = st["dem"].astype(np.float32).copy()

    assert glat_s2n[0] < glat_s2n[-1], "glat_s2n debe ir de Sur a Norte"
    assert wlat[0] < wlat[-1], "wlat debe ir de Sur a Norte"
    assert glon[0] < glon[-1] and wlon[0] < wlon[-1], "longitudes deben ir de Oeste a Este"

    Xtr_s2n = tr["X"][:, ::-1, :, :].astype(np.float32).copy()
    Ytr = tr["Y"].astype(np.float32).copy()
    ttr = tr["times"].astype(str).copy()

    Xte_s2n = te["X"][:, ::-1, :, :].astype(np.float32).copy()
    tte = te["times"].astype(str).copy()

    return {
        "Xtr_s2n": Xtr_s2n,
        "Ytr": Ytr,
        "ttr": ttr,
        "Xte_s2n": Xte_s2n,
        "tte": tte,
        "glat_s2n": glat_s2n,
        "glon": glon,
        "wlat": wlat,
        "wlon": wlon,
        "dem": dem,
    }


def climatology(Y, times):
    h = hour_of(times)
    return np.stack([Y[h == k].mean(axis=0, dtype=np.float64) for k in range(24)], axis=0).astype(np.float32)


def compute_score(pred, true, clim_rmse_ref):
    pred_f64 = pred.astype(np.float64)
    true_f64 = true.astype(np.float64)
    rmse = np.sqrt(((pred_f64 - true_f64) ** 2).mean(axis=(0, 1, 2)))
    per_var_skill = 1.0 - rmse / clim_rmse_ref.astype(np.float64)
    score = float(per_var_skill.mean())
    return (
        score,
        {v: round(float(r), 4) for v, r in zip(VARS, rmse)},
        {v: round(float(s), 4) for v, s in zip(VARS, per_var_skill)},
    )


def add_gfs_phys_channels(X_s2n):
    """(N, 17, 13, 4) -> (N, 17, 13, 7): [RH, T, U, V, W, e_vap, dd]."""
    rh = np.clip(X_s2n[..., 0], 1.0, 100.0)
    t_k = X_s2n[..., 1]
    u = X_s2n[..., 2]
    v = X_s2n[..., 3]
    w = np.sqrt(u * u + v * v)
    t_c = t_k - 273.15
    es = 6.112 * np.exp(17.67 * t_c / np.maximum(t_c + 243.5, 50.0))
    e_vap = (rh / 100.0) * es
    gamma = np.log(np.maximum(rh / 100.0, 1e-4)) + 17.67 * t_c / np.maximum(t_c + 243.5, 50.0)
    td_c = 243.5 * gamma / np.maximum(17.67 - gamma, 1e-3)
    dd = np.maximum(0.0, t_c - td_c)
    return np.stack([rh, t_k, u, v, w, e_vap, dd], axis=-1).astype(np.float32)


def compute_synoptic_17x13(X_s2n):
    """
    Gradientes sinopticos reales sobre grilla 17x13 (Sur->Norte, Oeste->Este):
      d/dx (4), d/dy (4), divergencia (1), vorticidad relativa (1) -> (N, 17, 13, 10).
    """
    d_dx = np.gradient(X_s2n, axis=2)
    d_dy = np.gradient(X_s2n, axis=1)
    div = d_dx[..., 2:3] + d_dy[..., 3:4]
    vort = d_dx[..., 3:4] - d_dy[..., 2:3]
    return np.concatenate([d_dx, d_dy, div, vort], axis=-1).astype(np.float32)


def build_windows_and_masks(X_phys, times, lags=LAGS_V2):
    """
    Ventanas simetricas (N, len(lags), 17, 13, 7) y mascara de validez M_valid (N, len(lags))
    marcando 1.0 si el lag existe y 0.0 si fue imputado cerca de un hueco temporal.
    """
    ts = [datetime.strptime(str(k), "%Y%m%d%H") for k in times]
    pos = {k: i for i, k in enumerate(ts)}
    n = len(X_phys)
    n_lags = len(lags)
    out = np.empty((n, n_lags) + X_phys.shape[1:], dtype=np.float32)
    mask = np.zeros((n, n_lags), dtype=np.float32)

    for i, t in enumerate(ts):
        for j, lag in enumerate(lags):
            idx = pos.get(t + timedelta(hours=lag), None)
            if idx is not None:
                mask[i, j] = 1.0
                out[i, j] = X_phys[idx]
            else:
                mask[i, j] = 0.0
                if lag == 0:
                    out[i, j] = X_phys[i]
                else:
                    step = -1 if lag < 0 else 1
                    cur = lag - step
                    found = None
                    while cur != 0 and found is None:
                        found = pos.get(t + timedelta(hours=cur), None)
                        cur -= step
                    out[i, j] = X_phys[found if found is not None else i]
    return out, mask


def bilinear_interp_s2n(arr_gfs, glat_s2n, glon, wlat, wlon):
    """Interpola bilinealmente arreglos GFS Sur->Norte hacia grilla WRF (70x35)."""
    fi = np.interp(wlat, glat_s2n, np.arange(len(glat_s2n)))
    fj = np.interp(wlon, glon, np.arange(len(glon)))
    i0 = np.clip(np.floor(fi).astype(int), 0, len(glat_s2n) - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, len(glon) - 2)

    if arr_gfs.ndim == 5:
        di = (fi - i0)[None, None, :, None, None]
        dj = (fj - j0)[None, None, None, :, None]
        A = arr_gfs[:, :, i0][:, :, :, j0]
        B = arr_gfs[:, :, i0][:, :, :, j0 + 1]
        C = arr_gfs[:, :, i0 + 1][:, :, :, j0]
        D = arr_gfs[:, :, i0 + 1][:, :, :, j0 + 1]
    else:
        di = (fi - i0)[None, :, None, None]
        dj = (fj - j0)[None, None, :, None]
        A = arr_gfs[:, i0][:, :, j0]
        B = arr_gfs[:, i0][:, :, j0 + 1]
        C = arr_gfs[:, i0 + 1][:, :, j0]
        D = arr_gfs[:, i0 + 1][:, :, j0 + 1]
    return ((A * (1.0 - dj) + B * dj) * (1.0 - di) + (C * (1.0 - dj) + D * dj) * di).astype(np.float32)


def make_grid_sample_coords(glat_s2n, glon, wlat, wlon):
    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (LAT - glat_s2n[0]) / (glat_s2n[-1] - glat_s2n[0]) * 2.0 - 1.0
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0
    return np.stack([gx, gy], axis=-1)[None].astype(np.float32)


def _compute_winstral_sx(dem, max_pix=10):
    H, W = dem.shape
    rr, cc = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    sx_list = []
    for dr, dc in WINSTRAL_DIRS:
        step_m = 3000.0 * float(np.hypot(dr, dc))
        best = np.full((H, W), -1.0, dtype=np.float32)
        for d_pix in range(1, max_pix + 1):
            coords = np.stack([rr + d_pix * dr, cc + d_pix * dc], axis=0)
            dem_shift = map_coordinates(dem, coords, order=1, mode="nearest")
            ang = np.arctan((dem_shift - dem) / (d_pix * step_m)).astype(np.float32)
            best = np.maximum(best, ang)
        sx_list.append(best)
    return np.stack(sx_list, axis=0).astype(np.float32)


def build_topo_bank_compact(wlat, wlon, dem):
    """
    Banco topografico compacto V2 (14, 70, 35):
      0: dem_norm
      1: d_elev_gfs_norm (sigma=4.5)
      2..4: tpi1, tpi3, valley_pool
      5..9: dz_dx, dz_dy, slope, aspect_sin, aspect_cos
      10..11: curvaturas d2x, d2y
      12..13: lat_n, lon_n
    Nota: sx_8 se retorna por separado para usarse solo dinamicamente con el viento (U(t), V(t)).
    """
    dem_f = dem.astype(np.float32)
    dem_norm = (dem_f - float(dem_f.mean(dtype=np.float64))) / (float(dem_f.std(dtype=np.float64)) + 1e-6)

    dem_gfs = gaussian_filter(dem_f, sigma=4.5).astype(np.float32)
    d_elev_gfs = (dem_f - dem_gfs).astype(np.float32)
    d_elev_gfs_norm = d_elev_gfs / (float(d_elev_gfs.std(dtype=np.float64)) + 1e-6)

    tpi1 = (dem_f - gaussian_filter(dem_f, sigma=1.0)) / 100.0
    tpi3 = (dem_f - gaussian_filter(dem_f, sigma=3.0)) / 250.0
    valley_pool = np.maximum(0.0, -tpi3).astype(np.float32)

    dz_dy, dz_dx = np.gradient(dem_f, 3000.0)
    dz_dx = (dz_dx * 10.0).astype(np.float32)
    dz_dy = (dz_dy * 10.0).astype(np.float32)
    slope = np.hypot(dz_dx, dz_dy).astype(np.float32)
    aspect_sin = (dz_dx / (slope + 1e-4)).astype(np.float32)
    aspect_cos = (dz_dy / (slope + 1e-4)).astype(np.float32)

    dem_s1 = gaussian_filter(dem_f, sigma=1.0).astype(np.float32)
    g_y, g_x = np.gradient(dem_s1, 3000.0)
    d2y, _ = np.gradient(g_y, 3000.0)
    _, d2x = np.gradient(g_x, 3000.0)
    d2x = (d2x / (float(d2x.std(dtype=np.float64)) + 1e-9)).astype(np.float32)
    d2y = (d2y / (float(d2y.std(dtype=np.float64)) + 1e-9)).astype(np.float32)

    lat_n, lon_n = np.meshgrid(
        (wlat - float(wlat.mean(dtype=np.float64))) / (float(wlat.std(dtype=np.float64)) + 1e-6),
        (wlon - float(wlon.mean(dtype=np.float64))) / (float(wlon.std(dtype=np.float64)) + 1e-6),
        indexing="ij",
    )
    sx_8 = _compute_winstral_sx(dem_f, max_pix=10)

    topo_bank = np.stack(
        [
            dem_norm,
            d_elev_gfs_norm,
            tpi1,
            tpi3,
            valley_pool,
            dz_dx,
            dz_dy,
            slope,
            aspect_sin,
            aspect_cos,
            d2x,
            d2y,
            lat_n.astype(np.float32),
            lon_n.astype(np.float32),
        ],
        axis=0,
    ).astype(np.float32)
    return topo_bank, sx_8, dz_dx, dz_dy, d_elev_gfs


def compute_dynamic_winstral(u0, v0, w0, sx_8):
    up_num = np.zeros_like(u0, dtype=np.float32)
    up_den = np.full_like(u0, 1e-6, dtype=np.float32)
    dn_num = np.zeros_like(u0, dtype=np.float32)
    dn_den = np.full_like(u0, 1e-6, dtype=np.float32)
    w_safe = np.maximum(w0, 1e-4)

    for k, (dr, dc) in enumerate(WINSTRAL_DIRS):
        norm = float(np.hypot(dr, dc))
        ux = dc / norm
        uy = dr / norm
        dot = (u0 * ux + v0 * uy) / w_safe
        c_up = np.maximum(0.0, -dot) ** 2
        c_dn = np.maximum(0.0, dot) ** 2
        up_num += c_up * sx_8[k][None]
        up_den += c_up
        dn_num += c_dn * sx_8[k][None]
        dn_den += c_dn

    gate = np.tanh(w0 / 2.0).astype(np.float32)
    return ((up_num / up_den) * gate).astype(np.float32), ((dn_num / dn_den) * gate).astype(np.float32)


def prepare_wrf_compact_v2(
    W_gfs,
    M_valid,
    syn_17x13,
    glat_s2n,
    glon,
    wlat,
    wlon,
    sx_8,
    dz_dx,
    dz_dy,
    mu_w=None,
    sd_w=None,
):
    """
    Tensores dinamicos finos en grilla WRF (N, 41, 70, 35):
      - 7 ch: t0 fisico [RH, T, U, V, W, e_vap, dd]
      - 10 ch: gradientes sinopticos + div + vort
      - 19 ch: derivadas limpias ponderadas por mascara: d_m1(7), d_p1[:4](4), d_m3[:4](4), d_p3[:4](4)
      - 5 ch: interacciones viento-relieve (oro_uplift, oro_cross, oro_slope, upwind_sx, downwind_sx)
    """
    key_lags = (-3, -1, 0, 1, 3)
    key_idx = [LAGS_V2.index(lag) for lag in key_lags]
    W_key = bilinear_interp_s2n(W_gfs[:, key_idx], glat_s2n, glon, wlat, wlon)
    syn_wrf = bilinear_interp_s2n(syn_17x13, glat_s2n, glon, wlat, wlon)

    tm3, tm1, t0, tp1, tp3 = [W_key[:, i] for i in range(5)]
    m_m3 = M_valid[:, LAGS_V2.index(-3), None, None, None]
    m_m1 = M_valid[:, LAGS_V2.index(-1), None, None, None]
    m_p1 = M_valid[:, LAGS_V2.index(1), None, None, None]
    m_p3 = M_valid[:, LAGS_V2.index(3), None, None, None]

    d_m1 = (t0 - tm1) * m_m1
    d_p1 = (tp1[..., :4] - t0[..., :4]) * m_p1
    d_m3 = (t0[..., :4] - tm3[..., :4]) * m_m3
    d_p3 = (tp3[..., :4] - t0[..., :4]) * m_p3

    u0 = t0[..., 2]
    v0 = t0[..., 3]
    w0 = t0[..., 4]
    slope = np.hypot(dz_dx, dz_dy).astype(np.float32)
    oro_uplift = u0 * dz_dx[None] + v0 * dz_dy[None]
    oro_cross = u0 * dz_dy[None] - v0 * dz_dx[None]
    oro_slope = w0 * slope[None]
    upwind_sx, downwind_sx = compute_dynamic_winstral(u0, v0, w0, sx_8)

    raw = np.concatenate(
        [
            t0,
            syn_wrf,
            d_m1,
            d_p1,
            d_m3,
            d_p3,
            np.stack([oro_uplift, oro_cross, oro_slope, upwind_sx, downwind_sx], axis=-1),
        ],
        axis=-1,
    )
    raw = np.transpose(raw, (0, 3, 1, 2)).astype(np.float32)

    if mu_w is None:
        mu_w = raw.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
        sd_w = raw.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    norm = ((raw - mu_w) / sd_w).astype(np.float32)
    return norm, t0.astype(np.float32), mu_w, sd_w


def build_gfs_base_v2(W_wrf_t0, d_elev_gfs):
    base = W_wrf_t0[..., :4].copy()
    base[..., 1] -= 0.0065 * d_elev_gfs[None, :, :]
    return base.astype(np.float32)


def make_sample_weights_v2(X_src_s2n, X_tgt_s2n, mode="linear"):
    """
    Pesos suaves sin colapso de muestra efectiva:
      - 'linear': linspace(0.55, 1.45) normalizado a media 1.0 (exacto V1)
      - 'gentle_cs': usa SOLO [mean(RH), mean(U), mean(V)] con C=0.05 y potencia 0.25 en [0.75, 1.35],
                     mezclado 0.35 * w_cs + 0.65 * w_lin.
    """
    n = len(X_src_s2n)
    w_lin = np.linspace(0.55, 1.45, n, dtype=np.float64)
    w_lin = w_lin / w_lin.mean()
    if mode == "linear":
        return w_lin.astype(np.float32)

    if mode == "gentle_cs":
        def _feat3(X):
            return X[..., [0, 2, 3]].mean(axis=(1, 2), dtype=np.float64)

        F_src = _feat3(X_src_s2n)
        F_tgt = _feat3(X_tgt_s2n)
        F_all = np.vstack([F_src, F_tgt])
        y_dom = np.concatenate([np.zeros(len(F_src), dtype=np.int64), np.ones(len(F_tgt), dtype=np.int64)])
        F_z = StandardScaler().fit_transform(F_all)
        clf = LogisticRegression(C=0.05, max_iter=500, random_state=42)
        clf.fit(F_z, y_dom)
        p_src = np.clip(clf.predict_proba(F_z[: len(F_src)])[:, 1], 1e-3, 1.0 - 1e-3)
        ratio = (p_src / (1.0 - p_src)) * (len(F_src) / float(len(F_tgt)))
        w_cs = np.clip(ratio ** 0.25, 0.75, 1.35)
        w_cs = w_cs / w_cs.mean()
        w = 0.35 * w_cs + 0.65 * w_lin
        w = w / w.mean()
        ess = float((w.sum() ** 2) / (w ** 2).sum() / n)
        print(
            f"  [gentle_cs] pesos min={w.min():.2f}, p50={np.median(w):.2f}, max={w.max():.2f}, ESS={ess*100:.1f}%",
            flush=True,
        )
        return w.astype(np.float32)

    raise ValueError(f"Modo de pesos desconocido: {mode}")


def build_time_features_compact(times, M_valid):
    """(N, 10): 6 armonicos (k=1,2,3) + 2 ciclo 6h + is_eval_3h + M_valid.mean()."""
    h = hour_of(times).astype(np.float32)
    feats = []
    for k in (1, 2, 3):
        ang = 2.0 * np.pi * k * h / 24.0
        feats.append(np.sin(ang))
        feats.append(np.cos(ang))
    ang6 = 2.0 * np.pi * (h % 6.0) / 6.0
    feats.append(np.sin(ang6))
    feats.append(np.cos(ang6))
    feats.append(((h % 3) == 0).astype(np.float32))
    feats.append(M_valid.mean(axis=1).astype(np.float32))
    return np.stack(feats, axis=1).astype(np.float32)

"""
Arquitecturas compactas y rapidas V2 — ChacraEscudo 3K
Disenadas para maxima generalizacion sobre 2,599-2,935 horas (~220K-300K params, ~3s/epoca):
  - V2MetricLoss (soporta 'v1_rmse' y 'ema_rmse')
  - AndesDilatedResNetV2 (evolucion directa de RegFastAndesNet + Winstral + cabezas termo/viento)
  - AndesCrossAttnNet (atencion cruzada directa 2,450 celdas 3km <- 221 columnas GFS)
  - AndesTemporalGRU (encoder conv compartido por lag + BiGRU + bloque ASPP multi-escala)
  - DirectGfsRidge (Ridge ponderado directo sobre residuo Y - y_base)
Entrenamiento: BatchNorm2d + Dropout2d(0.12) + OneCycleLR(2.8e-3) + EMA(0.986).
"""
import gc
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA



def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class V2MetricLoss(nn.Module):
    def __init__(self, clim_rmse, mode="v1_rmse"):
        super().__init__()
        self.mode = mode
        cr = torch.as_tensor(clim_rmse, dtype=torch.float32).clamp(min=1e-4)
        self.register_buffer("clim_rmse", cr)
        self.register_buffer("ema_rmse", (0.65 * cr).clone())
        self.register_buffer("grad_scale", torch.tensor([15.0, 5.0, 3.0, 3.0], dtype=torch.float32).view(1, 1, 1, 4))

    def forward(self, pred, yt, wb):
        sq = (pred.float() - yt) ** 2
        w_norm = wb / (wb.sum() + 1e-8)
        mse_var = (sq.mean(dim=(1, 2)) * w_norm[:, None]).sum(dim=0)

        if self.mode == "v1_rmse":
            loss_main = (torch.sqrt(mse_var + 1e-6) / self.clim_rmse).mean()
        elif self.mode == "ema_rmse":
            if self.training:
                with torch.no_grad():
                    b_rmse = torch.sqrt(mse_var.detach() + 1e-6)
                    self.ema_rmse.mul_(0.98).add_(b_rmse, alpha=0.02)
            ref = torch.clamp(self.ema_rmse, min=0.25 * self.clim_rmse, max=1.20 * self.clim_rmse)
            loss_main = (mse_var / (2.0 * self.clim_rmse * ref)).mean()
        else:
            raise ValueError(f"Modo loss desconocido: {self.mode}")

        diff_n = (pred.float() - yt) / self.grad_scale
        dy = torch.abs(diff_n[:, 1:, :, :] - diff_n[:, :-1, :, :]).mean()
        dx = torch.abs(diff_n[:, :, 1:, :] - diff_n[:, :, :-1, :]).mean()
        return loss_main + 0.025 * (dy + dx)


class SEBlock(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        mid = max(4, ch // r)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class DilatedBNResBlock(nn.Module):
    def __init__(self, ch, dilation=1, dropout=0.12):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.se = SEBlock(ch)

    def forward(self, x):
        return F.gelu(x + self.se(self.block(x)))


class SynopticAttention(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, 17 * 13, dim) * 0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim * 2, dim))

    def forward(self, x):
        B, C, H, W = x.shape
        tok = x.flatten(2).transpose(1, 2) + self.pos
        h = self.norm1(tok)
        tok = tok + self.attn(h, h, h, need_weights=False)[0]
        tok = tok + self.ffn(self.norm2(tok))
        return tok.transpose(1, 2).reshape(B, C, H, W)


class SpecializedHeads(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.head_thermo = nn.Sequential(DilatedBNResBlock(w, dilation=1, dropout=0.08), nn.Conv2d(w, 2, 1))
        self.head_wind = nn.Sequential(
            nn.Conv2d(w + 4, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            DilatedBNResBlock(w, dilation=2, dropout=0.10),
            nn.Conv2d(w, 2, 1),
        )
        self.register_buffer("phys_scale", torch.tensor([15.0, 5.0, 3.0, 3.0], dtype=torch.float32))

    def forward(self, h, tb, x_wrf, y_base):
        wind_ctx = torch.cat([h, tb[:, 5:7], x_wrf[:, -2:]], dim=1)
        delta = torch.cat([self.head_thermo(h), self.head_wind(wind_ctx)], dim=1).permute(0, 2, 3, 1)
        return y_base + delta * self.phys_scale


def _augment_inputs(training, x_gfs, m_valid, syn_17x13, x_wrf, center_idx=5):
    if not training:
        return x_gfs, m_valid, syn_17x13, x_wrf
    x_gfs = x_gfs + 0.018 * torch.randn_like(x_gfs)
    syn_17x13 = syn_17x13 + 0.018 * torch.randn_like(syn_17x13)
    x_wrf = x_wrf + 0.018 * torch.randn_like(x_wrf)
    return x_gfs, m_valid, syn_17x13, x_wrf


class AndesDilatedResNetV2(nn.Module):
    """Familia 1: Evolucion compacta de RegFastAndesNet con Winstral Sx, mascaras y cabezas especializadas."""

    def __init__(self, n_lags=11, gfs_ch=7, syn_ch=10, wrf_ch=41, topo_ch=14, time_ch=10, w=72):
        super().__init__()
        self.center_idx = LAGS_V2.index(0) if 0 in LAGS_V2 else n_lags // 2
        in_gfs = n_lags * gfs_ch + n_lags + syn_ch + time_ch
        self.enc_gfs = nn.Sequential(
            nn.Conv2d(in_gfs, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            DilatedBNResBlock(w, dilation=1, dropout=0.08),
            SynopticAttention(w, heads=4),
        )
        self.static_emb = nn.Parameter(torch.zeros(1, 6, 70, 35))
        self.hour_proj = nn.Linear(time_ch, 6)

        in_fine = w + wrf_ch + topo_ch + 6
        self.stem = nn.Sequential(nn.Conv2d(in_fine, w, 1, bias=False), nn.BatchNorm2d(w), nn.GELU())
        self.res1 = DilatedBNResBlock(w, dilation=1, dropout=0.12)
        self.res2 = DilatedBNResBlock(w, dilation=2, dropout=0.12)
        self.res3 = DilatedBNResBlock(w, dilation=4, dropout=0.12)
        self.res4 = DilatedBNResBlock(w, dilation=6, dropout=0.12)
        self.heads = SpecializedHeads(w)

    def forward(self, x_gfs, m_valid, syn_17x13, x_wrf, y_base, time_f, grid, topo_bank):
        B = x_gfs.shape[0]
        x_gfs, m_valid, syn_17x13, x_wrf = _augment_inputs(self.training, x_gfs, m_valid, syn_17x13, x_wrf, self.center_idx)

        xg = x_gfs.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        mv = m_valid[..., None, None].expand(B, m_valid.shape[1], 17, 13)
        tf = time_f[..., None, None].expand(B, time_f.shape[1], 17, 13)
        fg = self.enc_gfs(torch.cat([xg, mv, syn_17x13, tf], dim=1))
        f_up = F.grid_sample(fg, grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True)

        h_gate = torch.tanh(self.hour_proj(time_f))[..., None, None]
        st_mod = self.static_emb.expand(B, -1, -1, -1) * (1.0 + 0.5 * h_gate)
        tb = topo_bank.expand(B, -1, -1, -1)

        h = self.stem(torch.cat([f_up, x_wrf, tb, st_mod], dim=1))
        h = self.res4(self.res3(self.res2(self.res1(h))))
        return self.heads(h, tb, x_wrf, y_base)


class AndesCrossAttnNet(nn.Module):
    """Familia 2: Atencion cruzada directa de las 2,450 celdas 3 km hacia las 221 columnas GFS."""

    def __init__(self, n_lags=11, gfs_ch=7, syn_ch=10, wrf_ch=41, topo_ch=14, time_ch=10, w=72):
        super().__init__()
        self.center_idx = LAGS_V2.index(0) if 0 in LAGS_V2 else n_lags // 2
        in_gfs = n_lags * gfs_ch + n_lags + syn_ch + time_ch
        self.enc_gfs = nn.Sequential(
            nn.Conv2d(in_gfs, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            DilatedBNResBlock(w, dilation=1, dropout=0.08),
            SynopticAttention(w, heads=4),
        )
        self.kv_pos = nn.Parameter(torch.randn(1, 17 * 13, w) * 0.02)
        self.kv_norm = nn.LayerNorm(w)
        self.q_norm = nn.LayerNorm(w)
        self.cross_attn = nn.MultiheadAttention(w, num_heads=4, dropout=0.10, batch_first=True)
        self.ffn_norm = nn.LayerNorm(w)
        self.ffn = nn.Sequential(nn.Linear(w, w * 2), nn.GELU(), nn.Dropout(0.10), nn.Linear(w * 2, w))

        self.static_emb = nn.Parameter(torch.zeros(1, 6, 70, 35))
        self.hour_proj = nn.Linear(time_ch, 6)

        in_fine = w + wrf_ch + topo_ch + 6
        self.stem = nn.Sequential(nn.Conv2d(in_fine, w, 1, bias=False), nn.BatchNorm2d(w), nn.GELU())
        self.res1 = DilatedBNResBlock(w, dilation=1, dropout=0.12)
        self.res2 = DilatedBNResBlock(w, dilation=2, dropout=0.12)
        self.res3 = DilatedBNResBlock(w, dilation=4, dropout=0.12)
        self.heads = SpecializedHeads(w)

    def forward(self, x_gfs, m_valid, syn_17x13, x_wrf, y_base, time_f, grid, topo_bank):
        B = x_gfs.shape[0]
        x_gfs, m_valid, syn_17x13, x_wrf = _augment_inputs(self.training, x_gfs, m_valid, syn_17x13, x_wrf, self.center_idx)

        xg = x_gfs.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        mv = m_valid[..., None, None].expand(B, m_valid.shape[1], 17, 13)
        tf = time_f[..., None, None].expand(B, time_f.shape[1], 17, 13)
        fg = self.enc_gfs(torch.cat([xg, mv, syn_17x13, tf], dim=1))
        f_up = F.grid_sample(fg, grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True)

        h_gate = torch.tanh(self.hour_proj(time_f))[..., None, None]
        st_mod = self.static_emb.expand(B, -1, -1, -1) * (1.0 + 0.5 * h_gate)
        tb = topo_bank.expand(B, -1, -1, -1)

        q0 = self.stem(torch.cat([f_up, x_wrf, tb, st_mod], dim=1))
        q_tok = q0.flatten(2).transpose(1, 2)  # (B, 2450, w)
        kv_tok = self.kv_norm(fg.flatten(2).transpose(1, 2) + self.kv_pos)
        attn_out = self.cross_attn(self.q_norm(q_tok), kv_tok, kv_tok, need_weights=False)[0]
        q_tok = q_tok + attn_out
        q_tok = q_tok + self.ffn(self.ffn_norm(q_tok))
        h = q0 + q_tok.transpose(1, 2).reshape(B, -1, 70, 35)

        h = self.res3(self.res2(self.res1(h)))
        return self.heads(h, tb, x_wrf, y_base)


class ASPPBlock(nn.Module):
    def __init__(self, ch, dropout=0.12):
        super().__init__()
        b = max(8, ch // 4)
        self.b1 = nn.Sequential(nn.Conv2d(ch, b, 1, bias=False), nn.BatchNorm2d(b), nn.GELU())
        self.b2 = nn.Sequential(nn.Conv2d(ch, b, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(b), nn.GELU())
        self.b3 = nn.Sequential(nn.Conv2d(ch, b, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(b), nn.GELU())
        self.b4 = nn.Sequential(nn.Conv2d(ch, b, 3, padding=8, dilation=8, bias=False), nn.BatchNorm2d(b), nn.GELU())
        self.proj = nn.Sequential(
            nn.Conv2d(b * 4, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )

    def forward(self, x):
        cat = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return F.gelu(x + self.proj(cat))


class AndesTemporalGRU(nn.Module):
    """Familia 3: Conv2d compartida por lag + BiGRU ligero por celda 17x13 + bloque ASPP 70x35."""

    def __init__(self, n_lags=11, gfs_ch=7, syn_ch=10, wrf_ch=41, topo_ch=14, time_ch=10, w=72):
        super().__init__()
        self.center_idx = LAGS_V2.index(0) if 0 in LAGS_V2 else n_lags // 2
        self.lag_conv = nn.Sequential(
            nn.Conv2d(gfs_ch + 1, 36, 3, padding=1, bias=False),
            nn.BatchNorm2d(36),
            nn.GELU(),
        )
        self.gru = nn.GRU(36, 36, num_layers=1, bidirectional=True, batch_first=True)
        self.enc_gfs = nn.Sequential(
            nn.Conv2d(72 + syn_ch + time_ch, w, 1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            SynopticAttention(w, heads=4),
        )
        self.static_emb = nn.Parameter(torch.zeros(1, 6, 70, 35))
        self.hour_proj = nn.Linear(time_ch, 6)

        in_fine = w + wrf_ch + topo_ch + 6
        self.stem = nn.Sequential(nn.Conv2d(in_fine, w, 1, bias=False), nn.BatchNorm2d(w), nn.GELU())
        self.aspp = ASPPBlock(w, dropout=0.12)
        self.res1 = DilatedBNResBlock(w, dilation=1, dropout=0.12)
        self.res2 = DilatedBNResBlock(w, dilation=2, dropout=0.12)
        self.heads = SpecializedHeads(w)

    def forward(self, x_gfs, m_valid, syn_17x13, x_wrf, y_base, time_f, grid, topo_bank):
        B, L, H, W, C = x_gfs.shape
        x_gfs, m_valid, syn_17x13, x_wrf = _augment_inputs(self.training, x_gfs, m_valid, syn_17x13, x_wrf, self.center_idx)

        m_exp = m_valid.view(B, L, 1, 1, 1).expand(B, L, H, W, 1)
        lag_in = torch.cat([x_gfs, m_exp], dim=-1).permute(0, 1, 4, 2, 3).reshape(B * L, C + 1, H, W)
        lag_f = self.lag_conv(lag_in).reshape(B, L, 36, H, W)

        seq = lag_f.permute(0, 3, 4, 1, 2).reshape(B * H * W, L, 36)
        gru_out, _ = self.gru(seq)
        gru_feat = (gru_out[:, self.center_idx, :] + 0.5 * gru_out.mean(dim=1)).reshape(B, H, W, 72).permute(0, 3, 1, 2)

        tf = time_f[..., None, None].expand(B, time_f.shape[1], H, W)
        fg = self.enc_gfs(torch.cat([gru_feat, syn_17x13, tf], dim=1))
        f_up = F.grid_sample(fg, grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True)

        h_gate = torch.tanh(self.hour_proj(time_f))[..., None, None]
        st_mod = self.static_emb.expand(B, -1, -1, -1) * (1.0 + 0.5 * h_gate)
        tb = topo_bank.expand(B, -1, -1, -1)

        h = self.stem(torch.cat([f_up, x_wrf, tb, st_mod], dim=1))
        h = self.res2(self.res1(self.aspp(h)))
        return self.heads(h, tb, x_wrf, y_base)

class DirectGfsRidge:
    """Familia 4 (ML): Ridge ponderado directo sobre residuo fisico Y - y_base (sin fuga estacional)."""

    def __init__(self, n_pca=16, alphas=(1000.0, 3000.0, 10000.0, 30000.0)):
        self.n_pca = n_pca
        self.alphas = alphas
        self.pca = None
        self.mu_glob = None
        self.sd_glob = None
        self.mu_loc = None
        self.sd_loc = None
        self.W_per_var = None
        self.best_alphas = None

    def _extract_features(self, W_gfs, M_valid, X_wrf, times, fit_stats=False):
        N = len(W_gfs)
        c_idx = LAGS_V2.index(0)
        W_sub = W_gfs[:, [c_idx - 2, c_idx, c_idx + 2], :, :, :6]
        gfs_flat = W_sub.reshape(N, -1)
        if fit_stats:
            self.mu_glob = gfs_flat.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            self.sd_glob = gfs_flat.std(axis=0, keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
            gfs_z = (gfs_flat - self.mu_glob) / self.sd_glob
            self.pca = PCA(n_components=min(self.n_pca, N - 1), random_state=42)
            pcs = self.pca.fit_transform(gfs_z).astype(np.float32)
        else:
            gfs_z = (gfs_flat - self.mu_glob) / self.sd_glob
            pcs = self.pca.transform(gfs_z).astype(np.float32)

        tf = build_time_features_compact(times, M_valid)
        inter_glob = (tf[:, :2, None] * pcs[:, None, :4]).reshape(N, -1)
        F_glob = np.concatenate([np.ones((N, 1), dtype=np.float32), tf, pcs, inter_glob], axis=1)

        # X_wrf (N, 41, 70, 35)
        idx_loc = list(range(0, 21)) + list(range(24, 28)) + list(range(36, 41))
        loc_raw = np.transpose(X_wrf[:, idx_loc], (0, 2, 3, 1)).reshape(N, 2450, len(idx_loc))
        if fit_stats:
            self.mu_loc = loc_raw.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            self.sd_loc = loc_raw.std(axis=0, keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
        loc_z = (loc_raw - self.mu_loc) / self.sd_loc
        inter_loc = (tf[:, :2, None, None] * loc_z[:, None, :, :4]).transpose(0, 2, 1, 3).reshape(N, 2450, 8)
        F_loc = np.concatenate([loc_z, inter_loc], axis=2).astype(np.float32)
        return F_glob, F_loc

    def _build_normal_eq(self, F_glob, F_loc, Y_res, sample_w):
        N, P, L = F_loc.shape
        G = F_glob.shape[1]
        D = G + L
        dev = "cuda" if torch.cuda.is_available() else "cpu"

        sqrt_w = torch.tensor(np.sqrt(sample_w), dtype=torch.float32, device=dev)
        Fg = torch.tensor(F_glob, dtype=torch.float32, device=dev) * sqrt_w[:, None]
        Fl = torch.tensor(F_loc, dtype=torch.float32, device=dev) * sqrt_w[:, None, None]
        Yt = torch.tensor(Y_res.reshape(N, P, 4), dtype=torch.float32, device=dev) * sqrt_w[:, None, None]

        GG = Fg.T @ Fg
        Fl_p = Fl.permute(1, 0, 2)
        GL = torch.einsum("ng,pnl->pgl", Fg, Fl_p)
        LL = torch.bmm(Fl_p.transpose(1, 2), Fl_p)

        XtX = torch.empty((P, D, D), dtype=torch.float32, device=dev)
        XtX[:, :G, :G] = GG.unsqueeze(0)
        XtX[:, :G, G:] = GL
        XtX[:, G:, :G] = GL.transpose(1, 2)
        XtX[:, G:, G:] = LL

        GY = torch.einsum("ng,npk->pgk", Fg, Yt)
        LY = torch.bmm(Fl_p.transpose(1, 2), Yt.permute(1, 0, 2))
        XtY = torch.cat([GY, LY], dim=1)
        return XtX, XtY

    def _solve(self, XtX, XtY, alpha_list):
        P, D, _ = XtX.shape
        eye = torch.eye(D, dtype=torch.float32, device=XtX.device)
        eye[0, 0] = 0.0
        ws = []
        for k in range(4):
            A = XtX + alpha_list[k] * eye.unsqueeze(0)
            W_k = torch.linalg.solve(A, XtY[:, :, k : k + 1]).squeeze(-1)
            ws.append(W_k.cpu())
        return ws

    def _predict_res(self, F_glob, F_loc, weights_by_var):
        N, P, _ = F_loc.shape
        G = F_glob.shape[1]
        out = np.empty((N, P, 4), dtype=np.float32)
        Fg = torch.tensor(F_glob, dtype=torch.float32)
        Fl = torch.tensor(F_loc, dtype=torch.float32)
        for k in range(4):
            W_k = weights_by_var[k]
            pred_g = Fg @ W_k[:, :G].T
            pred_l = torch.einsum("npl,pl->np", Fl, W_k[:, G:])
            out[:, :, k] = (pred_g + pred_l).numpy()
        return out.reshape(N, 70, 35, 4)

    def fit(self, W_gfs, M_valid, X_wrf, times, Y_true, y_base, sample_w):
        n = len(W_gfs)
        cut = int(n * 0.85)
        in_m = np.zeros(n, dtype=bool)
        in_m[:cut] = True
        iv_m = ~in_m
        Y_res = (Y_true - y_base).astype(np.float32)

        Fg_in, Fl_in = self._extract_features(W_gfs[in_m], M_valid[in_m], X_wrf[in_m], times[in_m], fit_stats=True)
        Fg_iv, Fl_iv = self._extract_features(W_gfs[iv_m], M_valid[iv_m], X_wrf[iv_m], times[iv_m], fit_stats=False)
        XtX_in, XtY_in = self._build_normal_eq(Fg_in, Fl_in, Y_res[in_m], sample_w[in_m])

        best_alphas = [self.alphas[0]] * 4
        best_rmses = [1e9] * 4
        for a in self.alphas:
            ws = self._solve(XtX_in, XtY_in, [a] * 4)
            pred_phys = y_base[iv_m] + self._predict_res(Fg_iv, Fl_iv, ws)
            for k in range(4):
                pk = np.clip(pred_phys[..., k], 0.0, 100.0) if k == 0 else pred_phys[..., k]
                rmse = float(np.sqrt(((pk.astype(np.float64) - Y_true[iv_m, ..., k].astype(np.float64)) ** 2).mean()))
                if rmse < best_rmses[k]:
                    best_rmses[k] = rmse
                    best_alphas[k] = a
        self.best_alphas = best_alphas

        Fg_all, Fl_all = self._extract_features(W_gfs, M_valid, X_wrf, times, fit_stats=True)
        XtX_all, XtY_all = self._build_normal_eq(Fg_all, Fl_all, Y_res, sample_w)
        self.W_per_var = self._solve(XtX_all, XtY_all, best_alphas)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def predict(self, W_gfs, M_valid, X_wrf, times, y_base):
        Fg, Fl = self._extract_features(W_gfs, M_valid, X_wrf, times, fit_stats=False)
        pred = y_base + self._predict_res(Fg, Fl, self.W_per_var)
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        return pred.astype(np.float32)


def build_model_by_family(family, w, topo_ch=14, wrf_ch=41, gfs_ch=7, syn_ch=10, time_ch=10, n_lags=11):
    if family == "resnet":
        return AndesDilatedResNetV2(n_lags=n_lags, gfs_ch=gfs_ch, syn_ch=syn_ch, wrf_ch=wrf_ch, topo_ch=topo_ch, time_ch=time_ch, w=w)
    if family == "cross":
        return AndesCrossAttnNet(n_lags=n_lags, gfs_ch=gfs_ch, syn_ch=syn_ch, wrf_ch=wrf_ch, topo_ch=topo_ch, time_ch=time_ch, w=w)
    if family == "gru":
        return AndesTemporalGRU(n_lags=n_lags, gfs_ch=gfs_ch, syn_ch=syn_ch, wrf_ch=wrf_ch, topo_ch=topo_ch, time_ch=time_ch, w=w)
    raise ValueError(f"Familia desconocida: {family}")


def train_v2_model(
    family,
    W_gfs_trn,
    M_valid_trn,
    syn_trn,
    X_wrf_trn,
    y_base_trn,
    time_f_trn,
    Y_trn,
    sample_w,
    clim_trn_rmse,
    grid_t,
    topo_t,
    loss_mode="v1_rmse",
    seed=42,
    epochs=28,
    width=72,
    batch_size=64,
):
    set_seed(seed)
    dev = grid_t.device
    use_amp = dev.type == "cuda"
    in_dtype = torch.float32

    mu_g = W_gfs_trn.mean(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_g = W_gfs_trn.std(axis=(0, 1, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Xg_norm = ((W_gfs_trn - mu_g) / sd_g).astype(np.float32)

    syn_nchw = np.transpose(syn_trn, (0, 3, 1, 2)).astype(np.float32)
    mu_s = syn_nchw.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32)
    sd_s = syn_nchw.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64).astype(np.float32) + 1e-5
    Syn_norm = ((syn_nchw - mu_s) / sd_s).astype(np.float32)

    Xg_cpu = torch.from_numpy(Xg_norm)
    Mv_cpu = torch.from_numpy(M_valid_trn.astype(np.float32))
    Sy_cpu = torch.from_numpy(Syn_norm)
    Xw_cpu = torch.from_numpy(X_wrf_trn.astype(np.float32))
    Yb_cpu = torch.from_numpy(y_base_trn.astype(np.float32))
    Tf_cpu = torch.from_numpy(time_f_trn.astype(np.float32))
    Yt_cpu = torch.from_numpy(Y_trn.astype(np.float32))
    Wt_cpu = torch.from_numpy(sample_w.astype(np.float32))
    if use_amp:
        Xg_cpu = Xg_cpu.pin_memory()
        Mv_cpu = Mv_cpu.pin_memory()
        Sy_cpu = Sy_cpu.pin_memory()
        Xw_cpu = Xw_cpu.pin_memory()
        Yb_cpu = Yb_cpu.pin_memory()
        Tf_cpu = Tf_cpu.pin_memory()
        Yt_cpu = Yt_cpu.pin_memory()
        Wt_cpu = Wt_cpu.pin_memory()

    model = build_model_by_family(
        family,
        w=width,
        topo_ch=topo_t.shape[1],
        wrf_ch=X_wrf_trn.shape[1],
        gfs_ch=W_gfs_trn.shape[-1],
        syn_ch=syn_trn.shape[-1],
        time_ch=time_f_trn.shape[1],
        n_lags=W_gfs_trn.shape[1],
    ).to(dev)
    criterion = V2MetricLoss(clim_trn_rmse, mode=loss_mode).to(dev)

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.986

    opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=1e-3)
    N = len(Xg_cpu)
    steps_per_ep = int(np.ceil(N / batch_size))
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.8e-3, epochs=epochs, steps_per_epoch=steps_per_ep)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_amp)
    step_count = 0

    tag = f"{family}(w={width},s={seed},{loss_mode})"
    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        criterion.train()
        perm_cpu = torch.randperm(N)
        ep_loss = 0.0

        for s in range(0, N, batch_size):
            b = perm_cpu[s : s + batch_size]
            xg = Xg_cpu[b].to(dev, non_blocking=use_amp)
            mv = Mv_cpu[b].to(dev, non_blocking=use_amp)
            sy = Sy_cpu[b].to(dev, non_blocking=use_amp)
            xw = Xw_cpu[b].to(dev, non_blocking=use_amp)
            yb = Yb_cpu[b].to(dev, non_blocking=use_amp)
            tf = Tf_cpu[b].to(dev, non_blocking=use_amp)
            yt = Yt_cpu[b].to(dev, non_blocking=use_amp)
            wt = Wt_cpu[b].to(dev, non_blocking=use_amp)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(xg, mv, sy, xw, yb, tf, grid_t, topo_t)
                loss = criterion(pred, yt, wt)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale and step_count < total_steps:
                sched.step()
                step_count += 1

            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                    else:
                        ema_state[k].copy_(v)
            ep_loss += float(loss.item())

        if (ep + 1) in (1, epochs // 2, epochs):
            print(f"    [{tag}] ep {ep+1:02d}/{epochs} · loss={ep_loss/steps_per_ep:.4f} ({time.time()-t_ep:.2f}s/ep)", flush=True)

    model.load_state_dict(ema_state)
    model.eval()
    del Xg_cpu, Mv_cpu, Sy_cpu, Xw_cpu, Yb_cpu, Tf_cpu, Yt_cpu, Wt_cpu, criterion
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()

    return model, {"mu_g": mu_g, "sd_g": sd_g, "mu_s": mu_s, "sd_s": sd_s}


@torch.no_grad()
def predict_v2_model(model, stats, W_gfs, M_valid, syn, X_wrf, y_base, time_f, grid_t, topo_t, bs=64):
    dev = grid_t.device
    use_amp = dev.type == "cuda"
    Xg_norm = ((W_gfs - stats["mu_g"]) / stats["sd_g"]).astype(np.float32)
    syn_nchw = np.transpose(syn, (0, 3, 1, 2)).astype(np.float32)
    Syn_norm = ((syn_nchw - stats["mu_s"]) / stats["sd_s"]).astype(np.float32)

    model.eval()
    preds = []
    for s in range(0, len(Xg_norm), bs):
        xg = torch.tensor(Xg_norm[s : s + bs], dtype=torch.float32, device=dev)
        mv = torch.tensor(M_valid[s : s + bs], dtype=torch.float32, device=dev)
        sy = torch.tensor(Syn_norm[s : s + bs], dtype=torch.float32, device=dev)
        xw = torch.tensor(X_wrf[s : s + bs], dtype=torch.float32, device=dev)
        yb = torch.tensor(y_base[s : s + bs], dtype=torch.float32, device=dev)
        tf = torch.tensor(time_f[s : s + bs], dtype=torch.float32, device=dev)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(xg, mv, sy, xw, yb, tf, grid_t, topo_t)
        preds.append(out.float().cpu().numpy())

    arr = np.concatenate(preds, axis=0)
    arr[..., 0] = np.clip(arr[..., 0], 0.0, 100.0)
    return arr.astype(np.float32)
