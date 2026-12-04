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

RAIZ = Path(__file__).resolve().parent.parent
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