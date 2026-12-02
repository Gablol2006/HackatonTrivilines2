"use strict";

const fs = require("fs");
const path = require("path");

// Grilla GFS oficial de la competencia: 17 x 13 (~27 km), fila 0 = norte, col 0 = oeste
const GFS_LATS = Array.from({ length: 17 }, (_, i) => Number((-7.25 - i * 0.25).toFixed(2)));
const GFS_LONS = Array.from({ length: 13 }, (_, j) => Number((-79.0 + j * 0.25).toFixed(2)));

// Grilla WRF / 3 km: 70 x 35 (~3 km), fila 0 = sur, col 0 = oeste
const WRF_ROWS = 70;
const WRF_COLS = 35;
const WRF_LAT_MIN = -10.25;
const WRF_LAT_MAX = -8.38;
const WRF_LON_MIN = -78.12;
const WRF_LON_MAX = -77.10;

const WRF_LATS = Array.from({ length: WRF_ROWS }, (_, r) =>
  Number((WRF_LAT_MIN + (r / (WRF_ROWS - 1)) * (WRF_LAT_MAX - WRF_LAT_MIN)).toFixed(4))
);
const WRF_LONS = Array.from({ length: WRF_COLS }, (_, c) =>
  Number((WRF_LON_MIN + (c / (WRF_COLS - 1)) * (WRF_LON_MAX - WRF_LON_MIN)).toFixed(4))
);

const ANCASH_PRESETS_DEF = [
  {
    id: "carhuaz",
    nombre: "Carhuaz – Valle del Santa",
    provincia: "Carhuaz",
    zona: "Callejón de Huaylas",
    lat: -9.28,
    lon: -77.64,
    targetDem: 2640,
    descripcion: "Campiña hortícola y frutícola en fondo de valle; vulnerable a heladas nocturnas y ráfagas vespertinas."
  },
  {
    id: "yungay_mancos",
    nombre: "Yungay / Mancos – Faldas del Huascarán",
    provincia: "Yungay",
    zona: "Callejón de Huaylas",
    lat: -9.16,
    lon: -77.68,
    targetDem: 2530,
    descripcion: "Ladera baja fértil frente al macizo del Huascarán; contraste térmico marcado entre sol y madrugada."
  },
  {
    id: "catac_recuay",
    nombre: "Catac / Recuay – Pampa Altoandina",
    provincia: "Recuay",
    zona: "Sur del Callejón de Huaylas",
    lat: -9.80,
    lon: -77.45,
    targetDem: 3520,
    descripcion: "Pampa altoandina papero-ganadera con fuerte enfriamiento radiativo nocturno y vientos de paso."
  },
  {
    id: "olleros_alto",
    nombre: "Olleros Alto – Cabecera Cordillera Blanca",
    provincia: "Huaraz",
    zona: "Cabecera Altoandina (> 3,600 m)",
    lat: -9.66,
    lon: -77.41,
    targetDem: 3780,
    descripcion: "Zona altoandina sobre 3,600 m expuesta a nevadas, granizadas y heladas severas."
  },
  {
    id: "chavin",
    nombre: "Chavín de Huántar – Valle de Conchucos",
    provincia: "Huari",
    zona: "Vertiente Oriental (Conchucos)",
    lat: -9.58,
    lon: -77.18,
    targetDem: 3180,
    descripcion: "Vertiente oriental húmeda; alta incidencia de neblina prolongada y riesgo de rancha en papa y arveja."
  },
  {
    id: "caraz",
    nombre: "Caraz – Campiña Baja del Huaylas",
    provincia: "Huaylas",
    zona: "Norte del Callejón de Huaylas",
    lat: -9.04,
    lon: -77.81,
    targetDem: 2250,
    descripcion: "Valle interandino cálido y seco al mediodía; ideal para palto, fresa y maíz, sensible a golpes de calor."
  }
];

function gaussian2D(lat, lon, lat0, lon0, sigmaLat, sigmaLon, amp) {
  const dLat = (lat - lat0) / sigmaLat;
  const dLon = (lon - lon0) / sigmaLon;
  return amp * Math.exp(-0.5 * (dLat * dLat + dLon * dLon));
}

function buildSyntheticAncashDem() {
  const dem = Array.from({ length: WRF_ROWS }, () => new Float32Array(WRF_COLS));

  for (let r = 0; r < WRF_ROWS; r++) {
    const lat = WRF_LATS[r];
    const sn = (lat - WRF_LAT_MIN) / (WRF_LAT_MAX - WRF_LAT_MIN);

    // Eje del río Santa: pasa por Recuay/Catac (-9.80, -77.45), Huaraz (-9.53, -77.53), Carhuaz (-9.28, -77.64), Caraz (-9.04, -77.81)
    const santaLon = -77.33 - 0.56 * sn;
    const blancaLon = santaLon + 0.16;
    const negraLon = santaLon - 0.18;

    // Fondo del valle del Santa bajando de ~3,650 m en el sur a ~2,100 m en el norte
    const valleBase = 3680 - 1580 * Math.pow(sn, 0.95);

    for (let c = 0; c < WRF_COLS; c++) {
      const lon = WRF_LONS[c];

      // Cordillera Blanca al este del Santa (angosta y alta, 4,800–6,500 m)
      const dBlanca = (lon - blancaLon) / 0.055;
      const cordBlanca = 2350 * Math.exp(-0.5 * dBlanca * dBlanca);

      const huascaran = gaussian2D(lat, lon, -9.12, -77.60, 0.07, 0.045, 1450);
      const huandoy = gaussian2D(lat, lon, -9.03, -77.66, 0.06, 0.04, 1080);
      const huantsan = gaussian2D(lat, lon, -9.51, -77.31, 0.08, 0.05, 1180);
      const pastoruri = gaussian2D(lat, lon, -9.92, -77.19, 0.09, 0.06, 950);

      // Cordillera Negra al oeste del Santa (4,000–4,800 m)
      const dNegra = (lon - negraLon) / 0.06;
      const cordNegra = 1480 * Math.exp(-0.5 * dNegra * dNegra);

      // Vertiente occidental hacia la costa
      const westDrop = lon < negraLon - 0.09 ? Math.min(2000, (negraLon - 0.09 - lon) * 5200) : 0;

      // Valle oriental de Conchucos (Chavín ~3,180 m)
      const eastVal = lon > blancaLon + 0.12 ? Math.min(550, (lon - blancaLon - 0.12) * 1800) : 0;

      const micro = 65 * Math.sin(r * 0.55 + c * 0.42) + 40 * Math.cos(r * 1.1 - c * 0.7);

      let elev =
        valleBase +
        cordBlanca +
        huascaran +
        huandoy +
        huantsan +
        pastoruri +
        cordNegra -
        westDrop -
        eastVal +
        micro;

      elev = Math.max(850, Math.min(6550, Math.round(elev)));
      dem[r][c] = elev;
    }
  }

  return dem;
}

function nearestIndex(arr, val) {
  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < arr.length; i++) {
    const d = Math.abs(arr[i] - val);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = i;
    }
  }
  return bestIdx;
}

function loadStaticGrid() {
  const staticJsonPath = path.resolve(__dirname, "..", "storage", "static_dem.json");
  let dem;
  let wrfLats = WRF_LATS;
  let wrfLons = WRF_LONS;
  let source = "synthetic_ancash_dem_v1";

  if (fs.existsSync(staticJsonPath)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(staticJsonPath, "utf8"));
      if (Array.isArray(parsed.dem) && parsed.dem.length === WRF_ROWS) {
        dem = parsed.dem.map((row) => Float32Array.from(row));
        if (Array.isArray(parsed.wrf_lats) && parsed.wrf_lats.length === WRF_ROWS) {
          wrfLats = parsed.wrf_lats;
        }
        if (Array.isArray(parsed.wrf_lons) && parsed.wrf_lons.length === WRF_COLS) {
          wrfLons = parsed.wrf_lons;
        }
        source = "kaggle_static_npz";
      }
    } catch (_) {
      // Fallback a DEM sintético si hay error de lectura
    }
  }

  if (!dem) {
    dem = buildSyntheticAncashDem();
  }

  const presets = ANCASH_PRESETS_DEF.map((p) => {
    const r = nearestIndex(wrfLats, p.lat);
    const c = nearestIndex(wrfLons, p.lon);
    if (source === "synthetic_ancash_dem_v1" && typeof p.targetDem === "number") {
      // Mezcla suave en vecindad 3x3 para evitar discontinuidades artificiales de 1 píxel
      for (let dr = -1; dr <= 1; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          const rr = Math.max(0, Math.min(WRF_ROWS - 1, r + dr));
          const cc = Math.max(0, Math.min(WRF_COLS - 1, c + dc));
          const w = dr === 0 && dc === 0 ? 1.0 : 0.45;
          dem[rr][cc] = Math.round(dem[rr][cc] * (1 - w) + p.targetDem * w);
        }
      }
    }
    return {
      ...p,
      row: r,
      col: c,
      latGrid: wrfLats[r],
      lonGrid: wrfLons[c],
      dem: Math.round(dem[r][c])
    };
  });

  // Relieve suavizado (lo que percibe GFS ~27 km con kernel 9x9)
  const demSmooth = Array.from({ length: WRF_ROWS }, () => new Float32Array(WRF_COLS));
  const half = 4;
  for (let r = 0; r < WRF_ROWS; r++) {
    for (let c = 0; c < WRF_COLS; c++) {
      let acc = 0;
      let cnt = 0;
      for (let dr = -half; dr <= half; dr++) {
        for (let dc = -half; dc <= half; dc++) {
          const rr = Math.max(0, Math.min(WRF_ROWS - 1, r + dr));
          const cc = Math.max(0, Math.min(WRF_COLS - 1, c + dc));
          acc += dem[rr][cc];
          cnt++;
        }
      }
      demSmooth[r][c] = acc / cnt;
    }
  }

  return {
    gfsLats: GFS_LATS,
    gfsLons: GFS_LONS,
    wrfLats,
    wrfLons,
    rows: WRF_ROWS,
    cols: WRF_COLS,
    dem,
    demSmooth,
    presets,
    source
  };
}

module.exports = {
  GFS_LATS,
  GFS_LONS,
  WRF_ROWS,
  WRF_COLS,
  loadStaticGrid,
  nearestIndex
};