"use strict";

const fs = require("fs");
const path = require("path");
const dns = require("dns");
if (dns.setDefaultResultOrder) dns.setDefaultResultOrder("ipv4first");
const { GFS_LATS, GFS_LONS } = require("./ancash_dem");

const OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast";
const HOURLY_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m";
const CACHE_PATH = path.resolve(__dirname, "..", "cache", "gfs_cache.json");

const SCENARIOS = [
  {
    id: "live",
    nombre: "📡 GFS Open-Meteo en Vivo (27 km)",
    descripcion: "Descarga en vivo del modelo global GFS (con caché local de 2 h). Si no hay red, usa respaldo offline realista."
  },
  {
    id: "helada_negra",
    nombre: "❄️ Escenario Helada Negra y Advectiva",
    descripcion: "Cielo despejado, aire seco (RH baja) y madrugada fría en la sierra de Áncash con ráfagas de paso."
  },
  {
    id: "calor_viento",
    nombre: "☀️ Escenario Golpe de Calor + Ráfagas",
    descripcion: "Veranillo andino seco con máxima radiación solar al mediodía y ráfagas fuertes de tarde en valles."
  },
  {
    id: "rancha_nevada",
    nombre: "🍄 Escenario Rancha + Nevada (> 3,600 m)",
    descripcion: "Temporal húmedo desde la vertiente oriental: >88% de humedad prolongada en valles y nevada en altura."
  }
];

function formatUtcCompact(date) {
  const y = date.getUTCFullYear();
  const m = String(date.getUTCMonth() + 1).padStart(2, "0");
  const d = String(date.getUTCDate()).padStart(2, "0");
  const h = String(date.getUTCHours()).padStart(2, "0");
  return `${y}${m}${d}${h}`;
}

function parseUtcCompact(str) {
  const y = Number(str.slice(0, 4));
  const m = Number(str.slice(4, 6)) - 1;
  const d = Number(str.slice(6, 8));
  const h = Number(str.slice(8, 10));
  return new Date(Date.UTC(y, m, d, h, 0, 0));
}

function buildTimeAxis(totalHours, pastHours = 2) {
  const now = new Date();
  now.setUTCMinutes(0, 0, 0);
  const startMs = now.getTime() - pastHours * 3600 * 1000;
  const times = [];
  for (let i = 0; i < totalHours + pastHours; i++) {
    times.push(formatUtcCompact(new Date(startMs + i * 3600 * 1000)));
  }
  return times;
}

function buildScenarioGfsGrid(scenarioId = "helada_negra", forecastHours = 48) {
  const pastHours = 2;
  const times = buildTimeAxis(forecastHours, pastHours);
  const H = times.length;
  const R = GFS_LATS.length;
  const C = GFS_LONS.length;

  const X = Array.from({ length: H }, () =>
    Array.from({ length: R }, () =>
      Array.from({ length: C }, () => [70, 283.15, 1.5, 0.5])
    )
  );

  const cfg = {
    live_fallback: {
      tBaseC: 11.5,
      tAmp: 5.5,
      rhBase: 68,
      rhAmp: 16,
      uBase: -1.8,
      vBase: 1.1,
      windAmp: 2.2
    },
    helada_negra: {
      tBaseC: 6.8,
      tAmp: 7.2,
      rhBase: 46,
      rhAmp: 14,
      uBase: -2.4,
      vBase: -1.9,
      windAmp: 2.8
    },
    calor_viento: {
      tBaseC: 14.5,
      tAmp: 6.2,
      rhBase: 38,
      rhAmp: 13,
      uBase: -4.2,
      vBase: 2.6,
      windAmp: 3.8
    },
    rancha_nevada: {
      tBaseC: 9.2,
      tAmp: 2.4,
      rhBase: 90,
      rhAmp: 6,
      uBase: -3.2,
      vBase: 1.4,
      windAmp: 2.4
    }
  }[scenarioId] || {
    tBaseC: 11.0,
    tAmp: 5.5,
    rhBase: 68,
    rhAmp: 16,
    uBase: -1.8,
    vBase: 1.1,
    windAmp: 2.2
  };

  for (let hIdx = 0; hIdx < H; hIdx++) {
    const dt = parseUtcCompact(times[hIdx]);
    const localHour = (dt.getUTCHours() + 19) % 24;
    const diurnal = Math.sin(((localHour - 9) / 24) * 2 * Math.PI);
    const afternoonGust = Math.max(0, Math.sin(((localHour - 11) / 12) * Math.PI));
    const synoptic = Math.sin((hIdx / 36) * 2 * Math.PI);

    for (let r = 0; r < R; r++) {
      const lat = GFS_LATS[r];
      const latFactor = (lat - -9.25) * 0.9;

      for (let c = 0; c < C; c++) {
        const lon = GFS_LONS[c];
        const coastWarming = Math.max(0, (-77.9 - lon) * 7.0);
        const sierraCooling = Math.exp(-Math.pow((lon - -77.45) / 0.45, 2)) * 3.8;
        const eastMoisture = Math.max(0, (lon - -77.6) * 10.5);

        let tC =
          cfg.tBaseC +
          cfg.tAmp * diurnal +
          latFactor +
          coastWarming -
          sierraCooling +
          0.9 * synoptic;

        if (scenarioId === "helada_negra" && localHour >= 1 && localHour <= 6) {
          tC -= 2.2;
        }
        if (scenarioId === "calor_viento" && localHour >= 11 && localHour <= 16) {
          tC += 0.7;
        }

        let rh =
          cfg.rhBase -
          cfg.rhAmp * diurnal +
          eastMoisture -
          coastWarming * 0.8 +
          4.0 * Math.cos((hIdx / 24) * Math.PI);

        if (scenarioId === "rancha_nevada") {
          rh = Math.max(84, rh + 5);
        }
        rh = Math.max(18, Math.min(99, rh));

        const u = cfg.uBase - cfg.windAmp * afternoonGust - 0.6 * synoptic;
        const v = cfg.vBase + cfg.windAmp * 0.55 * afternoonGust + 0.4 * Math.cos(r * 0.3);

        X[hIdx][r][c] = [
          Number(rh.toFixed(2)),
          Number((tC + 273.15).toFixed(2)),
          Number(u.toFixed(2)),
          Number(v.toFixed(2))
        ];
      }
    }
  }

  return { X, times };
}

async function fetchChunk(lats, lons, pastHours, forecastHours, retries = 2) {
  const params = new URLSearchParams({
    latitude: lats.join(","),
    longitude: lons.join(","),
    hourly: HOURLY_VARS,
    models: "gfs_global",
    wind_speed_unit: "ms",
    timezone: "GMT",
    past_hours: String(pastHours),
    forecast_hours: String(forecastHours)
  });

  const url = `${OPEN_METEO_URL}?${params.toString()}`;
  let lastErr = null;
  for (let attempt = 0; attempt <= retries; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 25000);
    try {
      const res = await fetch(url, { signal: controller.signal });
      if (res.status === 429 || res.status >= 500) {
        throw new Error(`Open-Meteo HTTP ${res.status}`);
      }
      if (!res.ok) {
        throw new Error(`Open-Meteo HTTP ${res.status}`);
      }
      const json = await res.json();
      return Array.isArray(json) ? json : [json];
    } catch (err) {
      lastErr = err;
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 800 * (attempt + 1)));
      }
    } finally {
      clearTimeout(timer);
    }
  }
  throw lastErr || new Error("Open-Meteo no respondió");
}

async function fetchLiveOpenMeteoGfs(forecastHours = 48, pastHours = 2, forceRefresh = false, cacheMaxAgeHours = 2.0) {
  if (!forceRefresh && fs.existsSync(CACHE_PATH)) {
    try {
      const stat = fs.statSync(CACHE_PATH);
      const ageHours = (Date.now() - stat.mtimeMs) / 3600000;
      if (ageHours < cacheMaxAgeHours) {
        const cached = JSON.parse(fs.readFileSync(CACHE_PATH, "utf8"));
        if (cached && Array.isArray(cached.X) && Array.isArray(cached.times) && cached.X.length >= 12) {
          return {
            X: cached.X,
            times: cached.times,
            source: "open_meteo_cache",
            cacheAgeMinutes: Math.round(ageHours * 60),
            fetchedAt: cached.fetchedAt
          };
        }
      }
    } catch (_) {
      // Ignorar caché corrupta y volver a consultar
    }
  }

  const pts = [];
  for (let r = 0; r < GFS_LATS.length; r++) {
    for (let c = 0; c < GFS_LONS.length; c++) {
      pts.push({ r, c, lat: GFS_LATS[r], lon: GFS_LONS[c] });
    }
  }

  const chunk = 50;
  const pointSeries = new Map();
  let rawTimes = null;

  const slices = [];
  for (let i = 0; i < pts.length; i += chunk) {
    slices.push(pts.slice(i, i + chunk));
  }
  for (let sIdx = 0; sIdx < slices.length; sIdx += 2) {
    const batch = slices.slice(sIdx, sIdx + 2);
    const results = await Promise.all(
      batch.map((sub) =>
        fetchChunk(
          sub.map((p) => p.lat),
          sub.map((p) => p.lon),
          pastHours,
          forecastHours
        )
      )
    );
    for (let b = 0; b < batch.length; b++) {
      const sub = batch[b];
      const items = results[b];
      for (let k = 0; k < sub.length; k++) {
      const pt = sub[k];
      const hourly = items[k] && items[k].hourly;
      if (!hourly) throw new Error("Respuesta Open-Meteo incompleta");
      if (!rawTimes) rawTimes = hourly.time;

      const tArr = hourly.temperature_2m;
      const rhArr = hourly.relative_humidity_2m;
      const wsArr = hourly.wind_speed_10m;
      const wdArr = hourly.wind_direction_10m;

      const rows = tArr.map((tC, idx) => {
        const rh = rhArr[idx];
        const ws = wsArr[idx];
        const wd = wdArr[idx];
        if (tC == null || rh == null || ws == null || wd == null) return null;
        const rad = (wd * Math.PI) / 180;
        return [
          Number(Number(rh).toFixed(2)),
          Number((Number(tC) + 273.15).toFixed(2)),
          Number((-ws * Math.sin(rad)).toFixed(2)),
          Number((-ws * Math.cos(rad)).toFixed(2))
        ];
      });
        pointSeries.set(`${pt.r},${pt.c}`, rows);
      }
    }
  }

  const H = rawTimes.length;
  const X = [];
  const validTimes = [];

  for (let h = 0; h < H; h++) {
    let valid = true;
    const grid = Array.from({ length: GFS_LATS.length }, (_, r) =>
      Array.from({ length: GFS_LONS.length }, (__, c) => {
        const v = pointSeries.get(`${r},${c}`)[h];
        if (!v) valid = false;
        return v;
      })
    );
    if (valid) {
      X.push(grid);
      validTimes.push(rawTimes[h].replace(/[-T:]/g, "").slice(0, 10));
    }
  }

  const payload = {
    X,
    times: validTimes,
    fetchedAt: new Date().toISOString()
  };

  fs.mkdirSync(path.dirname(CACHE_PATH), { recursive: true });
  fs.writeFileSync(CACHE_PATH, JSON.stringify(payload), "utf8");

  return {
    X,
    times: validTimes,
    source: "open_meteo_live",
    cacheAgeMinutes: 0,
    fetchedAt: payload.fetchedAt
  };
}

function makeWindows(X, times, k = 3) {
  const H = X.length;
  const Xw = new Array(H);
  for (let i = 0; i < H; i++) {
    const win = new Array(k);
    for (let j = 0; j < k; j++) {
      const idx = Math.max(0, i - (k - 1 - j));
      win[j] = X[idx];
    }
    Xw[i] = win;
  }
  return { Xw, times };
}

async function getGfsInput({ scenario = "live", forecastHours = 48, forceRefresh = false } = {}) {
  const requestedHours = Math.max(12, Math.min(72, Number(forecastHours) || 48));

  if (scenario === "live") {
    try {
      const liveData = await fetchLiveOpenMeteoGfs(requestedHours, 2, forceRefresh);
      const { Xw, times } = makeWindows(liveData.X, liveData.times, 3);
      const offset = Math.min(2, Math.max(0, Xw.length - requestedHours));
      return {
        scenario: "live",
        source: liveData.source,
        sourceLabel:
          liveData.source === "open_meteo_live"
            ? "Open-Meteo GFS en vivo (27 km)"
            : `Open-Meteo GFS en caché (${liveData.cacheAgeMinutes} min)`,
        fetchedAt: liveData.fetchedAt,
        Xw: Xw.slice(offset),
        times: times.slice(offset),
        fallbackUsed: false
      };
    } catch (err) {
      if (fs.existsSync(CACHE_PATH)) {
        try {
          const cached = JSON.parse(fs.readFileSync(CACHE_PATH, "utf8"));
          const { Xw, times } = makeWindows(cached.X, cached.times, 3);
          const offset = Math.min(2, Math.max(0, Xw.length - requestedHours));
          return {
            scenario: "live",
            source: "open_meteo_stale_cache",
            sourceLabel: "Open-Meteo GFS (caché local de respaldo)",
            fetchedAt: cached.fetchedAt,
            Xw: Xw.slice(offset),
            times: times.slice(offset),
            fallbackUsed: true,
            warning: err.message
          };
        } catch (_) {
          // Seguir a fallback sintético
        }
      }

      const sim = buildScenarioGfsGrid("live_fallback", requestedHours);
      const { Xw, times } = makeWindows(sim.X, sim.times, 3);
      return {
        scenario: "live",
        source: "offline_gfs_fallback",
        sourceLabel: "Respaldo GFS offline (sin conexión a Open-Meteo)",
        fetchedAt: new Date().toISOString(),
        Xw: Xw.slice(2),
        times: times.slice(2),
        fallbackUsed: true,
        warning: err.message
      };
    }
  }

  const validScenario = ["helada_negra", "calor_viento", "rancha_nevada"].includes(scenario)
    ? scenario
    : "helada_negra";
  const sim = buildScenarioGfsGrid(validScenario, requestedHours);
  const { Xw, times } = makeWindows(sim.X, sim.times, 3);
  const meta = SCENARIOS.find((s) => s.id === validScenario);

  return {
    scenario: validScenario,
    source: `scenario_${validScenario}`,
    sourceLabel: meta ? meta.nombre : validScenario,
    fetchedAt: new Date().toISOString(),
    Xw: Xw.slice(2),
    times: times.slice(2),
    fallbackUsed: false
  };
}

module.exports = {
  SCENARIOS,
  getGfsInput,
  makeWindows,
  parseUtcCompact
};