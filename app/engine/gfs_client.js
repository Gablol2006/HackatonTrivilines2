"use strict";

const fs = require("fs");
const path = require("path");
const dns = require("dns");
if (dns.setDefaultResultOrder) dns.setDefaultResultOrder("ipv4first");
const { GFS_LATS, GFS_LONS } = require("./ancash_dem");

const OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast";
const HOURLY_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m";
const CACHE_PATH = path.resolve(__dirname, "..", "cache", "gfs_cache.json");
const PAST_CONTEXT_HOURS = 120;
const FUTURE_PAD_HOURS = 9;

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

function buildTimeAxis(totalHours, pastHours = PAST_CONTEXT_HOURS, futurePad = FUTURE_PAD_HOURS) {
  const now = new Date();
  now.setUTCMinutes(0, 0, 0);
  const startMs = now.getTime() - pastHours * 3600 * 1000;
  const count = pastHours + totalHours + futurePad;
  const times = new Array(count);
  for (let i = 0; i < count; i++) {
    times[i] = formatUtcCompact(new Date(startMs + i * 3600 * 1000));
  }
  return times;
}

function buildScenarioGfsGrid(scenarioId = "helada_negra", forecastHours = 48) {
  const pastHours = PAST_CONTEXT_HOURS;
  const futurePad = FUTURE_PAD_HOURS;
  const times = buildTimeAxis(forecastHours, pastHours, futurePad);
  const H = times.length;
  const R = GFS_LATS.length;
  const C = GFS_LONS.length;

  const X = new Array(H);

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

    const gridR = new Array(R);
    for (let r = 0; r < R; r++) {
      const lat = GFS_LATS[r];
      const latFactor = (lat - -9.25) * 0.9;
      const rowC = new Array(C);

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
          rh = Math.max(96, rh + 8);
          if (lon <= -77.45) {
            tC -= 12.0;
            rh = Math.max(rh, 98);
          } else if (lon >= -77.05) {
            tC += 7.5;
            rh = Math.max(rh, 96);
          } else {
            tC += 1.5;
            rh = Math.max(rh, 97);
          }
        }
        rh = Math.max(18, Math.min(99, rh));

        const u = cfg.uBase - cfg.windAmp * afternoonGust - 0.6 * synoptic;
        const v = cfg.vBase + cfg.windAmp * 0.55 * afternoonGust + 0.4 * Math.cos(r * 0.3);

        rowC[c] = [
          Number(rh.toFixed(2)),
          Number((tC + 273.15).toFixed(2)),
          Number(u.toFixed(2)),
          Number(v.toFixed(2))
        ];
      }
      gridR[r] = rowC;
    }
    X[hIdx] = gridR;
  }

  return { X, times, pastHours, futurePad };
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

async function fetchLiveOpenMeteoGfs(
  forecastHours = 48,
  pastHours = PAST_CONTEXT_HOURS,
  forceRefresh = false,
  cacheMaxAgeHours = 2.0
) {
  const reqForecastWithPad = Math.max(72, forecastHours) + FUTURE_PAD_HOURS;

  if (!forceRefresh && fs.existsSync(CACHE_PATH)) {
    try {
      const stat = fs.statSync(CACHE_PATH);
      const ageHours = (Date.now() - stat.mtimeMs) / 3600000;
      if (ageHours < cacheMaxAgeHours) {
        const cached = JSON.parse(fs.readFileSync(CACHE_PATH, "utf8"));
        if (
          cached &&
          cached.version === 2 &&
          Number(cached.pastHours || 0) >= pastHours &&
          Number(cached.forecastHours || 0) >= forecastHours + FUTURE_PAD_HOURS &&
          Array.isArray(cached.X) &&
          Array.isArray(cached.times) &&
          cached.X.length >= pastHours + forecastHours
        ) {
          return {
            X: cached.X,
            times: cached.times,
            pastHours: cached.pastHours,
            futurePad: cached.futurePad || FUTURE_PAD_HOURS,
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
          reqForecastWithPad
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
    version: 2,
    pastHours,
    forecastHours: reqForecastWithPad,
    futurePad: FUTURE_PAD_HOURS,
    X,
    times: validTimes,
    fetchedAt: new Date().toISOString()
  };

  fs.mkdirSync(path.dirname(CACHE_PATH), { recursive: true });
  fs.writeFileSync(CACHE_PATH, JSON.stringify(payload), "utf8");

  return {
    X,
    times: validTimes,
    pastHours,
    futurePad: FUTURE_PAD_HOURS,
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

function resolveTargetSlice(times, requestedHours, pastHint = PAST_CONTEXT_HOURS) {
  const now = new Date();
  now.setUTCMinutes(0, 0, 0);
  const nowCompact = formatUtcCompact(now);
  let offset = times.indexOf(nowCompact);
  if (offset < 0 || offset + requestedHours > times.length) {
    offset = Math.min(pastHint, Math.max(0, times.length - requestedHours));
  }
  if (offset + requestedHours > times.length) {
    offset = Math.max(0, times.length - requestedHours);
  }
  const targetLen = Math.min(requestedHours, times.length - offset);
  return { offset, targetLen };
}

async function getGfsInput({ scenario = "live", forecastHours = 48, forceRefresh = false } = {}) {
  const requestedHours = Math.max(12, Math.min(72, Number(forecastHours) || 48));

  if (scenario === "live") {
    try {
      const liveData = await fetchLiveOpenMeteoGfs(requestedHours, PAST_CONTEXT_HOURS, forceRefresh);
      const { Xw, times } = makeWindows(liveData.X, liveData.times, 3);
      const { offset, targetLen } = resolveTargetSlice(
        times,
        requestedHours,
        liveData.pastHours ?? PAST_CONTEXT_HOURS
      );
      return {
        scenario: "live",
        source: liveData.source,
        sourceLabel:
          liveData.source === "open_meteo_live"
            ? "Open-Meteo GFS en vivo (27 km)"
            : `Open-Meteo GFS en caché (${liveData.cacheAgeMinutes} min)`,
        fetchedAt: liveData.fetchedAt,
        Xw: Xw.slice(offset, offset + targetLen),
        times: times.slice(offset, offset + targetLen),
        Xfull: liveData.X,
        timesFull: liveData.times,
        targetOffset: offset,
        fallbackUsed: false
      };
    } catch (err) {
      if (fs.existsSync(CACHE_PATH)) {
        try {
          const cached = JSON.parse(fs.readFileSync(CACHE_PATH, "utf8"));
          const { Xw, times } = makeWindows(cached.X, cached.times, 3);
          const { offset, targetLen } = resolveTargetSlice(
            times,
            requestedHours,
            cached.pastHours ?? 2
          );
          return {
            scenario: "live",
            source: "open_meteo_stale_cache",
            sourceLabel: "Open-Meteo GFS (caché local de respaldo)",
            fetchedAt: cached.fetchedAt,
            Xw: Xw.slice(offset, offset + targetLen),
            times: times.slice(offset, offset + targetLen),
            Xfull: cached.X,
            timesFull: cached.times,
            targetOffset: offset,
            fallbackUsed: true,
            warning: err.message
          };
        } catch (_) {
          // Seguir a fallback sintético
        }
      }

      const sim = buildScenarioGfsGrid("live_fallback", requestedHours);
      const { Xw, times } = makeWindows(sim.X, sim.times, 3);
      const offset = sim.pastHours;
      return {
        scenario: "live",
        source: "offline_gfs_fallback",
        sourceLabel: "Respaldo GFS offline (sin conexión a Open-Meteo)",
        fetchedAt: new Date().toISOString(),
        Xw: Xw.slice(offset, offset + requestedHours),
        times: times.slice(offset, offset + requestedHours),
        Xfull: sim.X,
        timesFull: sim.times,
        targetOffset: offset,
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
  const offset = sim.pastHours;

  return {
    scenario: validScenario,
    source: `scenario_${validScenario}`,
    sourceLabel: meta ? meta.nombre : validScenario,
    fetchedAt: new Date().toISOString(),
    Xw: Xw.slice(offset, offset + requestedHours),
    times: times.slice(offset, offset + requestedHours),
    Xfull: sim.X,
    timesFull: sim.times,
    targetOffset: offset,
    fallbackUsed: false
  };
}

module.exports = {
  SCENARIOS,
  getGfsInput,
  makeWindows,
  parseUtcCompact
};
