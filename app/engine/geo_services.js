"use strict";

/**
 * Servicios de ubicación de ChacraEscudo 3K (todos gratuitos y sin API key):
 *  - Open-Meteo Geocoding API  -> buscar un lugar por nombre ("Carhuaz")
 *  - Open-Meteo Elevation API  -> altitud real del punto (Copernicus DEM 90 m)
 *  - Nominatim (OpenStreetMap) -> dirección aproximada del punto (máx. 1 consulta/segundo)
 * El servidor hace de intermediario: identifica la app (User-Agent), guarda caché
 * y respeta los límites de uso, así el navegador del agricultor nunca llama directo.
 */
const { nearestIndex } = require("./ancash_dem");

const USER_AGENT = "ChacraEscudo3K/1.0 (Hackathon IA PUCP 2026; demo local)";
const cache = new Map();
const CACHE_TTL_MS = 24 * 3600 * 1000;
let nominatimQueue = Promise.resolve();
let lastNominatimAt = 0;

async function fetchJson(url, timeoutMs = 10000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      headers: { "User-Agent": USER_AGENT, "Accept-Language": "es" }
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

async function cached(key, loader) {
  const hit = cache.get(key);
  if (hit && Date.now() - hit.at < CACHE_TTL_MS) return hit.value;
  const value = await loader();
  cache.set(key, { at: Date.now(), value });
  if (cache.size > 2000) cache.delete(cache.keys().next().value);
  return value;
}

function getDomainBounds(staticGrid) {
  const lats = staticGrid.wrfLats;
  const lons = staticGrid.wrfLons;
  const dLat = Math.abs(lats[1] - lats[0]);
  const dLon = Math.abs(lons[1] - lons[0]);
  return {
    latMin: Math.min(...lats) - dLat / 2,
    latMax: Math.max(...lats) + dLat / 2,
    lonMin: Math.min(...lons) - dLon / 2,
    lonMax: Math.max(...lons) + dLon / 2,
    dLat,
    dLon
  };
}

function isValidCoord(lat, lon) {
  return Number.isFinite(lat) && Number.isFinite(lon) && Math.abs(lat) <= 90 && Math.abs(lon) <= 180;
}

/** Convierte lat/lon en la celda 3x3 km del modelo (fila 0 = sur, col 0 = oeste). */
function resolveLocation(staticGrid, lat, lon) {
  const b = getDomainBounds(staticGrid);
  const inDomain = lat >= b.latMin && lat <= b.latMax && lon >= b.lonMin && lon <= b.lonMax;
  const row = nearestIndex(staticGrid.wrfLats, lat);
  const col = nearestIndex(staticGrid.wrfLons, lon);
  const cLat = staticGrid.wrfLats[row];
  const cLon = staticGrid.wrfLons[col];

  let nearestPreset = null;
  let bestKm = Infinity;
  for (const p of staticGrid.presets) {
    const km = Math.hypot((p.latGrid - lat) * 111.0, (p.lonGrid - lon) * 109.5);
    if (km < bestKm) {
      bestKm = km;
      nearestPreset = { id: p.id, nombre: p.nombre, km: Number(km.toFixed(1)) };
    }
  }

  return {
    lat,
    lon,
    inDomain,
    row,
    col,
    cellCenter: { lat: cLat, lon: cLon },
    cellBounds: [
      [cLat - b.dLat / 2, cLon - b.dLon / 2],
      [cLat + b.dLat / 2, cLon + b.dLon / 2]
    ],
    dem3k: Math.round(staticGrid.dem[row][col]),
    dem27k: Math.round(staticGrid.demSmooth[row][col]),
    nearestPreset,
    domain: b
  };
}

async function searchPlaces(query, staticGrid) {
  const q = String(query || "").trim().slice(0, 80);
  if (q.length < 2) return [];
  const results = await cached(`geo:${q.toLowerCase()}`, async () => {
    const url =
      "https://geocoding-api.open-meteo.com/v1/search?" +
      new URLSearchParams({ name: q, count: "10", language: "es", format: "json", countryCode: "PE" });
    const data = await fetchJson(url);
    return (data.results || []).map((r) => ({
      nombre: r.name,
      region: [r.admin3, r.admin2, r.admin1].filter(Boolean).join(", "),
      lat: r.latitude,
      lon: r.longitude,
      elevacion: r.elevation != null ? Math.round(r.elevation) : null
    }));
  });
  const b = getDomainBounds(staticGrid);
  return results
    .map((r) => ({
      ...r,
      inDomain: r.lat >= b.latMin && r.lat <= b.latMax && r.lon >= b.lonMin && r.lon <= b.lonMax
    }))
    .sort((a, b2) => Number(b2.inDomain) - Number(a.inDomain));
}

async function getElevation(lat, lon) {
  const key = `elev:${lat.toFixed(4)},${lon.toFixed(4)}`;
  return cached(key, async () => {
    const url = `https://api.open-meteo.com/v1/elevation?latitude=${lat.toFixed(5)}&longitude=${lon.toFixed(5)}`;
    const data = await fetchJson(url);
    const val = Array.isArray(data.elevation) ? data.elevation[0] : null;
    return val != null ? Math.round(val) : null;
  });
}

/** Nominatim exige máximo 1 consulta por segundo: se encolan y espacian las llamadas. */
function reverseGeocode(lat, lon) {
  const key = `rev:${lat.toFixed(3)},${lon.toFixed(3)}`;
  return cached(key, () => {
    const job = nominatimQueue.then(async () => {
      const wait = Math.max(0, 1100 - (Date.now() - lastNominatimAt));
      if (wait) await new Promise((r) => setTimeout(r, wait));
      lastNominatimAt = Date.now();
      const url =
        "https://nominatim.openstreetmap.org/reverse?" +
        new URLSearchParams({ format: "jsonv2", lat: lat.toFixed(5), lon: lon.toFixed(5), zoom: "14", "accept-language": "es" });
      const data = await fetchJson(url);
      const a = data.address || {};
      return {
        lugar: a.village || a.town || a.city || a.hamlet || a.suburb || a.county || null,
        provincia: a.county || a.state_district || null,
        region: a.state || null,
        direccion: data.display_name || null
      };
    });
    nominatimQueue = job.catch(() => null);
    return job;
  });
}

module.exports = {
  getDomainBounds,
  isValidCoord,
  resolveLocation,
  searchPlaces,
  getElevation,
  reverseGeocode
};