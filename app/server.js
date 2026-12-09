"use strict";

const http = require("http");
const fs = require("fs");
const path = require("path");
const { URL } = require("url");

const { loadStaticGrid } = require("./engine/ancash_dem");
const { SCENARIOS, getGfsInput } = require("./engine/gfs_client");
const { runDownscaling, getEngineStatus } = require("./engine/downscaler");
const {
  CROP_CATALOG,
  COBERTURA_AJUSTES,
  evaluateFarm,
  buildMapLayers
} = require("./engine/agronomy");
const {
  getDomainBounds,
  isValidCoord,
  resolveLocation,
  searchPlaces,
  getElevation,
  reverseGeocode
} = require("./engine/geo_services");

const PUBLIC_DIR = path.resolve(__dirname, "public");
const DEFAULT_STORAGE_PATH = path.resolve(__dirname, "storage", "chacras.json");

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".webmanifest": "application/manifest+json; charset=utf-8",
  ".woff2": "font/woff2"
};

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on("data", (chunk) => {
      size += chunk.length;
      if (size > 2 * 1024 * 1024) {
        reject(new Error("Payload demasiado grande"));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      if (chunks.length === 0) return resolve({});
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
      } catch (err) {
        reject(new Error("JSON inválido"));
      }
    });
    req.on("error", reject);
  });
}

function sendJson(res, statusCode, data) {
  const body = JSON.stringify(data);
  res.writeHead(statusCode, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store"
  });
  res.end(body);
}

function createAppServer(options = {}) {
  const storagePath = options.storagePath || DEFAULT_STORAGE_PATH;
  const staticGrid = loadStaticGrid();
  const forecastCache = new Map();

  function loadChacras() {
    if (!fs.existsSync(storagePath)) return [];
    try {
      const data = JSON.parse(fs.readFileSync(storagePath, "utf8"));
      return Array.isArray(data) ? data : [];
    } catch (_) {
      return [];
    }
  }

  function saveChacras(list) {
    fs.mkdirSync(path.dirname(storagePath), { recursive: true });
    fs.writeFileSync(storagePath, JSON.stringify(list, null, 2), "utf8");
  }

  async function getForecastBundle(scenario = "live", horas = 48, refresh = false) {
    const h = Math.max(12, Math.min(72, Number(horas) || 48));
    const key = `${scenario}:${h}`;
    const existing = forecastCache.get(key);
    if (!refresh && existing && Date.now() - existing.createdAt < 15 * 60 * 1000) {
      return existing;
    }

    const gfs = await getGfsInput({ scenario, forecastHours: h, forceRefresh: refresh });
    const down = await runDownscaling(gfs.Xw, gfs.times, staticGrid, gfs.scenario, {
      Xfull: gfs.Xfull,
      timesFull: gfs.timesFull,
      targetOffset: gfs.targetOffset,
      targetLen: gfs.times.length
    });
    const maps = buildMapLayers(down.Y3k, down.Y27k, staticGrid);

    const bundle = {
      createdAt: Date.now(),
      scenario: gfs.scenario,
      source: gfs.source,
      sourceLabel: gfs.sourceLabel,
      fetchedAt: gfs.fetchedAt,
      fallbackUsed: gfs.fallbackUsed,
      warning: gfs.warning || null,
      times: gfs.times,
      inferenceMs: down.inferenceMs,
      usedBackend: down.usedBackend,
      usedBackendLabel: down.usedBackendLabel,
      Y3k: down.Y3k,
      Y27k: down.Y27k,
      maps
    };
    forecastCache.set(key, bundle);
    return bundle;
  }

  const server = http.createServer(async (req, res) => {
    try {
      const parsedUrl = new URL(req.url, `http://${req.headers.host || "localhost"}`);
      const pathname = parsedUrl.pathname;

      if (pathname === "/api/meta" && req.method === "GET") {
        return sendJson(res, 200, {
          appName: "ChacraEscudo 3K",
          grid: {
            rows: staticGrid.rows,
            cols: staticGrid.cols,
            wrfLats: staticGrid.wrfLats,
            wrfLons: staticGrid.wrfLons,
            gfsLats: staticGrid.gfsLats,
            gfsLons: staticGrid.gfsLons,
            demSource: staticGrid.source,
            domain: getDomainBounds(staticGrid)
          },
          presets: staticGrid.presets,
          crops: CROP_CATALOG,
          coberturas: COBERTURA_AJUSTES,
          scenarios: SCENARIOS,
          engine: getEngineStatus()
        });
      }

      if (pathname.startsWith("/api/geo/") && req.method === "GET") {
        const q = parsedUrl.searchParams;
        if (pathname === "/api/geo/buscar") {
          try {
            return sendJson(res, 200, { resultados: await searchPlaces(q.get("q"), staticGrid) });
          } catch (err) {
            return sendJson(res, 503, { error: "Búsqueda de lugares no disponible: " + err.message, resultados: [] });
          }
        }
        const lat = Number(q.get("lat"));
        const lon = Number(q.get("lon"));
        if (!isValidCoord(lat, lon)) return sendJson(res, 400, { error: "Coordenadas inválidas" });

        if (pathname === "/api/geo/resolver") {
          return sendJson(res, 200, resolveLocation(staticGrid, lat, lon));
        }
        if (pathname === "/api/geo/elevacion") {
          try {
            return sendJson(res, 200, { elevacion: await getElevation(lat, lon) });
          } catch (err) {
            return sendJson(res, 503, { error: "Altitud no disponible: " + err.message, elevacion: null });
          }
        }
        if (pathname === "/api/geo/reverso") {
          try {
            return sendJson(res, 200, await reverseGeocode(lat, lon));
          } catch (err) {
            return sendJson(res, 503, { error: "Dirección no disponible: " + err.message, lugar: null });
          }
        }
        return sendJson(res, 404, { error: "Endpoint geo no encontrado" });
      }

      if (pathname === "/api/chacras" && req.method === "GET") {
        return sendJson(res, 200, { chacras: loadChacras() });
      }

      if (pathname === "/api/chacras" && req.method === "POST") {
        const body = await readJsonBody(req);
        const chacras = loadChacras();
        const bLat = Number(body.lat);
        const bLon = Number(body.lon);
        const hasCoords = body.lat != null && body.lon != null && isValidCoord(bLat, bLon);
        const loc = hasCoords ? resolveLocation(staticGrid, bLat, bLon) : null;
        if (loc && !loc.inDomain) {
          return sendJson(res, 400, { error: "La ubicación está fuera de la zona cubierta a 3 km (Cordillera Blanca / Áncash)." });
        }
        const row = loc ? loc.row : Math.max(0, Math.min(staticGrid.rows - 1, Number(body.row ?? 35)));
        const col = loc ? loc.col : Math.max(0, Math.min(staticGrid.cols - 1, Number(body.col ?? 17)));
        const id =
          (body.id && String(body.id).trim()) ||
          `chacra-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;

        const nueva = {
          id,
          nombre: String(body.nombre || "Nueva Chacra").trim(),
          agricultor: String(body.agricultor || "Agricultor Local").trim(),
          localidad: String(body.localidad || `Celda (${row}, ${col})`).trim(),
          presetId: body.presetId || null,
          row,
          col,
          areaHa: Number(body.areaHa || 1.0),
          lat: loc ? Number(bLat.toFixed(5)) : staticGrid.wrfLats[row],
          lon: loc ? Number(bLon.toFixed(5)) : staticGrid.wrfLons[col],
          ubicacionFuente: body.ubicacionFuente || (loc ? "mapa" : "celda"),
          elevacionReal: body.elevacionReal != null ? Number(body.elevacionReal) : null,
          lugar: body.lugar ? String(body.lugar).slice(0, 160) : null,
          crops: Array.isArray(body.crops) && body.crops.length > 0
            ? body.crops
            : [{ cropId: "papa", etapa: "Desarrollo", cobertura: "campo_abierto", customThresholds: null }],
          accionesLog: []
        };
        chacras.push(nueva);
        saveChacras(chacras);
        return sendJson(res, 201, { chacra: nueva, chacras });
      }

      const actionMatch = pathname.match(/^\/api\/chacras\/([^/]+)\/acciones$/);
      if (actionMatch && req.method === "POST") {
        const id = decodeURIComponent(actionMatch[1]);
        const body = await readJsonBody(req);
        const chacras = loadChacras();
        const idx = chacras.findIndex((c) => c.id === id);
        if (idx === -1) return sendJson(res, 404, { error: "Chacra no encontrada" });

        const entry = {
          id: `act-${Date.now().toString(36)}`,
          fecha: new Date().toISOString(),
          usuario: String(body.usuario || chacras[idx].agricultor || "Agricultor"),
          detalle: String(body.detalle || "").trim()
        };
        if (!entry.detalle) return sendJson(res, 400, { error: "Falta detalle de la acción" });

        chacras[idx].accionesLog = [entry, ...(chacras[idx].accionesLog || [])].slice(0, 30);
        saveChacras(chacras);
        return sendJson(res, 201, { accion: entry, chacra: chacras[idx] });
      }

      const chacraMatch = pathname.match(/^\/api\/chacras\/([^/]+)$/);
      if (chacraMatch && req.method === "PUT") {
        const id = decodeURIComponent(chacraMatch[1]);
        const body = await readJsonBody(req);
        const chacras = loadChacras();
        const idx = chacras.findIndex((c) => c.id === id);
        if (idx === -1) return sendJson(res, 404, { error: "Chacra no encontrada" });

        const current = chacras[idx];
        const pLat = Number(body.lat);
        const pLon = Number(body.lon);
        const coordsChanged =
          body.lat != null && body.lon != null && isValidCoord(pLat, pLon) &&
          (pLat !== current.lat || pLon !== current.lon);
        const pLoc = coordsChanged ? resolveLocation(staticGrid, pLat, pLon) : null;
        if (pLoc && !pLoc.inDomain) {
          return sendJson(res, 400, { error: "La ubicación está fuera de la zona cubierta a 3 km (Cordillera Blanca / Áncash)." });
        }
        if (pLoc) {
          body.row = pLoc.row;
          body.col = pLoc.col;
        }
        const updated = {
          ...current,
          nombre: body.nombre != null ? String(body.nombre).trim() : current.nombre,
          agricultor: body.agricultor != null ? String(body.agricultor).trim() : current.agricultor,
          localidad: body.localidad != null ? String(body.localidad).trim() : current.localidad,
          presetId: body.presetId !== undefined ? body.presetId : current.presetId,
          row: body.row != null ? Math.max(0, Math.min(staticGrid.rows - 1, Number(body.row))) : current.row,
          col: body.col != null ? Math.max(0, Math.min(staticGrid.cols - 1, Number(body.col))) : current.col,
          areaHa: body.areaHa != null ? Number(body.areaHa) : current.areaHa,
          crops: Array.isArray(body.crops) ? body.crops : current.crops,
          lat: pLoc ? Number(pLat.toFixed(5)) : body.row != null || body.col != null ? (body.lat != null ? Number(body.lat) : current.lat) : current.lat,
          lon: pLoc ? Number(pLon.toFixed(5)) : body.row != null || body.col != null ? (body.lon != null ? Number(body.lon) : current.lon) : current.lon,
          ubicacionFuente: body.ubicacionFuente || current.ubicacionFuente || null,
          elevacionReal: body.elevacionReal !== undefined ? body.elevacionReal : current.elevacionReal ?? null,
          lugar: body.lugar !== undefined ? body.lugar : current.lugar ?? null
        };
        chacras[idx] = updated;
        saveChacras(chacras);
        return sendJson(res, 200, { chacra: updated, chacras });
      }

      if (chacraMatch && req.method === "DELETE") {
        const id = decodeURIComponent(chacraMatch[1]);
        const chacras = loadChacras();
        const filtered = chacras.filter((c) => c.id !== id);
        if (filtered.length === chacras.length) {
          return sendJson(res, 404, { error: "Chacra no encontrada" });
        }
        saveChacras(filtered);
        return sendJson(res, 200, { ok: true, chacras: filtered });
      }

      if (pathname === "/api/pronostico" && req.method === "GET") {
        const scenario = parsedUrl.searchParams.get("scenario") || "live";
        const horas = Number(parsedUrl.searchParams.get("horas") || 48);
        const refresh = parsedUrl.searchParams.get("refresh") === "1";

        const bundle = await getForecastBundle(scenario, horas, refresh);
        return sendJson(res, 200, {
          scenario: bundle.scenario,
          source: bundle.source,
          sourceLabel: bundle.sourceLabel,
          fetchedAt: bundle.fetchedAt,
          fallbackUsed: bundle.fallbackUsed,
          warning: bundle.warning,
          horas: bundle.times.length,
          times: bundle.times,
          inferenceMs: bundle.inferenceMs,
          usedBackend: bundle.usedBackend,
          usedBackendLabel: bundle.usedBackendLabel,
          maps: bundle.maps
        });
      }

      if (pathname === "/api/evaluar" && req.method === "POST") {
        const body = await readJsonBody(req);
        const scenario = body.scenario || "live";
        const horas = Number(body.horas || 48);
        const refresh = Boolean(body.refresh);

        const bundle = await getForecastBundle(scenario, horas, refresh);
        let farmData = null;

        if (body.chacraId) {
          const chacras = loadChacras();
          farmData = chacras.find((c) => c.id === body.chacraId) || null;
        }

        const row = body.row != null ? body.row : farmData ? farmData.row : 35;
        const col = body.col != null ? body.col : farmData ? farmData.col : 17;
        const crops = Array.isArray(body.crops) ? body.crops : farmData ? farmData.crops : [];
        const farmName = body.farmName || (farmData ? farmData.nombre : "Mi Chacra");

        const evaluation = evaluateFarm({
          farmName,
          row,
          col,
          crops,
          Y3k: bundle.Y3k,
          Y27k: bundle.Y27k,
          times: bundle.times,
          staticGrid
        });

        return sendJson(res, 200, {
          scenario: bundle.scenario,
          sourceLabel: bundle.sourceLabel,
          inferenceMs: bundle.inferenceMs,
          usedBackend: bundle.usedBackend,
          usedBackendLabel: bundle.usedBackendLabel,
          evaluation
        });
      }

      // Archivos estáticos de app/public
      let relPath = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
      const targetPath = path.resolve(PUBLIC_DIR, relPath);
      if (!targetPath.startsWith(PUBLIC_DIR)) {
        res.writeHead(403);
        return res.end("Forbidden");
      }

      if (fs.existsSync(targetPath) && fs.statSync(targetPath).isFile()) {
        const ext = path.extname(targetPath).toLowerCase();
        const headers = { "Content-Type": MIME_TYPES[ext] || "application/octet-stream" };
        if (relPath === "sw.js") headers["Cache-Control"] = "no-cache";
        res.writeHead(200, headers);
        return fs.createReadStream(targetPath).pipe(res);
      }

      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Not Found");
    } catch (err) {
      sendJson(res, 500, { error: err.message || "Error interno del servidor" });
    }
  });

  return { server, staticGrid };
}

if (require.main === module) {
  const port = Number(process.env.PORT || 3000);
  const { server } = createAppServer();
  server.listen(port, () => {
    console.log(`[Amachay] Servidor listo en http://localhost:${port} · Motor: ${getEngineStatus().backendLabel}`);
  });
}

module.exports = { createAppServer };