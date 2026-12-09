"use strict";

const state = {
  meta: null,
  chacras: [],
  activeFarmId: null,
  draftFarm: null,
  forecast: null,
  evaluation: null,
  scenario: "live",
  horas: 48,
  activeLayer: "tmin",
  mapRes: "3",
  chartVar: "tC",
  chartCropId: null,
  bulletinLang: "es",
  dayIdx: 0,
  view: "panel"
};

const $ = (id) => document.getElementById(id);
const els = {
  scenarioSelect: $("scenarioSelect"),
  horizonSelect: $("horizonSelect"),
  btnRefresh: $("btnRefresh"),
  engineBadge: $("engineBadge"),
  sourceBanner: $("sourceBanner"),
  themeBtn: $("themeBtn"),
  themeIco: $("themeIco"),
  kpiStatusCard: $("kpiStatusCard"),
  kpiOverall: $("kpiOverall"),
  kpiPrioritySub: $("kpiPrioritySub"),
  kpiAnticipation: $("kpiAnticipation"),
  kpiAnticipationSub: $("kpiAnticipationSub"),
  ringArc: $("ringArc"),
  kpiCropsRatio: $("kpiCropsRatio"),
  kpiCropsSub: $("kpiCropsSub"),
  alertList: $("alertList"),
  kpiGap: $("kpiGap"),
  kpiGapSub: $("kpiGapSub"),
  days: $("days"),
  dayChart: $("dayChart"),
  dMin: $("dMin"),
  dMax: $("dMax"),
  windBars: $("windBars"),
  windMax: $("windMax"),
  windSub: $("windSub"),
  timeline: $("timeline"),
  tlStart: $("tlStart"),
  tlStartSub: $("tlStartSub"),
  tlEnd: $("tlEnd"),
  tlEndSub: $("tlEndSub"),
  tlIco: $("tlIco"),
  tlDur: $("tlDur"),
  tiles: $("tiles"),
  mainMap: $("mainMap"),
  resSeg: $("resSeg"),
  zIn: $("zIn"),
  zOut: $("zOut"),
  btnLocate: $("btnLocate"),
  mapReadout: $("mapReadout"),
  farmSelect: $("farmSelect"),
  btnNewFarm: $("btnNewFarm"),
  btnEditFarm: $("btnEditFarm"),
  farmNameStatic: $("farmNameStatic"),
  farmFarmerStatic: $("farmFarmerStatic"),
  farmMiniMap: $("farmMiniMap"),
  locationChip: $("locationChip"),
  cropPicker: $("cropPicker"),
  thresholdsEditor: $("thresholdsEditor"),
  btnSaveFarm: $("btnSaveFarm"),
  saveToast: $("saveToast"),
  layerTabs: $("layerTabs"),
  canvas27k: $("canvas27k"),
  canvas3k: $("canvas3k"),
  legendTitle: $("legendTitle"),
  legendBar: $("legendBar"),
  legendMin: $("legendMin"),
  legendMid: $("legendMid"),
  legendMax: $("legendMax"),
  gapCallout: $("gapCallout"),
  hoverReadout: $("hoverReadout"),
  lblHoras: $("lblHoras"),
  priorityBanner: $("priorityBanner"),
  riskMatrixWrap: $("riskMatrixWrap"),
  cellDetail: $("cellDetail"),
  chartCropSelect: $("chartCropSelect"),
  chartVarTabs: $("chartVarTabs"),
  chartCanvas: $("chartCanvas"),
  customActionInput: $("customActionInput"),
  btnLogAction: $("btnLogAction"),
  actionsLog: $("actionsLog"),
  bulletinTabs: $("bulletinTabs"),
  bulletinText: $("bulletinText"),
  btnCopyBulletin: $("btnCopyBulletin"),
  newFarmModal: $("newFarmModal"),
  newFarmName: $("newFarmName"),
  newFarmFarmer: $("newFarmFarmer"),
  newFarmPreset: $("newFarmPreset"),
  btnCloseModal: $("btnCloseModal"),
  btnCancelModal: $("btnCancelModal"),
  btnConfirmNewFarm: $("btnConfirmNewFarm")
};

const RISKS = [
  ["helada", "Helada"],
  ["calor", "Calor"],
  ["viento", "Viento"],
  ["rancha", "Rancha"],
  ["nevada", "Nevada"]
];
const LEVEL_WORD = { rojo: "Peligro", ambar: "Cuidado", verde: "Bien" };
const LEVEL_MARK = { rojo: "!!", ambar: "!", verde: "·" };
const LEVEL_RANK = { verde: 0, ambar: 1, rojo: 2 };
const RING_LEN = 251.3;

// ---------- Utilidades ----------
async function api(url, options = {}) {
  const res = await fetch(url, { headers: { "Content-Type": "application/json" }, ...options });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}
const cloneFarm = (farm) => JSON.parse(JSON.stringify(farm));
const getCropMeta = (cropId) => state.meta.crops.find((c) => c.id === cropId);
const cssVar = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const esc = (s) =>
  String(s == null ? "" : s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
const iconId = (cropId) => {
  const known = ["papa", "arveja", "haba", "lechuga", "zanahoria", "fresa", "palto", "arandano"];
  if (cropId === "maiz_choclo") return "maiz";
  return known.includes(cropId) ? cropId : "hoja";
};
const svg = (id, cls = "ico sm") => `<svg class="${cls}"><use href="#i-${id}"/></svg>`;
const cropIcon = (cropId, cls) => svg(iconId(cropId), cls);
// "Mié 02/12 23:00" → "Mié 23:00" (corto) o "Mié 02/12" (día)
const shortWhen = (lima) => (lima ? lima.replace(/ \d{2}\/\d{2}/, "") : "");
const dayKey = (lima) => (lima ? lima.split(" ").slice(0, 2).join(" ") : "");
const hourOf = (p) => Number(String(p.timeLima || "").slice(-5, -3));
const worst = (a, b) => (LEVEL_RANK[a] >= LEVEL_RANK[b] ? a : b);

function showToast(msg) {
  els.saveToast.textContent = msg;
  setTimeout(() => {
    if (els.saveToast.textContent === msg) els.saveToast.textContent = "";
  }, 3000);
}

// ---------- Colores de capas ----------
function interpolateStops(stops, t) {
  const pos = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(pos));
  const f = pos - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return `rgb(${a.map((x, k) => Math.round(x + (b[k] - x) * f)).join(",")})`;
}
const PALETTES = {
  temp: [[33, 102, 172], [103, 169, 207], [247, 247, 247], [253, 174, 97], [215, 25, 28]],
  humidity: [[245, 224, 175], [171, 217, 233], [69, 117, 180], [35, 62, 145]],
  wind: [[237, 248, 233], [161, 217, 155], [254, 178, 76], [227, 26, 28]],
  dem: [[61, 138, 69], [186, 206, 110], [168, 132, 86], [215, 215, 222], [255, 255, 255]]
};
function getColorForValue(val, min, max, palette) {
  const t = Math.max(0, Math.min(1, (val - min) / (max - min || 1)));
  return interpolateStops(PALETTES[palette] || PALETTES.dem, t);
}
function getLayerConfig(layer) {
  const configs = {
    tmin: { title: "Temp. mínima", min: -6, max: 16, palette: "temp", unit: "°C" },
    tmax: { title: "Temp. máxima", min: 2, max: 32, palette: "temp", unit: "°C" },
    rhmax: { title: "Humedad máx.", min: 40, max: 100, palette: "humidity", unit: "%" },
    wmax: { title: "Viento máx.", min: 1, max: 14, palette: "wind", unit: "m/s" },
    dem: { title: "Relieve", min: 1200, max: 6000, palette: "dem", unit: "m" }
  };
  return configs[layer] || configs.tmin;
}
function layerMatrix(layer, res) {
  const maps = state.forecast.maps;
  if (layer === "dem") return res === "27" ? maps.demSmooth || maps.dem : maps.dem;
  return res === "27" ? maps.layers27k[layer] : maps.layers3k[layer];
}
// Valor de una celda; en 27 km se muestrea el centro de bloques de 9×6 celdas.
function cellValue(matrix, r, c, is27k) {
  if (!is27k) return matrix[r][c];
  const rows = matrix.length;
  const cols = matrix[0].length;
  const br = Math.min(rows - 1, Math.floor(r / 9) * 9 + 4);
  const bc = Math.min(cols - 1, Math.floor(c / 6) * 6 + 3);
  return matrix[br][bc];
}
// Dibuja la grilla con el norte arriba (fila 0 = sur).
function paintGrid(canvas, matrix, cfg, is27k) {
  const ctx = canvas.getContext("2d");
  const rows = matrix.length;
  const cols = matrix[0].length;
  const cw = canvas.width / cols;
  const ch = canvas.height / rows;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (let r = 0; r < rows; r++) {
    const y = canvas.height - (r + 1) * ch;
    for (let c = 0; c < cols; c++) {
      ctx.fillStyle = getColorForValue(cellValue(matrix, r, c, is27k), cfg.min, cfg.max, cfg.palette);
      ctx.fillRect(Math.floor(c * cw), Math.floor(y), Math.ceil(cw) + 1, Math.ceil(ch) + 1);
    }
  }
  return { ctx, cw, ch };
}
function farmDot(ctx, x, y, s) {
  ctx.save();
  ctx.fillStyle = "rgba(200,80,44,.3)";
  ctx.beginPath();
  ctx.arc(x, y, 13 * s, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#c8502c";
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 3 * s;
  ctx.beginPath();
  ctx.arc(x, y, 6.5 * s, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

// ---------- Tema ----------
function setTheme(t) {
  document.documentElement.setAttribute("data-theme", t);
  try {
    localStorage.setItem("ce-theme", t);
  } catch (e) {
    /* almacenamiento no disponible */
  }
  els.themeIco.setAttribute("href", t === "dark" ? "#i-sol" : "#i-luna");
  drawDayChart();
  renderChart();
}

// ---------- Vistas ----------
function showView(v) {
  state.view = v;
  document.querySelectorAll(".view").forEach((x) => x.classList.toggle("on", x.id === `v-${v}`));
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
  window.scrollTo(0, 0);
  if (v === "panel") {
    if (mainMapState.map) mainMapState.map.invalidateSize();
    drawDayChart();
  }
  if (v === "pronostico") renderChart();
  if (v === "chacra" && miniMapState.map) {
    miniMapState.map.invalidateSize();
    if (state.draftFarm) renderFarmMiniMap(state.draftFarm);
  }
}

// ---------- Ubicación de la chacra ----------
function farmLatLon(farm) {
  const g = state.meta.grid;
  return {
    lat: farm.lat != null ? Number(farm.lat) : g.wrfLats[farm.row],
    lon: farm.lon != null ? Number(farm.lon) : g.wrfLons[farm.col]
  };
}
function cellBoundsOf(row, col) {
  const g = state.meta.grid;
  const dLat = g.domain ? g.domain.dLat : 0.027;
  const dLon = g.domain ? g.domain.dLon : 0.03;
  const cLat = g.wrfLats[row];
  const cLon = g.wrfLons[col];
  return [[cLat - dLat / 2, cLon - dLon / 2], [cLat + dLat / 2, cLon + dLon / 2]];
}
function cellAt(lat, lon) {
  const g = state.meta.grid;
  const d = g.domain;
  if (!d || lat < d.latMin || lat > d.latMax || lon < d.lonMin || lon > d.lonMax) return null;
  const r = Math.max(0, Math.min(g.rows - 1, Math.round((lat - g.wrfLats[0]) / d.dLat)));
  const c = Math.max(0, Math.min(g.cols - 1, Math.round((lon - g.wrfLons[0]) / d.dLon)));
  return { r, c };
}
function readoutText(r, c) {
  const cfg = getLayerConfig(state.activeLayer);
  const maps = state.forecast.maps;
  const v3 = cellValue(layerMatrix(state.activeLayer, "3"), r, c, false);
  const v27 = cellValue(layerMatrix(state.activeLayer, "27"), r, c, true);
  return `${maps.dem[r][c]} m · 3 km ${v3} ${cfg.unit} · 27 km ${v27} ${cfg.unit}`;
}

// ---------- Mapa principal (Leaflet + grilla 3 km) ----------
const mainMapState = { map: null, overlay: null, marker: null, rect: null, canvas: null };

function initMainMap() {
  if (mainMapState.map || typeof L === "undefined") return;
  L.Icon.Default.imagePath = "vendor/leaflet/images/";
  const map = L.map(els.mainMap, { zoomControl: false, attributionControl: true });
  L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
    maxZoom: 16,
    subdomains: "abc",
    attribution: "&copy; OpenStreetMap &copy; OpenTopoMap"
  }).addTo(map);
  mainMapState.map = map;
  mainMapState.canvas = document.createElement("canvas");
  const d = state.meta.grid.domain;
  map.setView([(d.latMin + d.latMax) / 2, (d.lonMin + d.lonMax) / 2], 9);
  map.on("click mousemove", (e) => {
    if (!state.forecast) return;
    const cell = cellAt(e.latlng.lat, e.latlng.lng);
    els.mapReadout.textContent = cell ? readoutText(cell.r, cell.c) : "Fuera de la zona del modelo.";
  });
  els.zIn.addEventListener("click", () => map.zoomIn());
  els.zOut.addEventListener("click", () => map.zoomOut());
}

function renderMainMap(recenter) {
  const m = mainMapState;
  if (!m.map || !state.forecast) return;
  const g = state.meta.grid;
  const d = g.domain;
  const cfg = getLayerConfig(state.activeLayer);
  m.canvas.width = g.cols * 8;
  m.canvas.height = g.rows * 8;
  paintGrid(m.canvas, layerMatrix(state.activeLayer, state.mapRes), cfg, state.mapRes === "27");
  const url = m.canvas.toDataURL();
  const bounds = [[d.latMin, d.lonMin], [d.latMax, d.lonMax]];
  if (m.overlay) m.overlay.setUrl(url);
  else m.overlay = L.imageOverlay(url, bounds, { opacity: 0.5, className: "grid-overlay" }).addTo(m.map);

  const farm = state.draftFarm;
  if (!farm) return;
  const p = farmLatLon(farm);
  const label = `${esc(farm.nombre || "Mi chacra")}${state.evaluation ? ` · ${state.evaluation.location.elevationM} m` : ""}`;
  if (!m.marker) {
    m.rect = L.rectangle(cellBoundsOf(farm.row, farm.col), { color: "#c8502c", weight: 2, fillOpacity: 0.08, interactive: false }).addTo(m.map);
    m.marker = L.marker([p.lat, p.lon], {
      icon: L.divIcon({ className: "", html: '<div class="farm-pin"></div>', iconSize: [22, 22], iconAnchor: [11, 11] }),
      keyboard: false
    })
      .addTo(m.map)
      .bindTooltip(label, { permanent: true, direction: "right", offset: [14, 0], className: "farm-tip" });
    recenter = true;
  } else {
    m.marker.setLatLng([p.lat, p.lon]);
    m.marker.setTooltipContent(label);
    m.rect.setBounds(cellBoundsOf(farm.row, farm.col));
  }
  if (recenter) m.map.setView([p.lat, p.lon], 11, { animate: false });
}

function renderMaps() {
  if (!state.forecast || !state.draftFarm) return;
  const cfg = getLayerConfig(state.activeLayer);
  renderMainMap(false);

  // Comparativa (vista Pronóstico)
  [[els.canvas27k, "27"], [els.canvas3k, "3"]].forEach(([cv, res]) => {
    const g = paintGrid(cv, layerMatrix(state.activeLayer, res), cfg, res === "27");
    const x = (state.draftFarm.col + 0.5) * g.cw;
    const y = cv.height - (state.draftFarm.row + 0.5) * g.ch;
    farmDot(g.ctx, x, y, 1.4);
  });

  els.legendTitle.textContent = `${cfg.title} · ${state.mapRes} km`;
  els.legendBar.style.background = `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1]
    .map((t) => getColorForValue(cfg.min + t * (cfg.max - cfg.min), cfg.min, cfg.max, cfg.palette))
    .join(",")})`;
  els.legendMin.textContent = `${cfg.min} ${cfg.unit}`;
  els.legendMid.textContent = `${Math.round((cfg.min + cfg.max) / 2)} ${cfg.unit}`;
  els.legendMax.textContent = `${cfg.max} ${cfg.unit}`;
}

// ---------- Minimapa (Mi chacra) ----------
const miniMapState = { map: null, marker: null, rect: null };
function renderFarmMiniMap(farm) {
  if (!els.farmMiniMap || !state.meta || !farm || typeof L === "undefined") return;
  const p = farmLatLon(farm);
  const bounds = cellBoundsOf(farm.row, farm.col);
  if (!miniMapState.map) {
    L.Icon.Default.imagePath = "vendor/leaflet/images/";
    miniMapState.map = L.map(els.farmMiniMap, {
      zoomControl: false,
      dragging: false,
      scrollWheelZoom: false,
      doubleClickZoom: false,
      boxZoom: false,
      keyboard: false,
      touchZoom: false
    }).setView([p.lat, p.lon], 12);
    L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
      maxZoom: 17,
      subdomains: "abc",
      attribution: "&copy; OpenTopoMap / OSM"
    }).addTo(miniMapState.map);
    miniMapState.rect = L.rectangle(bounds, { color: "#c8502c", weight: 2, fillOpacity: 0.12, interactive: false }).addTo(miniMapState.map);
    miniMapState.marker = L.marker([p.lat, p.lon], {
      icon: L.divIcon({ className: "", html: '<div class="farm-pin"></div>', iconSize: [22, 22], iconAnchor: [11, 11] }),
      interactive: false
    }).addTo(miniMapState.map);
  } else {
    miniMapState.map.setView([p.lat, p.lon], 12, { animate: false });
    miniMapState.marker.setLatLng([p.lat, p.lon]);
    miniMapState.rect.setBounds(bounds);
  }
}

// ---------- Mi chacra + límites ----------
function renderFarm() {
  const farm = state.draftFarm;
  if (!farm || !state.meta) return;

  els.farmSelect.innerHTML = state.chacras
    .map((f) => `<option value="${esc(f.id)}" ${f.id === farm.id ? "selected" : ""}>${esc(f.nombre)}</option>`)
    .join("");
  els.farmNameStatic.textContent = farm.nombre || "Mi chacra";
  els.farmFarmerStatic.textContent = farm.agricultor || "Agricultor local";
  renderFarmMiniMap(farm);

  const loc = state.evaluation && state.evaluation.location;
  const p = farmLatLon(farm);
  const elevExtra = farm.elevacionReal != null ? ` · real ${farm.elevacionReal} m` : "";
  els.locationChip.textContent = loc
    ? `${p.lat.toFixed(4)}, ${p.lon.toFixed(4)} · ${loc.elevationM} m (modelo 3 km)${elevExtra} · celda (${loc.row}, ${loc.col})`
    : `${p.lat.toFixed(4)}, ${p.lon.toFixed(4)} · celda (${farm.row}, ${farm.col})`;

  const selected = new Set(farm.crops.map((c) => c.cropId));
  els.cropPicker.innerHTML = state.meta.crops
    .map(
      (c) => `<div class="crop-chip ${selected.has(c.id) ? "selected" : ""}" data-crop-id="${esc(c.id)}">
        ${cropIcon(c.id, "ico lg")}<span>${esc(c.nombre.split(" ")[0])}</span></div>`
    )
    .join("");

  els.thresholdsEditor.innerHTML = farm.crops
    .map((cfg, idx) => {
      const meta = getCropMeta(cfg.cropId);
      if (!meta) return "";
      const th = cfg.customThresholds || meta.defaults;
      const isMod = Boolean(cfg.customThresholds) || (cfg.cobertura && cfg.cobertura !== "campo_abierto");
      const num = (label, key, step, extra = "") =>
        `<label class="thresh-field">${label}<input type="number" step="${step}" ${extra} class="inp-thresh" data-idx="${idx}" data-key="${key}" value="${
          th[key] != null ? th[key] : meta.defaults[key]
        }" /></label>`;
      return `
      <div class="thresh-card" data-idx="${idx}">
        <div class="thresh-card-head">${cropIcon(cfg.cropId, "ico")}${esc(meta.nombre)}
          <span class="end"><span class="chip ${isMod ? "ambar" : ""}">${isMod ? "Cambiado" : "Por defecto"}</span>
          ${isMod ? `<button class="pill ghost btn-reset-thresh" data-idx="${idx}" title="Volver a los valores por defecto">Restaurar</button>` : ""}</span>
        </div>
        <div class="thresh-inputs">
          ${num("Helada bajo (°C)", "tmin_c", "0.5")}
          ${num("Calor sobre (°C)", "tmax_c", "0.5")}
          ${num("Humedad rancha (%)", "rh_max", "1")}
          ${num("Horas húmedas", "rh_horas", "1", 'min="2" max="24"')}
          ${num("Viento máx. (m/s)", "viento_max", "0.5")}
          <label class="thresh-field">Cobertura<select class="inp-cobertura" data-idx="${idx}">
            ${Object.entries(state.meta.coberturas)
              .map(([k, v]) => `<option value="${k}" ${cfg.cobertura === k ? "selected" : ""}>${esc(v.label)}</option>`)
              .join("")}
          </select></label>
          <label class="thresh-field">Etapa<input type="text" class="inp-etapa" data-idx="${idx}" value="${esc(cfg.etapa || "Desarrollo")}" /></label>
        </div>
        ${cfg.cobertura && cfg.cobertura !== "campo_abierto" ? `<div class="thresh-note">Con cobertura, los límites efectivos se ajustan automáticamente.</div>` : ""}
      </div>`;
    })
    .join("");

  els.thresholdsEditor.querySelectorAll(".inp-thresh").forEach((inp) => {
    inp.addEventListener("change", () => {
      const idx = Number(inp.dataset.idx);
      const item = state.draftFarm.crops[idx];
      const meta = getCropMeta(item.cropId);
      if (!item.customThresholds) item.customThresholds = { ...meta.defaults };
      item.customThresholds[inp.dataset.key] = Number(inp.value);
      renderFarm();
      evaluateCurrentFarm();
    });
  });
  els.thresholdsEditor.querySelectorAll(".inp-cobertura").forEach((sel) => {
    sel.addEventListener("change", () => {
      state.draftFarm.crops[Number(sel.dataset.idx)].cobertura = sel.value;
      renderFarm();
      evaluateCurrentFarm();
    });
  });
  els.thresholdsEditor.querySelectorAll(".inp-etapa").forEach((inp) => {
    inp.addEventListener("change", () => {
      state.draftFarm.crops[Number(inp.dataset.idx)].etapa = inp.value;
    });
  });
  els.thresholdsEditor.querySelectorAll(".btn-reset-thresh").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.idx);
      state.draftFarm.crops[idx].customThresholds = null;
      state.draftFarm.crops[idx].cobertura = "campo_abierto";
      renderFarm();
      evaluateCurrentFarm();
    });
  });

  renderLog();
}

function renderLog() {
  const logs = (state.draftFarm && state.draftFarm.accionesLog) || [];
  els.actionsLog.innerHTML = logs.length
    ? logs
        .map(
          (l) => `<div class="log-entry"><span class="when">${esc(new Date(l.fecha).toLocaleString("es-PE"))} · ${esc(l.usuario)}</span><br>${esc(
            l.detalle
          )}</div>`
        )
        .join("")
    : `<div class="muted small">Sin anotaciones todavía.</div>`;
}

// ---------- Evaluación: panel, semáforo, pronóstico ----------
function riskAggregates(ev) {
  // Peor nivel por amenaza entre todos los cultivos, y su primera hora de inicio.
  const out = {};
  RISKS.forEach(([k]) => {
    let lvl = "verde";
    let when = null;
    let whenIdx = Infinity;
    ev.cropsEvaluated.forEach((c) => {
      const r = c.riesgos[k];
      if (!r) return;
      if (LEVEL_RANK[r.nivel] > LEVEL_RANK[lvl]) {
        lvl = r.nivel;
        whenIdx = Infinity;
      }
      if (r.nivel === lvl && r.nivel !== "verde" && r.horaInicioIdx >= 0 && r.horaInicioIdx < whenIdx) {
        whenIdx = r.horaInicioIdx;
        when = r.horaInicioLima;
      }
    });
    out[k] = { lvl, when };
  });
  return out;
}

function renderStatus(ev) {
  const s = ev.summary;
  const lvl = s.overallLevel;
  els.kpiStatusCard.className = `chip ${lvl}`;
  els.kpiOverall.textContent = lvl === "verde" ? "SIN ALERTAS" : LEVEL_WORD[lvl].toUpperCase();
  els.lblHoras.textContent = String(state.horas);
  document.querySelectorAll(".lblHoras2").forEach((x) => (x.textContent = String(state.horas)));

  // Línea de tiempo del evento principal
  const pa = ev.priorityAction;
  if (pa && pa.horaInicioIdx >= 0) {
    const endIdx = Math.min(ev.series3k.length - 1, pa.horaInicioIdx + Math.max(1, pa.horasRiesgo) - 1);
    els.tlStart.textContent = shortWhen(pa.horaInicioLima);
    els.tlStartSub.textContent = pa.cropNombre;
    els.tlEnd.textContent = shortWhen(ev.series3k[endIdx].timeLima);
    els.tlEndSub.textContent = `${ev.location.elevationM} m`;
    els.tlIco.className = `tl-ico ${pa.nivel}`;
    els.tlIco.innerHTML = svg(pa.id);
    els.kpiPrioritySub.textContent = `${pa.subtipo} · ${pa.valorExtremo} (límite ${pa.umbralTxt})`;
    els.tlDur.textContent = `${pa.horasRiesgo} h en riesgo`;
  } else {
    els.tlStart.textContent = "--";
    els.tlStartSub.textContent = "";
    els.tlEnd.textContent = "--";
    els.tlEndSub.textContent = "";
    els.tlIco.className = "tl-ico";
    els.tlIco.innerHTML = svg("hoja");
    els.kpiPrioritySub.textContent = "Ningún cultivo supera sus límites";
    els.tlDur.textContent = `Próximas ${state.horas} h`;
  }

  // Baldosas por amenaza
  const agg = riskAggregates(ev);
  const values = {
    helada: [s.tMin3k, "°C"],
    calor: [s.tMax3k, "°C"],
    viento: [s.wMax3k, "m/s"],
    rancha: [s.rhMax3k, "%"],
    nevada: [ev.location.elevationM, "m"]
  };
  els.tiles.innerHTML = RISKS.map(([k, n]) => {
    const a = agg[k];
    const [v, u] = values[k];
    const sub = a.lvl === "verde" ? "Sin riesgo" : shortWhen(a.when) || LEVEL_WORD[a.lvl];
    return `<div class="tile ${a.lvl}"><div class="t">${svg(k)}${n}</div><div class="v">${v}<small>${u}</small></div><div class="s">${esc(sub)}</div></div>`;
  }).join("");

  // Anticipación
  const h = s.anticipationHours;
  if (h != null) {
    els.kpiAnticipation.innerHTML = h === 0 ? "Ahora" : `${h} <small>${h === 1 ? "hora" : "horas"}</small>`;
    els.kpiAnticipationSub.textContent = pa ? `${pa.nombre} · ${shortWhen(pa.horaInicioLima)}` : "";
    els.ringArc.style.strokeDashoffset = String(RING_LEN * (1 - Math.min(h, state.horas) / state.horas));
    els.ringArc.style.stroke = `var(--${pa && pa.nivel === "rojo" ? "red" : "amber"})`;
  } else {
    els.kpiAnticipation.innerHTML = `${state.horas}+ <small>horas</small>`;
    els.kpiAnticipationSub.textContent = "Sin eventos en el horizonte";
    els.ringArc.style.strokeDashoffset = "0";
    els.ringArc.style.stroke = "var(--green)";
  }
}

function renderWind(ev) {
  const lim = Math.min(...ev.cropsEvaluated.map((c) => c.thresholds.viento_max).filter(Number.isFinite));
  const limCrop = ev.cropsEvaluated.find((c) => c.thresholds.viento_max === lim);
  const pts = ev.series3k.slice(0, 24);
  const bars = [];
  for (let i = 0; i < pts.length; i += 2) bars.push(Math.max(...pts.slice(i, i + 2).map((p) => p.wind)));
  const top = Math.max(...bars, Number.isFinite(lim) ? lim : 0, 1);
  els.windBars.innerHTML = bars
    .map((v) => {
      const cls = Number.isFinite(lim) && v >= lim ? "rojo" : Number.isFinite(lim) && v >= lim * 0.8 ? "ambar" : "";
      return `<i class="${cls}" style="height:${Math.max(4, Math.round((v / top) * 100))}%" title="${v.toFixed(1)} m/s"></i>`;
    })
    .join("");
  els.windMax.innerHTML = `${ev.summary.wMax3k} <small>m/s</small>`;
  els.windSub.textContent = Number.isFinite(lim) ? `Límite menor: ${lim} m/s (${limCrop ? limCrop.nombre.split(" ")[0] : ""})` : "";
}

function renderDays(ev) {
  const groups = [];
  ev.series3k.forEach((p) => {
    const k = dayKey(p.timeLima);
    let g = groups.find((x) => x.k === k);
    if (!g) groups.push((g = { k, pts: [] }));
    g.pts.push(p);
  });
  // Un día con muy pocas horas (inicio o fin del horizonte) se une al día vecino.
  if (groups.length > 1 && groups[0].pts.length < 6) {
    groups[1].pts = groups[0].pts.concat(groups[1].pts);
    groups.shift();
  }
  if (groups.length > 1 && groups[groups.length - 1].pts.length < 6) {
    const last = groups.pop();
    groups[groups.length - 1].pts.push(...last.pts);
  }
  const frost = Math.max(...ev.cropsEvaluated.map((c) => c.thresholds.tmin_c));
  const windLim = Math.min(...ev.cropsEvaluated.map((c) => c.thresholds.viento_max));
  state.days = groups.map((g) => {
    const tMin = Math.min(...g.pts.map((p) => p.tC));
    const wMax = Math.max(...g.pts.map((p) => p.wind));
    let lvl = "verde";
    if (tMin <= frost || wMax >= windLim) lvl = "rojo";
    else if (tMin <= frost + 2 || wMax >= windLim * 0.8) lvl = "ambar";
    const [wd, dm] = g.k.split(" ");
    return { ...g, wd, dd: (dm || "").split("/")[0], lvl, frost };
  });
  if (state.dayIdx >= state.days.length) state.dayIdx = 0;
  els.days.innerHTML = state.days
    .map(
      (d, i) => `<button class="day ${i === state.dayIdx ? "on" : ""}" data-i="${i}">${esc(d.wd)}<b>${esc(d.dd)}</b><span class="dot ${d.lvl}"></span></button>`
    )
    .join("");
  els.days.querySelectorAll(".day").forEach((b) =>
    b.addEventListener("click", () => {
      state.dayIdx = Number(b.dataset.i);
      els.days.querySelectorAll(".day").forEach((x) => x.classList.toggle("on", x === b));
      drawDayChart();
    })
  );
  drawDayChart();
}

function drawDayChart() {
  const cv = els.dayChart;
  const d = state.days && state.days[state.dayIdx];
  const W = cv.clientWidth;
  const H = cv.clientHeight;
  if (!d || !W) return;
  const dpr = window.devicePixelRatio || 1;
  cv.width = W * dpr;
  cv.height = H * dpr;
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const t = d.pts.map((p) => p.tC);
  const mn = Math.min(...t);
  const mx = Math.max(...t);
  const lo = Math.min(mn, d.frost) - 2;
  const hi = mx + 2;
  const X = (i) => 6 + (i / Math.max(1, t.length - 1)) * (W - 12);
  const Y = (v) => 6 + (1 - (v - lo) / (hi - lo || 1)) * (H - 12);
  ctx.strokeStyle = cssVar("--text-2");
  ctx.setLineDash([3, 4]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, Y(d.frost));
  ctx.lineTo(W, Y(d.frost));
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = cssVar("--text-2");
  ctx.font = "11px Manrope, sans-serif";
  ctx.fillText(`helada ${d.frost}°`, 6, Y(d.frost) - 4);
  ctx.strokeStyle = "#c8502c";
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.beginPath();
  t.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
  ctx.stroke();
  const iMin = t.indexOf(mn);
  ctx.fillStyle = cssVar("--card");
  ctx.strokeStyle = cssVar("--text");
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(X(iMin), Y(mn), 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  els.dMin.textContent = `${mn.toFixed(1)}°`;
  els.dMax.textContent = `${mx.toFixed(1)}°`;
}

function renderAlertList(ev) {
  const s = ev.summary;
  const alerts = ev.cropsEvaluated
    .filter((c) => c.nivelGeneral !== "verde" && c.riesgoPrincipal)
    .sort((a, b) => LEVEL_RANK[b.nivelGeneral] - LEVEL_RANK[a.nivelGeneral]);
  els.alertList.innerHTML = alerts.length
    ? alerts
        .map((c) => {
          const r = c.riesgoPrincipal;
          return `<li><span class="lv ${c.nivelGeneral}"></span><div><div class="what">${cropIcon(c.cropId)}${esc(c.nombre)}</div><div class="why">${esc(
            r.subtipo
          )}${r.horaInicioLima ? ` · ${esc(shortWhen(r.horaInicioLima))}` : ""}</div></div><b class="val">${esc(r.valorExtremo)}</b></li>`;
        })
        .join("")
    : `<li class="empty">Ningún cultivo fuera de sus límites en las próximas ${state.horas} h.</li>`;
  const n = s.cropsRed + s.cropsAmber;
  els.kpiCropsRatio.className = `end chip ${s.overallLevel}`;
  els.kpiCropsRatio.textContent = `${n} de ${s.cropsTotal}`;
  els.kpiCropsSub.textContent = `${s.cropsRed} en peligro · ${s.cropsAmber} en cuidado · ${s.cropsGreen} bien`;
}

function renderSemaforo(ev) {
  const pa = ev.priorityAction;
  els.priorityBanner.className = `priority ${pa ? pa.nivel : ""}`;
  els.priorityBanner.innerHTML = pa
    ? `${svg(pa.id, "ico lg")}<div><b>Mayor riesgo: ${esc(pa.cropNombre)}.</b> ${esc(pa.nombre)} (${esc(pa.subtipo)}, ${esc(pa.valorExtremo)}) desde ${esc(
        pa.horaInicioLima
      )}. Límite ${esc(pa.umbralTxt)}.</div>`
    : `${svg("hoja", "ico lg")}<div>Ningún cultivo supera sus límites en las próximas ${state.horas} h.</div>`;

  els.riskMatrixWrap.innerHTML =
    `<table class="matrix"><thead><tr><th>Cultivo</th>${RISKS.map(([k, n]) => `<th title="${n}">${svg(k, "ico")}<small>${n}</small></th>`).join(
      ""
    )}</tr></thead><tbody>` +
    ev.cropsEvaluated
      .map(
        (c, i) =>
          `<tr><td><div class="crop-name">${cropIcon(c.cropId)}${esc(c.nombre)}</div><div class="crop-meta">${esc(c.etapa)} · ${esc(c.coberturaLabel)}${
            c.isModified ? " · límites cambiados" : ""
          }</div></td>${RISKS.map(([k]) => {
            const r = c.riesgos[k];
            const detail = r.horaInicioLima ? `${r.valorExtremo} · ${shortWhen(r.horaInicioLima)}` : r.valorExtremo;
            return `<td><button class="risk-cell ${r.nivel}" data-c="${i}" data-k="${k}" aria-label="${esc(c.nombre)} ${k}: ${LEVEL_WORD[r.nivel]}"><span class="m">${
              LEVEL_MARK[r.nivel]
            }</span><span class="t">${esc(r.subtipo)}</span><span class="d">${esc(detail)}</span></button></td>`;
          }).join("")}</tr>`
      )
      .join("") +
    "</tbody></table>";

  const first = els.riskMatrixWrap.querySelector(".risk-cell.rojo") || els.riskMatrixWrap.querySelector(".risk-cell.ambar");
  if (first) showCell(first);
  else els.cellDetail.textContent = "Toca una celda para ver el detalle.";
}

function showCell(btn) {
  const ev = state.evaluation;
  els.riskMatrixWrap.querySelectorAll(".risk-cell").forEach((x) => x.classList.toggle("sel", x === btn));
  const c = ev.cropsEvaluated[Number(btn.dataset.c)];
  const r = c.riesgos[btn.dataset.k];
  els.cellDetail.innerHTML = `<span class="small">${esc(c.nombre)} · ${esc(r.nombre)}</span><br><b>${LEVEL_WORD[r.nivel]} · ${esc(r.subtipo)}</b>
    <div class="small">${esc(r.valorExtremo)}${r.horaInicioLima ? ` · desde ${esc(r.horaInicioLima)}` : ""}${
      r.horasRiesgo ? ` · ${r.horasRiesgo} h` : ""
    } · límite ${esc(r.umbralTxt)}</div>`;
}

function renderPronostico(ev) {
  const s = ev.summary;
  const loc = ev.location;
  els.kpiGap.textContent = `${s.gapTempMinC > 0 ? "+" : ""}${s.gapTempMinC} °C`;
  els.kpiGapSub.textContent = "diferencia en la temperatura mínima (3 km − 27 km)";
  els.gapCallout.textContent =
    `El pronóstico global promedia el relieve a ${loc.elevation27M} m (mín. ${s.tMin27k} °C). ` +
    `La chacra está a ${loc.elevationM} m: mín. ${s.tMin3k} °C, máx. ${s.tMax3k} °C.`;

  if (!state.chartCropId || !ev.cropsEvaluated.some((c) => c.cropId === state.chartCropId)) {
    state.chartCropId = ev.cropsEvaluated[0] ? ev.cropsEvaluated[0].cropId : null;
  }
  els.chartCropSelect.innerHTML = ev.cropsEvaluated
    .map((c) => `<option value="${esc(c.cropId)}" ${c.cropId === state.chartCropId ? "selected" : ""}>${esc(c.nombre)}</option>`)
    .join("");
  renderChart();
}

function renderChart() {
  const ev = state.evaluation;
  const canvas = els.chartCanvas;
  if (!ev || !ev.series3k.length || !canvas.clientWidth) return;
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const s3 = ev.series3k;
  const s27 = ev.series27k;
  const vKey = state.chartVar;
  const vals3 = s3.map((p) => p[vKey]);
  const vals27 = s27.map((p) => p[vKey]);
  const crop = ev.cropsEvaluated.find((c) => c.cropId === state.chartCropId);
  const thLines = [];
  if (crop) {
    if (vKey === "tC") {
      thLines.push({ val: crop.thresholds.tmin_c, color: "#5b84a8", label: `Helada ${crop.thresholds.tmin_c}°` });
      thLines.push({ val: crop.thresholds.tmax_c, color: "#c8502c", label: `Calor ${crop.thresholds.tmax_c}°` });
    } else if (vKey === "rh") {
      thLines.push({ val: crop.thresholds.rh_max, color: "#c8502c", label: `Rancha ${crop.thresholds.rh_max}%` });
    } else {
      thLines.push({ val: crop.thresholds.viento_max, color: "#c8502c", label: `Viento ${crop.thresholds.viento_max} m/s` });
    }
  }
  const all = [...vals3, ...vals27, ...thLines.map((t) => t.val)];
  let yMin = Math.floor(Math.min(...all) - 2);
  let yMax = Math.ceil(Math.max(...all) + 2);
  if (vKey === "rh") {
    yMin = Math.max(0, Math.min(35, yMin));
    yMax = 100;
  } else if (vKey === "wind") yMin = 0;

  const pad = { l: 40, r: 12, t: 12, b: 26 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const X = (i) => pad.l + (i / Math.max(1, s3.length - 1)) * pw;
  const Y = (v) => pad.t + (1 - (v - yMin) / (yMax - yMin || 1)) * ph;
  const step = pw / Math.max(1, s3.length - 1);

  ctx.fillStyle = cssVar("--card-2");
  s3.forEach((p, i) => {
    const h = hourOf(p);
    if (h >= 18 || h < 6) ctx.fillRect(X(i) - step / 2, pad.t, step + 0.5, ph);
  });
  ctx.strokeStyle = cssVar("--chart-grid");
  ctx.lineWidth = 1;
  ctx.fillStyle = cssVar("--text-2");
  ctx.font = "12px Manrope, sans-serif";
  for (let k = 0; k <= 4; k++) {
    const v = yMin + (k / 4) * (yMax - yMin);
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(v));
    ctx.lineTo(W - pad.r, Y(v));
    ctx.stroke();
    ctx.fillText(v.toFixed(0), 6, Y(v) + 4);
  }
  const lblStep = Math.max(1, Math.round(s3.length / Math.max(3, Math.floor(pw / 70))));
  for (let i = 0; i < s3.length; i += lblStep) ctx.fillText(`${String(hourOf(s3[i])).padStart(2, "0")}h`, X(i) - 12, H - 6);

  thLines.forEach((th) => {
    ctx.save();
    ctx.strokeStyle = th.color;
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(th.val));
    ctx.lineTo(W - pad.r, Y(th.val));
    ctx.stroke();
    ctx.fillStyle = th.color;
    ctx.font = "600 12px Manrope, sans-serif";
    ctx.fillText(th.label, pad.l + 6, Math.max(14, Y(th.val) - 6));
    ctx.restore();
  });
  const line = (vals, color, w, dash) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = w;
    ctx.setLineDash(dash);
    ctx.lineJoin = "round";
    ctx.beginPath();
    vals.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
    ctx.stroke();
    ctx.restore();
  };
  line(vals27, cssVar("--text-2"), 2, [5, 4]);
  line(vals3, "#8e9a4b", 3, []);
}

function renderBulletin() {
  if (!state.evaluation) return;
  els.bulletinText.value = state.bulletinLang === "qu" ? state.evaluation.bulletins.qu : state.evaluation.bulletins.es;
}

function renderEvaluation() {
  const ev = state.evaluation;
  if (!ev) return;
  renderStatus(ev);
  renderWind(ev);
  renderDays(ev);
  renderAlertList(ev);
  renderSemaforo(ev);
  renderPronostico(ev);
  renderBulletin();
}

// ---------- Datos ----------
async function loadForecast(refresh = false) {
  els.sourceBanner.textContent = "Calculando el pronóstico…";
  const data = await api(
    `/api/pronostico?scenario=${encodeURIComponent(state.scenario)}&horas=${state.horas}&refresh=${refresh ? 1 : 0}`
  );
  state.forecast = data;
  els.engineBadge.textContent = `Modelo 3 km · ${data.inferenceMs} ms · ${data.usedBackend}`;
  els.sourceBanner.textContent = `${data.sourceLabel} · horizonte ${data.horas} h · act. ${new Date(data.fetchedAt).toLocaleTimeString("es-PE")}`;
  renderMaps();
}

async function evaluateCurrentFarm() {
  if (!state.draftFarm) return;
  const res = await api("/api/evaluar", {
    method: "POST",
    body: JSON.stringify({
      scenario: state.scenario,
      horas: state.horas,
      farmName: state.draftFarm.nombre,
      row: state.draftFarm.row,
      col: state.draftFarm.col,
      crops: state.draftFarm.crops
    })
  });
  state.evaluation = res.evaluation;
  renderMaps();
  renderFarm();
  renderEvaluation();
}

async function saveCurrentFarm() {
  if (!state.draftFarm) return;
  state.draftFarm.nombre = (state.draftFarm.nombre || "Mi Chacra").trim();
  state.draftFarm.agricultor = (state.draftFarm.agricultor || "Agricultor Local").trim();
  const res = await api(`/api/chacras/${encodeURIComponent(state.draftFarm.id)}`, {
    method: "PUT",
    body: JSON.stringify(state.draftFarm)
  });
  state.chacras = res.chacras;
  state.draftFarm = cloneFarm(res.chacra);
  await evaluateCurrentFarm();
  showToast("Chacra y límites guardados.");
}

async function logFieldAction(detalle) {
  if (!detalle || !state.draftFarm) return;
  const res = await api(`/api/chacras/${encodeURIComponent(state.draftFarm.id)}/acciones`, {
    method: "POST",
    body: JSON.stringify({ usuario: state.draftFarm.agricultor || "Agricultor Local", detalle })
  });
  state.draftFarm = cloneFarm(res.chacra);
  const idx = state.chacras.findIndex((c) => c.id === res.chacra.id);
  if (idx >= 0) state.chacras[idx] = res.chacra;
  renderLog();
  showToast("Anotado en el cuaderno.");
}

function attachCompareEvents(canvas) {
  const read = (e) => {
    if (!state.forecast || !state.meta) return;
    const rect = canvas.getBoundingClientRect();
    const { rows, cols } = state.meta.grid;
    const c = Math.max(0, Math.min(cols - 1, Math.floor(((e.clientX - rect.left) / rect.width) * cols)));
    const r = Math.max(0, Math.min(rows - 1, rows - 1 - Math.floor(((e.clientY - rect.top) / rect.height) * rows)));
    const g = state.meta.grid;
    els.hoverReadout.textContent = `${g.wrfLats[r].toFixed(2)}, ${g.wrfLons[c].toFixed(2)} · ${readoutText(r, c)}`;
  };
  canvas.addEventListener("mousemove", read);
  canvas.addEventListener("click", read);
}

function bindTabs(container, onPick) {
  container.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      onPick(btn);
    });
  });
}

// ---------- Inicio ----------
async function init() {
  const [meta, farmsRes] = await Promise.all([api("/api/meta"), api("/api/chacras")]);
  state.meta = meta;
  state.chacras = farmsRes.chacras;

  els.scenarioSelect.innerHTML = meta.scenarios.map((s) => `<option value="${esc(s.id)}">${esc(s.nombre)}</option>`).join("");
  els.newFarmPreset.innerHTML = meta.presets.map((p) => `<option value="${esc(p.id)}">${esc(p.nombre)} (${p.dem} m)</option>`).join("");

  if (state.chacras.length > 0) {
    state.activeFarmId = state.chacras[0].id;
    state.draftFarm = cloneFarm(state.chacras[0]);
  }

  els.themeBtn.addEventListener("click", () =>
    setTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark")
  );
  els.themeIco.setAttribute("href", document.documentElement.getAttribute("data-theme") === "dark" ? "#i-sol" : "#i-luna");
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));

  els.scenarioSelect.addEventListener("change", async () => {
    state.scenario = els.scenarioSelect.value;
    await loadForecast(false);
    await evaluateCurrentFarm();
  });
  els.horizonSelect.addEventListener("change", async () => {
    state.horas = Number(els.horizonSelect.value);
    await loadForecast(false);
    await evaluateCurrentFarm();
  });
  els.btnRefresh.addEventListener("click", async () => {
    await loadForecast(true);
    await evaluateCurrentFarm();
    showToast("Pronóstico actualizado.");
  });
  els.farmSelect.addEventListener("change", () => {
    const found = state.chacras.find((f) => f.id === els.farmSelect.value);
    if (!found) return;
    state.activeFarmId = found.id;
    state.draftFarm = cloneFarm(found);
    renderMainMap(true);
    evaluateCurrentFarm();
  });
  els.btnSaveFarm.addEventListener("click", saveCurrentFarm);

  bindTabs(els.layerTabs, (btn) => {
    state.activeLayer = btn.dataset.layer;
    renderMaps();
  });
  els.resSeg.querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => {
      els.resSeg.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      state.mapRes = b.dataset.res;
      renderMaps();
    })
  );
  bindTabs(els.chartVarTabs, (btn) => {
    state.chartVar = btn.dataset.var;
    renderChart();
  });
  els.chartCropSelect.addEventListener("change", () => {
    state.chartCropId = els.chartCropSelect.value;
    renderChart();
  });
  bindTabs(els.bulletinTabs, (btn) => {
    state.bulletinLang = btn.dataset.lang;
    renderBulletin();
  });
  els.riskMatrixWrap.addEventListener("click", (e) => {
    const b = e.target.closest(".risk-cell");
    if (b) showCell(b);
  });

  els.btnCopyBulletin.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(els.bulletinText.value);
      showToast("Mensaje copiado.");
    } catch (e) {
      els.bulletinText.select();
      showToast("Selecciona y copia el texto manualmente.");
    }
  });
  const logFromInput = () => {
    const val = els.customActionInput.value.trim();
    if (!val) return;
    els.customActionInput.value = "";
    logFieldAction(val);
  };
  els.btnLogAction.addEventListener("click", logFromInput);
  els.customActionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") logFromInput();
  });

  const openNewFarm = (firstRun) => {
    if (!window.ChacraOnboarding) {
      els.newFarmModal.classList.remove("hidden");
      return;
    }
    window.ChacraOnboarding.open({
      meta: state.meta,
      mode: "nuevo",
      firstRun: Boolean(firstRun),
      onConfirm: async (payload) => {
        const res = await api("/api/chacras", { method: "POST", body: JSON.stringify(payload) });
        state.chacras = res.chacras;
        state.activeFarmId = res.chacra.id;
        state.draftFarm = cloneFarm(res.chacra);
        renderMainMap(true);
        await evaluateCurrentFarm();
        showToast("Chacra creada.");
      }
    });
  };
  const openEditFarm = () => {
    if (!window.ChacraOnboarding || !state.draftFarm) return;
    window.ChacraOnboarding.open({
      meta: state.meta,
      mode: "editar",
      firstRun: false,
      farm: state.draftFarm,
      canDelete: state.chacras.length > 1,
      onConfirm: async (payload) => {
        Object.assign(state.draftFarm, payload);
        const res = await api(`/api/chacras/${encodeURIComponent(state.draftFarm.id)}`, {
          method: "PUT",
          body: JSON.stringify(state.draftFarm)
        });
        state.chacras = res.chacras;
        state.draftFarm = cloneFarm(res.chacra);
        renderMainMap(true);
        await evaluateCurrentFarm();
        showToast("Chacra actualizada.");
      },
      onDelete: async (farmId) => {
        if (state.chacras.length <= 1) throw new Error("Debe quedar al menos 1 chacra registrada.");
        const res = await api(`/api/chacras/${encodeURIComponent(farmId)}`, { method: "DELETE" });
        state.chacras = res.chacras;
        state.activeFarmId = state.chacras[0].id;
        state.draftFarm = cloneFarm(state.chacras[0]);
        renderMainMap(true);
        await evaluateCurrentFarm();
        showToast("Chacra borrada.");
      }
    });
  };
  els.btnNewFarm.addEventListener("click", () => openNewFarm(false));
  els.btnEditFarm.addEventListener("click", openEditFarm);
  els.btnLocate.addEventListener("click", openEditFarm);

  // Modal de respaldo (sin mapa)
  const toggleModal = (open) => els.newFarmModal.classList.toggle("hidden", !open);
  els.btnCloseModal.addEventListener("click", () => toggleModal(false));
  els.btnCancelModal.addEventListener("click", () => toggleModal(false));
  els.btnConfirmNewFarm.addEventListener("click", async () => {
    const preset = state.meta.presets.find((p) => p.id === els.newFarmPreset.value) || state.meta.presets[0];
    const res = await api("/api/chacras", {
      method: "POST",
      body: JSON.stringify({
        nombre: els.newFarmName.value.trim() || `Chacra ${preset.provincia}`,
        agricultor: els.newFarmFarmer.value.trim() || "Agricultor Local",
        localidad: preset.nombre,
        presetId: preset.id,
        row: preset.row,
        col: preset.col,
        crops: [{ cropId: "papa", etapa: "Desarrollo", cobertura: "campo_abierto", customThresholds: null }]
      })
    });
    state.chacras = res.chacras;
    state.activeFarmId = res.chacra.id;
    state.draftFarm = cloneFarm(res.chacra);
    els.newFarmName.value = "";
    els.newFarmFarmer.value = "";
    toggleModal(false);
    renderMainMap(true);
    await evaluateCurrentFarm();
  });

  attachCompareEvents(els.canvas3k);
  attachCompareEvents(els.canvas27k);
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      drawDayChart();
      renderChart();
    }, 120);
  });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => {
    drawDayChart();
    renderChart();
  });

  initMainMap();
  renderFarm();
  await loadForecast(false);
  await evaluateCurrentFarm();
  renderMainMap(true);

  if (window.ChacraOnboarding && window.ChacraOnboarding.isFirstRun()) openNewFarm(true);
}

init().catch((err) => {
  console.error(err);
  els.sourceBanner.textContent = `Error al iniciar: ${err.message}`;
  els.kpiOverall.textContent = "SIN DATOS";
  els.kpiPrioritySub.textContent = "No se pudo cargar el pronóstico. Revisa la conexión y actualiza.";
});
