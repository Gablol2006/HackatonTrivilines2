"use strict";

const I18N = window.ChacraI18n;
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
  chartVar: "tC",
  chartCropId: null,
  dayIdx: 0,
  view: "panel",
  lang: I18N ? I18N.getLang() : "es"
};

const $ = (id) => document.getElementById(id);
const els = {
  langSelect: $("langSelect"),
  horizonSelect: $("horizonSelect"),
  btnRefresh: $("btnRefresh"),
  heroSummary: $("heroSummary"),
  heroBadge: $("heroBadge"),
  heroTitle: $("heroTitle"),
  heroAction: $("heroAction"),
  btnSpeak: $("btnSpeak"),
  btnAlerts: $("btnAlerts"),
  btnCalendar: $("btnCalendar"),
  btnInstall: $("btnInstall"),
  syncStatus: $("syncStatus"),
  themeBtn: $("themeBtn"),
  themeIco: $("themeIco"),
  kpiStatusCard: $("kpiStatusCard"),
  kpiOverall: $("kpiOverall"),
  kpiPrioritySub: $("kpiPrioritySub"),
  kpiAnticipation: $("kpiAnticipation"),
  kpiAnticipationSub: $("kpiAnticipationSub"),
  ringArc: $("ringArc"),
  ringLabel: $("ringLabel"),
  ringSub: $("ringSub"),
  kpiCropsRatio: $("kpiCropsRatio"),
  kpiCropsSub: $("kpiCropsSub"),
  alertList: $("alertList"),
  days: $("days"),
  dayChart: $("dayChart"),
  dMin: $("dMin"),
  dMax: $("dMax"),
  windBars: $("windBars"),
  windMax: $("windMax"),
  windSub: $("windSub"),
  windTapInfo: $("windTapInfo"),
  timeline: $("timeline"),
  tlStart: $("tlStart"),
  tlStartSub: $("tlStartSub"),
  tlEnd: $("tlEnd"),
  tlEndSub: $("tlEndSub"),
  tlIco: $("tlIco"),
  tlDur: $("tlDur"),
  tiles: $("tiles"),
  mainMap: $("mainMap"),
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
  legendTitle: $("legendTitle"),
  legendBar: $("legendBar"),
  legendMin: $("legendMin"),
  legendMid: $("legendMid"),
  legendMax: $("legendMax"),
  lblHoras: $("lblHoras"),
  priorityBanner: $("priorityBanner"),
  riskMatrixWrap: $("riskMatrixWrap"),
  cellDetail: $("cellDetail"),
  chartCropSelect: $("chartCropSelect"),
  chartVarTabs: $("chartVarTabs"),
  chartCanvas: $("chartCanvas"),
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
  ["rancha", "Humedad"],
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
const OFFLINE_CACHE_KEY = "ce-offline-cache-v1";
function formatHour12(h24) {
  const h = ((Number(h24) % 24) + 24) % 24;
  const period = h >= 12 ? "p. m." : "a. m.";
  const h12 = h % 12 === 0 ? 12 : h % 12;
  return `${h12}:00 ${period}`;
}
function shortHour12(h24) {
  const h = ((Number(h24) % 24) + 24) % 24;
  const h12 = h % 12 === 0 ? 12 : h % 12;
  return `${h12}${h >= 12 ? "p" : "a"}`;
}
function formatDateTime12(dateObj) {
  const d = new Date(dateObj);
  const h = d.getHours();
  const m = String(d.getMinutes()).padStart(2, "0");
  const period = h >= 12 ? "p. m." : "a. m.";
  const h12 = h % 12 === 0 ? 12 : h % 12;
  return `${h12}:${m} ${period}`;
}
// "Mié 02/12 23:00" → "Mié 11:00 p. m."
const shortWhen = (lima) => {
  if (!lima) return "";
  const clean = lima.replace(/ \d{2}\/\d{2}/, "");
  return clean.replace(/(\d{2}):\d{2}$/, (_, hh) => formatHour12(Number(hh)));
};
const dayKey = (lima) => (lima ? lima.split(" ").slice(0, 2).join(" ") : "");
const hourOf = (p) => Number(String(p.timeLima || "").slice(-5, -3));
const worst = (a, b) => (LEVEL_RANK[a] >= LEVEL_RANK[b] ? a : b);
const toKmh = (ms) => Math.round(Number(ms || 0) * 3.6);
const t = (key, vars) => (I18N ? I18N.t(key, vars) : key);
const riskLabel = (id, short, fallback) => (I18N ? I18N.riskName(id, short) : fallback || id);
const cropLabel = (crop) => (I18N ? I18N.cropName(crop.cropId || crop.id, crop.nombre) : crop.nombre);
const levelWord = (lvl) => t(`lvl_${lvl}`);
function windWord(ms) {
  return I18N ? I18N.windIntensity(ms) : "Suave";
}
function friendlyValue(r) {
  if (!r || !r.valorExtremo) return "";
  const v = String(r.valorExtremo);
  const msMatch = v.match(/([\d.]+)\s*m\/s/i);
  if (msMatch) {
    const ms = Number(msMatch[1]);
    return `${toKmh(ms)} km/h (${windWord(ms)})`;
  }
  const rhMatch = v.match(/(\d+)%\s*RH/i);
  if (rhMatch) return t("hum_val", { v: rhMatch[1] });
  return v;
}
function friendlyRiskName(id, fallback) {
  return riskLabel(id, false, fallback);
}
function friendlySubtipo(id, subtipo, nivel) {
  if (nivel === "verde") return t("no_risk");
  if (!subtipo) return "";
  if (String(subtipo) === "Sin riesgo") return t("no_risk");
  if (id === "rancha") {
    const m = String(subtipo).match(/(\d+\s*h)/i);
    return t("hum_hours_sub", { h: m ? m[1] : "" }).trim();
  }
  return subtipo;
}
function friendlyEventText(pa) {
  if (!pa) return t("no_crop_over_limit");
  const val = friendlyValue(pa);
  const hrs = pa.horasRiesgo || "";
  if (pa.id === "rancha") return t("ev_rancha", { val, hrs });
  if (pa.id === "helada") return t("ev_helada", { val, hrs });
  if (pa.id === "calor") return t("ev_calor", { val, hrs });
  if (pa.id === "viento") return t("ev_viento", { val, hrs });
  if (pa.id === "nevada") return t("ev_nevada", { val });
  return `${friendlyRiskName(pa.id, pa.nombre)} · ${val}`;
}
function formatAffectedCrops(crops, total) {
  if (!crops || crops.length === 0) return t("no_crop_affected");
  if (total > 1 && crops.length === total) return t("all_crops", { n: total });
  const names = crops.map((c) => cropLabel(c).split(" ")[0]);
  if (names.length <= 3) return names.join(", ");
  return t("and_more_crops", { first: names.slice(0, 2).join(", "), n: names.length - 2 });
}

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
    tmin: { title: t("layer_title_tmin"), min: -6, max: 16, palette: "temp", unit: "°C" },
    tmax: { title: t("layer_title_tmax"), min: 2, max: 32, palette: "temp", unit: "°C" },
    rhmax: { title: t("layer_title_rhmax"), min: 40, max: 100, palette: "humidity", unit: "%" },
    wmax: { title: t("layer_title_wmax"), min: 4, max: 50, palette: "wind", unit: "km/h" },
    dem: { title: t("layer_title_dem"), min: 1200, max: 6000, palette: "dem", unit: "m" }
  };
  return configs[layer] || configs.tmin;
}
function layerMatrix(layer) {
  const maps = state.forecast.maps;
  if (layer === "dem") return maps.dem;
  if (layer === "wmax") return maps.layers3k.wmax.map((row) => row.map((v) => Math.round(v * 3.6)));
  return maps.layers3k[layer];
}
// Dibuja la grilla con el norte arriba (fila 0 = sur).
function paintGrid(canvas, matrix, cfg) {
  const ctx = canvas.getContext("2d");
  const rows = matrix.length;
  const cols = matrix[0].length;
  const cw = canvas.width / cols;
  const ch = canvas.height / rows;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (let r = 0; r < rows; r++) {
    const y = canvas.height - (r + 1) * ch;
    for (let c = 0; c < cols; c++) {
      ctx.fillStyle = getColorForValue(matrix[r][c], cfg.min, cfg.max, cfg.palette);
      ctx.fillRect(Math.floor(c * cw), Math.floor(y), Math.ceil(cw) + 1, Math.ceil(ch) + 1);
    }
  }
  return { ctx, cw, ch };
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
    renderChart();
  }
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
  const v3 = layerMatrix(state.activeLayer)[r][c];
  return t("map_readout_fmt", { dem: maps.dem[r][c], val: v3, unit: cfg.unit });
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
    els.mapReadout.textContent = cell ? readoutText(cell.r, cell.c) : t("map_outside");
  });
  els.zIn.addEventListener("click", () => map.zoomIn());
  document.getElementById("btnRecenterMap")?.addEventListener("click", () => {
    if (!state.draftFarm) return;
    const p = farmLatLon(state.draftFarm);
    map.setView([p.lat, p.lon], 11, { animate: true });
  });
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
  paintGrid(m.canvas, layerMatrix(state.activeLayer), cfg);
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

  els.legendTitle.textContent = `${cfg.title} · 3 km`;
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
  const place = farm.lugar || farm.localidad || t("zone_registered");
  const elev = farm.elevacionReal != null ? farm.elevacionReal : loc ? loc.elevationM : null;
  els.locationChip.textContent = elev != null ? `${place} · ${t("height_prefix", { m: elev })}` : place;

  const selected = new Set(farm.crops.map((c) => c.cropId));
  els.cropPicker.innerHTML = state.meta.crops
    .map(
      (c) => `<div class="crop-chip ${selected.has(c.id) ? "selected" : ""}" data-crop-id="${esc(c.id)}">
        ${cropIcon(c.id, "ico lg")}<span>${esc(cropLabel(c).split(" ")[0])}</span></div>`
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
        <div class="thresh-card-head">${cropIcon(cfg.cropId, "ico")}${esc(cropLabel(meta))}
          <span class="end"><span class="chip ${isMod ? "ambar" : ""}">${isMod ? t("thresh_changed") : t("thresh_default")}</span>
          ${isMod ? `<button class="pill ghost btn-reset-thresh" data-idx="${idx}">${t("thresh_restore")}</button>` : ""}</span>
        </div>
        <div class="thresh-inputs">
          ${num(t("lbl_frost_under"), "tmin_c", "0.5")}
          ${num(t("lbl_heat_over"), "tmax_c", "0.5")}
          ${num(t("lbl_hum_high"), "rh_max", "1")}
          ${num(t("lbl_hum_hours"), "rh_horas", "1", 'min="2" max="24"')}
          ${num(t("lbl_wind_max"), "viento_max", "0.5")}
          <label class="thresh-field">${t("lbl_cover")}<select class="inp-cobertura" data-idx="${idx}">
            ${Object.entries(state.meta.coberturas)
              .map(([k, v]) => `<option value="${k}" ${cfg.cobertura === k ? "selected" : ""}>${esc(v.label)}</option>`)
              .join("")}
          </select></label>
          <label class="thresh-field">${t("lbl_stage")}<input type="text" class="inp-etapa" data-idx="${idx}" value="${esc(cfg.etapa || "Desarrollo")}" /></label>
        </div>
        ${cfg.cobertura && cfg.cobertura !== "campo_abierto" ? `<div class="thresh-note">${t("cover_note")}</div>` : ""}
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
  els.cropPicker.querySelectorAll(".crop-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const cropId = chip.dataset.cropId;
      const list = state.draftFarm.crops || [];
      const idx = list.findIndex((c) => c.cropId === cropId);
      if (idx >= 0) {
        if (list.length <= 1) {
          showToast(t("toast_min_crop"));
          return;
        }
        list.splice(idx, 1);
      } else {
        list.push({ cropId, etapa: "Desarrollo", cobertura: "campo_abierto", customThresholds: null });
      }
      state.draftFarm.crops = list;
      renderFarm();
      evaluateCurrentFarm();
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
  els.kpiOverall.textContent = lvl === "verde" ? t("badge_no_alerts") : levelWord(lvl).toUpperCase();
  const hWrap = $("lblHorasWrap");
  if (hWrap) hWrap.textContent = t("next_hours", { h: state.horas });
  const h2Wrap = $("lblHoras2Wrap");
  if (h2Wrap) h2Wrap.textContent = t("next_hours", { h: state.horas });

  // Línea de tiempo del evento principal
  const pa = ev.priorityAction;
  if (pa && pa.horaInicioIdx >= 0) {
    const endIdx = Math.min(ev.series3k.length - 1, pa.horaInicioIdx + Math.max(1, pa.horasRiesgo) - 1);
    els.tlStart.textContent = shortWhen(pa.horaInicioLima);
    els.tlStartSub.textContent = cropLabel({ cropId: pa.cropId, nombre: pa.cropNombre });
    els.tlEnd.textContent = shortWhen(ev.series3k[endIdx].timeLima);
    els.tlEndSub.textContent = `${ev.location.elevationM} m`;
    els.tlIco.className = `tl-ico ${pa.nivel}`;
    els.tlIco.innerHTML = svg(pa.id);
    els.kpiPrioritySub.textContent = friendlyEventText(pa);
    els.tlDur.textContent = t("hours_at_risk", { h: pa.horasRiesgo });
  } else {
    els.tlStart.textContent = "--";
    els.tlStartSub.textContent = "";
    els.tlEnd.textContent = "--";
    els.tlEndSub.textContent = "";
    els.tlIco.className = "tl-ico";
    els.tlIco.innerHTML = svg("hoja");
    els.kpiPrioritySub.textContent = t("no_crop_over_limit");
    els.tlDur.textContent = t("next_hours", { h: state.horas });
  }

  // Baldosas por amenaza
  const agg = riskAggregates(ev);
  const values = {
    helada: [s.tMin3k, "°C"],
    calor: [s.tMax3k, "°C"],
    viento: [toKmh(s.wMax3k), "km/h"],
    rancha: [s.rhMax3k, "%"],
    nevada: [ev.location.elevationM, "m"]
  };
  els.tiles.innerHTML = RISKS.map(([k, n]) => {
    const a = agg[k];
    const [v, u] = values[k];
    const sub = a.lvl === "verde" ? t("no_risk") : shortWhen(a.when) || levelWord(a.lvl);
    return `<div class="tile ${a.lvl}"><div class="t">${svg(k)}${esc(riskLabel(k, true, n))}</div><div class="v">${v}<small>${u}</small></div><div class="s">${esc(sub)}</div></div>`;
  }).join("");

  // Anticipación
  const h = s.anticipationHours;
  const totalCrops = ev.cropsEvaluated.length;
  const horizonRef = Math.max(state.horas, h || 0, 1);
  if (h != null) {
    els.ringLabel.textContent = h === 0 ? t("now") : t("in_hours", { h });
    els.ringSub.textContent = t("of_hours", { h: horizonRef });
    els.ringArc.style.strokeDashoffset = String(RING_LEN * (1 - Math.min(h, horizonRef) / horizonRef));
    els.ringArc.style.stroke = `var(--${pa && pa.nivel === "rojo" ? "red" : "amber"})`;
    let affected = ev.cropsEvaluated.filter(
      (c) => pa && c.riesgos && c.riesgos[pa.id] && c.riesgos[pa.id].nivel !== "verde"
    );
    if (affected.length === 0) affected = ev.cropsEvaluated.filter((c) => c.nivelGeneral !== "verde");
    els.kpiAnticipation.textContent = pa ? friendlyRiskName(pa.id, pa.nombre) : t("badge_amber");
    els.kpiAnticipationSub.textContent = pa
      ? `${shortWhen(pa.horaInicioLima)} · ${formatAffectedCrops(affected, totalCrops)}`
      : "";
  } else {
    els.ringLabel.textContent = `${state.horas}+ h`;
    els.ringSub.textContent = t("no_alerts_short");
    els.kpiAnticipation.textContent = t("all_calm");
    els.kpiAnticipationSub.textContent = t("no_alerts_crops", { n: totalCrops });
    els.ringArc.style.strokeDashoffset = "0";
    els.ringArc.style.stroke = "var(--green)";
  }
}

function renderWind(ev) {
  const lim = Math.min(...ev.cropsEvaluated.map((c) => c.thresholds.viento_max).filter(Number.isFinite));
  const pts = ev.series3k.slice(0, 24);
  const bars = [];
  for (let i = 0; i < pts.length; i += 2) {
    const chunk = pts.slice(i, i + 2);
    bars.push({
      v: Math.max(...chunk.map((p) => p.wind)),
      when: chunk[0] ? shortWhen(chunk[0].timeLima) : ""
    });
  }
  const top = Math.max(...bars.map((b) => b.v), Number.isFinite(lim) ? lim : 0, 1);
  els.windBars.innerHTML = bars
    .map(({ v, when }) => {
      const cls = Number.isFinite(lim) && v >= lim ? "rojo" : Number.isFinite(lim) && v >= lim * 0.8 ? "ambar" : "";
      const kmh = toKmh(v);
      const info = when ? `${when} · ${kmh} km/h (${windWord(v)})` : `${kmh} km/h (${windWord(v)})`;
      return `<button type="button" class="bar-btn ${cls}" style="height:${Math.max(8, Math.round((v / top) * 100))}%" data-info="${esc(info)}" title="${esc(info)}" aria-label="${esc(info)}"></button>`;
    })
    .join("");
  els.windBars.querySelectorAll(".bar-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      els.windBars.querySelectorAll(".bar-btn").forEach((b) => b.classList.toggle("sel", b === btn));
      if (els.windTapInfo) els.windTapInfo.textContent = btn.dataset.info || "";
    });
  });
  const peakPt = ev.series3k.reduce((best, p) => (!best || p.wind > best.wind ? p : best), null);
  const peakWhen = peakPt ? shortWhen(peakPt.timeLima) : "";
  if (els.windTapInfo) {
    els.windTapInfo.textContent = peakWhen
      ? t("wind_tap_peak", { when: peakWhen })
      : t("wind_tap_default");
  }
  const windAffected = ev.cropsEvaluated.filter(
    (c) => c.riesgos && c.riesgos.viento && c.riesgos.viento.nivel !== "verde"
  );
  const totalCrops = ev.cropsEvaluated.length;
  const peakPrefix = peakWhen ? t("wind_peak_prefix", { when: peakWhen }) : "";
  els.windMax.innerHTML = `${toKmh(ev.summary.wMax3k)} <small>km/h (${windWord(ev.summary.wMax3k)})</small>`;
  if (windAffected.length > 0) {
    els.windSub.textContent = t("wind_affects", { peak: peakPrefix, crops: formatAffectedCrops(windAffected, totalCrops) });
  } else {
    els.windSub.textContent = t("wind_safe_all", { peak: peakPrefix, n: totalCrops });
  }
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

function fmtHour12(pt) {
  if (!pt || !pt.timeLima) return "";
  const [hhStr, mmStr] = pt.timeLima.slice(11, 16).split(":");
  const hh = Number(hhStr);
  const ampm = hh >= 12 ? "PM" : "AM";
  const h12 = hh % 12 || 12;
  return `${h12}:${mmStr} ${ampm}`;
}

function renderForecastChart(cv, d, detailed = false, hoverIdx = -1) {
  const W = cv.clientWidth;
  const H = cv.clientHeight;
  if (!d || !W) return null;
  const dpr = window.devicePixelRatio || 1;
  cv.width = W * dpr;
  cv.height = H * dpr;
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const temps = d.pts.map((p) => p.tC);
  const mn = Math.min(...temps);
  const mx = Math.max(...temps);
  const lo = Math.min(mn, d.frost) - 2;
  const hi = mx + 2;
  const padL = detailed ? 42 : 34;
  const padR = detailed ? 14 : 8;
  const padT = detailed ? 14 : 8;
  const padB = detailed ? 26 : 8;
  const X = (i) => padL + (i / Math.max(1, temps.length - 1)) * (W - padL - padR);
  const Y = (v) => padT + (1 - (v - lo) / (hi - lo || 1)) * (H - padT - padB);

  // Eje Y de temperatura basado en los valores reales de la curva
  const mid = (mn + mx) / 2;
  let ticks;
  if (detailed) {
    const uniq = [...new Set(temps.map((v) => Number(v.toFixed(1))))].sort((a, b) => a - b);
    if (uniq.length <= 7) {
      ticks = uniq;
    } else {
      ticks = [0, 1, 2, 3, 4, 5, 6].map((k) => uniq[Math.round((k * (uniq.length - 1)) / 6)]);
      ticks = [...new Set(ticks)];
    }
  } else {
    ticks = mx - mn > 2 ? [mn, mid, mx] : [mn, mx];
  }
  if (detailed && ticks.length > 1) {
    const minGapPx = 26;
    let minGap = Infinity;
    for (let i = 1; i < ticks.length; i++) {
      minGap = Math.min(minGap, Math.abs(Y(ticks[i - 1]) - Y(ticks[i])));
    }
    if (minGap > 0 && minGap < minGapPx && H < 640) {
      const targetH = Math.min(640, Math.round(H * (minGapPx / minGap)));
      if (targetH > H) {
        cv.style.height = `${targetH}px`;
        return renderForecastChart(cv, d, detailed, hoverIdx);
      }
    }
  }
  ctx.font = detailed ? "11px Manrope, sans-serif" : "10px Manrope, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ticks.forEach((v) => {
    const y = Y(v);
    ctx.strokeStyle = cssVar("--border") || "rgba(0,0,0,0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillStyle = cssVar("--text-2");
    ctx.fillText(`${v.toFixed(1)}°`, padL - 6, y);
  });

  if (detailed && d.pts.length > 1) {
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const step = Math.max(1, Math.floor(d.pts.length / 6));
    for (let i = 0; i < d.pts.length; i += step) {
      const lbl = fmtHour12(d.pts[i]);
      if (lbl) ctx.fillText(lbl, X(i), H - padB + 6);
    }
  }

  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";

  ctx.strokeStyle = cssVar("--text-2");
  ctx.setLineDash([3, 4]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, Y(d.frost));
  ctx.lineTo(W - padR, Y(d.frost));
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = cssVar("--text-2");
  ctx.font = "11px Manrope, sans-serif";
  ctx.fillText(t("frost_line", { v: d.frost }), padL + 4, Y(d.frost) - 4);
  ctx.strokeStyle = "#c8502c";
  ctx.lineWidth = detailed ? 2.5 : 2;
  ctx.lineJoin = "round";
  ctx.beginPath();
  temps.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
  ctx.stroke();

  if (temps.length > 1) {
    const grad = ctx.createLinearGradient(0, padT, 0, H - padB);
    grad.addColorStop(0, "rgba(200, 80, 44, 0.16)");
    grad.addColorStop(1, "rgba(200, 80, 44, 0.0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    temps.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
    ctx.lineTo(X(temps.length - 1), H - padB);
    ctx.lineTo(X(0), H - padB);
    ctx.closePath();
    ctx.fill();
  }

  const iMin = temps.indexOf(mn);
  const iMax = temps.indexOf(mx);
  const drawExtremum = (idx, val, stroke) => {
    const x = X(idx);
    const y = Y(val);
    ctx.save();
    ctx.fillStyle = stroke;
    ctx.globalAlpha = 0.22;
    ctx.beginPath();
    ctx.arc(x, y, detailed ? 10 : 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.shadowColor = stroke;
    ctx.shadowBlur = 8;
    ctx.fillStyle = cssVar("--card");
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, detailed ? 5 : 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  };
  drawExtremum(iMin, mn, "#3b82f6");
  drawExtremum(iMax, mx, "#c8502c");

  if (detailed && hoverIdx >= 0 && hoverIdx < d.pts.length) {
    const hx = X(hoverIdx);
    const hy = Y(temps[hoverIdx]);
    ctx.save();
    ctx.strokeStyle = cssVar("--text-2");
    ctx.setLineDash([2, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(hx, padT);
    ctx.lineTo(hx, H - padB);
    ctx.moveTo(padL, hy);
    ctx.lineTo(hx, hy);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = cssVar("--text");
    ctx.beginPath();
    ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
    ctx.fill();

    const label = `${temps[hoverIdx].toFixed(1)}°C · ${fmtHour12(d.pts[hoverIdx])}`;
    ctx.font = "600 12px Manrope, sans-serif";
    const tw = ctx.measureText(label).width + 14;
    const th = 24;
    const bx = Math.min(Math.max(padL, hx - tw / 2), W - padR - tw);
    const by = Math.max(padT, hy - th - 10);
    ctx.fillStyle = cssVar("--card");
    ctx.strokeStyle = cssVar("--border") || "rgba(128,128,128,0.4)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(bx, by, tw, th, 6);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = cssVar("--text");
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, bx + tw / 2, by + th / 2);
    ctx.restore();
  }
  return { mn, mx, iMin, iMax, padL, padR, W };
}

function drawDayChart() {
  const d = state.days && state.days[state.dayIdx];
  const res = renderForecastChart(els.dayChart, d, false);
  if (!res) return;
  const { mn, mx, iMin, iMax } = res;
  const minH = fmtHour12(d.pts[iMin]);
  const maxH = fmtHour12(d.pts[iMax]);
  els.dMin.innerHTML = `${mn.toFixed(1)}°C${minH ? `<span class="minmax-time">${minH}</span>` : ""}`;
  els.dMax.innerHTML = `${mx.toFixed(1)}°C${maxH ? `<span class="minmax-time">${maxH}</span>` : ""}`;
}

function openChartModal() {
  const modal = document.getElementById("chartModal");
  const cv = document.getElementById("dayChartModal");
  const meta = document.getElementById("chartModalMeta");
  const title = document.getElementById("chartModalTitle");
  const d = state.days && state.days[state.dayIdx];
  if (!modal || !cv || !d) return;
  const activeDay = els.days.querySelector(".day.on");
  if (title) {
    const dayTxt = activeDay ? activeDay.textContent.trim() : "";
    const fullDays = {
      Lun: "Lunes",
      Mar: "Martes",
      Mié: "Miércoles",
      Jue: "Jueves",
      Vie: "Viernes",
      Sáb: "Sábado",
      Dom: "Domingo",
    };
    const m = dayTxt.match(/^([A-Za-zÁÉÍÓÚáéíóú]+)\s*(\d+)$/);
    const fullDayTxt = m ? `${fullDays[m[1]] || m[1]} ${m[2]}` : dayTxt;
    title.textContent = fullDayTxt ? `Pronóstico detallado · ${fullDayTxt}` : "Pronóstico detallado";
  }
  modal.classList.remove("hidden");
  cv.style.height = "";
  const res = renderForecastChart(cv, d, true);
  if (res && meta) {
    const minH = fmtHour12(d.pts[res.iMin]);
    const maxH = fmtHour12(d.pts[res.iMax]);
    meta.innerHTML =
      `<span><b>Mínima:</b> ${res.mn.toFixed(1)}°C${minH ? ` (${minH})` : ""}</span>` +
      `<span><b>Máxima:</b> ${res.mx.toFixed(1)}°C${maxH ? ` (${maxH})` : ""}</span>` +
      `<span><b>Helada:</b> ${d.frost}°C</span>`;
  }
}

const modalCanvas = document.getElementById("dayChartModal");
const handleModalHover = (e) => {
  const d = state.days && state.days[state.dayIdx];
  if (!modalCanvas || !d || !d.pts.length) return;
  const rect = modalCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const padL = 42;
  const padR = 14;
  const ratio = Math.min(1, Math.max(0, (x - padL) / Math.max(1, rect.width - padL - padR)));
  const idx = Math.round(ratio * (d.pts.length - 1));
  renderForecastChart(modalCanvas, d, true, idx);
};
modalCanvas?.addEventListener("mousemove", handleModalHover);
modalCanvas?.addEventListener("click", handleModalHover);
modalCanvas?.addEventListener("mouseleave", () => {
  const d = state.days && state.days[state.dayIdx];
  if (d) renderForecastChart(modalCanvas, d, true, -1);
});

document.getElementById("btnExpandChart")?.addEventListener("click", openChartModal);
document.getElementById("btnCloseChartModal")?.addEventListener("click", () => {
  document.getElementById("chartModal")?.classList.add("hidden");
});
document.getElementById("chartModal")?.addEventListener("click", (e) => {
  if (e.target.id === "chartModal") e.target.classList.add("hidden");
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") document.getElementById("chartModal")?.classList.add("hidden");
});

function renderAlertList(ev) {
  const s = ev.summary;
  const alerts = ev.cropsEvaluated
    .filter((c) => c.nivelGeneral !== "verde" && c.riesgoPrincipal)
    .sort((a, b) => LEVEL_RANK[b.nivelGeneral] - LEVEL_RANK[a.nivelGeneral]);
  els.alertList.innerHTML = alerts.length
    ? alerts
        .map((c) => {
          const r = c.riesgoPrincipal;
          return `<li><span class="lv ${c.nivelGeneral}"></span><div><div class="what">${cropIcon(c.cropId)}${esc(cropLabel(c))}</div><div class="why">${esc(
            friendlySubtipo(r.id, r.subtipo, r.nivel)
          )}${r.horaInicioLima ? ` · ${esc(shortWhen(r.horaInicioLima))}` : ""}</div></div><b class="val">${esc(friendlyValue(r))}</b></li>`;
        })
        .join("")
    : `<li class="empty">${esc(t("no_crops_alert", { h: state.horas }))}</li>`;
  const n = s.cropsRed + s.cropsAmber;
  els.kpiCropsRatio.className = `end chip ${s.overallLevel}`;
  els.kpiCropsRatio.textContent = t("crops_ratio", { n, total: s.cropsTotal });
  els.kpiCropsSub.textContent = t("crops_summary", { red: s.cropsRed, amber: s.cropsAmber, green: s.cropsGreen });
}

function renderSemaforo(ev) {
  const pa = ev.priorityAction;
  els.priorityBanner.className = `priority ${pa ? pa.nivel : ""}`;
  els.priorityBanner.innerHTML = pa
    ? `${svg(pa.id, "ico lg")}<div><b>${esc(t("major_risk", { crop: cropLabel({ cropId: pa.cropId, nombre: pa.cropNombre }) }))}</b> ${esc(
        friendlyRiskName(pa.id, pa.nombre)
      )} ${esc(t("from_when", { when: shortWhen(pa.horaInicioLima) }))}. ${esc(friendlyEventText(pa))}.</div>`
    : `${svg("hoja", "ico lg")}<div>${esc(t("no_crops_alert", { h: state.horas }))}</div>`;

  els.riskMatrixWrap.innerHTML =
    `<table class="matrix"><thead><tr><th>${esc(t("col_crop"))}</th>${RISKS.map(([k, n]) => {
      const rn = riskLabel(k, true, n);
      return `<th title="${esc(rn)}">${svg(k, "ico")}<small>${esc(rn)}</small></th>`;
    }).join("")}</tr></thead><tbody>` +
    ev.cropsEvaluated
      .map(
        (c, i) =>
          `<tr><td><div class="crop-name">${cropIcon(c.cropId)}${esc(cropLabel(c))}</div><div class="crop-meta">${esc(c.etapa)} · ${esc(c.coberturaLabel)}${
            c.isModified ? ` · ${esc(t("thresh_changed").toLowerCase())}` : ""
          }</div></td>${RISKS.map(([k]) => {
            const r = c.riesgos[k];
            const valTxt = friendlyValue(r);
            const detail = r.horaInicioLima ? `${valTxt} · ${shortWhen(r.horaInicioLima)}` : valTxt;
            return `<td><button class="risk-cell ${r.nivel}" data-c="${i}" data-k="${k}" aria-label="${esc(cropLabel(c))} ${k}: ${esc(levelWord(r.nivel))}"><span class="m">${
              LEVEL_MARK[r.nivel]
            }</span><span class="t">${esc(friendlySubtipo(k, r.subtipo, r.nivel))}</span><span class="d">${esc(detail)}</span></button></td>`;
          }).join("")}</tr>`
      )
      .join("") +
    "</tbody></table>";

  const first = els.riskMatrixWrap.querySelector(".risk-cell.rojo") || els.riskMatrixWrap.querySelector(".risk-cell.ambar");
  if (first) showCell(first);
  else els.cellDetail.textContent = t("cell_tap_hint");
}

function showCell(btn) {
  const ev = state.evaluation;
  els.riskMatrixWrap.querySelectorAll(".risk-cell").forEach((x) => x.classList.toggle("sel", x === btn));
  const c = ev.cropsEvaluated[Number(btn.dataset.c)];
  const r = c.riesgos[btn.dataset.k];
  const humNote = btn.dataset.k === "rancha" && r.nivel !== "verde" ? `<br>${esc(t("hum_long_note"))}` : "";
  els.cellDetail.innerHTML = `<span class="small">${esc(cropLabel(c))} · ${esc(friendlyRiskName(btn.dataset.k, r.nombre))}</span><br><b>${esc(
    levelWord(r.nivel)
  )} · ${esc(friendlySubtipo(btn.dataset.k, r.subtipo, r.nivel))}</b>
    <div class="small">${esc(friendlyValue(r))}${r.horaInicioLima ? ` · ${esc(t("from_when", { when: shortWhen(r.horaInicioLima) }))}` : ""}${
      r.horasRiesgo ? ` · ${esc(t("lasts_hours", { h: r.horasRiesgo }))}` : ""
    }${humNote}</div>`;
}

function renderPronostico(ev) {
  if (!state.chartCropId || !ev.cropsEvaluated.some((c) => c.cropId === state.chartCropId)) {
    state.chartCropId = ev.cropsEvaluated[0] ? ev.cropsEvaluated[0].cropId : null;
  }
  els.chartCropSelect.innerHTML = ev.cropsEvaluated
    .map((c) => `<option value="${esc(c.cropId)}" ${c.cropId === state.chartCropId ? "selected" : ""}>${esc(cropLabel(c))}</option>`)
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
  const vKey = state.chartVar;
  const vals3 = s3.map((p) => (vKey === "wind" ? toKmh(p.wind) : p[vKey]));
  const crop = ev.cropsEvaluated.find((c) => c.cropId === state.chartCropId);
  const thLines = [];
  if (crop) {
    if (vKey === "tC") {
      thLines.push({ val: crop.thresholds.tmin_c, color: "#5b84a8", label: t("frost_line", { v: crop.thresholds.tmin_c }) });
      thLines.push({ val: crop.thresholds.tmax_c, color: "#c8502c", label: t("heat_line", { v: crop.thresholds.tmax_c }) });
    } else if (vKey === "rh") {
      thLines.push({ val: crop.thresholds.rh_max, color: "#c8502c", label: t("hum_line", { v: crop.thresholds.rh_max }) });
    } else {
      const wLimKmh = toKmh(crop.thresholds.viento_max);
      thLines.push({ val: wLimKmh, color: "#c8502c", label: t("wind_line", { v: wLimKmh }) });
    }
  }
  const all = [...vals3, ...thLines.map((t) => t.val)];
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
  for (let i = 0; i < s3.length; i += lblStep) ctx.fillText(shortHour12(hourOf(s3[i])), X(i) - 10, H - 6);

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
  line(vals3, "#8e9a4b", 3, []);
}

let lastSpeechText = "";

function buildSpeechSummary(ev) {
  const lang = state.lang;
  const rawFarm = (state.draftFarm && state.draftFarm.nombre) || t("nav_chacra");
  const farmName = I18N ? I18N.replaceDigitsInText(rawFarm, lang) : rawFarm;
  const pa = ev.priorityAction;
  const s = ev.summary;
  if (!pa || s.overallLevel === "verde") {
    return t("speech_safe", {
      farm: farmName,
      n: I18N ? I18N.numberToWords(ev.cropsEvaluated.length, lang) : ev.cropsEvaluated.length,
      h: I18N ? I18N.numberToWords(state.horas, lang) : state.horas
    });
  }
  const lvlWord = s.overallLevel === "rojo" ? t("speech_lvl_red") : t("speech_lvl_amber");
  let affected = ev.cropsEvaluated.filter(
    (c) => c.riesgos && c.riesgos[pa.id] && c.riesgos[pa.id].nivel !== "verde"
  );
  if (affected.length === 0) affected = ev.cropsEvaluated.filter((c) => c.nivelGeneral !== "verde");
  const cropsTxt = I18N ? I18N.spokenCrops(affected, ev.cropsEvaluated.length, lang) : formatAffectedCrops(affected, ev.cropsEvaluated.length);
  const whenTxt = I18N ? I18N.spokenWhen(pa.horaInicioLima, lang) : shortWhen(pa.horaInicioLima);
  const riskTxt = friendlyRiskName(pa.id, pa.nombre);
  const detailTxt = I18N ? I18N.spokenEventText(pa, lang) : friendlyEventText(pa);
  return t("speech_alert", { lvl: lvlWord, farm: farmName, risk: riskTxt, when: whenTxt, crops: cropsTxt, detail: detailTxt });
}

function renderHeroSummary(ev) {
  if (!els.heroSummary) return;
  const s = ev.summary;
  const pa = ev.priorityAction;
  const lvl = s.overallLevel || "verde";
  els.heroSummary.className = `card hero-summary ${lvl}`;
  els.heroBadge.className = `chip ${lvl}`;
  els.heroBadge.textContent = lvl === "rojo" ? t("badge_red") : lvl === "ambar" ? t("badge_amber") : t("badge_ok");

  if (pa && pa.horaInicioIdx >= 0) {
    let affected = ev.cropsEvaluated.filter(
      (c) => c.riesgos && c.riesgos[pa.id] && c.riesgos[pa.id].nivel !== "verde"
    );
    if (affected.length === 0) affected = ev.cropsEvaluated.filter((c) => c.nivelGeneral !== "verde");
    const cropsTxt = formatAffectedCrops(affected, ev.cropsEvaluated.length);
    els.heroTitle.textContent = t("hero_alert_title", {
      risk: friendlyRiskName(pa.id, pa.nombre),
      when: shortWhen(pa.horaInicioLima),
      crops: cropsTxt
    });
    els.heroAction.textContent = friendlyEventText(pa);
  } else {
    els.heroTitle.textContent = t("hero_safe_title", { n: ev.cropsEvaluated.length, h: state.horas });
    els.heroAction.textContent = t("hero_safe_sub");
  }
  lastSpeechText = buildSpeechSummary(ev);
  if (els.btnCalendar) {
    els.btnCalendar.classList.toggle("hidden", !(pa && pa.horaInicioIdx >= 0));
  }
  maybeNotifyEvaluation(ev);
}

function pickVoiceForLang(lang) {
  const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
  if (!voices.length) return null;
  const prefs = lang === "qu" ? ["qu", "es-pe", "es"] : lang === "ay" ? ["ay", "es-pe", "es-bo", "es"] : ["es-pe", "es"];
  for (const p of prefs) {
    const match = voices.find((v) => (v.lang || "").toLowerCase().startsWith(p));
    if (match) return match;
  }
  return null;
}

function toggleSpeak() {
  if (!("speechSynthesis" in window)) {
    showToast(t("toast_no_voice"));
    return;
  }
  if (window.speechSynthesis.speaking) {
    window.speechSynthesis.cancel();
    if (els.btnSpeak) els.btnSpeak.querySelector("span").textContent = t("btn_speak");
    return;
  }
  if (!lastSpeechText) return;
  const utter = new SpeechSynthesisUtterance(lastSpeechText);
  const voice = pickVoiceForLang(state.lang);
  if (voice) {
    utter.voice = voice;
    utter.lang = voice.lang;
  } else {
    utter.lang = state.lang === "qu" || state.lang === "ay" ? "es-PE" : "es-PE";
  }
  utter.rate = 0.92;
  utter.onend = () => {
    if (els.btnSpeak) els.btnSpeak.querySelector("span").textContent = t("btn_speak");
  };
  utter.onerror = () => {
    if (els.btnSpeak) els.btnSpeak.querySelector("span").textContent = t("btn_speak");
  };
  if (els.btnSpeak) els.btnSpeak.querySelector("span").textContent = t("btn_stop_speak");
  window.speechSynthesis.speak(utter);
}

const ALERTS_KEY = "ce-alerts-on";
const LAST_NOTIF_KEY = "ce-last-notif";
let swRegistration = null;
let deferredInstallPrompt = null;

function isAlertsEnabled() {
  try {
    return localStorage.getItem(ALERTS_KEY) === "1" && "Notification" in window && Notification.permission === "granted";
  } catch (e) {
    return false;
  }
}

function updateAlertsButton() {
  if (!els.btnAlerts) return;
  const active = isAlertsEnabled();
  els.btnAlerts.classList.toggle("active", active);
  const span = els.btnAlerts.querySelector("span");
  if (span) span.textContent = t(active ? "btn_alerts_on" : "btn_alerts_off");
}

async function showSystemNotification(title, body, tag) {
  if (!("Notification" in window) || Notification.permission !== "granted") return;
  const opts = {
    body,
    icon: "/icon-192.png",
    badge: "/icon-192.png",
    tag: tag || "amachay-alerta",
    renotify: true
  };
  if (swRegistration && swRegistration.showNotification) {
    await swRegistration.showNotification(title, opts);
    return;
  }
  new Notification(title, opts);
}

async function toggleAlerts() {
  if (!("Notification" in window)) {
    showToast(t("toast_alerts_unsupported"));
    return;
  }
  if (isAlertsEnabled()) {
    try { localStorage.setItem(ALERTS_KEY, "0"); } catch (e) {}
    updateAlertsButton();
    showToast(t("toast_alerts_off"));
    return;
  }
  const perm = Notification.permission === "granted" ? "granted" : await Notification.requestPermission();
  if (perm !== "granted") {
    try { localStorage.setItem(ALERTS_KEY, "0"); } catch (e) {}
    updateAlertsButton();
    showToast(t("toast_alerts_denied"));
    return;
  }
  try {
    localStorage.setItem(ALERTS_KEY, "1");
    localStorage.removeItem(LAST_NOTIF_KEY);
  } catch (e) {}
  updateAlertsButton();
  showToast(t("toast_alerts_on"));

  const ev = state.evaluation;
  const farmName = (state.draftFarm && state.draftFarm.nombre) || t("nav_chacra");
  if (ev && ev.priorityAction && ev.priorityAction.horaInicioIdx >= 0) {
    await maybeNotifyEvaluation(ev, true);
  } else {
    await showSystemNotification(
      t("notif_ready_title", { farm: farmName }),
      t("notif_ready_body"),
      "amachay-ready"
    );
  }
}

async function maybeNotifyEvaluation(ev, force = false) {
  if (!isAlertsEnabled() || !ev || !ev.priorityAction || ev.priorityAction.horaInicioIdx < 0) return;
  const pa = ev.priorityAction;
  const farmId = (state.draftFarm && state.draftFarm.id) || "farm";
  const farmName = (state.draftFarm && state.draftFarm.nombre) || t("nav_chacra");
  const key = `${farmId}:${pa.id}:${pa.horaInicioLima}`;
  try {
    if (!force && localStorage.getItem(LAST_NOTIF_KEY) === key) return;
    localStorage.setItem(LAST_NOTIF_KEY, key);
  } catch (e) {}

  let affected = ev.cropsEvaluated.filter(
    (c) => c.riesgos && c.riesgos[pa.id] && c.riesgos[pa.id].nivel !== "verde"
  );
  if (affected.length === 0) affected = ev.cropsEvaluated.filter((c) => c.nivelGeneral !== "verde");
  const title = `${pa.nivel === "rojo" ? t("badge_red") : t("badge_amber")} · ${farmName}`;
  const body = `${friendlyRiskName(pa.id, pa.nombre)} (${shortWhen(pa.horaInicioLima)}) · ${formatAffectedCrops(
    affected,
    ev.cropsEvaluated.length
  )}. ${friendlyEventText(pa)}`;
  await showSystemNotification(title, body, `chacra-${farmId}`);
}

function utcCompactToIcs(str, addHours = 0) {
  const y = Number(str.slice(0, 4));
  const m = Number(str.slice(4, 6)) - 1;
  const d = Number(str.slice(6, 8));
  const h = Number(str.slice(8, 10));
  const dt = new Date(Date.UTC(y, m, d, h + addHours, 0, 0));
  const pad = (n) => String(n).padStart(2, "0");
  return `${dt.getUTCFullYear()}${pad(dt.getUTCMonth() + 1)}${pad(dt.getUTCDate())}T${pad(dt.getUTCHours())}0000Z`;
}

function downloadAlertIcs() {
  const ev = state.evaluation;
  if (!ev || !ev.priorityAction || ev.priorityAction.horaInicioIdx < 0) return;
  const pa = ev.priorityAction;
  const startPt = ev.series3k[pa.horaInicioIdx];
  if (!startPt || !startPt.timeUtc) return;

  const farmName = (state.draftFarm && state.draftFarm.nombre) || t("nav_chacra");
  let affected = ev.cropsEvaluated.filter(
    (c) => c.riesgos && c.riesgos[pa.id] && c.riesgos[pa.id].nivel !== "verde"
  );
  if (affected.length === 0) affected = ev.cropsEvaluated.filter((c) => c.nivelGeneral !== "verde");

  const dtStart = utcCompactToIcs(startPt.timeUtc, 0);
  const dtEnd = utcCompactToIcs(startPt.timeUtc, Math.max(1, pa.horasRiesgo || 1));
  const nowStr = new Date().toISOString().replace(/[-:]/g, "").replace(/\.\d{3}Z$/, "Z");
  const escIcs = (s) => String(s || "").replace(/[\\,;]/g, (m) => "\\" + m).replace(/\r?\n/g, "\\n");
  const summary = `${friendlyRiskName(pa.id, pa.nombre)} - ${farmName}`;
  const desc = `${formatAffectedCrops(affected, ev.cropsEvaluated.length)} - ${friendlyEventText(pa)}`;

  const ics = [
    "BEGIN:VCALENDAR",
    "VERSION:2.0",
    "PRODID:-//Amachay//PWA//ES",
    "CALSCALE:GREGORIAN",
    "BEGIN:VEVENT",
    `UID:amachay-${Date.now()}@amachay.local`,
    `DTSTAMP:${nowStr}`,
    `DTSTART:${dtStart}`,
    `DTEND:${dtEnd}`,
    `SUMMARY:${escIcs(summary)}`,
    `DESCRIPTION:${escIcs(desc)}`,
    "BEGIN:VALARM",
    "TRIGGER:-PT30M",
    "ACTION:DISPLAY",
    `DESCRIPTION:${escIcs(summary)}`,
    "END:VALARM",
    "END:VEVENT",
    "END:VCALENDAR"
  ].join("\r\n");

  const blob = new Blob([ics], { type: "text/calendar;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "alerta-amachay.ics";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  showToast(t("toast_ics_saved"));
}

function initPwa() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker
      .register("/sw.js")
      .then((reg) => {
        swRegistration = reg;
      })
      .catch(() => {});
  }
  updateAlertsButton();
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    deferredInstallPrompt = e;
    if (els.btnInstall) els.btnInstall.classList.remove("hidden");
  });
  window.addEventListener("appinstalled", () => {
    deferredInstallPrompt = null;
    if (els.btnInstall) els.btnInstall.classList.add("hidden");
    showToast(t("toast_installed"));
  });
}

function saveOfflineSnapshot() {
  try {
    if (!state.meta || !state.forecast || !state.evaluation) return;
    const payload = {
      savedAt: Date.now(),
      meta: state.meta,
      chacras: state.chacras,
      activeFarmId: state.activeFarmId,
      horas: state.horas,
      forecast: state.forecast,
      evaluation: state.evaluation
    };
    localStorage.setItem(OFFLINE_CACHE_KEY, JSON.stringify(payload));
  } catch (e) {
    /* almacenamiento lleno o bloqueado */
  }
}

function loadOfflineSnapshot() {
  try {
    const raw = localStorage.getItem(OFFLINE_CACHE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch (e) {
    return null;
  }
}

function setSyncStatus(isOffline, ts) {
  if (!els.syncStatus) return;
  if (!ts) {
    els.syncStatus.textContent = "";
    return;
  }
  state.lastSync = { isOffline, ts };
  const timeTxt = formatDateTime12(ts);
  els.syncStatus.textContent = isOffline
    ? t("sync_offline", { time: timeTxt })
    : t("sync_live", { time: timeTxt });
}

function renderEvaluation() {
  const ev = state.evaluation;
  if (!ev) return;
  renderHeroSummary(ev);
  renderStatus(ev);
  renderWind(ev);
  renderDays(ev);
  renderAlertList(ev);
  renderSemaforo(ev);
  renderPronostico(ev);
}

// ---------- Datos ----------
async function loadForecast(refresh = false) {
  let data;
  try {
    data = await api(
      `/api/pronostico?scenario=${encodeURIComponent(state.scenario)}&horas=${state.horas}&refresh=${refresh ? 1 : 0}`
    );
  } catch (err) {
    const snap = loadOfflineSnapshot();
    if (snap && snap.forecast) {
      state.forecast = snap.forecast;
      setSyncStatus(true, snap.savedAt);
      renderMaps();
      return;
    }
    throw err;
  }
  state.forecast = data;
  setSyncStatus(Boolean(data.fallbackUsed), data.fetchedAt || Date.now());
  renderMaps();
}

async function evaluateCurrentFarm() {
  if (!state.draftFarm) return;
  let res;
  try {
    res = await api("/api/evaluar", {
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
  } catch (err) {
    const snap = loadOfflineSnapshot();
    if (snap && snap.evaluation && snap.activeFarmId === state.draftFarm.id) {
      state.evaluation = snap.evaluation;
      setSyncStatus(true, snap.savedAt);
      renderMaps();
      renderFarm();
      renderEvaluation();
      return;
    }
    throw err;
  }
  state.evaluation = res.evaluation;
  renderMaps();
  renderFarm();
  renderEvaluation();
  saveOfflineSnapshot();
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
  showToast(t("toast_saved"));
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

  els.horizonSelect.addEventListener("change", async () => {
    state.horas = Number(els.horizonSelect.value);
    await loadForecast(false);
    await evaluateCurrentFarm();
  });
  if (els.langSelect && I18N) {
    els.langSelect.value = state.lang;
    I18N.applyDomTranslations(state.lang);
    els.langSelect.addEventListener("change", () => {
      state.lang = I18N.setLang(els.langSelect.value);
      if ("speechSynthesis" in window && window.speechSynthesis.speaking) {
        window.speechSynthesis.cancel();
      }
      I18N.applyDomTranslations(state.lang);
      updateAlertsButton();
      if (state.lastSync) setSyncStatus(state.lastSync.isOffline, state.lastSync.ts);
      renderMaps();
      renderFarm();
      renderEvaluation();
    });
  }
  els.btnRefresh.addEventListener("click", async () => {
    await loadForecast(true);
    await evaluateCurrentFarm();
    showToast(t("toast_updated"));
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
  if (els.btnSpeak) els.btnSpeak.addEventListener("click", toggleSpeak);
  if (els.btnAlerts) els.btnAlerts.addEventListener("click", toggleAlerts);
  if (els.btnCalendar) els.btnCalendar.addEventListener("click", downloadAlertIcs);
  if (els.btnInstall) {
    els.btnInstall.addEventListener("click", async () => {
      if (!deferredInstallPrompt) return;
      deferredInstallPrompt.prompt();
      await deferredInstallPrompt.userChoice;
      deferredInstallPrompt = null;
      els.btnInstall.classList.add("hidden");
    });
  }
  initPwa();

  bindTabs(els.layerTabs, (btn) => {
    state.activeLayer = btn.dataset.layer;
    renderMaps();
  });
  bindTabs(els.chartVarTabs, (btn) => {
    state.chartVar = btn.dataset.var;
    renderChart();
  });
  els.chartCropSelect.addEventListener("change", () => {
    state.chartCropId = els.chartCropSelect.value;
    renderChart();
  });
  els.riskMatrixWrap.addEventListener("click", (e) => {
    const b = e.target.closest(".risk-cell");
    if (b) showCell(b);
  });

  const closeAllInfo = () => {
    document.querySelectorAll(".info-pop").forEach((p) => p.classList.add("hidden"));
    document.querySelectorAll(".info-btn").forEach((b) => b.setAttribute("aria-expanded", "false"));
  };
  document.querySelectorAll(".info-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const pop = $(btn.dataset.info);
      if (!pop) return;
      const willOpen = pop.classList.contains("hidden");
      closeAllInfo();
      if (willOpen) {
        pop.classList.remove("hidden");
        btn.setAttribute("aria-expanded", "true");
      }
    });
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".info-pop") && !e.target.closest(".info-btn")) closeAllInfo();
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
  const snap = loadOfflineSnapshot();
  if (snap && snap.meta && snap.forecast && snap.evaluation) {
    state.meta = snap.meta;
    state.chacras = snap.chacras || [];
    state.activeFarmId = snap.activeFarmId || (state.chacras[0] && state.chacras[0].id) || null;
    state.draftFarm = state.chacras.find((f) => f.id === state.activeFarmId) || state.chacras[0] || null;
    state.horas = snap.horas || 48;
    state.forecast = snap.forecast;
    state.evaluation = snap.evaluation;
    initMainMap();
    renderFarm();
    renderMaps();
    renderEvaluation();
    renderMainMap(true);
    if (I18N) I18N.applyDomTranslations(state.lang);
    setSyncStatus(true, snap.savedAt);
    showToast(t("toast_offline"));
    return;
  }
  els.kpiOverall.textContent = t("no_data");
  els.kpiPrioritySub.textContent = t("no_data_sub");
  if (els.heroTitle) els.heroTitle.textContent = t("no_conn_title");
  if (els.heroAction) els.heroAction.textContent = t("no_conn_sub");
});
