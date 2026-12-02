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
  chartVar: "tC",
  chartCropId: null,
  bulletinLang: "es"
};

const els = {
  scenarioSelect: document.getElementById("scenarioSelect"),
  horizonSelect: document.getElementById("horizonSelect"),
  btnRefresh: document.getElementById("btnRefresh"),
  engineBadge: document.getElementById("engineBadge"),
  sourceBanner: document.getElementById("sourceBanner"),
  kpiStatusCard: document.getElementById("kpiStatusCard"),
  kpiOverall: document.getElementById("kpiOverall"),
  kpiPrioritySub: document.getElementById("kpiPrioritySub"),
  kpiAnticipation: document.getElementById("kpiAnticipation"),
  kpiAnticipationSub: document.getElementById("kpiAnticipationSub"),
  kpiCropsRatio: document.getElementById("kpiCropsRatio"),
  kpiCropsSub: document.getElementById("kpiCropsSub"),
  kpiGap: document.getElementById("kpiGap"),
  kpiGapSub: document.getElementById("kpiGapSub"),
  farmSelect: document.getElementById("farmSelect"),
  btnNewFarm: document.getElementById("btnNewFarm"),
  btnEditFarm: document.getElementById("btnEditFarm"),
  farmNameStatic: document.getElementById("farmNameStatic"),
  farmFarmerStatic: document.getElementById("farmFarmerStatic"),
  farmMiniMap: document.getElementById("farmMiniMap"),
  locationChip: document.getElementById("locationChip"),
  cropPicker: document.getElementById("cropPicker"),
  thresholdsEditor: document.getElementById("thresholdsEditor"),
  btnSaveFarm: document.getElementById("btnSaveFarm"),
  saveToast: document.getElementById("saveToast"),
  layerTabs: document.getElementById("layerTabs"),
  canvas27k: document.getElementById("canvas27k"),
  canvas3k: document.getElementById("canvas3k"),
  legendTitle: document.getElementById("legendTitle"),
  legendBar: document.getElementById("legendBar"),
  legendMin: document.getElementById("legendMin"),
  legendMid: document.getElementById("legendMid"),
  legendMax: document.getElementById("legendMax"),
  gapCallout: document.getElementById("gapCallout"),
  hoverReadout: document.getElementById("hoverReadout"),
  lblHoras: document.getElementById("lblHoras"),
  priorityBanner: document.getElementById("priorityBanner"),
  riskMatrixWrap: document.getElementById("riskMatrixWrap"),
  chartCropSelect: document.getElementById("chartCropSelect"),
  chartVarTabs: document.getElementById("chartVarTabs"),
  chartCanvas: document.getElementById("chartCanvas"),
  actionChecklist: document.getElementById("actionChecklist"),
  customActionInput: document.getElementById("customActionInput"),
  btnLogAction: document.getElementById("btnLogAction"),
  actionsLog: document.getElementById("actionsLog"),
  bulletinTabs: document.getElementById("bulletinTabs"),
  bulletinText: document.getElementById("bulletinText"),
  btnCopyBulletin: document.getElementById("btnCopyBulletin"),
  newFarmModal: document.getElementById("newFarmModal"),
  newFarmName: document.getElementById("newFarmName"),
  newFarmFarmer: document.getElementById("newFarmFarmer"),
  newFarmPreset: document.getElementById("newFarmPreset"),
  btnCloseModal: document.getElementById("btnCloseModal"),
  btnCancelModal: document.getElementById("btnCancelModal"),
  btnConfirmNewFarm: document.getElementById("btnConfirmNewFarm"),
  sumActions: document.getElementById("sumActions"),
  sumCrops: document.getElementById("sumCrops"),
  sumFarm: document.getElementById("sumFarm"),
  btnMoreActions: document.getElementById("btnMoreActions"),
  secFarm: document.getElementById("secFarm")
};

const LEVEL_WORD = { rojo: "Peligro", ambar: "Cuidado", verde: "Bien" };
const RISK_LABELS = {
  helada: "Helada",
  calor: "Calor fuerte",
  viento: "Viento fuerte",
  rancha: "Hongos / rancha",
  nevada: "Nevada"
};
const MAX_VISIBLE_ACTIONS = 3;

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

function cloneFarm(farm) {
  return JSON.parse(JSON.stringify(farm));
}

function getCropMeta(cropId) {
  return state.meta.crops.find((c) => c.id === cropId);
}

function getColorForValue(val, min, max, palette) {
  const t = Math.max(0, Math.min(1, (val - min) / (max - min || 1)));
  if (palette === "temp") {
    const stops = [
      [33, 102, 172],
      [103, 169, 207],
      [247, 247, 247],
      [253, 174, 97],
      [215, 25, 28]
    ];
    return interpolateStops(stops, t);
  }
  if (palette === "humidity") {
    const stops = [
      [245, 224, 175],
      [171, 217, 233],
      [69, 117, 180],
      [35, 62, 145]
    ];
    return interpolateStops(stops, t);
  }
  if (palette === "wind") {
    const stops = [
      [237, 248, 233],
      [161, 217, 155],
      [254, 178, 76],
      [227, 26, 28]
    ];
    return interpolateStops(stops, t);
  }
  const stops = [
    [61, 138, 69],
    [186, 206, 110],
    [168, 132, 86],
    [215, 215, 222],
    [255, 255, 255]
  ];
  return interpolateStops(stops, t);
}

function interpolateStops(stops, t) {
  const pos = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(pos));
  const f = pos - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  const r = Math.round(a[0] + (b[0] - a[0]) * f);
  const g = Math.round(a[1] + (b[1] - a[1]) * f);
  const bl = Math.round(a[2] + (b[2] - a[2]) * f);
  return `rgb(${r},${g},${bl})`;
}

function getLayerConfig(layer) {
  const configs = {
    tmin: { title: "Temperatura Mínima (°C)", min: -6, max: 16, palette: "temp", unit: "°C" },
    tmax: { title: "Temperatura Máxima (°C)", min: 2, max: 32, palette: "temp", unit: "°C" },
    rhmax: { title: "Humedad Relativa Máx (%)", min: 40, max: 100, palette: "humidity", unit: "%" },
    wmax: { title: "Viento Máximo (m/s)", min: 1, max: 14, palette: "wind", unit: "m/s" },
    dem: { title: "Altitud Relieve DEM (m)", min: 1200, max: 6000, palette: "dem", unit: "m" }
  };
  return configs[layer] || configs.tmin;
}

function renderMapCanvas(canvas, matrix, layerCfg, farmRow, farmCol, is27k) {
  const ctx = canvas.getContext("2d");
  const rows = matrix.length;
  const cols = matrix[0].length;
  const cellW = canvas.width / cols;
  const cellH = canvas.height / rows;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (let r = 0; r < rows; r++) {
    const y = canvas.height - (r + 1) * cellH;
    for (let c = 0; c < cols; c++) {
      let val = matrix[r][c];
      if (is27k) {
        const br = Math.floor(r / 9) * 9 + 4;
        const bc = Math.floor(c / 6) * 6 + 3;
        val = matrix[Math.min(rows - 1, br)][Math.min(cols - 1, bc)];
      }
      ctx.fillStyle = getColorForValue(val, layerCfg.min, layerCfg.max, layerCfg.palette);
      ctx.fillRect(c * cellW, y, Math.ceil(cellW), Math.ceil(cellH));
    }
  }

  const px = (farmCol + 0.5) * cellW;
  const py = canvas.height - (farmRow + 0.5) * cellH;

  ctx.save();
  ctx.strokeStyle = "#2e2a24";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(px, py, 7, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = "#fffdf8";
  ctx.beginPath();
  ctx.arc(px, py, 4.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function renderMaps() {
  if (!state.forecast || !state.draftFarm) return;
  const layer = state.activeLayer;
  const cfg = getLayerConfig(layer);
  const maps = state.forecast.maps;

  const mat3k = layer === "dem" ? maps.dem : maps.layers3k[layer];
  const mat27k = layer === "dem" ? (maps.demSmooth || maps.dem) : maps.layers27k[layer];

  renderMapCanvas(els.canvas27k, mat27k, cfg, state.draftFarm.row, state.draftFarm.col, true);
  renderMapCanvas(els.canvas3k, mat3k, cfg, state.draftFarm.row, state.draftFarm.col, false);

  els.legendTitle.textContent = cfg.title;
  const c0 = getColorForValue(cfg.min, cfg.min, cfg.max, cfg.palette);
  const cMid = getColorForValue((cfg.min + cfg.max) / 2, cfg.min, cfg.max, cfg.palette);
  const c1 = getColorForValue(cfg.max, cfg.min, cfg.max, cfg.palette);
  els.legendBar.style.background = `linear-gradient(90deg, ${c0}, ${cMid}, ${c1})`;
  els.legendMin.textContent = `${cfg.min} ${cfg.unit}`;
  els.legendMid.textContent = `${Math.round((cfg.min + cfg.max) / 2)} ${cfg.unit}`;
  els.legendMax.textContent = `${cfg.max} ${cfg.unit}`;
}

const miniMapState = { map: null, marker: null, rect: null };

function renderFarmMiniMap(farm) {
  if (!els.farmMiniMap || !state.meta || !farm || typeof L === "undefined") return;
  const g = state.meta.grid;
  const lat = farm.lat != null ? Number(farm.lat) : g.wrfLats[farm.row];
  const lon = farm.lon != null ? Number(farm.lon) : g.wrfLons[farm.col];
  const cLat = g.wrfLats[farm.row];
  const cLon = g.wrfLons[farm.col];
  const dLat = g.domain ? g.domain.dLat : 0.027;
  const dLon = g.domain ? g.domain.dLon : 0.03;
  const cellBounds = [
    [cLat - dLat / 2, cLon - dLon / 2],
    [cLat + dLat / 2, cLon + dLon / 2]
  ];

  if (!miniMapState.map) {
    L.Icon.Default.imagePath = "vendor/leaflet/images/";
    miniMapState.map = L.map(els.farmMiniMap, {
      zoomControl: false,
      dragging: false,
      scrollWheelZoom: false,
      doubleClickZoom: false,
      boxZoom: false,
      keyboard: false,
      touchZoom: false,
      attributionControl: true
    }).setView([lat, lon], 12);

    L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
      maxZoom: 17,
      subdomains: "abc",
      attribution: "&copy; OpenTopoMap / OSM"
    }).addTo(miniMapState.map);

    miniMapState.rect = L.rectangle(cellBounds, {
      color: "#a8741f",
      weight: 2,
      fillOpacity: 0.16,
      interactive: false
    }).addTo(miniMapState.map);

    miniMapState.marker = L.marker([lat, lon], { interactive: false }).addTo(miniMapState.map);
  } else {
    miniMapState.map.setView([lat, lon], 12, { animate: false });
    miniMapState.marker.setLatLng([lat, lon]);
    miniMapState.rect.setBounds(cellBounds);
  }
}

function renderFarmSidebar() {
  const farm = state.draftFarm;
  if (!farm || !state.meta) return;

  els.farmSelect.innerHTML = state.chacras
    .map((f) => `<option value="${f.id}" ${f.id === farm.id ? "selected" : ""}>${f.nombre} (${f.localidad})</option>`)
    .join("");

  if (els.farmNameStatic) els.farmNameStatic.textContent = farm.nombre || "Mi Chacra";
  if (els.farmFarmerStatic) els.farmFarmerStatic.textContent = farm.agricultor || "Agricultor Local";
  if (els.sumFarm) {
    const cropNames = farm.crops
      .map((c) => getCropMeta(c.cropId))
      .filter(Boolean)
      .map((m) => m.nombre.split(" ")[0]);
    els.sumFarm.textContent = `${farm.nombre || "Mi chacra"} · ${cropNames.join(", ")}`;
  }
  renderFarmMiniMap(farm);

  const loc = state.evaluation && state.evaluation.location;
  const latShow = farm.lat != null ? Number(farm.lat) : loc ? loc.lat : null;
  const lonShow = farm.lon != null ? Number(farm.lon) : loc ? loc.lon : null;
  const elevExtra = farm.elevacionReal != null ? ` · Real: ${farm.elevacionReal} m` : "";
  els.locationChip.textContent = loc
    ? `Altura aprox. ${loc.elevationM} m${elevExtra} · ${latShow.toFixed(4)}°, ${lonShow.toFixed(4)}° · celda (${loc.row}, ${loc.col})`
    : `Celda (${farm.row}, ${farm.col})`;

  const selectedIds = new Set(farm.crops.map((c) => c.cropId));
  els.cropPicker.innerHTML = state.meta.crops
    .map(
      (c) => `
      <div class="crop-chip ${selectedIds.has(c.id) ? "selected" : ""}" data-crop-id="${c.id}">
        <div>${c.icono}</div>
        <div>${c.nombre.split(" ")[0]}</div>
      </div>`
    )
    .join("");

  // Solo lectura en Mi Chacra: los cultivos se modifican desde el botón Editar.

  els.thresholdsEditor.innerHTML = farm.crops
    .map((cfg, idx) => {
      const meta = getCropMeta(cfg.cropId);
      if (!meta) return "";
      const th = cfg.customThresholds || meta.defaults;
      const isMod = Boolean(cfg.customThresholds) || (cfg.cobertura && cfg.cobertura !== "campo_abierto");

      return `
      <div class="thresh-card" data-idx="${idx}">
        <div class="thresh-card-head">
          <span class="thresh-title">${meta.icono} ${meta.nombre}</span>
          <div class="row-gap">
            <span class="${isMod ? "badge-custom" : "badge-default"}">${isMod ? "Cambiado" : "Recomendado"}</span>
            ${isMod ? `<button class="btn btn-ghost btn-sm btn-reset-thresh" data-idx="${idx}" title="Volver a los límites recomendados">Restaurar</button>` : ""}
          </div>
        </div>
        <div class="thresh-inputs">
          <div class="thresh-field">
            <label>Helada bajo (°C)</label>
            <input type="number" step="0.5" class="inp-thresh" data-idx="${idx}" data-key="tmin_c" value="${th.tmin_c}" />
          </div>
          <div class="thresh-field">
            <label>Calor sobre (°C)</label>
            <input type="number" step="0.5" class="inp-thresh" data-idx="${idx}" data-key="tmax_c" value="${th.tmax_c}" />
          </div>
          <div class="thresh-field">
            <label>Humedad rancha (%)</label>
            <input type="number" step="1" class="inp-thresh" data-idx="${idx}" data-key="rh_max" value="${th.rh_max}" />
          </div>
          <div class="thresh-field">
            <label>Horas húmedas</label>
            <input type="number" step="1" min="2" max="24" class="inp-thresh" data-idx="${idx}" data-key="rh_horas" value="${th.rh_horas != null ? th.rh_horas : meta.defaults.rh_horas}" />
          </div>
          <div class="thresh-field">
            <label>Viento máx. (m/s)</label>
            <input type="number" step="0.5" class="inp-thresh" data-idx="${idx}" data-key="viento_max" value="${th.viento_max}" />
          </div>
          <div class="thresh-field">
            <label>Cobertura</label>
            <select class="inp-cobertura" data-idx="${idx}">
              ${Object.entries(state.meta.coberturas)
                .map(([k, v]) => `<option value="${k}" ${cfg.cobertura === k ? "selected" : ""}>${v.label}</option>`)
                .join("")}
            </select>
          </div>
          <div class="thresh-field">
            <label>Etapa del cultivo</label>
            <input type="text" class="inp-etapa" data-idx="${idx}" value="${cfg.etapa || "Desarrollo"}" />
          </div>
        </div>
        ${cfg.cobertura && cfg.cobertura !== "campo_abierto" ? `<div class="thresh-note">La cobertura protege al cultivo: los límites se ajustan solos.</div>` : ""}
      </div>`;
    })
    .join("");

  els.thresholdsEditor.querySelectorAll(".inp-thresh").forEach((inp) => {
    inp.addEventListener("change", () => {
      const idx = Number(inp.dataset.idx);
      const key = inp.dataset.key;
      const item = state.draftFarm.crops[idx];
      const meta = getCropMeta(item.cropId);
      if (!item.customThresholds) {
        item.customThresholds = { ...meta.defaults };
      }
      item.customThresholds[key] = Number(inp.value);
      renderFarmSidebar();
      evaluateCurrentFarm();
    });
  });

  els.thresholdsEditor.querySelectorAll(".inp-cobertura").forEach((sel) => {
    sel.addEventListener("change", () => {
      const idx = Number(sel.dataset.idx);
      state.draftFarm.crops[idx].cobertura = sel.value;
      renderFarmSidebar();
      evaluateCurrentFarm();
    });
  });

  els.thresholdsEditor.querySelectorAll(".inp-etapa").forEach((inp) => {
    inp.addEventListener("change", () => {
      const idx = Number(inp.dataset.idx);
      state.draftFarm.crops[idx].etapa = inp.value;
    });
  });

  els.thresholdsEditor.querySelectorAll(".btn-reset-thresh").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.idx);
      state.draftFarm.crops[idx].customThresholds = null;
      state.draftFarm.crops[idx].cobertura = "campo_abierto";
      renderFarmSidebar();
      evaluateCurrentFarm();
    });
  });
}

function badgeLevel(level) {
  if (level === "rojo") return "Peligro";
  if (level === "ambar") return "Cuidado";
  return "Todo bien";
}
function renderEvaluation() {
  const ev = state.evaluation;
  if (!ev) return;

  const s = ev.summary;
  const loc = ev.location;

  els.kpiStatusCard.className = `kpi-card level-${s.overallLevel}`;
  els.kpiOverall.textContent = badgeLevel(s.overallLevel);
  els.kpiPrioritySub.textContent = ev.priorityAction
    ? `${ev.priorityAction.cropNombre}: ${ev.priorityAction.nombre.toLowerCase()}`
    : "Ningún cultivo en riesgo";

  els.kpiAnticipation.textContent =
    s.anticipationHours != null ? `${s.anticipationHours} horas` : "Sin riesgo";
  els.kpiAnticipationSub.textContent =
    ev.priorityAction && ev.priorityAction.horaInicioLima
      ? `Empieza ${ev.priorityAction.horaInicioLima}`
      : `en las próximas ${state.horas} h`;

  els.kpiCropsRatio.textContent = `${s.cropsRed + s.cropsAmber} de ${s.cropsTotal}`;
  els.kpiCropsSub.textContent =
    s.cropsRed + s.cropsAmber === 0
      ? "todos bien"
      : [s.cropsRed ? `${s.cropsRed} en peligro` : "", s.cropsAmber ? `${s.cropsAmber} con cuidado` : ""]
          .filter(Boolean)
          .join(" · ");

  const diffSign = s.gapTempMinC > 0 ? "+" : "";
  els.kpiGap.textContent = `${diffSign}${s.gapTempMinC} °C`;
  els.kpiGapSub.textContent = "de diferencia en la temperatura mínima";

  els.gapCallout.innerHTML =
    `El pronóstico general cree que tu zona está a <b>${loc.elevation27M} m</b> (mínima ${s.tMin27k} °C). ` +
    `Tu chacra está a <b>${loc.elevationM} m</b>: mínima <b>${s.tMin3k} °C</b>, máxima <b>${s.tMax3k} °C</b>.`;

  els.lblHoras.textContent = String(state.horas);
  els.priorityBanner.className = `priority-banner level-${s.overallLevel}`;
  if (ev.priorityAction) {
    const pa = ev.priorityAction;
    els.priorityBanner.innerHTML =
      `<b>${pa.accion}</b><br>${pa.cropNombre}: ${pa.nombre.toLowerCase()} (${pa.subtipo}, ${pa.valorExtremo}) desde ${pa.horaInicioLima}.`;
  } else {
    els.priorityBanner.innerHTML =
      `Tus ${s.cropsTotal} cultivos están dentro de sus límites. Sigue con el cuidado de rutina.`;
  }

  els.riskMatrixWrap.innerHTML = ev.cropsEvaluated
    .map((c) => {
      const lvl = c.nivelGeneral || "verde";
      const rp = c.riesgoPrincipal;
      const status =
        lvl !== "verde" && rp ? `${LEVEL_WORD[lvl]}: ${rp.nombre.toLowerCase()}` : "Bien, sin riesgos";
      const risks = Object.keys(RISK_LABELS)
        .map((rk) => {
          const r = c.riesgos[rk];
          if (!r) return "";
          const detail = r.horaInicioLima ? `${r.valorExtremo} · ${r.horaInicioLima}` : r.valorExtremo;
          return `<li class="risk-cell ${r.nivel}">
            ${RISK_LABELS[rk]}: ${LEVEL_WORD[r.nivel] || ""}${r.nivel !== "verde" ? ` (${r.subtipo})` : ""}
            <small>${detail} · límite ${r.umbralTxt}</small>
          </li>`;
        })
        .join("");

      return `<details class="crop-card ${lvl}"${lvl === "rojo" ? " open" : ""}>
        <summary>
          <span class="crop-icon" aria-hidden="true">${c.icono}</span>
          <span class="crop-main">
            <span class="crop-name">${c.nombre}</span>
            <span class="crop-status">${status}</span>
          </span>
          <span class="crop-more">Ver</span>
        </summary>
        <div class="crop-body">
          <div class="crop-meta">
            ${c.etapa} · ${c.coberturaLabel}
            ${c.isModified ? ' · <span class="badge-custom">Límites cambiados</span>' : ""}
          </div>
          <ul class="risk-list">${risks}</ul>
        </div>
      </details>`;
    })
    .join("");

  if (els.sumCrops) {
    const alertCount = s.cropsRed + s.cropsAmber;
    els.sumCrops.textContent =
      alertCount === 0 ? `${s.cropsTotal} cultivos, todos bien` : `${alertCount} de ${s.cropsTotal} necesitan atención`;
  }

  if (!state.chartCropId || !ev.cropsEvaluated.some((c) => c.cropId === state.chartCropId)) {
    state.chartCropId = ev.cropsEvaluated[0] ? ev.cropsEvaluated[0].cropId : null;
  }
  els.chartCropSelect.innerHTML = ev.cropsEvaluated
    .map((c) => `<option value="${c.cropId}" ${c.cropId === state.chartCropId ? "selected" : ""}>${c.icono} ${c.nombre}</option>`)
    .join("");

  renderChart();
  renderActionsPanel();
  renderBulletin();
}

function renderChart() {
  const ev = state.evaluation;
  if (!ev || !ev.series3k.length) return;

  const canvas = els.chartCanvas;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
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
      thLines.push({ val: crop.thresholds.tmin_c, color: "#3f6c8a", label: `Helada (${crop.thresholds.tmin_c}°C)` });
      thLines.push({ val: crop.thresholds.tmax_c, color: "#a9452a", label: `Calor (${crop.thresholds.tmax_c}°C)` });
    } else if (vKey === "rh") {
      thLines.push({ val: crop.thresholds.rh_max, color: "#6d5a8a", label: `Rancha (${crop.thresholds.rh_max}%)` });
    } else if (vKey === "wind") {
      thLines.push({ val: crop.thresholds.viento_max, color: "#a8741f", label: `Viento (${crop.thresholds.viento_max} m/s)` });
    }
  }

  const allVals = [...vals3, ...vals27, ...thLines.map((t) => t.val)];
  let yMin = Math.floor(Math.min(...allVals) - 2);
  let yMax = Math.ceil(Math.max(...allVals) + 2);
  if (vKey === "rh") {
    yMin = Math.max(0, Math.min(35, yMin));
    yMax = 100;
  } else if (vKey === "wind") {
    yMin = 0;
  }

  const pad = { top: 24, right: 24, bottom: 38, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const xOf = (i) => pad.left + (i / Math.max(1, s3.length - 1)) * plotW;
  const yOf = (v) => pad.top + (1 - (v - yMin) / (yMax - yMin || 1)) * plotH;

  ctx.strokeStyle = "#ebe4d6";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#6b6358";
  ctx.font = "13px Segoe UI, sans-serif";
  for (let k = 0; k <= 4; k++) {
    const val = yMin + (k / 4) * (yMax - yMin);
    const y = yOf(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(0), 10, y + 4);
  }

  const step = Math.max(1, Math.floor(s3.length / 8));
  for (let i = 0; i < s3.length; i += step) {
    const x = xOf(i);
    ctx.fillText(s3[i].hourShort, x - 14, H - 12);
  }

  thLines.forEach((th) => {
    const y = yOf(th.val);
    ctx.save();
    ctx.strokeStyle = th.color;
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
    ctx.fillStyle = th.color;
    ctx.font = "bold 13px Segoe UI, sans-serif";
    ctx.fillText(th.label, pad.left + 8, Math.max(14, y - 5));
    ctx.restore();
  });

  ctx.save();
  ctx.strokeStyle = "#9a8f7e";
  ctx.setLineDash([6, 4]);
  ctx.lineWidth = 2;
  ctx.beginPath();
  vals27.forEach((v, i) => {
    const x = xOf(i);
    const y = yOf(v);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();

  ctx.save();
  ctx.strokeStyle = "#4f6b3a";
  ctx.lineWidth = 2.8;
  ctx.beginPath();
  vals3.forEach((v, i) => {
    const x = xOf(i);
    const y = yOf(v);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();

}

function renderActionsPanel() {
  const ev = state.evaluation;
  const farm = state.draftFarm;
  if (!ev || !farm) return;

  const alertCrops = ev.cropsEvaluated.filter((c) => c.nivelGeneral !== "verde" && c.riesgoPrincipal);
  if (alertCrops.length === 0) {
    els.actionChecklist.innerHTML = `<div class="action-item"><span>Nada urgente hoy. Sigue con el cuidado de rutina.</span></div>`;
  } else {
    els.actionChecklist.innerHTML = alertCrops
      .map((c, i) => {
        const rp = c.riesgoPrincipal;
        const text = `${c.nombre}: ${rp.accion}`;
        return `<div class="action-item${i >= MAX_VISIBLE_ACTIONS ? " is-extra" : ""}">
          <div>
            <strong>${rp.accion}</strong>
            <div class="action-detail">${c.icono} ${c.nombre} · ${rp.nombre.toLowerCase()}</div>
          </div>
          <button class="btn btn-secondary btn-sm btn-quick-log" data-msg="${text.replace(/"/g, "&quot;")}">Ya lo hice</button>
        </div>`;
      })
      .join("");

    els.actionChecklist.querySelectorAll(".btn-quick-log").forEach((btn) => {
      btn.addEventListener("click", () => logFieldAction(btn.dataset.msg));
    });
  }

  const extra = Math.max(0, alertCrops.length - MAX_VISIBLE_ACTIONS);
  els.actionChecklist.classList.remove("show-all");
  if (els.btnMoreActions) {
    els.btnMoreActions.classList.toggle("hidden", extra === 0);
    els.btnMoreActions.textContent = `Ver ${extra} ${extra === 1 ? "acción" : "acciones"} más`;
  }
  if (els.sumActions) {
    const n = alertCrops.length;
    els.sumActions.textContent = n === 0 ? "Nada urgente" : n === 1 ? "1 acción recomendada" : `${n} acciones recomendadas`;
  }

  const logs = farm.accionesLog || [];
  els.actionsLog.innerHTML = logs.length
    ? logs
        .map(
          (l) => `<div class="log-entry">
            <strong>${l.usuario}</strong> · <span class="log-date">${new Date(l.fecha).toLocaleString("es-PE")}</span><br>
            ${l.detalle}
          </div>`
        )
        .join("")
    : `<div class="help-text">Todavía no anotaste nada.</div>`;
}

function renderBulletin() {
  if (!state.evaluation) return;
  els.bulletinText.value =
    state.bulletinLang === "qu" ? state.evaluation.bulletins.qu : state.evaluation.bulletins.es;
}

function showToast(msg) {
  els.saveToast.textContent = msg;
  setTimeout(() => {
    if (els.saveToast.textContent === msg) els.saveToast.textContent = "";
  }, 3000);
}

async function loadForecast(refresh = false) {
  els.sourceBanner.textContent = "Calculando el pronóstico para tu zona…";
  const data = await api(
    `/api/pronostico?scenario=${encodeURIComponent(state.scenario)}&horas=${state.horas}&refresh=${refresh ? 1 : 0}`
  );
  state.forecast = data;
  els.engineBadge.textContent = `Modelo 3 km calculado en ${data.inferenceMs} ms`;
  els.sourceBanner.innerHTML = `
    <span>Fuente: ${data.sourceLabel} · Motor: ${data.usedBackend}</span>
    <span>Horizonte: ${data.horas} h · Actualizado: ${new Date(data.fetchedAt).toLocaleTimeString("es-PE")}</span>`;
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
  renderFarmSidebar();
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
  renderFarmSidebar();
  await evaluateCurrentFarm();
  showToast("Cambios guardados.");
}

async function logFieldAction(detalle) {
  if (!detalle || !state.draftFarm) return;
  const res = await api(`/api/chacras/${encodeURIComponent(state.draftFarm.id)}/acciones`, {
    method: "POST",
    body: JSON.stringify({
      usuario: state.draftFarm.agricultor || "Agricultor Local",
      detalle
    })
  });
  state.draftFarm = cloneFarm(res.chacra);
  const idx = state.chacras.findIndex((c) => c.id === res.chacra.id);
  if (idx >= 0) state.chacras[idx] = res.chacra;
  renderActionsPanel();
  showToast("Anotado en tu cuaderno.");
}

function attachMapEvents(canvas) {
  canvas.addEventListener("mousemove", (e) => {
    if (!state.forecast || !state.meta) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const cols = state.meta.grid.cols;
    const rows = state.meta.grid.rows;
    const c = Math.max(0, Math.min(cols - 1, Math.floor((x / rect.width) * cols)));
    const r = Math.max(0, Math.min(rows - 1, rows - 1 - Math.floor((y / rect.height) * rows)));
    const maps = state.forecast.maps;
    const lat = state.meta.grid.wrfLats[r];
    const lon = state.meta.grid.wrfLons[c];
    const dem = maps.dem[r][c];
    const layer = state.activeLayer;
    const cfg = getLayerConfig(layer);
    const dem27 = maps.demSmooth ? maps.demSmooth[r][c] : dem;
    const v3 = layer === "dem" ? dem : maps.layers3k[layer][r][c];
    const v27 = layer === "dem" ? dem27 : maps.layers27k[layer][r][c];

    els.hoverReadout.innerHTML =
      `<strong>Celda (${r}, ${c})</strong> · ${lat.toFixed(2)}°, ${lon.toFixed(2)}°<br>` +
      `Altitud DEM: <b>${dem} m</b><br>` +
      `${cfg.title}: <b>${v3} ${cfg.unit}</b> (3 km) vs <b>${v27} ${cfg.unit}</b> (27 km)`;
  });

  canvas.addEventListener("click", (e) => {
    if (!state.meta || !state.draftFarm) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const cols = state.meta.grid.cols;
    const rows = state.meta.grid.rows;
    const c = Math.max(0, Math.min(cols - 1, Math.floor((x / rect.width) * cols)));
    const r = Math.max(0, Math.min(rows - 1, rows - 1 - Math.floor((y / rect.height) * rows)));
    state.draftFarm.row = r;
    state.draftFarm.col = c;
    state.draftFarm.localidad = `Celda Áncash (${r}, ${c})`;
    evaluateCurrentFarm();
    showToast("Chacra movida en el mapa. Guarda para conservarla.");
  });
}

async function init() {
  const [meta, farmsRes] = await Promise.all([api("/api/meta"), api("/api/chacras")]);
  state.meta = meta;
  state.chacras = farmsRes.chacras;

  els.scenarioSelect.innerHTML = meta.scenarios
    .map((s) => `<option value="${s.id}">${s.nombre}</option>`)
    .join("");

  els.newFarmPreset.innerHTML = meta.presets
    .map((p) => `<option value="${p.id}">${p.nombre} (${p.dem} m)</option>`)
    .join("");

  if (state.chacras.length > 0) {
    state.activeFarmId = state.chacras[0].id;
    state.draftFarm = cloneFarm(state.chacras[0]);
  }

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
  });

  els.farmSelect.addEventListener("change", () => {
    const found = state.chacras.find((f) => f.id === els.farmSelect.value);
    if (found) {
      state.activeFarmId = found.id;
      state.draftFarm = cloneFarm(found);
      renderFarmSidebar();
      evaluateCurrentFarm();
    }
  });

  els.btnSaveFarm.addEventListener("click", saveCurrentFarm);

  els.layerTabs.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      els.layerTabs.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.activeLayer = btn.dataset.layer;
      renderMaps();
    });
  });

  els.chartVarTabs.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      els.chartVarTabs.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.chartVar = btn.dataset.var;
      renderChart();
    });
  });

  els.chartCropSelect.addEventListener("change", () => {
    state.chartCropId = els.chartCropSelect.value;
    renderChart();
  });

  els.bulletinTabs.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      els.bulletinTabs.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.bulletinLang = btn.dataset.lang;
      renderBulletin();
    });
  });

  els.btnCopyBulletin.addEventListener("click", async () => {
    await navigator.clipboard.writeText(els.bulletinText.value);
    showToast("Mensaje copiado.");
  });

  els.btnLogAction.addEventListener("click", () => {
    const val = els.customActionInput.value.trim();
    if (val) {
      els.customActionInput.value = "";
      logFieldAction(val);
    }
  });

  const openNewFarmOnboarding = (firstRun) => {
    if (!window.ChacraOnboarding) return;
    window.ChacraOnboarding.open({
      meta: state.meta,
      mode: "nuevo",
      firstRun: Boolean(firstRun),
      onConfirm: async (payload) => {
        const res = await api("/api/chacras", {
          method: "POST",
          body: JSON.stringify(payload)
        });
        state.chacras = res.chacras;
        state.activeFarmId = res.chacra.id;
        state.draftFarm = cloneFarm(res.chacra);
        renderFarmSidebar();
        await evaluateCurrentFarm();
        showToast("Chacra creada.");
      }
    });
  };

  const toggleModal = (open) => els.newFarmModal.classList.toggle("hidden", !open);
  els.btnNewFarm.addEventListener("click", () => openNewFarmOnboarding(false));

  if (els.btnEditFarm) {
    els.btnEditFarm.addEventListener("click", () => {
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
          renderFarmSidebar();
          await evaluateCurrentFarm();
          showToast("Chacra actualizada.");
        },
        onDelete: async (farmId) => {
          if (state.chacras.length <= 1) {
            throw new Error("Debe quedar al menos 1 chacra registrada.");
          }
          const res = await api(`/api/chacras/${encodeURIComponent(farmId)}`, { method: "DELETE" });
          state.chacras = res.chacras;
          state.activeFarmId = state.chacras[0].id;
          state.draftFarm = cloneFarm(state.chacras[0]);
          renderFarmSidebar();
          await evaluateCurrentFarm();
          showToast("Chacra borrada.");
        }
      });
    });
  }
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
        crops: [
          { cropId: "papa", etapa: "Tuberización", cobertura: "campo_abierto", customThresholds: null },
          { cropId: "maiz_choclo", etapa: "Floración", cobertura: "campo_abierto", customThresholds: null },
          { cropId: "fresa", etapa: "Cosecha", cobertura: "campo_abierto", customThresholds: null }
        ]
      })
    });
    state.chacras = res.chacras;
    state.activeFarmId = res.chacra.id;
    state.draftFarm = cloneFarm(res.chacra);
    els.newFarmName.value = "";
    els.newFarmFarmer.value = "";
    toggleModal(false);
    renderFarmSidebar();
    await evaluateCurrentFarm();
  });

  if (els.btnMoreActions) {
    els.btnMoreActions.addEventListener("click", () => {
      els.actionChecklist.classList.add("show-all");
      els.btnMoreActions.classList.add("hidden");
    });
  }

  // El minimapa Leaflet vive en una sección plegada: recalcular tamaño al abrirla.
  if (els.secFarm) {
    els.secFarm.addEventListener("toggle", () => {
      if (els.secFarm.open && miniMapState.map) {
        miniMapState.map.invalidateSize();
        if (state.draftFarm) renderFarmMiniMap(state.draftFarm);
      }
    });
  }

  attachMapEvents(els.canvas3k);
  attachMapEvents(els.canvas27k);

  renderFarmSidebar();
  await loadForecast(false);
  await evaluateCurrentFarm();

  if (window.ChacraOnboarding && window.ChacraOnboarding.isFirstRun()) {
    openNewFarmOnboarding(true);
  }
}

init().catch((err) => {
  console.error(err);
  els.sourceBanner.textContent = `Error al iniciar ChacraEscudo: ${err.message}`;
  els.kpiOverall.textContent = "Sin datos";
  els.kpiPrioritySub.textContent = "No se pudo cargar el pronóstico. Revisa tu conexión y toca Actualizar.";
});