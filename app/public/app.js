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
  btnConfirmNewFarm: document.getElementById("btnConfirmNewFarm")
};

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
  ctx.strokeStyle = "#111";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(px, py, 7, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = "#ffd166";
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
      color: "#f59f00",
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
  renderFarmMiniMap(farm);

  const loc = state.evaluation && state.evaluation.location;
  const latShow = farm.lat != null ? Number(farm.lat) : loc ? loc.lat : null;
  const lonShow = farm.lon != null ? Number(farm.lon) : loc ? loc.lon : null;
  const elevExtra = farm.elevacionReal != null ? ` · Real: ${farm.elevacionReal} m` : "";
  els.locationChip.textContent = loc
    ? `Celda (${loc.row}, ${loc.col}) · ${latShow.toFixed(4)}°, ${lonShow.toFixed(4)}° · DEM 3 km: ${loc.elevationM} m${elevExtra}`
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
            <span class="${isMod ? "badge-custom" : "badge-default"}">${isMod ? "Personalizado" : "Default"}</span>
            ${isMod ? `<button class="btn btn-ghost btn-sm btn-reset-thresh" data-idx="${idx}" title="Restaurar Default">↺</button>` : ""}
          </div>
        </div>
        <div class="thresh-inputs">
          <div class="thresh-field">
            <label>Helada T_min (°C)</label>
            <input type="number" step="0.5" class="inp-thresh" data-idx="${idx}" data-key="tmin_c" value="${th.tmin_c}" />
          </div>
          <div class="thresh-field">
            <label>Calor T_max (°C)</label>
            <input type="number" step="0.5" class="inp-thresh" data-idx="${idx}" data-key="tmax_c" value="${th.tmax_c}" />
          </div>
          <div class="thresh-field">
            <label>Rancha RH_max (%)</label>
            <input type="number" step="1" class="inp-thresh" data-idx="${idx}" data-key="rh_max" value="${th.rh_max}" />
          </div>
          <div class="thresh-field">
            <label>Rancha horas (h)</label>
            <input type="number" step="1" min="2" max="24" class="inp-thresh" data-idx="${idx}" data-key="rh_horas" value="${th.rh_horas != null ? th.rh_horas : meta.defaults.rh_horas}" />
          </div>
          <div class="thresh-field">
            <label>Viento máx (m/s)</label>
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
            <label>Etapa fenológica</label>
            <input type="text" class="inp-etapa" data-idx="${idx}" value="${cfg.etapa || "Desarrollo"}" />
          </div>
        </div>
        ${cfg.cobertura && cfg.cobertura !== "campo_abierto" ? `<div style="font-size:11px; color:var(--primary); margin-top:6px;">🛡️ Cobertura activa ajusta los límites efectivos en el semáforo.</div>` : ""}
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
  if (level === "rojo") return "🔴 Crítico";
  if (level === "ambar") return "🟠 Preventivo";
  return "🟢 Seguro";
}
function renderEvaluation() {
  const ev = state.evaluation;
  if (!ev) return;

  const s = ev.summary;
  const loc = ev.location;

  els.kpiStatusCard.className = `kpi-card level-${s.overallLevel}`;
  els.kpiOverall.textContent = badgeLevel(s.overallLevel);
  els.kpiPrioritySub.textContent = ev.priorityAction
    ? `${ev.priorityAction.cropIcono} ${ev.priorityAction.cropNombre}: ${ev.priorityAction.nombre}`
    : "Todos los cultivos dentro de sus límites";

  els.kpiAnticipation.textContent =
    s.anticipationHours != null ? `${s.anticipationHours} h` : "48+ h seguras";
  els.kpiAnticipationSub.textContent =
    ev.priorityAction && ev.priorityAction.horaInicioLima
      ? `Inicio estimado: ${ev.priorityAction.horaInicioLima}`
      : "Sin cruce de umbrales en el horizonte";

  els.kpiCropsRatio.textContent = `${s.cropsRed + s.cropsAmber} en alerta / ${s.cropsGreen} OK`;
  els.kpiCropsSub.textContent = `${s.cropsRed} críticos · ${s.cropsAmber} preventivos · ${s.cropsTotal} total`;

  const diffSign = s.gapTempMinC > 0 ? "+" : "";
  els.kpiGap.textContent = `${diffSign}${s.gapTempMinC} °C (T_min)`;
  els.kpiGapSub.textContent = `DEM ${loc.elevationM} m vs GFS ${loc.elevation27M} m (${loc.elevationDiffM >= 0 ? "+" : ""}${loc.elevationDiffM} m)`;

  els.gapCallout.innerHTML =
    `<strong>¿Por qué falla el pronóstico de 27 km aquí?</strong><br>` +
    `GFS (27 km) ve un relieve promediado de <b>${loc.elevation27M} m</b> (T_min <b>${s.tMin27k} °C</b>), ` +
    `mientras tu chacra a 3 km está a <b>${loc.elevationM} m</b> (T_min real <b>${s.tMin3k} °C</b>, T_max <b>${s.tMax3k} °C</b>).`;

  els.lblHoras.textContent = String(state.horas);
  els.priorityBanner.className = `priority-banner level-${s.overallLevel}`;
  if (ev.priorityAction) {
    const pa = ev.priorityAction;
    els.priorityBanner.innerHTML =
      `⚡ Prioridad hoy: <b>${pa.cropIcono} ${pa.cropNombre}</b> entra en <b>${pa.icono} ${pa.nombre}</b> (${pa.subtipo}, ${pa.valorExtremo}) a partir de <b>${pa.horaInicioLima}</b>. 👉 <i>${pa.accion}</i>`;
  } else {
    els.priorityBanner.innerHTML =
      `✅ Ninguno de tus ${s.cropsTotal} cultivos rompe sus límites configurados en las próximas ${state.horas} horas.`;
  }

  const rowsHtml = ev.cropsEvaluated
    .map((c) => {
      const cells = ["helada", "calor", "viento", "rancha", "nevada"]
        .map((rk) => {
          const r = c.riesgos[rk];
          const detail = r.horaInicioLima ? `${r.valorExtremo} · ${r.horaInicioLima}` : r.valorExtremo;
          return `<td>
            <div class="risk-cell ${r.nivel}">
              ${r.nivel === "rojo" ? "🔴" : r.nivel === "ambar" ? "🟠" : "🟢"} ${r.subtipo}
              <small>${detail} (límite ${r.umbralTxt})</small>
            </div>
          </td>`;
        })
        .join("");

      return `<tr>
        <td>
          <strong>${c.icono} ${c.nombre}</strong>
          <div style="font-size:11px; color:var(--muted);">
            ${c.etapa} · ${c.coberturaLabel}<br>
            <span class="${c.isModified ? "badge-custom" : "badge-default"}">${c.isModified ? "Límite Modificado" : "Default"}</span>
          </div>
        </td>
        ${cells}
      </tr>`;
    })
    .join("");

  els.riskMatrixWrap.innerHTML = `
    <table class="risk-table">
      <thead>
        <tr>
          <th>Verdura / Fruta</th>
          <th>❄️ Heladas</th>
          <th>☀️ Golpe de Calor</th>
          <th>💨 Viento Fuerte</th>
          <th>🍄 Hongos / Rancha</th>
          <th>🌨️ Nevada Altura</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>`;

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
      thLines.push({ val: crop.thresholds.tmin_c, color: "#1d4ed8", label: `Límite Helada (${crop.thresholds.tmin_c}°C)` });
      thLines.push({ val: crop.thresholds.tmax_c, color: "#dc2626", label: `Límite Calor (${crop.thresholds.tmax_c}°C)` });
    } else if (vKey === "rh") {
      thLines.push({ val: crop.thresholds.rh_max, color: "#7c3aed", label: `Límite Rancha (${crop.thresholds.rh_max}%)` });
    } else if (vKey === "wind") {
      thLines.push({ val: crop.thresholds.viento_max, color: "#d97706", label: `Límite Viento (${crop.thresholds.viento_max} m/s)` });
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

  ctx.strokeStyle = "#e4ebe6";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#5a6d61";
  ctx.font = "11px Segoe UI, sans-serif";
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
    ctx.font = "bold 11px Segoe UI, sans-serif";
    ctx.fillText(th.label, pad.left + 8, Math.max(14, y - 5));
    ctx.restore();
  });

  ctx.save();
  ctx.strokeStyle = "#7a8c81";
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
  ctx.strokeStyle = "#146c43";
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

  ctx.fillStyle = "#146c43";
  ctx.fillRect(W - 295, 6, 14, 4);
  ctx.fillStyle = "#15241b";
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.fillText("ChacraEscudo 3 km", W - 275, 12);

  ctx.strokeStyle = "#7a8c81";
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(W - 150, 8);
  ctx.lineTo(W - 134, 8);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillText("GFS 27 km", W - 128, 12);
}

function renderActionsPanel() {
  const ev = state.evaluation;
  const farm = state.draftFarm;
  if (!ev || !farm) return;

  const alertCrops = ev.cropsEvaluated.filter((c) => c.nivelGeneral !== "verde" && c.riesgoPrincipal);
  if (alertCrops.length === 0) {
    els.actionChecklist.innerHTML = `<div class="action-item"><span>✅ Sin acciones de emergencia requeridas hoy. Mantener monitoreo rutinario.</span></div>`;
  } else {
    els.actionChecklist.innerHTML = alertCrops
      .map((c) => {
        const rp = c.riesgoPrincipal;
        const text = `${c.nombre}: ${rp.accion}`;
        return `<div class="action-item">
          <div>
            <strong>${c.icono} ${c.nombre} · ${rp.icono} ${rp.nombre}</strong>
            <div style="font-size:11.5px; color:var(--muted);">${rp.accion}</div>
          </div>
          <button class="btn btn-secondary btn-sm btn-quick-log" data-msg="${text.replace(/"/g, "&quot;")}">✔ Aplicado</button>
        </div>`;
      })
      .join("");

    els.actionChecklist.querySelectorAll(".btn-quick-log").forEach((btn) => {
      btn.addEventListener("click", () => logFieldAction(btn.dataset.msg));
    });
  }

  const logs = farm.accionesLog || [];
  els.actionsLog.innerHTML = logs.length
    ? logs
        .map(
          (l) => `<div class="log-entry">
            <strong>${l.usuario}</strong> · <span style="color:var(--muted);">${new Date(l.fecha).toLocaleString("es-PE")}</span><br>
            ${l.detalle}
          </div>`
        )
        .join("")
    : `<div class="help-text">Aún no se han registrado acciones ejecutadas en campo.</div>`;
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
  els.sourceBanner.textContent = "Descargando / calculando mapa de microclima a 3 km...";
  const data = await api(
    `/api/pronostico?scenario=${encodeURIComponent(state.scenario)}&horas=${state.horas}&refresh=${refresh ? 1 : 0}`
  );
  state.forecast = data;
  els.engineBadge.textContent = `⚡ Inferencia 3 km: ${data.inferenceMs} ms`;
  els.sourceBanner.innerHTML = `
    <span><strong>Fuente GFS:</strong> ${data.sourceLabel} · <strong>Backend:</strong> ${data.usedBackend}</span>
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
  showToast("✅ Chacra y umbrales guardados en disco.");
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
  showToast("✅ Acción registrada en la bitácora.");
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
    showToast("📍 Ubicación actualizada en el mapa (guarda para persistir).");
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
    showToast("📋 Boletín copiado al portapapeles.");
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
        showToast("✅ Ubicación confirmada y chacra creada.");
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
          showToast("✅ Datos y ubicación de la chacra actualizados.");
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
          showToast("🗑️ Chacra eliminada.");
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
  els.sourceBanner.textContent = `Error inicializando ChacraEscudo 3K: ${err.message}`;
});