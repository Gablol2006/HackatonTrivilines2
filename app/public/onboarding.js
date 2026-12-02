"use strict";

/**
 * Flujo de bienvenida / ubicación de la chacra (ChacraEscudo 3K).
 * 1) GPS del navegador (Geolocation API, sin servidores de terceros)
 * 2) Búsqueda por nombre (Open-Meteo Geocoding, vía /api/geo/buscar)
 * 3) Coordenadas escritas o zona rápida
 * 4) Confirmación en mapa Leaflet (OpenTopoMap / OpenStreetMap) con la celda 3x3 km
 */
(function () {
  const STORAGE_KEY = "chacraescudo.onboarding.v1";
  const FUENTES = {
    gps: "GPS del dispositivo",
    mapa: "Marcado en el mapa",
    manual: "Coordenadas escritas",
    busqueda: "Búsqueda por nombre",
    zona: "Zona rápida",
    celda: "Celda del mapa 3 km"
  };

  const st = {
    map: null,
    marker: null,
    accCircle: null,
    cellRect: null,
    meta: null,
    opts: null,
    point: null,
    info: null,
    fuente: null,
    extra: { elev: null, lugar: null, loading: false },
    reqId: 0,
    extraTimer: null,
    tileErrors: 0,
    selectedCrops: new Set(["papa"])
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s == null ? "" : s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  const fmt = (n) => (n == null || Number.isNaN(n) ? "--" : Number(n).toLocaleString("es-PE"));

  async function getJSON(url) {
    const res = await fetch(url);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function setStatus(msg, kind) {
    const el = $("onbStatus");
    el.className = `onb-status ${kind || "info"}`;
    el.textContent = msg;
  }

  function parseNumbers(raw) {
    return (String(raw || "").match(/-?\d+(?:[.,]\d+)?/g) || []).map((s) => Number(s.replace(",", ".")));
  }

  function inDomain(lat, lon) {
    const d = st.meta.grid.domain;
    return lat >= d.latMin && lat <= d.latMax && lon >= d.lonMin && lon <= d.lonMax;
  }

  function initMap() {
    if (st.map) return;
    L.Icon.Default.imagePath = "vendor/leaflet/images/";
    const d = st.meta.grid.domain;
    st.map = L.map("onbMap", { zoomControl: true }).setView([(d.latMin + d.latMax) / 2, (d.lonMin + d.lonMax) / 2], 9);

    const topo = L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
      maxZoom: 17,
      subdomains: "abc",
      attribution:
        'Datos &copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a>, SRTM | Estilo &copy; <a href="https://opentopomap.org" target="_blank" rel="noopener">OpenTopoMap</a> (CC-BY-SA)'
    });
    const osm = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a>'
    });
    topo.addTo(st.map);
    L.control.layers({ "Relieve (OpenTopoMap)": topo, "Calles y pueblos (OpenStreetMap)": osm }, null, { position: "topright" }).addTo(st.map);

    [topo, osm].forEach((layer) =>
      layer.on("tileerror", () => {
        st.tileErrors++;
        if (st.tileErrors === 8) {
          setStatus("No se pudieron cargar los mapas (¿sin internet?). Igual puedes escribir coordenadas o elegir una zona rápida.", "warn");
        }
      })
    );

    L.rectangle([[d.latMin, d.lonMin], [d.latMax, d.lonMax]], {
      color: "#146c43",
      weight: 2,
      dashArray: "6 6",
      fill: false,
      interactive: false
    }).addTo(st.map);

    st.map.on("click", (e) => setPoint(e.latlng.lat, e.latlng.lng, "mapa", { fly: false }));
  }

  function renderInfo() {
    const info = st.info;
    const box = $("onbInfo");
    if (!st.point) {
      box.innerHTML = "";
      return;
    }
    const lug = st.extra.lugar;
    const lugarTxt = st.extra.loading
      ? "buscando…"
      : lug && (lug.lugar || lug.direccion)
      ? esc([...new Set([lug.lugar, lug.provincia, lug.region].filter(Boolean))].join(", ") || lug.direccion)
      : "no disponible";
    const elevTxt = st.extra.loading ? "consultando…" : st.extra.elev != null ? `${fmt(st.extra.elev)} m` : "no disponible";

    let html = `
      <div><span>Coordenadas</span><b>${st.point.lat.toFixed(5)}, ${st.point.lon.toFixed(5)}</b></div>
      <div><span>Origen</span><b>${esc(FUENTES[st.fuente] || st.fuente)}</b></div>
      <div><span>Lugar aproximado</span><b>${lugarTxt}</b></div>
      <div><span>Altitud real del punto</span><b>${elevTxt}</b></div>`;
    if (info) {
      html += `
      <div><span>Celda del modelo 3 km</span><b>fila ${info.row}, col ${info.col} · ${fmt(info.dem3k)} m</b></div>
      <div><span>Altitud que "ve" el GFS 27 km</span><b>${fmt(info.dem27k)} m (${info.dem3k - info.dem27k >= 0 ? "+" : ""}${fmt(info.dem3k - info.dem27k)} m)</b></div>
      <div><span>Cobertura</span><b class="${info.inDomain ? "ok" : "bad"}">${info.inDomain ? "✅ Dentro de la zona 3 km" : "⛔ Fuera de la zona 3 km"}</b></div>`;
    }
    box.innerHTML = html;
  }

  function updateConfirm() {
    const btn = $("onbConfirm");
    btn.disabled = !(st.info && st.info.inDomain) || st.selectedCrops.size === 0;
  }

  async function setPoint(lat, lon, fuente, o) {
    o = o || {};
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) {
      setStatus("Coordenadas inválidas. Revisa latitud (−90 a 90) y longitud (−180 a 180).", "error");
      return;
    }
    st.point = { lat, lon };
    st.fuente = fuente;
    st.info = null;
    st.extra = { elev: null, lugar: null, loading: true };

    if (!st.marker) {
      st.marker = L.marker([lat, lon], { draggable: true, autoPan: true }).addTo(st.map);
      st.marker.on("dragend", () => {
        const p = st.marker.getLatLng();
        setPoint(p.lat, p.lng, "mapa", { fly: false });
      });
    } else {
      st.marker.setLatLng([lat, lon]);
    }
    if (st.accCircle) {
      st.map.removeLayer(st.accCircle);
      st.accCircle = null;
    }
    if (o.accuracy) {
      st.accCircle = L.circle([lat, lon], { radius: o.accuracy, color: "#0d6efd", weight: 1, fillOpacity: 0.08, interactive: false }).addTo(st.map);
    }
    if (o.fly !== false) st.map.setView([lat, lon], Math.max(st.map.getZoom(), 12));

    $("onbLat").value = lat.toFixed(5);
    $("onbLon").value = lon.toFixed(5);
    renderInfo();
    updateConfirm();

    const myReq = ++st.reqId;
    try {
      st.info = await getJSON(`/api/geo/resolver?lat=${lat}&lon=${lon}`);
    } catch (err) {
      setStatus("No se pudo calcular la celda 3 km: " + err.message, "error");
      return;
    }
    if (myReq !== st.reqId) return;

    if (st.cellRect) st.cellRect.setBounds(st.info.cellBounds);
    else st.cellRect = L.rectangle(st.info.cellBounds, { color: "#f59f00", weight: 2, fillOpacity: 0.18, interactive: false }).addTo(st.map);

    if (st.info.inDomain) {
      setStatus("📍 Ubicación dentro de la zona cubierta. Revisa que el marcador esté sobre tu chacra y confirma.", "ok");
    } else {
      const np = st.info.nearestPreset;
      setStatus(
        `Este punto está fuera de la zona que cubre el modelo a 3 km (Cordillera Blanca / sierra de Áncash).` +
          (np ? ` La zona cubierta más cercana es ${np.nombre} (a ${fmt(np.km)} km).` : "") +
          " Marca tu chacra dentro del recuadro verde.",
        "warn"
      );
    }
    renderInfo();
    updateConfirm();

    clearTimeout(st.extraTimer);
    st.extraTimer = setTimeout(async () => {
      const [e, r] = await Promise.allSettled([
        getJSON(`/api/geo/elevacion?lat=${lat}&lon=${lon}`),
        getJSON(`/api/geo/reverso?lat=${lat}&lon=${lon}`)
      ]);
      if (myReq !== st.reqId) return;
      st.extra = {
        elev: e.status === "fulfilled" ? e.value.elevacion : null,
        lugar: r.status === "fulfilled" ? r.value : null,
        loading: false
      };
      renderInfo();
    }, 450);
  }

  function useGps() {
    if (!("geolocation" in navigator)) {
      setStatus("Tu navegador no permite obtener la ubicación. Busca tu pueblo o márcala en el mapa.", "warn");
      return;
    }
    if (!window.isSecureContext) {
      setStatus("El GPS del navegador solo funciona en https:// o en http://localhost. Márcala en el mapa.", "warn");
      return;
    }
    const btn = $("onbGpsBtn");
    btn.disabled = true;
    setStatus("Solicitando tu ubicación… acepta el permiso que muestra el navegador.", "info");
    navigator.geolocation.getCurrentPosition(
      async (pos) => {
        btn.disabled = false;
        const { latitude, longitude, accuracy } = pos.coords;
        await setPoint(latitude, longitude, "gps", { accuracy });
        if (st.info && !st.info.inDomain) {
          setStatus(
            "Tu ubicación actual está fuera de la zona cubierta a 3 km. Si ahora no estás en tu chacra, búscala por nombre o márcala en el mapa.",
            "warn"
          );
        } else if (accuracy > 300) {
          setStatus(`Ubicación aproximada (±${fmt(Math.round(accuracy))} m). Arrastra el marcador hasta tu chacra si hace falta.`, "warn");
        }
      },
      (err) => {
        btn.disabled = false;
        const msgs = {
          1: "Permiso de ubicación denegado. No pasa nada: busca tu pueblo o haz clic en el mapa.",
          2: "No se pudo determinar tu ubicación. Búscala por nombre o márcala en el mapa.",
          3: "El GPS tardó demasiado. Inténtalo otra vez o márcala en el mapa."
        };
        setStatus(msgs[err.code] || "No se pudo obtener la ubicación.", "warn");
      },
      { enableHighAccuracy: true, timeout: 15000, maximumAge: 60000 }
    );
  }

  async function doSearch() {
    const q = $("onbSearch").value.trim();
    const box = $("onbResults");
    if (q.length < 2) {
      box.innerHTML = '<div class="onb-muted">Escribe al menos 2 letras.</div>';
      return;
    }
    box.innerHTML = '<div class="onb-muted">Buscando…</div>';
    try {
      const d = await getJSON(`/api/geo/buscar?q=${encodeURIComponent(q)}`);
      if (!d.resultados.length) {
        box.innerHTML = '<div class="onb-muted">Sin resultados en Perú. Prueba otro nombre o marca en el mapa.</div>';
        return;
      }
      box.innerHTML = d.resultados
        .map(
          (r, i) => `<button type="button" class="onb-result ${r.inDomain ? "" : "out"}" data-i="${i}">
            <strong>${esc(r.nombre)}</strong>
            <span>${esc(r.region)}${r.elevacion != null ? " · " + fmt(r.elevacion) + " m" : ""}${r.inDomain ? "" : " · fuera de cobertura"}</span>
          </button>`
        )
        .join("");
      box.querySelectorAll(".onb-result").forEach((b) =>
        b.addEventListener("click", () => {
          const r = d.resultados[Number(b.dataset.i)];
          box.innerHTML = "";
          setPoint(r.lat, r.lon, "busqueda");
        })
      );
    } catch (err) {
      box.innerHTML = `<div class="onb-muted">Búsqueda no disponible (${esc(err.message)}). Usa el mapa o escribe coordenadas.</div>`;
    }
  }

  function goManual() {
    let lat;
    let lon;
    const nLat = parseNumbers($("onbLat").value);
    const nLon = parseNumbers($("onbLon").value);
    if (nLat.length >= 2 && nLon.length === 0) {
      [lat, lon] = nLat;
    } else {
      lat = nLat[0];
      lon = nLon[0];
    }
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
      setStatus("Escribe latitud y longitud (ej. -9.28 y -77.64), o pega ambas en el primer campo.", "error");
      return;
    }
    if (lat > 0 && lon > 0 && inDomain(-lat, -lon)) {
      lat = -lat;
      lon = -lon;
      setTimeout(() => setStatus("Corregimos el signo: en Perú la latitud (Sur) y la longitud (Oeste) son negativas.", "info"), 900);
    }
    setPoint(lat, lon, "manual");
  }

  function renderPresets() {
    $("onbPresets").innerHTML = st.meta.presets
      .map((p, i) => `<button type="button" class="onb-chip" data-i="${i}">${esc(p.nombre.split(" – ")[0])}<small>${fmt(p.dem)} m</small></button>`)
      .join("");
    $("onbPresets").querySelectorAll(".onb-chip").forEach((b) =>
      b.addEventListener("click", () => {
        const p = st.meta.presets[Number(b.dataset.i)];
        setPoint(p.latGrid, p.lonGrid, "zona");
      })
    );
  }

  function renderCrops() {
    $("onbCrops").innerHTML = st.meta.crops
      .map(
        (c) => `<div class="crop-chip ${st.selectedCrops.has(c.id) ? "selected" : ""}" data-crop-id="${c.id}">
          <div>${c.icono}</div><div>${esc(c.nombre.split(" ")[0])}</div></div>`
      )
      .join("");
    $("onbCrops").querySelectorAll(".crop-chip").forEach((chip) =>
      chip.addEventListener("click", () => {
        const id = chip.dataset.cropId;
        if (st.selectedCrops.has(id)) st.selectedCrops.delete(id);
        else st.selectedCrops.add(id);
        renderCrops();
        updateConfirm();
      })
    );
  }

  async function confirm() {
    if (!st.info || !st.info.inDomain) return;
    const lug = st.extra.lugar;
    const lugarTxt = lug ? [...new Set([lug.lugar, lug.provincia].filter(Boolean))].join(", ") || null : null;
    const payload = {
      lat: Number(st.point.lat.toFixed(5)),
      lon: Number(st.point.lon.toFixed(5)),
      row: st.info.row,
      col: st.info.col,
      ubicacionFuente: st.fuente,
      elevacionReal: st.extra.elev,
      lugar: lugarTxt
    };
    const existingCrops = new Map(
      ((st.opts.farm && st.opts.farm.crops) || []).map((c) => [c.cropId, c])
    );
    payload.nombre = $("onbFarmName").value.trim() || (st.opts.farm && st.opts.farm.nombre) || "Mi Chacra";
    payload.agricultor = $("onbFarmer").value.trim() || (st.opts.farm && st.opts.farm.agricultor) || "Agricultor Local";
    payload.localidad =
      lugarTxt ||
      (st.opts.mode === "editar" && st.opts.farm && st.opts.farm.row === st.info.row && st.opts.farm.col === st.info.col
        ? st.opts.farm.localidad
        : st.info.nearestPreset
        ? `Cerca de ${st.info.nearestPreset.nombre}`
        : `Celda (${st.info.row}, ${st.info.col})`);
    payload.crops = [...st.selectedCrops].map((id) => {
      if (existingCrops.has(id)) return existingCrops.get(id);
      return {
        cropId: id,
        etapa: "Desarrollo / Producción",
        cobertura: "campo_abierto",
        customThresholds: null
      };
    });
    const btn = $("onbConfirm");
    const label = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Guardando…";
    try {
      await st.opts.onConfirm(payload);
      markDone();
      close();
    } catch (err) {
      setStatus("No se pudo guardar: " + err.message, "error");
    } finally {
      btn.textContent = label;
      updateConfirm();
    }
  }

  function markDone() {
    try {
      localStorage.setItem(STORAGE_KEY, new Date().toISOString());
    } catch (_) {
      /* modo privado: no persistir */
    }
  }

  function isFirstRun() {
    try {
      return !localStorage.getItem(STORAGE_KEY);
    } catch (_) {
      return true;
    }
  }

  function close() {
    $("onbModal").classList.add("hidden");
    document.body.classList.remove("onb-open");
  }

  function open(opts) {
    st.opts = opts;
    st.meta = opts.meta;
    const isNew = opts.mode === "nuevo";
    $("onbTitle").textContent = opts.firstRun
      ? "🌾 Bienvenido a ChacraEscudo 3K"
      : isNew
      ? "🌱 Registrar una nueva chacra"
      : "✏️ Editar datos y ubicación de tu chacra";
    $("onbSubtitle").textContent = isNew
      ? "Para avisarte de heladas, calor, viento, rancha o nevada justo en tu chacra, primero necesitamos saber dónde está."
      : "Modifica el nombre, agricultor, cultivos o ubicación en el mapa. También puedes borrar esta chacra si ya no la necesitas.";
    $("onbFarmFields").classList.remove("hidden");
    $("onbSkip").classList.toggle("hidden", !opts.firstRun);
    $("onbClose").classList.toggle("hidden", !!opts.firstRun);

    const delBtn = $("onbDelete");
    if (delBtn) {
      const showDelete = !isNew && typeof opts.onDelete === "function";
      delBtn.classList.toggle("hidden", !showDelete);
      delBtn.disabled = opts.canDelete === false;
      delBtn.title = opts.canDelete === false ? "Debe quedar al menos 1 chacra registrada" : "Borrar esta chacra";
    }

    $("onbConfirm").textContent = isNew ? "✅ Confirmar ubicación y crear mi chacra" : "💾 Guardar cambios";
    $("onbResults").innerHTML = "";
    $("onbSearch").value = "";

    if (isNew) {
      st.selectedCrops = new Set(["papa"]);
      $("onbFarmName").value = "";
      $("onbFarmer").value = "";
    } else if (opts.farm) {
      st.selectedCrops = new Set((opts.farm.crops || []).map((c) => c.cropId));
      if (st.selectedCrops.size === 0) st.selectedCrops.add("papa");
      $("onbFarmName").value = opts.farm.nombre || "";
      $("onbFarmer").value = opts.farm.agricultor || "";
    }
    renderCrops();
    renderPresets();

    $("onbModal").classList.remove("hidden");
    document.body.classList.add("onb-open");
    initMap();
    setTimeout(() => st.map.invalidateSize(), 60);

    st.point = null;
    st.info = null;
    renderInfo();
    updateConfirm();

    const farm = opts.farm;
    if (farm) {
      const lat = farm.lat != null ? farm.lat : st.meta.grid.wrfLats[farm.row];
      const lon = farm.lon != null ? farm.lon : st.meta.grid.wrfLons[farm.col];
      setTimeout(() => setPoint(lat, lon, farm.ubicacionFuente || "celda"), 80);
    } else {
      setStatus("Elige una opción para ubicar tu chacra: GPS, búsqueda, coordenadas, zona rápida o clic en el mapa.", "info");
    }
  }

  function bind() {
    $("onbGpsBtn").addEventListener("click", useGps);
    $("onbSearchBtn").addEventListener("click", doSearch);
    $("onbSearch").addEventListener("keydown", (e) => {
      if (e.key === "Enter") doSearch();
    });
    $("onbManualBtn").addEventListener("click", goManual);
    [$("onbLat"), $("onbLon")].forEach((el) =>
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter") goManual();
      })
    );
    $("onbConfirm").addEventListener("click", confirm);
    $("onbClose").addEventListener("click", close);
    const delBtn = $("onbDelete");
    if (delBtn) {
      delBtn.addEventListener("click", async () => {
        if (!st.opts || typeof st.opts.onDelete !== "function" || !st.opts.farm) return;
        const ok = window.confirm(`¿Seguro que deseas borrar la chacra "${st.opts.farm.nombre}"?`);
        if (!ok) return;
        delBtn.disabled = true;
        try {
          await st.opts.onDelete(st.opts.farm.id);
          close();
        } catch (err) {
          setStatus("No se pudo borrar: " + err.message, "error");
          delBtn.disabled = false;
        }
      });
    }
    $("onbSkip").addEventListener("click", () => {
      markDone();
      close();
      if (st.opts && st.opts.onSkip) st.opts.onSkip();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && st.opts && !st.opts.firstRun && !$("onbModal").classList.contains("hidden")) close();
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bind);
  else bind();

  window.ChacraOnboarding = { open, close, isFirstRun, markDone };
})();