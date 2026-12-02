"use strict";

const { parseUtcCompact } = require("./gfs_client");

const CROP_CATALOG = [
  {
    id: "papa",
    nombre: "Papa Nativa / Blanca",
    icono: "🥔",
    categoria: "Tubérculo",
    defaults: {
      tmin_c: 0.0,
      tmax_c: 26.0,
      rh_max: 85,
      rh_horas: 6,
      viento_max: 9.0
    },
    notaAgronomica: "Muy sensible a helada negra y a rancha (Phytophthora infestans) con humedad >85% en temperaturas templadas.",
    acciones: {
      helada: "Riego por aspersión preventivo antes de medianoche, humo/quema controlada de rastrojo en bordes y aporque alto.",
      calor: "Riego ligero al amanecer para evitar estrés hídrico durante tuberización.",
      viento: "Revisar estabilidad de surcos y mantener humedad superficial para evitar erosión.",
      rancha: "Aplicar fungicida preventivo de contacto/sistémico antes del pico de humedad y evitar riego nocturno.",
      nevada: "Sacudir suavemente cobertura o evaluar aporque protector si es brote tierno."
    }
  },
  {
    id: "maiz_choclo",
    nombre: "Maíz Choclo",
    icono: "🌽",
    categoria: "Cereal",
    defaults: {
      tmin_c: 2.0,
      tmax_c: 30.0,
      rh_max: 88,
      rh_horas: 8,
      viento_max: 7.5
    },
    notaAgronomica: "Tallo alto susceptible a acame/tumbado por ráfagas de viento; sensible a heladas tempranas.",
    acciones: {
      helada: "Riego de gravedad nocturno en surcos para liberar calor latente y proteger mazorca tierna.",
      calor: "Riego suplementario en floración/espigado para evitar esterilidad del polen.",
      viento: "Reforzar aporque en la base del tallo y colocar tutores/cortavientos en bordes expuestos.",
      rancha: "Monitorear manchas foliares en hojas inferiores y mejorar ventilación entre surcos.",
      nevada: "Retirar peso de nieve en bordes y drenar exceso de agua de deshielo."
    }
  },
  {
    id: "arveja",
    nombre: "Arveja",
    icono: "🫛",
    categoria: "Leguminosa",
    defaults: {
      tmin_c: -1.0,
      tmax_c: 25.0,
      rh_max: 85,
      rh_horas: 6,
      viento_max: 8.0
    },
    notaAgronomica: "En floración y llenado de vaina sufre caída de flores por calor seco o ráfagas, y oídio/hongos por humedad.",
    acciones: {
      helada: "Colocar cobertura ligera o humedecer suelo al atardecer en lotes en floración.",
      calor: "Aplicar riego temprano y bioestimulante antiestrés en etapa de floración.",
      viento: "Tensionar espalderas/tutorado y revisar amarras para evitar caída de vainas.",
      rancha: "Aplicar control preventivo contra ascochyta/mildiu y evitar mojar el follaje.",
      nevada: "Sacudir acumulación sobre mallas o tutores para evitar colapso."
    }
  },
  {
    id: "haba",
    nombre: "Haba",
    icono: "🫘",
    categoria: "Leguminosa",
    defaults: {
      tmin_c: -2.0,
      tmax_c: 24.0,
      rh_max: 86,
      rh_horas: 6,
      viento_max: 8.5
    },
    notaAgronomica: "Cultivo rústico altoandino, pero la mancha chocolate (Botrytis) y las heladas en floración reducen el rendimiento.",
    acciones: {
      helada: "Riego ligero previo a la madrugada crítica si las plantas están en plena floración.",
      calor: "Mantener humedad radicular uniforme para evitar aborto floral.",
      viento: "Aporcar la base y reforzar hileras en laderas abiertas.",
      rancha: "Vigilar mancha chocolate por alta humedad prolongada y despejar malezas.",
      nevada: "Drenar surcos tras la nevada y evaluar daño en ápices."
    }
  },
  {
    id: "lechuga",
    nombre: "Lechuga",
    icono: "🥬",
    categoria: "Hortaliza",
    defaults: {
      tmin_c: 0.5,
      tmax_c: 23.0,
      rh_max: 87,
      rh_horas: 6,
      viento_max: 7.0
    },
    notaAgronomica: "Hortaliza de hoja muy sensible a quemadura por helada, espigado prematuro por calor y pudrición por exceso de humedad.",
    acciones: {
      helada: "Cubrir camas con manta térmica o agrotextil antes de las 18:00 h.",
      calor: "Activar malla raschel 50% y dar pulsos cortos de riego refrescante antes del mediodía.",
      viento: "Fijar mantas térmicas y microtúneles con sacos/estacas para evitar desgarro.",
      rancha: "Reducir lámina de riego y prevenir mildiu/esclerotinia ventilando el follaje.",
      nevada: "Instalar arcos de microtúnel con plástico tenso para que la nieve resbale."
    }
  },
  {
    id: "zanahoria",
    nombre: "Zanahoria",
    icono: "🥕",
    categoria: "Hortaliza",
    defaults: {
      tmin_c: -1.5,
      tmax_c: 27.0,
      rh_max: 88,
      rh_horas: 8,
      viento_max: 10.0
    },
    notaAgronomica: "Raíz tolerante al frío moderado, pero plántulas recién emergidas y follaje sufren con heladas severas y alternaria húmeda.",
    acciones: {
      helada: "Aplicar mulch de paja sobre camas con plántulas tiernas y humedecer suelo.",
      calor: "Riego corto en horas frescas para evitar encostramiento del suelo.",
      viento: "Mantener suelo húmedo para evitar voladura de semilla o erosión de camellones.",
      rancha: "Prevenir tizón foliar (Alternaria) tras periodos largos de neblina húmeda.",
      nevada: "Proteger almácigos recién germinados con cobertura temporal."
    }
  },
  {
    id: "fresa",
    nombre: "Fresa",
    icono: "🍓",
    categoria: "Fruta",
    defaults: {
      tmin_c: 1.0,
      tmax_c: 27.0,
      rh_max: 84,
      rh_horas: 5,
      viento_max: 6.5
    },
    notaAgronomica: "Fruta de alto valor muy sensible a heladas en flor, botrytis con alta humedad y daño mecánico en microtúneles.",
    acciones: {
      helada: "Cerrar microtúneles térmicos desde las 16:30 h y activar riego localizado preventivo.",
      calor: "Ventilar microtúneles al mediodía y aplicar riego por goteo para evitar golpe de sol en fruto.",
      viento: "Asegurar plásticos de microtúnel y tensores laterales contra ráfagas.",
      rancha: "Cosechar fruta madura antes de las lluvias/neblina, ventilar túnel y prevenir Botrytis.",
      nevada: "Reforzar arcos del microtúnel y retirar nieve acumulada."
    }
  },
  {
    id: "palto",
    nombre: "Palta",
    icono: "🥑",
    categoria: "Fruta",
    defaults: {
      tmin_c: 2.5,
      tmax_c: 30.0,
      rh_max: 88,
      rh_horas: 8,
      viento_max: 7.0
    },
    notaAgronomica: "Frutal de valles interandinos (< 2,700 m) muy sensible a heladas en brotes/flor y caída de fruto cuajado por vientos.",
    acciones: {
      helada: "Activar microaspersión bajo copa o calentadores/cortinas de humo en zonas bajas del huerto.",
      calor: "Asegurar riego por goteo profundo y aplicar protector solar (caolín) en frutos expuestos.",
      viento: "Revisar tutores en plantones jóvenes y barreras cortaviento vivas.",
      rancha: "Drenar pozas en cuello de raíz y monitorear antracnosis en flor/fruto.",
      nevada: "Zona normalmente fuera de rango de nevada; proteger plantones si ocurre granizo súbito."
    }
  },
  {
    id: "arandano",
    nombre: "Arándano",
    icono: "🫐",
    categoria: "Fruta",
    defaults: {
      tmin_c: 1.0,
      tmax_c: 29.0,
      rh_max: 85,
      rh_horas: 6,
      viento_max: 7.5
    },
    notaAgronomica: "Berrie sensible a heladas en yema floral, deshidratación por viento seco y botrytis con exceso de humedad.",
    acciones: {
      helada: "Activar control de helada por aspersión sobre copa o cobertura de manta térmica en hileras.",
      calor: "Pulsos de riego frecuentes y sombreado temporal si la radiación supera el umbral.",
      viento: "Verificar mallas cortaviento y tensores en camas elevadas.",
      rancha: "Abrir cortinas de túneles para reducir condensación y aplicar biofungicida preventivo.",
      nevada: "Sacudir ramas y mallas antipájaro para evitar quiebre de cargadores."
    }
  }
];

const CROP_MAP = new Map(CROP_CATALOG.map((c) => [c.id, c]));

const COBERTURA_AJUSTES = {
  campo_abierto: { label: "Campo abierto", dTmin: 0.0, dTmax: 0.0, windMult: 1.0 },
  malla_raschel: { label: "Malla Raschel / Cortaviento", dTmin: -0.5, dTmax: 2.0, windMult: 1.35 },
  microtunel: { label: "Microtúnel / Cobertor térmico", dTmin: -2.5, dTmax: -1.5, windMult: 1.5 }
};

function toLimaLabel(utcStr) {
  const dt = parseUtcCompact(utcStr);
  const lima = new Date(dt.getTime() - 5 * 3600 * 1000);
  const dias = ["Dom", "Lun", "Mar", "Mié", "Jue", "Vie", "Sáb"];
  const d = dias[lima.getUTCDay()];
  const dd = String(lima.getUTCDate()).padStart(2, "0");
  const mm = String(lima.getUTCMonth() + 1).padStart(2, "0");
  const hh = String(lima.getUTCHours()).padStart(2, "0");
  return `${d} ${dd}/${mm} ${hh}:00`;
}

function toLimaShortHour(utcStr) {
  const dt = parseUtcCompact(utcStr);
  const lima = new Date(dt.getTime() - 5 * 3600 * 1000);
  const dd = String(lima.getUTCDate()).padStart(2, "0");
  const hh = String(lima.getUTCHours()).padStart(2, "0");
  return `${dd} ${hh}h`;
}

function getEffectiveThresholds(cropConfig) {
  const base = CROP_MAP.get(cropConfig.cropId);
  if (!base) return null;

  const custom = cropConfig.customThresholds || {};
  const coberturaKey = cropConfig.cobertura || "campo_abierto";
  const cob = COBERTURA_AJUSTES[coberturaKey] || COBERTURA_AJUSTES.campo_abierto;

  const rawTmin = custom.tmin_c != null ? Number(custom.tmin_c) : base.defaults.tmin_c;
  const rawTmax = custom.tmax_c != null ? Number(custom.tmax_c) : base.defaults.tmax_c;
  const rhMax = custom.rh_max != null ? Number(custom.rh_max) : base.defaults.rh_max;
  const rhHoras = custom.rh_horas != null ? Number(custom.rh_horas) : base.defaults.rh_horas;
  const rawViento = custom.viento_max != null ? Number(custom.viento_max) : base.defaults.viento_max;

  // Aplicar efecto real de la cobertura elegida (microtúnel / malla raschel)
  const tmin = Number((rawTmin + cob.dTmin).toFixed(1));
  const tmax = Number((rawTmax + cob.dTmax).toFixed(1));
  const vientoMax = Number((rawViento * cob.windMult).toFixed(1));

  const isModified =
    Math.abs(rawTmin - base.defaults.tmin_c) > 1e-4 ||
    Math.abs(rawTmax - base.defaults.tmax_c) > 1e-4 ||
    Math.abs(rhMax - base.defaults.rh_max) > 1e-4 ||
    Math.abs(rhHoras - base.defaults.rh_horas) > 1e-4 ||
    Math.abs(rawViento - base.defaults.viento_max) > 1e-4 ||
    coberturaKey !== "campo_abierto";

  return {
    base,
    tmin_c: tmin,
    tmax_c: tmax,
    rh_max: rhMax,
    rh_horas: rhHoras,
    viento_max: vientoMax,
    etapa: cropConfig.etapa || "Desarrollo / Producción",
    cobertura: coberturaKey,
    isModified
  };
}

function maxLevel(a, b) {
  const rank = { verde: 0, ambar: 1, rojo: 2 };
  return rank[a] >= rank[b] ? a : b;
}

function evaluateCropRisks(cropConfig, series3k, times, elevationM) {
  const eff = getEffectiveThresholds(cropConfig);
  if (!eff) return null;
  const { base, tmin_c, tmax_c, rh_max, rh_horas, viento_max, cobertura, etapa, isModified } = eff;

  let heladaNivel = "verde";
  let heladaHorasRojo = 0;
  let heladaHorasAmbar = 0;
  let heladaPrimeraIdx = -1;
  let minTemp = Infinity;
  let minTempIdx = 0;
  let tipoHelada = "Sin helada";

  let calorNivel = "verde";
  let calorHorasRojo = 0;
  let calorHorasAmbar = 0;
  let calorPrimeraIdx = -1;
  let maxTemp = -Infinity;

  let vientoNivel = "verde";
  let vientoHorasRojo = 0;
  let vientoHorasAmbar = 0;
  let vientoPrimeraIdx = -1;
  let maxWind = 0;

  let ranchaRachaActual = 0;
  let ranchaMaxRacha = 0;
  let ranchaInicioActual = -1;
  let ranchaMejorInicio = -1;
  let ranchaTotalHoras = 0;
  let maxRh = 0;

  let nevadaNivel = "verde";
  let nevadaHorasRojo = 0;
  let nevadaHorasAmbar = 0;
  let nevadaPrimeraIdx = -1;

  for (let h = 0; h < series3k.length; h++) {
    const pt = series3k[h];
    const tC = pt.tC;
    const rh = pt.rh;
    const wind = pt.wind;

    if (tC < minTemp) {
      minTemp = tC;
      minTempIdx = h;
    }
    if (tC > maxTemp) maxTemp = tC;
    if (wind > maxWind) maxWind = wind;
    if (rh > maxRh) maxRh = rh;

    // 1. Heladas
    if (tC <= tmin_c) {
      heladaHorasRojo++;
      if (heladaPrimeraIdx === -1) heladaPrimeraIdx = h;
    } else if (tC <= tmin_c + 2.0) {
      heladaHorasAmbar++;
      if (heladaPrimeraIdx === -1) heladaPrimeraIdx = h;
    }

    // 2. Golpe de calor
    if (tC >= tmax_c && rh < 55) {
      calorHorasRojo++;
      if (calorPrimeraIdx === -1) calorPrimeraIdx = h;
    } else if (tC >= tmax_c - 1.5 || tC >= tmax_c) {
      calorHorasAmbar++;
      if (calorPrimeraIdx === -1) calorPrimeraIdx = h;
    }

    // 3. Vientos fuertes
    if (wind >= viento_max) {
      vientoHorasRojo++;
      if (vientoPrimeraIdx === -1) vientoPrimeraIdx = h;
    } else if (wind >= viento_max * 0.8) {
      vientoHorasAmbar++;
      if (vientoPrimeraIdx === -1) vientoPrimeraIdx = h;
    }

    // 4. Rancha / Hongos
    if (rh >= rh_max && tC >= 9.0 && tC <= 21.5) {
      if (ranchaRachaActual === 0) ranchaInicioActual = h;
      ranchaRachaActual++;
      ranchaTotalHoras++;
      if (ranchaRachaActual > ranchaMaxRacha) {
        ranchaMaxRacha = ranchaRachaActual;
        ranchaMejorInicio = ranchaInicioActual;
      }
    } else {
      ranchaRachaActual = 0;
    }

    // 5. Nevadas / Granizadas en altura
    if (elevationM >= 3600 && tC <= 2.0 && rh >= 88) {
      nevadaHorasRojo++;
      if (nevadaPrimeraIdx === -1) nevadaPrimeraIdx = h;
    } else if (elevationM >= 3400 && tC <= 3.0 && rh >= 84) {
      nevadaHorasAmbar++;
      if (nevadaPrimeraIdx === -1) nevadaPrimeraIdx = h;
    }
  }

  if (heladaHorasRojo > 0) heladaNivel = "rojo";
  else if (heladaHorasAmbar > 0) heladaNivel = "ambar";

  if (heladaNivel !== "verde") {
    const ptCrit = series3k[minTempIdx];
    if (ptCrit.wind >= 4.0) tipoHelada = "Helada Advectiva (viento frío)";
    else if (ptCrit.rh < 65) tipoHelada = "Helada Negra / Seca";
    else tipoHelada = "Helada Blanca / Escarcha";
  }

  if (calorHorasRojo > 0) calorNivel = "rojo";
  else if (calorHorasAmbar > 0) calorNivel = "ambar";

  if (vientoHorasRojo > 0) vientoNivel = "rojo";
  else if (vientoHorasAmbar > 0) vientoNivel = "ambar";

  let ranchaNivel = "verde";
  const ambarStreak = Math.max(3, Math.ceil(rh_horas * 0.6));
  if (ranchaMaxRacha >= rh_horas) ranchaNivel = "rojo";
  else if (ranchaMaxRacha >= ambarStreak) ranchaNivel = "ambar";

  if (nevadaHorasRojo > 0) nevadaNivel = "rojo";
  else if (nevadaHorasAmbar > 0) nevadaNivel = "ambar";

  const riesgos = {
    helada: {
      id: "helada",
      nombre: "Helada",
      icono: "❄️",
      nivel: heladaNivel,
      subtipo: tipoHelada,
      valorExtremo: `${minTemp.toFixed(1)} °C`,
      umbralTxt: `<= ${tmin_c.toFixed(1)} °C`,
      horaInicioIdx: heladaPrimeraIdx,
      horaInicioLima: heladaPrimeraIdx >= 0 ? toLimaLabel(times[heladaPrimeraIdx]) : null,
      horasRiesgo: heladaHorasRojo + heladaHorasAmbar,
      anticipacionHoras: heladaPrimeraIdx >= 0 ? heladaPrimeraIdx : null,
      accion: base.acciones.helada
    },
    calor: {
      id: "calor",
      nombre: "Golpe de Calor",
      icono: "☀️",
      nivel: calorNivel,
      subtipo: calorNivel === "rojo" ? "Estrés térmico seco" : "Alerta térmica",
      valorExtremo: `${maxTemp.toFixed(1)} °C`,
      umbralTxt: `>= ${tmax_c.toFixed(1)} °C`,
      horaInicioIdx: calorPrimeraIdx,
      horaInicioLima: calorPrimeraIdx >= 0 ? toLimaLabel(times[calorPrimeraIdx]) : null,
      horasRiesgo: calorHorasRojo + calorHorasAmbar,
      anticipacionHoras: calorPrimeraIdx >= 0 ? calorPrimeraIdx : null,
      accion: base.acciones.calor
    },
    viento: {
      id: "viento",
      nombre: "Viento Fuerte",
      icono: "💨",
      nivel: vientoNivel,
      subtipo: vientoNivel === "rojo" ? "Ráfagas dañinas" : "Viento moderado-alto",
      valorExtremo: `${maxWind.toFixed(1)} m/s`,
      umbralTxt: `>= ${viento_max.toFixed(1)} m/s`,
      horaInicioIdx: vientoPrimeraIdx,
      horaInicioLima: vientoPrimeraIdx >= 0 ? toLimaLabel(times[vientoPrimeraIdx]) : null,
      horasRiesgo: vientoHorasRojo + vientoHorasAmbar,
      anticipacionHoras: vientoPrimeraIdx >= 0 ? vientoPrimeraIdx : null,
      accion: base.acciones.viento
    },
    rancha: {
      id: "rancha",
      nombre: "Hongos / Rancha",
      icono: "🍄",
      nivel: ranchaNivel,
      subtipo: `Racha húmeda máx: ${ranchaMaxRacha}h`,
      valorExtremo: `${maxRh.toFixed(0)}% RH`,
      umbralTxt: `>= ${rh_max}% (${rh_horas}h)`,
      horaInicioIdx: ranchaMejorInicio,
      horaInicioLima: ranchaMejorInicio >= 0 ? toLimaLabel(times[ranchaMejorInicio]) : null,
      horasRiesgo: ranchaTotalHoras,
      anticipacionHoras: ranchaMejorInicio >= 0 ? ranchaMejorInicio : null,
      accion: base.acciones.rancha
    },
    nevada: {
      id: "nevada",
      nombre: "Nevada / Granizada",
      icono: "🌨️",
      nivel: nevadaNivel,
      subtipo: elevationM >= 3600 ? `Altura crítica (${elevationM} m)` : `Bajo cota 3,600 m (${elevationM} m)`,
      valorExtremo: `${minTemp.toFixed(1)} °C · ${maxRh.toFixed(0)}%`,
      umbralTxt: ">= 3,600 m & <= 2 °C",
      horaInicioIdx: nevadaPrimeraIdx,
      horaInicioLima: nevadaPrimeraIdx >= 0 ? toLimaLabel(times[nevadaPrimeraIdx]) : null,
      horasRiesgo: nevadaHorasRojo + nevadaHorasAmbar,
      anticipacionHoras: nevadaPrimeraIdx >= 0 ? nevadaPrimeraIdx : null,
      accion: base.acciones.nevada
    }
  };

  let nivelGeneral = "verde";
  let riesgoPrincipal = null;
  const riskOrder = ["helada", "nevada", "calor", "viento", "rancha"];
  for (const key of riskOrder) {
    const r = riesgos[key];
    nivelGeneral = maxLevel(nivelGeneral, r.nivel);
    if (!riesgoPrincipal && r.nivel === "rojo") riesgoPrincipal = r;
  }
  if (!riesgoPrincipal) {
    for (const key of riskOrder) {
      if (riesgos[key].nivel === "ambar") {
        riesgoPrincipal = riesgos[key];
        break;
      }
    }
  }

  return {
    cropId: base.id,
    nombre: base.nombre,
    icono: base.icono,
    categoria: base.categoria,
    etapa,
    cobertura,
    coberturaLabel: (COBERTURA_AJUSTES[cobertura] || COBERTURA_AJUSTES.campo_abierto).label,
    isModified,
    thresholds: {
      tmin_c,
      tmax_c,
      rh_max,
      rh_horas,
      viento_max
    },
    defaults: base.defaults,
    nivelGeneral,
    riesgoPrincipal,
    riesgos
  };
}

function buildBulletins(farmName, elevationM, cropsEvaluated, overallLevel) {
  const rojos = cropsEvaluated.filter((c) => c.nivelGeneral === "rojo");
  const ambares = cropsEvaluated.filter((c) => c.nivelGeneral === "ambar");
  const criticos = rojos.length > 0 ? rojos : ambares;

  if (criticos.length === 0) {
    const es = `✅ *ChacraEscudo 3K · ${farmName} (${elevationM} m)*\nEstado: VERDE (Sin amenazas en las próximas 48 h).\nTodos tus cultivos (${cropsEvaluated.map((c) => c.nombre).join(", ")}) operan dentro de sus límites seguros. Mantén tu riego habitual.`;
    const qu = `✅ *ChacraEscudo 3K · ${farmName} (${elevationM} m)*\nAllillanchu! Kay 48 hurakunapiqa manam qasa, sinchi wayra, nitaq rancha kanchu. Muruykikunaqa allinmi kachkan.`;
    return { es, qu };
  }

  const linesEs = criticos.map((c) => {
    const rp = c.riesgoPrincipal;
    return `• *${c.icono} ${c.nombre}*: ${rp.icono} *${rp.nombre}* (${rp.subtipo}, ${rp.valorExtremo}) desde *${rp.horaInicioLima}*.\n  👉 Acción: ${rp.accion}`;
  });

  const es =
    `${overallLevel === "rojo" ? "🔴 ALERTA ROJA" : "🟠 ALERTA PREVENTIVA"} · *ChacraEscudo 3K*\n` +
    `📍 ${farmName} (${elevationM} m)\n` +
    `Cultivos en peligro:\n${linesEs.join("\n")}\n` +
    `⏱️ Prioriza hoy los lotes marcados antes del inicio del evento.`;

  const riskQuechuaMap = {
    helada: "Qasa (helada)",
    calor: "Sinchi rupay (golpe de calor)",
    viento: "Sinchi wayra (viento fuerte)",
    rancha: "Rancha / quyu (hongos por humedad)",
    nevada: "Raju / chikchi (nevada/granizada)"
  };

  const linesQu = criticos.map((c) => {
    const rp = c.riesgoPrincipal;
    const rq = riskQuechuaMap[rp.id] || rp.nombre;
    return `• *${c.nombre}*: ${rq} chayamunqa *${rp.horaInicioLima}* (${rp.valorExtremo}).`;
  });

  const qu =
    `⚠️ *ChacraEscudo 3K · Willakuy (${farmName}, ${elevationM} m)*\n` +
    `Allillanchu! Kay 48 hurakunapi muruykikunata qhaway:\n${linesQu.join("\n")}\n` +
    `👉 Kunan p'unchaw chakraykita waqaychay (qarpay, qatay utaq jampiy).`;

  return { es, qu };
}

function evaluateFarm({ farmName, row, col, crops, Y3k, Y27k, times, staticGrid }) {
  const r = Math.max(0, Math.min(staticGrid.rows - 1, Number(row)));
  const c = Math.max(0, Math.min(staticGrid.cols - 1, Number(col)));
  const elevationM = Math.round(staticGrid.dem[r][c]);
  const elevation27M = Math.round(staticGrid.demSmooth[r][c]);
  const lat = staticGrid.wrfLats[r];
  const lon = staticGrid.wrfLons[c];

  const series3k = [];
  const series27k = [];

  for (let h = 0; h < Y3k.length; h++) {
    const [rh3, t3K, u3, v3] = Y3k[h][r][c];
    const [rh27, t27K, u27, v27] = Y27k[h][r][c];
    series3k.push({
      timeUtc: times[h],
      timeLima: toLimaLabel(times[h]),
      hourShort: toLimaShortHour(times[h]),
      rh: Number(rh3.toFixed(1)),
      tC: Number((t3K - 273.15).toFixed(2)),
      u: Number(u3.toFixed(2)),
      v: Number(v3.toFixed(2)),
      wind: Number(Math.hypot(u3, v3).toFixed(2))
    });
    series27k.push({
      timeUtc: times[h],
      timeLima: toLimaLabel(times[h]),
      hourShort: toLimaShortHour(times[h]),
      rh: Number(rh27.toFixed(1)),
      tC: Number((t27K - 273.15).toFixed(2)),
      u: Number(u27.toFixed(2)),
      v: Number(v27.toFixed(2)),
      wind: Number(Math.hypot(u27, v27).toFixed(2))
    });
  }

  const cropsEvaluated = (crops || [])
    .map((cfg) => evaluateCropRisks(cfg, series3k, times, elevationM))
    .filter(Boolean);

  let overallLevel = "verde";
  let earliestIdx = Infinity;
  let priorityAction = null;
  const sevRank = { verde: 0, ambar: 1, rojo: 2 };

  for (const ce of cropsEvaluated) {
    overallLevel = maxLevel(overallLevel, ce.nivelGeneral);
    if (ce.riesgoPrincipal && ce.riesgoPrincipal.horaInicioIdx >= 0) {
      const cand = ce.riesgoPrincipal;
      const candSev = sevRank[cand.nivel] || 0;
      const curSev = priorityAction ? (sevRank[priorityAction.nivel] || 0) : -1;
      const isBetter =
        candSev > curSev ||
        (candSev === curSev && cand.horaInicioIdx < earliestIdx);
      if (isBetter) {
        earliestIdx = cand.horaInicioIdx;
        priorityAction = {
          cropId: ce.cropId,
          cropNombre: ce.nombre,
          cropIcono: ce.icono,
          ...cand
        };
      }
    }
  }

  const tMin3k = Math.min(...series3k.map((s) => s.tC));
  const tMin27k = Math.min(...series27k.map((s) => s.tC));
  const tMax3k = Math.max(...series3k.map((s) => s.tC));
  const tMax27k = Math.max(...series27k.map((s) => s.tC));
  const rhMax3k = Math.max(...series3k.map((s) => s.rh));
  const wMax3k = Math.max(...series3k.map((s) => s.wind));

  const bulletins = buildBulletins(farmName || "Mi Chacra", elevationM, cropsEvaluated, overallLevel);

  return {
    location: {
      row: r,
      col: c,
      lat,
      lon,
      elevationM,
      elevation27M,
      elevationDiffM: elevationM - elevation27M
    },
    summary: {
      overallLevel,
      cropsTotal: cropsEvaluated.length,
      cropsRed: cropsEvaluated.filter((x) => x.nivelGeneral === "rojo").length,
      cropsAmber: cropsEvaluated.filter((x) => x.nivelGeneral === "ambar").length,
      cropsGreen: cropsEvaluated.filter((x) => x.nivelGeneral === "verde").length,
      anticipationHours: Number.isFinite(earliestIdx) ? earliestIdx : null,
      tMin3k: Number(tMin3k.toFixed(1)),
      tMin27k: Number(tMin27k.toFixed(1)),
      tMax3k: Number(tMax3k.toFixed(1)),
      tMax27k: Number(tMax27k.toFixed(1)),
      rhMax3k: Number(rhMax3k.toFixed(0)),
      wMax3k: Number(wMax3k.toFixed(1)),
      gapTempMinC: Number((tMin3k - tMin27k).toFixed(1)),
      gapTempMaxC: Number((tMax3k - tMax27k).toFixed(1))
    },
    priorityAction,
    cropsEvaluated,
    series3k,
    series27k,
    bulletins
  };
}

function buildMapLayers(Y3k, Y27k, staticGrid) {
  const { rows, cols, dem } = staticGrid;
  const H = Y3k.length;

  const tmin3k = Array.from({ length: rows }, () => new Array(cols));
  const tmax3k = Array.from({ length: rows }, () => new Array(cols));
  const rhmax3k = Array.from({ length: rows }, () => new Array(cols));
  const wmax3k = Array.from({ length: rows }, () => new Array(cols));
  const riskScore3k = Array.from({ length: rows }, () => new Array(cols));

  const tmin27k = Array.from({ length: rows }, () => new Array(cols));
  const tmax27k = Array.from({ length: rows }, () => new Array(cols));
  const rhmax27k = Array.from({ length: rows }, () => new Array(cols));
  const wmax27k = Array.from({ length: rows }, () => new Array(cols));

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      let mn3 = Infinity, mx3 = -Infinity, rhm3 = 0, wm3 = 0;
      let mn27 = Infinity, mx27 = -Infinity, rhm27 = 0, wm27 = 0;
      let hasFrost = false, hasHeat = false, hasWind = false, hasRancha = false, hasSnow = false;

      for (let h = 0; h < H; h++) {
        const [rh3, t3K, u3, v3] = Y3k[h][r][c];
        const t3C = t3K - 273.15;
        const w3 = Math.hypot(u3, v3);
        if (t3C < mn3) mn3 = t3C;
        if (t3C > mx3) mx3 = t3C;
        if (rh3 > rhm3) rhm3 = rh3;
        if (w3 > wm3) wm3 = w3;

        if (t3C <= 0.5) hasFrost = true;
        if (t3C >= 27 && rh3 < 55) hasHeat = true;
        if (w3 >= 7.5) hasWind = true;
        if (rh3 >= 85 && t3C >= 9 && t3C <= 21) hasRancha = true;
        if (dem[r][c] >= 3600 && t3C <= 2 && rh3 >= 88) hasSnow = true;

        const [rh27, t27K, u27, v27] = Y27k[h][r][c];
        const t27C = t27K - 273.15;
        const w27 = Math.hypot(u27, v27);
        if (t27C < mn27) mn27 = t27C;
        if (t27C > mx27) mx27 = t27C;
        if (rh27 > rhm27) rhm27 = rh27;
        if (w27 > wm27) wm27 = w27;
      }

      tmin3k[r][c] = Number(mn3.toFixed(1));
      tmax3k[r][c] = Number(mx3.toFixed(1));
      rhmax3k[r][c] = Number(rhm3.toFixed(0));
      wmax3k[r][c] = Number(wm3.toFixed(1));
      riskScore3k[r][c] = (hasFrost ? 1 : 0) + (hasHeat ? 1 : 0) + (hasWind ? 1 : 0) + (hasRancha ? 1 : 0) + (hasSnow ? 1 : 0);

      tmin27k[r][c] = Number(mn27.toFixed(1));
      tmax27k[r][c] = Number(mx27.toFixed(1));
      rhmax27k[r][c] = Number(rhm27.toFixed(0));
      wmax27k[r][c] = Number(wm27.toFixed(1));
    }
  }

  return {
    dem: Array.from(staticGrid.dem, (row) => Array.from(row, (v) => Math.round(v))),
    demSmooth: Array.from(staticGrid.demSmooth, (row) => Array.from(row, (v) => Math.round(v))),
    layers3k: { tmin: tmin3k, tmax: tmax3k, rhmax: rhmax3k, wmax: wmax3k, riskScore: riskScore3k },
    layers27k: { tmin: tmin27k, tmax: tmax27k, rhmax: rhmax27k, wmax: wmax27k }
  };
}

module.exports = {
  CROP_CATALOG,
  CROP_MAP,
  COBERTURA_AJUSTES,
  evaluateFarm,
  buildMapLayers
};