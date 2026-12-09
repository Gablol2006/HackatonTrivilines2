"use strict";

(function () {
  const LANG_KEY = "ce-lang";
  const SUPPORTED = ["es", "qu", "ay"];

  const DICT = {
    es: {
      nav_panel: "Inicio",
      nav_semaforo: "Semáforo",
      nav_pronostico: "Pronóstico",
      nav_chacra: "Mi chacra",
      nav_chacra_short: "Chacra",
      badge_loading: "CARGANDO",
      badge_ok: "TODO BIEN",
      badge_amber: "CUIDADO",
      badge_red: "PELIGRO",
      badge_no_alerts: "SIN ALERTAS",
      btn_speak: "Escuchar resumen",
      btn_stop_speak: "Detener voz",
      hero_loading: "Revisando el clima de tu chacra…",
      hero_safe_title: "Tus {n} cultivos están seguros en las próximas {h} horas.",
      hero_safe_sub: "No se esperan heladas, calor extremo, vientos fuertes ni exceso de humedad.",
      hero_alert_title: "{risk} desde {when} · Afecta: {crops}",
      sync_live: "Actualizado hoy a las {time}",
      sync_offline: "Sin señal · Mostrando datos guardados ({time})",
      card_forecast: "Pronóstico",
      peru_time: "Hora de Perú",
      min_lbl: "T. mínima",
      max_lbl: "T. máxima",
      anticipation: "Anticipación",
      info_anticipation: "Muestra cuánto tiempo falta desde ahora hasta que empiece el próximo cambio fuerte del clima en tu chacra. El círculo muestra el tiempo de margen disponible y debajo ves qué pasará y qué cultivos podrían verse afectados.",
      wind: "Viento",
      info_wind: "Cada barra muestra qué tan fuerte soplará el viento durante las próximas 24 horas, de izquierda a derecha. Cuando una barra se pinta de amarillo o rojo, indica que a esa hora el viento puede ser demasiado fuerte para algunos de tus cultivos.",
      now: "Ahora",
      wind_tap_default: "Toca una barra para ver la hora",
      wind_tap_peak: "Mayor viento: {when} · Toca una barra para ver cada hora",
      wind_safe_all: "{peak}Seguro para todos tus cultivos ({n})",
      wind_affects: "{peak}Afecta: {crops}",
      wind_peak_prefix: "Pico {when} · ",
      crops_alert: "Cultivos en alerta",
      no_crops_alert: "Ningún cultivo fuera de sus límites en las próximas {h} h.",
      crops_summary: "{red} en peligro · {amber} en cuidado · {green} bien",
      crops_ratio: "{n} de {total}",
      btn_locate: "Buscar o mover mi chacra",
      layer_tmin: "Frío",
      layer_tmax: "Calor",
      layer_rhmax: "Humedad",
      layer_wmax: "Viento",
      layer_dem: "Altura",
      layer_title_tmin: "Temp. mínima",
      layer_title_tmax: "Temp. máxima",
      layer_title_rhmax: "Humedad máx.",
      layer_title_wmax: "Viento máx.",
      layer_title_dem: "Altura",
      legend_scale: "Escala",
      map_readout_hint: "Toca el mapa para leer un punto.",
      map_outside: "Fuera de la zona del modelo.",
      map_readout_fmt: "Altura {dem} m · {val} {unit}",
      today_status: "Estado de hoy",
      next_hours: "Próximas {h} h",
      start_lbl: "Inicio",
      end_lbl: "Fin",
      hours_at_risk: "{h} h en riesgo",
      no_crop_over_limit: "Ningún cultivo supera sus límites",
      in_hours: "En {h} h",
      of_hours: "de {h} h",
      no_alerts_short: "sin alertas",
      all_calm: "Todo tranquilo",
      no_alerts_crops: "Sin alertas para tus {n} cultivos",
      no_risk: "Sin riesgo",
      semaforo_title: "Semáforo de alertas",
      col_crop: "Cultivo",
      cell_tap_hint: "Toca una celda para ver el detalle.",
      key_red: "Peligro !!",
      key_amber: "Cuidado !",
      key_ok: "Bien",
      major_risk: "Mayor riesgo: {crop}.",
      from_when: "desde {when}",
      lasts_hours: "dura {h} h",
      chart_title: "Evolución horaria",
      chart_res: "Resolución 3 km",
      var_temp: "Temperatura",
      var_hum: "Humedad",
      var_wind: "Viento",
      key_3k: "Tu chacra (3 km)",
      key_limits: "Límites del cultivo",
      key_night: "Noche",
      farm_step1: "1. ¿Dónde está tu chacra?",
      btn_change_place: "Cambiar lugar",
      btn_new_farm: "+ Nueva",
      lbl_farm: "Chacra",
      lbl_farmer: "Agricultor",
      farm_step2: "2. ¿Qué tienes sembrado?",
      tap_to_choose: "Toca para elegir",
      adv_summary: "Ajustes avanzados (opcional)",
      adv_note: "La app ya trae límites listos para cada cultivo. Abre esta sección solo si deseas cambiarlos manualmente.",
      btn_save_changes: "Guardar cambios",
      thresh_changed: "Cambiado",
      thresh_default: "Por defecto",
      thresh_restore: "Restaurar",
      lbl_frost_under: "Helada bajo (°C)",
      lbl_heat_over: "Calor sobre (°C)",
      lbl_hum_high: "Humedad alta (%)",
      lbl_hum_hours: "Horas húmedas",
      lbl_wind_max: "Viento máx. (m/s)",
      lbl_cover: "Cobertura",
      lbl_stage: "Etapa",
      cover_note: "Con cobertura, los límites efectivos se ajustan automáticamente.",
      height_prefix: "Altura: {m} m",
      zone_registered: "Zona registrada",
      no_crop_affected: "Ningún cultivo afectado",
      all_crops: "Todos tus cultivos ({n})",
      and_more_crops: "{first} y {n} más",
      wind_soft: "Suave",
      wind_mod: "Moderado",
      wind_strong: "Fuerte",
      hum_val: "Humedad {v}%",
      hum_hours_sub: "Mucha humedad por {h}",
      hum_long_note: "Varias horas seguidas de aire muy húmedo y clima templado.",
      ev_rancha: "Aire muy húmedo ({val}) durante {hrs} h seguidas",
      ev_helada: "Temperatura muy baja ({val}) durante {hrs} h",
      ev_calor: "Calor intenso ({val}) durante {hrs} h",
      ev_viento: "Viento {val} durante {hrs} h",
      ev_nevada: "Frío con lluvia o nieve en altura ({val})",
      frost_line: "helada {v}°",
      heat_line: "Calor {v}°",
      hum_line: "Humedad alta {v}%",
      wind_line: "Viento {v} km/h",
      lvl_rojo: "Peligro",
      lvl_ambar: "Cuidado",
      lvl_verde: "Bien",
      speech_safe: "Resumen para {farm}. Todo está bien. Ninguno de tus {n} cultivos tiene riesgo en las próximas {h} horas.",
      speech_alert: "{lvl} para {farm}. Se espera {risk} desde el {when}, afectando a {crops}. {detail}.",
      speech_lvl_red: "Alerta de peligro",
      speech_lvl_amber: "Aviso de cuidado",
      toast_min_crop: "Debe quedar al menos 1 cultivo seleccionado.",
      toast_saved: "Chacra y límites guardados.",
      toast_updated: "Pronóstico actualizado.",
      toast_offline: "Sin señal: usando datos guardados.",
      toast_no_voice: "Tu navegador no permite lectura en voz alta.",
      btn_alerts_off: "Activar alertas",
      btn_alerts_on: "Alertas activas",
      btn_calendar: "Aviso sin señal",
      btn_install: "Instalar app",
      toast_alerts_on: "Alertas activadas en este dispositivo.",
      toast_alerts_off: "Alertas desactivadas.",
      toast_alerts_denied: "Permiso de notificaciones bloqueado en el navegador.",
      toast_alerts_unsupported: "Este navegador no permite notificaciones.",
      toast_ics_saved: "Recordatorio guardado para tu calendario.",
      toast_installed: "Amachay instalada como app.",
      notif_ready_title: "Alertas activadas · {farm}",
      notif_ready_body: "Te avisaremos si aparece riesgo de helada, calor, viento o humedad.",
      no_data: "SIN DATOS",
      no_data_sub: "No se pudo cargar el pronóstico. Revisa la conexión y actualiza.",
      no_conn_title: "Sin conexión en este momento",
      no_conn_sub: "Cuando tengas señal, toca Actualizar para cargar el clima.",
      risks: {
        helada: "Helada",
        calor: "Calor",
        viento: "Viento",
        rancha: "Exceso de humedad",
        nevada: "Nevada"
      },
      risksShort: {
        helada: "Helada",
        calor: "Calor",
        viento: "Viento",
        rancha: "Humedad",
        nevada: "Nevada"
      },
      crops: {
        papa: "Papa Nativa / Blanca",
        maiz_choclo: "Maíz Choclo",
        arveja: "Arveja",
        haba: "Haba",
        lechuga: "Lechuga",
        zanahoria: "Zanahoria",
        fresa: "Fresa",
        palto: "Palta",
        arandano: "Arándano"
      }
    },

    qu: {
      nav_panel: "Qallariy",
      nav_semaforo: "Willakuy",
      nav_pronostico: "Pacha willakuy",
      nav_chacra: "Chakray",
      nav_chacra_short: "Chakra",
      badge_loading: "MASKHASHANMI",
      badge_ok: "ALLILLANMI",
      badge_amber: "QHAWAY",
      badge_red: "LLAKI",
      badge_no_alerts: "MANAM LLAKI KANCHU",
      btn_speak: "Uyariy willakuyta",
      btn_stop_speak: "Sayachiy",
      hero_loading: "Chakraykipi pacha qhawashaniku…",
      hero_safe_title: "{n} muruykikunaqa allillanmi kachkan kay {h} hurakunapi.",
      hero_safe_sub: "Manam qasa, sinchi rupay, sinchi wayra, nitaq sinchi uqu kanchu.",
      hero_alert_title: "{risk} qallarinqa {when} · Murukuna: {crops}",
      sync_live: "Kunan p'unchaw musuqchasqa {time}",
      sync_offline: "Mana señal kanchu · Waqaychasqa willakuy ({time})",
      card_forecast: "Pacha willakuy",
      peru_time: "Perú hura",
      min_lbl: "Aswan chiri",
      max_lbl: "Aswan q'uñi",
      anticipation: "Ñawpaq willakuy",
      info_anticipation: "Qhawachin hayk'a hura faltan kunanmanta chakraykipi sinchi pacha tikray qallarinankama. Ruyruqa rikuchin hayk'a tiempoyki kan, urapitaq imakunam kanqa.",
      wind: "Wayra",
      info_wind: "Sapa sayay rikuchin hayk'a kallpawan wayra phukunqa kay 24 hurakunapi. Q'illu utaq puka kaptinqa, chay hurapi sinchi wayra muruykikunapaq kanman.",
      now: "Kunan",
      wind_tap_default: "Huk sayayta llapch'iy hurata qhawanapaq",
      wind_tap_peak: "Aswan sinchi wayra: {when} · Sayayta llapch'iy",
      wind_safe_all: "{peak}Llapa muruykikunapaq allinmi ({n})",
      wind_affects: "{peak}Chayachin: {crops}",
      wind_peak_prefix: "Aswan sinchi {when} · ",
      crops_alert: "Qhawana murukuna",
      no_crops_alert: "Manam ima murupas llakipichu kay {h} hurakunapi.",
      crops_summary: "{red} llakipi · {amber} qhawanapi · {green} allin",
      crops_ratio: "{n} / {total}",
      btn_locate: "Chakrayta maskhay utaq kuyuchiy",
      layer_tmin: "Chiri",
      layer_tmax: "Rupay",
      layer_rhmax: "Uqu",
      layer_wmax: "Wayra",
      layer_dem: "Hanaq",
      layer_title_tmin: "Aswan chiri",
      layer_title_tmax: "Aswan rupay",
      layer_title_rhmax: "Sinchi uqu",
      layer_title_wmax: "Sinchi wayra",
      layer_title_dem: "Hanaq kaynin",
      legend_scale: "Tupuy",
      map_readout_hint: "Mapata llapch'iy qhawanapaq.",
      map_outside: "Chay llaqtaqa hawa ladupim kachkan.",
      map_readout_fmt: "Hanaq {dem} m · {val} {unit}",
      today_status: "Kunan p'unchaw",
      next_hours: "Hamuq {h} h",
      start_lbl: "Qallariy",
      end_lbl: "Tukuy",
      hours_at_risk: "{h} h llakipi",
      no_crop_over_limit: "Llapa muruykikunaqa allinmi kachkan",
      in_hours: "{h} h-pi",
      of_hours: "{h} h-manta",
      no_alerts_short: "mana llaki",
      all_calm: "Thakmi kachkan",
      no_alerts_crops: "Mana llakichu {n} muruykikunapaq",
      no_risk: "Allinmi",
      semaforo_title: "Llaki qhawana",
      col_crop: "Muruyki",
      cell_tap_hint: "Huk k'uchuta llapch'iy astawan qhawanapaq.",
      key_red: "Llaki !!",
      key_amber: "Qhaway !",
      key_ok: "Allin",
      major_risk: "Aswan hatun llaki: {crop}.",
      from_when: "{when} pacha",
      lasts_hours: "{h} h unayanqa",
      chart_title: "Hura-huramanta",
      chart_res: "3 km tupuy",
      var_temp: "Q'uñi / chiri",
      var_hum: "Uqu kaynin",
      var_wind: "Wayra",
      key_3k: "Chakrayki (3 km)",
      key_limits: "Murupa saywan",
      key_night: "Tuta",
      farm_step1: "1. ¿Maypitaq chakrayki kachkan?",
      btn_change_place: "Tiyayta tikray",
      btn_new_farm: "+ Musuq",
      lbl_farm: "Chakra",
      lbl_farmer: "Chakraruna",
      farm_step2: "2. ¿Imakunatam tarpurqanki?",
      tap_to_choose: "Llapch'iy akllanapaq",
      adv_summary: "Astawan tupuykuna (munaptiyki)",
      adv_note: "Kay appqa sapa murupaq tupuykunata apamunña. Munaspallayki kayta kichay.",
      btn_save_changes: "Waqaychay",
      thresh_changed: "Tikrasqa",
      thresh_default: "Ñawpaq kaq",
      thresh_restore: "Kutichiy",
      lbl_frost_under: "Qasa urapi (°C)",
      lbl_heat_over: "Rupay hawapi (°C)",
      lbl_hum_high: "Sinchi uqu (%)",
      lbl_hum_hours: "Uqu hurakuna",
      lbl_wind_max: "Sinchi wayra (m/s)",
      lbl_cover: "Qatay",
      lbl_stage: "Wiñaynin",
      cover_note: "Qataywanqa tupuykunaqa kikillanmanta allichakun.",
      height_prefix: "Hanaq: {m} m",
      zone_registered: "Waqaychasqa chakra",
      no_crop_affected: "Manam ima murupas chayanchu",
      all_crops: "Llapa muruykikuna ({n})",
      and_more_crops: "{first}, {n} astawan",
      wind_soft: "Llamp'u",
      wind_mod: "Chawpi",
      wind_strong: "Sinchi",
      hum_val: "Uqu {v}%",
      hum_hours_sub: "Sinchi uqu {h}",
      hum_long_note: "Achka hura qatiqninpi sinchi uqu wayrawan.",
      ev_rancha: "Sinchi uqu wayra ({val}) {hrs} h qatiqninpi",
      ev_helada: "Sinchi chiri ({val}) {hrs} h",
      ev_calor: "Sinchi rupay ({val}) {hrs} h",
      ev_viento: "Wayra {val} {hrs} h",
      ev_nevada: "Chiri parawan utaq riti hanaqpi ({val})",
      frost_line: "qasa {v}°",
      heat_line: "Rupay {v}°",
      hum_line: "Sinchi uqu {v}%",
      wind_line: "Wayra {v} km/h",
      lvl_rojo: "Llaki",
      lvl_ambar: "Qhaway",
      lvl_verde: "Allin",
      speech_safe: "{farm} willakuy. Allillanmi kachkan. Kay {h} hurakunapiqa manam ima llakipas kanchu {n} muruykikunapaq.",
      speech_alert: "{lvl} {farm} chakrapaq. {risk} chayamunqa {when} pacha, chayachinqa {crops}. {detail}.",
      speech_lvl_red: "Hatun llaki willakuy",
      speech_lvl_amber: "Qhaway willakuy",
      toast_min_crop: "Huk murullapas akllasqa kananmi.",
      toast_saved: "Chakrayki waqaychasqaña.",
      toast_updated: "Pacha willakuy musuqchasqa.",
      toast_offline: "Mana señal kanchu: waqaychasqa willakuywan.",
      toast_no_voice: "Kay celularqa manam rimayta atinchu.",
      btn_alerts_off: "Willakuyta kichay",
      btn_alerts_on: "Willakuy kichasqa",
      btn_calendar: "Mana señalpaq waqaychay",
      btn_install: "App churay",
      toast_alerts_on: "Willakuykuna kichasqaña.",
      toast_alerts_off: "Willakuykuna wisq'asqa.",
      toast_alerts_denied: "Navegadorqa willakuyta hark'anmi.",
      toast_alerts_unsupported: "Kay celularqa manam willakuyta atinchu.",
      toast_ics_saved: "Yuyariy p'unchaw waqaychasqaña.",
      toast_installed: "Amachay churasqaña.",
      notif_ready_title: "Willakuy kichasqa · {farm}",
      notif_ready_body: "Qasa, rupay, wayra utaq uqu kaptinqa willasqaykiku.",
      no_data: "MANA WILLAKUY",
      no_data_sub: "Manam willakuyta tariyta atikunchu. Señalta qhaway.",
      no_conn_title: "Mana señal kanchu kunan",
      no_conn_sub: "Señal kaptinqa musuqchayta llapch'iy.",
      risks: {
        helada: "Qasa",
        calor: "Sinchi rupay",
        viento: "Sinchi wayra",
        rancha: "Sinchi uqu",
        nevada: "Riti / chikchi"
      },
      risksShort: {
        helada: "Qasa",
        calor: "Rupay",
        viento: "Wayra",
        rancha: "Uqu",
        nevada: "Riti"
      },
      crops: {
        papa: "Papa",
        maiz_choclo: "Chuqllu sara",
        arveja: "Alwirjas",
        haba: "Hawas",
        lechuga: "Lichuwa",
        zanahoria: "Sanawriya",
        fresa: "Phrisa",
        palto: "Palta",
        arandano: "Arándano"
      }
    },

    ay: {
      nav_panel: "Qallta",
      nav_semaforo: "Chikhi uñjaña",
      nav_pronostico: "Pacha yatiya",
      nav_chacra: "Yapuja",
      nav_chacra_short: "Yapu",
      badge_loading: "THAQHASKIWA",
      badge_ok: "WALIKIWA",
      badge_amber: "UÑJASIÑA",
      badge_red: "CHIKHI",
      badge_no_alerts: "JANIW CHIKHIKITI",
      btn_speak: "Yatiya ist'aña",
      btn_stop_speak: "Sayt'ayaña",
      hero_loading: "Yapun pacha uñjaskiwa…",
      hero_safe_title: "{n} yapunakamax walikiskiwa akat {h} uranakana.",
      hero_safe_sub: "Janiw juyphi, jach'a junt'u, jach'a thaya, ni jach'a ch'aran utjkiti.",
      hero_alert_title: "{risk} qalltäni {when} · Yapu: {crops}",
      sync_live: "Jichhür machaqacht'ata {time}",
      sync_offline: "Janiw señal utjkiti · Imaña yatiya ({time})",
      card_forecast: "Pacha yatiya",
      peru_time: "Perú ura",
      min_lbl: "Juk'amp thaya",
      max_lbl: "Juk'amp junt'u",
      anticipation: "Nayraqat yatiya",
      info_anticipation: "Qhawqha uras faltaski yapuman jach'a pacha mayjt'awi qalltañapataki uñacht'ayi. Muyuñax qhawqha pachas utji uk uñacht'ayi.",
      wind: "Thaya",
      info_wind: "Sapa sayt'ax 24 uranakana qhawqha ch'amampis thaya phust'ani uk uñacht'ayi. Q'illu jan ukax wila uñjasisax, uka urax jach'a thaya yapunakamatak utjaspa.",
      now: "Jichha",
      wind_tap_default: "May sayt'a limt'am ura uñjañataki",
      wind_tap_peak: "Jach'a thaya: {when} · Sayt'a limt'am",
      wind_safe_all: "{peak}Taqi yapunakamatak walikiwa ({n})",
      wind_affects: "{peak}Jark'asiña: {crops}",
      wind_peak_prefix: "Jach'a {when} · ",
      crops_alert: "Uñjaña yapunaka",
      no_crops_alert: "Janiw kuna yapus chikhipankiti akat {h} uranakana.",
      crops_summary: "{red} chikhina · {amber} uñjañana · {green} waliki",
      crops_ratio: "{n} / {total}",
      btn_locate: "Yapuja thaqhaña jan ukax mayjt'ayaña",
      layer_tmin: "Thaya",
      layer_tmax: "Junt'u",
      layer_rhmax: "Ch'aran",
      layer_wmax: "Thaya",
      layer_dem: "Altu",
      layer_title_tmin: "Juk'amp thaya",
      layer_title_tmax: "Juk'amp junt'u",
      layer_title_rhmax: "Jach'a ch'aran",
      layer_title_wmax: "Jach'a thaya",
      layer_title_dem: "Altu",
      legend_scale: "Tupu",
      map_readout_hint: "Mapa limt'am uñjañataki.",
      map_outside: "Uka chiqax anqäxankiwa.",
      map_readout_fmt: "Altu {dem} m · {val} {unit}",
      today_status: "Jichhür pacha",
      next_hours: "Jutir {h} h",
      start_lbl: "Qallta",
      end_lbl: "Tukuya",
      hours_at_risk: "{h} h chikhina",
      no_crop_over_limit: "Taqi yapunakamax walikiskiwa",
      in_hours: "{h} h-na",
      of_hours: "{h} h-ta",
      no_alerts_short: "janiw chikhiti",
      all_calm: "Taqi kunas waliki",
      no_alerts_crops: "Janiw chikhikiti {n} yapunakamataki",
      no_risk: "Waliki",
      semaforo_title: "Chikhi uñjaña",
      col_crop: "Yapu",
      cell_tap_hint: "May chiqa limt'am sum uñjañataki.",
      key_red: "Chikhi !!",
      key_amber: "Uñjasiña !",
      key_ok: "Waliki",
      major_risk: "Jach'a chikhi: {crop}.",
      from_when: "{when} pacha",
      lasts_hours: "{h} h utjani",
      chart_title: "Ura-urata",
      chart_res: "3 km tupu",
      var_temp: "Junt'u / thaya",
      var_hum: "Ch'aran",
      var_wind: "Thaya",
      key_3k: "Yapuma (3 km)",
      key_limits: "Yapuna tupu",
      key_night: "Aruma",
      farm_step1: "1. ¿Kawkinkisa yapumaxa?",
      btn_change_place: "Chiqa mayjt'ayaña",
      btn_new_farm: "+ Machaqa",
      lbl_farm: "Yapu",
      lbl_farmer: "Yapuchiri",
      farm_step2: "2. ¿Kunanakas yapuchta?",
      tap_to_choose: "Limt'am ajlliñataki",
      adv_summary: "Yaqha tupunakanaka (munasaxa)",
      adv_note: "Aka appax sapa yaputak tupunakanak apanxiwa. Munasakiw aka jist'aram.",
      btn_save_changes: "Imaña",
      thresh_changed: "Mayjt'ayata",
      thresh_default: "Nayrïri",
      thresh_restore: "Kutt'ayaña",
      lbl_frost_under: "Juyphi manqhanki (°C)",
      lbl_heat_over: "Junt'u patanki (°C)",
      lbl_hum_high: "Jach'a ch'aran (%)",
      lbl_hum_hours: "Ch'aran uranaka",
      lbl_wind_max: "Jach'a thaya (m/s)",
      lbl_cover: "Jark'a",
      lbl_stage: "Jilawi",
      cover_note: "Jark'ampix tupunakanakax pachpa askichasi.",
      height_prefix: "Altu: {m} m",
      zone_registered: "Imaña yapu",
      no_crop_affected: "Janiw kuna yapus wakt'kiti",
      all_crops: "Taqi yapunakama ({n})",
      and_more_crops: "{first}, {n} juk'ampi",
      wind_soft: "Jisk'a",
      wind_mod: "Taypi",
      wind_strong: "Jach'a",
      hum_val: "Ch'aran {v}%",
      hum_hours_sub: "Jach'a ch'aran {h}",
      hum_long_note: "Walja uranak arkaskir ch'aran thayampi.",
      ev_rancha: "Jach'a ch'aran thaya ({val}) {hrs} h arkaskiri",
      ev_helada: "Jach'a juyphi ({val}) {hrs} h",
      ev_calor: "Jach'a junt'u ({val}) {hrs} h",
      ev_viento: "Thaya {val} {hrs} h",
      ev_nevada: "Thaya jallumpi jan ukax khunu altuna ({val})",
      frost_line: "juyphi {v}°",
      heat_line: "Junt'u {v}°",
      hum_line: "Ch'aran {v}%",
      wind_line: "Thaya {v} km/h",
      lvl_rojo: "Chikhi",
      lvl_ambar: "Uñjasiña",
      lvl_verde: "Waliki",
      speech_safe: "{farm} yatiya. Taqi kunas walikiskiwa. Akat {h} uranakanx janiw kuna chikhis {n} yapunakamatak utjkiti.",
      speech_alert: "{lvl} {farm} yaputaki. {risk} jutani {when} pacha, wakt'ani {crops}. {detail}.",
      speech_lvl_red: "Jach'a chikhi yatiya",
      speech_lvl_amber: "Uñjasiñ yatiya",
      toast_min_crop: "May yapukis ajllitäñapawa.",
      toast_saved: "Yapumax imataxiwa.",
      toast_updated: "Pacha yatiya machaqacht'ata.",
      toast_offline: "Janiw señal utjkiti: imaña yatiyampi.",
      toast_no_voice: "Aka celularax janiw arsuñ atkiti.",
      btn_alerts_off: "Yatiyaña jist'araña",
      btn_alerts_on: "Yatiyaña jist'arata",
      btn_calendar: "Jani señalatak imaña",
      btn_install: "App uchaña",
      toast_alerts_on: "Yatiyanakax jist'arataxiwa.",
      toast_alerts_off: "Yatiyanakax jist'antatawa.",
      toast_alerts_denied: "Navegadorax yatiyanak jark'iwa.",
      toast_alerts_unsupported: "Aka celularax janiw yatiyañ atkiti.",
      toast_ics_saved: "Amtäwix urutaki imataxiwa.",
      toast_installed: "Amachay uñt'ayataxiwa.",
      notif_ready_title: "Yatiyaña jist'arata · {farm}",
      notif_ready_body: "Juyphi, junt'u, thaya jan ukax ch'aran utjipanx yatiyämawa.",
      no_data: "JANIW YATIY UTJKITI",
      no_data_sub: "Janiw pacha yatiya apsuñ atiskiti. Señal uñjam.",
      no_conn_title: "Jichhax janiw señal utjkiti",
      no_conn_sub: "Señal utjipanx machaqacht'am.",
      risks: {
        helada: "Juyphi",
        calor: "Jach'a junt'u",
        viento: "Jach'a thaya",
        rancha: "Jach'a ch'aran",
        nevada: "Khunu"
      },
      risksShort: {
        helada: "Juyphi",
        calor: "Junt'u",
        viento: "Thaya",
        rancha: "Ch'aran",
        nevada: "Khunu"
      },
      crops: {
        papa: "Ch'uqi",
        maiz_choclo: "Tunqu",
        arveja: "Alwirja",
        haba: "Jawas",
        lechuga: "Lichuwa",
        zanahoria: "Sanawriya",
        fresa: "Phrisa",
        palto: "Palta",
        arandano: "Arándano"
      }
    }
  };

  let currentLang = "es";
  try {
    const saved = localStorage.getItem(LANG_KEY);
    if (SUPPORTED.includes(saved)) currentLang = saved;
  } catch (e) {}

  function getLang() {
    return currentLang;
  }

  function setLang(lang) {
    currentLang = SUPPORTED.includes(lang) ? lang : "es";
    try {
      localStorage.setItem(LANG_KEY, currentLang);
    } catch (e) {}
    document.documentElement.setAttribute("lang", currentLang);
    return currentLang;
  }

  function t(key, vars) {
    const table = DICT[currentLang] || DICT.es;
    let val = table[key] != null ? table[key] : DICT.es[key];
    if (typeof val !== "string") return val != null ? String(val) : key;
    if (vars) {
      Object.keys(vars).forEach((k) => {
        val = val.replace(new RegExp("\\{" + k + "\\}", "g"), String(vars[k]));
      });
    }
    return val;
  }

  function riskName(id, short) {
    const table = DICT[currentLang] || DICT.es;
    const bag = short ? table.risksShort : table.risks;
    const fb = short ? DICT.es.risksShort : DICT.es.risks;
    return (bag && bag[id]) || (fb && fb[id]) || id;
  }

  function cropName(id, fallback) {
    const table = DICT[currentLang] || DICT.es;
    return (table.crops && table.crops[id]) || (DICT.es.crops && DICT.es.crops[id]) || fallback || id;
  }

  function windIntensity(ms) {
    const kmh = Math.round(Number(ms || 0) * 3.6);
    if (kmh < 15) return t("wind_soft");
    if (kmh < 25) return t("wind_mod");
    return t("wind_strong");
  }

  const QU_UNITS = ["", "huk", "iskay", "kimsa", "tawa", "pichqa", "suqta", "qanchis", "pusaq", "isqun"];
  const AY_UNITS = ["", "maya", "paya", "kimsa", "pusi", "phisqa", "suxta", "paqallqu", "kimsaqallqu", "llätunka"];
  const AY_UNITS_NI = ["", "mayani", "payani", "kimsani", "pusini", "phisqani", "suxtani", "paqallquni", "kimsaqallquni", "llätunkani"];

  function quUnitYuq(u) {
    const w = QU_UNITS[u];
    if (!w) return "";
    return /[aeiou]$/.test(w) ? w + "yuq" : w + "niyuq";
  }

  function quIntToWords(n) {
    n = Math.round(Number(n));
    if (!Number.isFinite(n)) return "";
    if (n < 0) return "ch'usaqmanta urapi " + quIntToWords(-n);
    if (n === 0) return "ch'usaq";
    if (n >= 1000) {
      const k = Math.floor(n / 1000);
      const rem = n % 1000;
      const head = k > 1 ? quIntToWords(k) + " waranqa" : "waranqa";
      return rem ? head + " " + quIntToWords(rem) : head;
    }
    if (n >= 100) {
      const c = Math.floor(n / 100);
      const rem = n % 100;
      const head = c > 1 ? QU_UNITS[c] + " pachak" : "pachak";
      return rem ? head + " " + quIntToWords(rem) : head;
    }
    if (n >= 10) {
      const d = Math.floor(n / 10);
      const u = n % 10;
      const head = d > 1 ? QU_UNITS[d] + " chunka" : "chunka";
      return u ? head + " " + quUnitYuq(u) : head;
    }
    return QU_UNITS[n];
  }

  function ayIntToWords(n) {
    n = Math.round(Number(n));
    if (!Number.isFinite(n)) return "";
    if (n < 0) return "ch'usat manqhanki " + ayIntToWords(-n);
    if (n === 0) return "ch'usa";
    if (n >= 1000) {
      const k = Math.floor(n / 1000);
      const rem = n % 1000;
      const head = k > 1 ? (k === 2 ? "pä" : ayIntToWords(k)) + " waranqa" : "waranqa";
      return rem ? head + " " + ayIntToWords(rem) : head;
    }
    if (n >= 100) {
      const c = Math.floor(n / 100);
      const rem = n % 100;
      const head = c > 1 ? (c === 2 ? "pä" : AY_UNITS[c]) + " pataka" : "pataka";
      return rem ? head + " " + ayIntToWords(rem) : head;
    }
    if (n >= 10) {
      const d = Math.floor(n / 10);
      const u = n % 10;
      const head = d > 1 ? (d === 2 ? "pä" : AY_UNITS[d]) + " tunka" : "tunka";
      return u ? head + " " + AY_UNITS_NI[u] : head;
    }
    return AY_UNITS[n];
  }

  function numberToWords(n, lang) {
    const l = lang || currentLang;
    const num = Number(n);
    if (!Number.isFinite(num)) return String(n || "");
    if (l === "es") return String(num);
    const rounded = Math.round(num * 10) / 10;
    const intPart = Math.trunc(rounded);
    const decPart = Math.abs(Math.round((rounded - intPart) * 10));
    const fn = l === "qu" ? quIntToWords : ayIntToWords;
    if (decPart === 0) return fn(intPart);
    if (decPart === 5) {
      return l === "qu" ? fn(intPart) + " chawpiwan" : fn(intPart) + " chikatampi";
    }
    return fn(intPart) + " " + fn(decPart);
  }

  function replaceDigitsInText(text, lang) {
    const l = lang || currentLang;
    if (l === "es") return String(text || "");
    return String(text || "").replace(/-?\d+(?:\.\d+)?/g, (m) => numberToWords(Number(m), l));
  }

  function spokenHours(h, lang) {
    const l = lang || currentLang;
    const num = Math.round(Number(h || 0));
    if (l === "qu") return numberToWords(num, "qu") + " hura";
    if (l === "ay") return numberToWords(num, "ay") + " ura";
    return num === 1 ? "1 hora" : num + " horas";
  }

  function spokenWhen(timeLima, lang) {
    const l = lang || currentLang;
    if (!timeLima) return "";
    const str = String(timeLima).trim();
    const dayAbbr = str.slice(0, 3);
    const m = str.match(/(\d{1,2}):\d{2}$/);
    const h24 = m ? Number(m[1]) : 0;
    const h12 = h24 % 12 === 0 ? 12 : h24 % 12;

    if (l === "qu") {
      const days = {
        Dom: "Intichaw",
        Lun: "Killachaw",
        Mar: "Antichaw",
        "Mié": "Qoyllurchaw",
        Jue: "Illapachaw",
        Vie: "Ch'askachaw",
        "Sáb": "K'uychichaw"
      };
      const period = h24 < 5 || h24 >= 19 ? "tuta" : h24 < 12 ? "tutamanta" : h24 === 12 ? "chawpi p'unchaw" : "ch'isiyaq";
      return (days[dayAbbr] || "") + ", " + period + " " + numberToWords(h12, "qu") + " hura";
    }
    if (l === "ay") {
      const days = {
        Dom: "Inti uru",
        Lun: "Phaxsi uru",
        Mar: "Ati uru",
        "Mié": "Qullqa uru",
        Jue: "Illapa uru",
        Vie: "Ururi uru",
        "Sáb": "K'uychi uru"
      };
      const period = h24 < 5 || h24 >= 19 ? "aruma" : h24 < 12 ? "alwa" : h24 === 12 ? "chika uru" : "jayp'u";
      return (days[dayAbbr] || "") + ", " + period + " " + numberToWords(h12, "ay") + " ura";
    }
    const daysEs = {
      Dom: "Domingo",
      Lun: "Lunes",
      Mar: "Martes",
      "Mié": "Miércoles",
      Jue: "Jueves",
      Vie: "Viernes",
      "Sáb": "Sábado"
    };
    const periodEs =
      h24 === 0
        ? "de la medianoche"
        : h24 < 12
          ? "de la mañana"
          : h24 === 12
            ? "del mediodía"
            : h24 < 19
              ? "de la tarde"
              : "de la noche";
    return (daysEs[dayAbbr] || dayAbbr) + " a las " + h12 + " " + periodEs;
  }

  function spokenPercent(val, lang) {
    const l = lang || currentLang;
    const n = Math.round(Number(val || 0));
    if (l === "qu") return "pachakmanta " + numberToWords(n, "qu");
    if (l === "ay") return "patakat " + numberToWords(n, "ay");
    return n + " por ciento";
  }

  function spokenValue(r, lang) {
    const l = lang || currentLang;
    if (!r || !r.valorExtremo) return "";
    const v = String(r.valorExtremo);

    const msMatch = v.match(/([\d.]+)\s*m\/s/i);
    if (msMatch) {
      const ms = Number(msMatch[1]);
      const kmh = Math.round(ms * 3.6);
      const intensity = windIntensity(ms);
      if (l === "qu") return numberToWords(kmh, "qu") + " kilumitru sapa hura, " + intensity;
      if (l === "ay") return numberToWords(kmh, "ay") + " kilumitru sapa ura, " + intensity;
      return kmh + " kilómetros por hora, " + intensity;
    }

    const rhMatch = v.match(/(\d+)%\s*RH/i);
    if (rhMatch) {
      const pct = Number(rhMatch[1]);
      if (l === "qu") return "uqu " + spokenPercent(pct, "qu");
      if (l === "ay") return "ch'aran " + spokenPercent(pct, "ay");
      return "humedad del " + spokenPercent(pct, "es");
    }

    const degMatch = v.match(/(-?[\d.]+)\s*°\s*C/i);
    const pctMatch = v.match(/(\d+)\s*%/);
    if (degMatch && pctMatch) {
      const deg = Number(degMatch[1]);
      const pct = Number(pctMatch[1]);
      if (l === "qu") return numberToWords(deg, "qu") + " q'uñi tupuy, uqu " + spokenPercent(pct, "qu");
      if (l === "ay") return numberToWords(deg, "ay") + " junt'u tupu, ch'aran " + spokenPercent(pct, "ay");
      return deg + " grados y humedad del " + spokenPercent(pct, "es");
    }
    if (degMatch) {
      const deg = Number(degMatch[1]);
      if (l === "qu") return numberToWords(deg, "qu") + " q'uñi tupuy";
      if (l === "ay") return numberToWords(deg, "ay") + " junt'u tupu";
      return deg + " grados";
    }

    return replaceDigitsInText(v, l);
  }

  function spokenEventText(pa, lang) {
    const l = lang || currentLang;
    if (!pa) return t("no_crop_over_limit");
    const val = spokenValue(pa, l);
    const hrs = spokenHours(pa.horasRiesgo || 0, l);
    if (pa.id === "rancha") {
      if (l === "qu") return "Sinchi " + val + ", " + hrs + " qatiqninpi";
      if (l === "ay") return "Jach'a " + val + ", " + hrs + " arkaskiri";
      return "Aire muy húmedo con " + val + " durante " + hrs + " seguidas";
    }
    if (pa.id === "helada") {
      if (l === "qu") return "Sinchi chiri " + val + ", " + hrs;
      if (l === "ay") return "Jach'a juyphi " + val + ", " + hrs;
      return "Temperatura muy baja de " + val + " durante " + hrs;
    }
    if (pa.id === "calor") {
      if (l === "qu") return "Sinchi rupay " + val + ", " + hrs;
      if (l === "ay") return "Jach'a junt'u " + val + ", " + hrs;
      return "Calor intenso de " + val + " durante " + hrs;
    }
    if (pa.id === "viento") {
      if (l === "qu") return "Sinchi wayra " + val + ", " + hrs;
      if (l === "ay") return "Jach'a thaya " + val + ", " + hrs;
      return "Viento de " + val + " durante " + hrs;
    }
    if (pa.id === "nevada") {
      if (l === "qu") return "Chiri parawan utaq riti hanaqpi, " + val;
      if (l === "ay") return "Thaya jallumpi jan ukax khunu altuna, " + val;
      return "Frío con lluvia o nieve en altura, " + val;
    }
    return riskName(pa.id) + ", " + val;
  }

  function spokenCrops(crops, total, lang) {
    const l = lang || currentLang;
    if (!crops || crops.length === 0) return t("no_crop_affected");
    if (total > 1 && crops.length === total) {
      const cnt = numberToWords(total, l);
      if (l === "qu") return "llapa " + cnt + " muruykikunata";
      if (l === "ay") return "taqi " + cnt + " yapunakamaru";
      return "todos tus " + total + " cultivos";
    }
    const names = crops.map((c) => cropName(c.cropId || c.id, c.nombre).split(" ")[0]);
    if (names.length <= 3) return names.join(", ");
    const rest = numberToWords(names.length - 2, l);
    if (l === "qu") return names.slice(0, 2).join(", ") + ", " + rest + " astawan";
    if (l === "ay") return names.slice(0, 2).join(", ") + ", " + rest + " juk'ampi";
    return names.slice(0, 2).join(", ") + " y " + (names.length - 2) + " más";
  }

  function applyDomTranslations(lang) {
    if (lang) setLang(lang);
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (key) el.textContent = t(key);
    });
  }

  window.ChacraI18n = {
    getLang,
    setLang,
    t,
    riskName,
    cropName,
    windIntensity,
    numberToWords,
    replaceDigitsInText,
    spokenHours,
    spokenWhen,
    spokenPercent,
    spokenValue,
    spokenEventText,
    spokenCrops,
    applyDomTranslations
  };
})();
