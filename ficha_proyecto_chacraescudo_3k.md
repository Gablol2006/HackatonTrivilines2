# 🌾 FICHA GENERAL DEL PROYECTO — HACKATHON IA PUCP 2026

## Nombre de la Idea: **ChacraEscudo 3K**
*Monitor Agroclimático Personalizable a 3 km: Alerta Multi-Riesgo por Verdura/Fruta con Umbrales Modificables*

---

### 1. Problema, Usuario y Valor
* **Problema:** En las zonas agrícolas de la Cordillera Blanca y la sierra de Áncash, los pronósticos globales (`27 km`) promedian un valle agrícola con un nevado y fallan en capturar el microclima real de cada terreno. Además, un agricultor suele sembrar **varias verduras, tubérculos y frutas distintas en su misma chacra**, y sus cultivos no solo sufren por heladas: también pierden cosechas por **estrés de calor**, **vientos fuertes** (que tumban cultivos altos o botan flores), **exceso de humedad prolongada** (que dispara hongos como la *rancha*) y **nevadas/granizadas** en zonas altas.
* **Usuario objetivo:** Pequeños y medianos agricultores de las distintas zonas agrícolas de la Cordillera Blanca y la sierra de Áncash que cultivan múltiples productos (papa, maíz choclo, arveja, haba, lechuga, zanahoria, fresa, palto, arándano) y técnicos de cooperativas agrarias.
* **Propuesta de valor:**
  * **Mini-registro guardado ("Mi Chacra"):** El agricultor registra en segundos su ubicación en el mapa de Áncash (asignada a su celda de `3×3 km` y altitud `DEM`) y selecciona qué verduras o frutas tiene sembradas.
  * **Límites inteligentes `Default` + Modificables:** Cada verdura o fruta carga automáticamente sus límites seguros por defecto (temperatura mínima, temperatura máxima, humedad y viento), pero **si el agricultor lo desea, puede modificar y guardar esos límites** según su variedad de semilla, etapa del cultivo o si usa cobertores/invernaderos.
  * **Cobertura Agroclimática Integral (aprovechando `T, RH, U, V` + `DEM`):**
    1. **Heladas (`T <= T_min`):** Distingue *Helada Negra/Seca* (`RH` baja), *Helada Blanca* (`RH` alta) y *Helada Advectiva* (con viento fuerte).
    2. **Estrés Térmico / Golpe de Calor (`T >= T_max` + `RH` baja):** Alerta de deshidratación, caída de flores o daño en hortalizas sensibles.
    3. **Vientos Fuertes / Ráfagas (`U, V` altos):** Alerta de tumbado de cultivos altos, caída de frutos, daño a mallas/microtúneles y peligro de propagación de fuego.
    4. **Riesgo Fitosanitario / Hongos y "Rancha" (`RH > 85%` prolongada + `T` templada `10–20 °C`):** Alerta temprana por exceso de humedad para proteger papa, fresa y arveja.
    5. **Nevadas / Granizadas en Altura (`DEM > 3,600 m` + `T <= 2 °C` + `RH > 88%`):** Alerta de aplastamiento de cultivos altoandinos.
* **Decisión real que toma:** *"Entre todas las verduras y frutas que sembré en mi chacra, ¿qué amenaza climática real ocurrirá en las próximas 24–48 horas (helada, calor extremo, viento fuerte, exceso de humedad o nevada), qué cultivo romperá su límite y qué acción preventiva debo priorizar hoy?"*

---

### 2. Cómo actúa la IA (sin verse forzada)
1. **IA Analítica / Deep Learning (Modelo Kaggle — Núcleo Obligatorio):** Toma el pronóstico global `GFS` en vivo de Open-Meteo (`27 km`) junto con el relieve `DEM` (`static.npz`) y predice en menos de 1 segundo el microclima hora por hora a **`3 km`** en sus **4 variables**: Temperatura (`T`), Humedad Relativa (`RH`) y componentes del Viento (`U, V`).
2. **Motor Físico-Agronómico y Evaluador de Umbrales por Cultivo:** Cruza la curva horaria predicha en la celda de `3 km` del agricultor contra el perfil guardado de sus verduras/frutas (usando su límite `default` o el modificado por él). Evalúa simultáneamente los **5 tipos de riesgo agroclimático** e identifica con un semáforo claro (🟢 / 🟠 / 🔴) **qué cultivo específico entra en peligro, a qué hora exacta y durante cuántas horas**.

---

### 3. *Human-in-the-loop* e Impacto
* **¿Dónde sigue decidiendo la persona?**
  1. **Calibración de límites:** La app sugiere límites `default` agronómicos por verdura/fruta (`T_min`, `T_max`, humedad y viento), pero **el agricultor decide si mantenerlos o modificarlos** según su experiencia de campo y guardarlos en su perfil.
  2. **Ejecución en campo:** El agricultor (o técnico de la cooperativa) decide y confirma qué medida preventiva aplicó.
* **Métricas de impacto:**
  * Horas de anticipación efectiva (**12 a 24 h** antes de que el cultivo cruce cualquiera de sus límites).
  * Ahorro de recursos (agua, insumos y mano de obra focalizados solo en los cultivos en riesgo real).
  * % de hectáreas/lotes protegidos frente a eventos climáticos extremos en Áncash.

---

### 4. Qué Tenemos que Construir (Resumen de Entregables Obligatorios)
1. **Kaggle (35 pts):** Entrenar el modelo ML/DL de super-resolución (`17×13` $\rightarrow$ `70×35` con `DEM`) solo con la data oficial y enviar las 2 submissions finales con el nombre exacto del equipo.
2. **Producto Punta a Punta (45 pts):** App web ligera (local en Streamlit o FastAPI + Web) con:
   * Mini-registro persistente en `JSON/SQLite` local (`Mi Chacra` + selector de verduras/frutas + límites `default` modificables).
   * Conexión en vivo a `gfs_forecast.py` (Open-Meteo) + inferencia real con los pesos de tu modelo de Kaggle.
   * Semáforo multi-riesgo por cultivo (🟢/🟠/🔴: Heladas, Calor, Viento, Hongos/Rancha y Nevada) y comparativa visual `27 km vs. 3 km`.
3. **Repositorio GitHub Público (10 pts):** Notebook reproducible del entrenamiento, pesos del modelo, código de la app, `README.md` en 3 pasos y Reporte del Producto.
4. **Video Pitch (10 pts):** Máximo 5 minutos priorizando la **demo en vivo** del mini-registro, modificación de límites, predicción a 3 km y alertas multi-riesgo por verdura/fruta.
