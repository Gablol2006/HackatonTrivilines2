# Guía para Santiago — Avance V3 (`0.4384` local `b2+b3`) y cómo seguir desde tu laptop sin repetir corridas

> **Resumen rápido:** Sobre el último blend (`0.52185` en Kaggle Public LB), implementamos **3 técnicas nuevas** con 100 % data oficial de Kaggle y validamos todo bajo tu regla estricta de **ambos bloques (`b2` y `b3`, cada 3 h UTC)**. Subimos el score local de **`0.4362` → `0.4384`** (`+0.0036` en `b3`, superando el `0.4369` de `cand_G`).

---

## 1. Qué ya corrimos en la RTX 3080 (NO lo vuelvas a correr)

Todo lo pesado ya quedó entrenado y guardado. En el archivo **`paquete_v3_diego.zip`** (~125 MB, adjunto aparte por Drive/Discord porque los `.npy` no van a GitHub) te paso **únicamente las familias nuevas que tú no tienes en `paquete_blend_G`**:

| Familia / Modelo | Qué incluye en `paquete_v3_diego.zip` | Score standalone `b2` / `b3` (3 h UTC) |
|---|---|---|
| **`AndesMultiDayThermoUNetV3`** *(nueva familia)* | `oof/thermo_unet_v3_s{42,101,202}_b{2,3}.npy` (3 seeds)<br>`preds/thermo_unet_v3_s{42,101,202,303}.npy` (4 seeds `full`) | **`0.4095` / `0.4043`** *(media `0.4069`)* |
| **`AndesWindNet`** *(especialista `U, V`)* | `oof/wind_s{42,101}_b{2,3}.npy` (2 seeds)<br>`preds/wind_s{42,101}.npy` (2 seeds `full`, 2 canales `U,V`) | Mejora `b3` manteniendo `b2` |

*(También entrenamos localmente en la 3080 las anclas que nos faltaban de `diego_resnet_e45` [4 seeds], `diego_cross_e45` [3 seeds], `diego_ridge` OOF y `Nuestras_e25`, pero eso **tú ya lo tienes con más semillas** en tu `paquete_blend_G`.)*

---

## 2. Qué trae de nuevo `AndesMultiDayThermoUNetV3` (las 3 técnicas)

Implementado en [`train/colas/v3_common.py`](train/colas/v3_common.py) y [`train/colas/v3_step3_thermo_unet.py`](train/colas/v3_step3_thermo_unet.py):

1. **Memoria multi-día del GFS (`24h / 72h / 120h`, gap-aware):**
   - Concatena cronológicamente `X_train` + `X_test` (solo inputs GFS, cero fuga de `Y`) para calcular promedios causales de 1, 3 y 5 días, amplitud térmica/hídrica diurna (`24h`) y anomalía frente a la media móvil de `72h`. Captura el secado estacional andino de varios días que una ventana `±9h` no ve.
2. **Conservación termodinámica Clausius-Clapeyron (`T_d` / `dd = T - T_d`):**
   - Parte de una base hidrostática de presión de vapor ajustada por elevación (`e_base = e_gfs * exp(-d_elev / 2200)`), predice depresión del punto de rocío `dd >= 0` junto con `T`, reconstruye `RH_cc(T, dd)` en `fp32` y la mezcla con `RH_dir` mediante una compuerta aprendida por píxel.
3. **Nueva arquitectura diversa U-Net multi-escala + Winstral 6/15/30 km:**
   - Encoder temporal `BiGRU + SynopticAttention` sobre `17×13` (`±9h`) → interpolación a `70×35` → **U-Net de 3 escalas (`70×35 → 35×18 → 18×9`)** con `SpatialBottleneckAttention` en el cuello y *skip connections* con todo el relieve (`d_elev_gfs` + Winstral dinámico a 6, 15 y 30 km).
   - **Correlación / impacto:** por sí sola superó a cualquier familia individual previa (`RH=0.707` en `b2`, `RH=0.498, T=0.603, U=0.304, V=0.212` en `b3`).

---

## 3. Escalera de validación medida (`b2` + `b3`, cada 3 h UTC)

| Paso | `b2` (`28 may`) | `b3` (`16 jun`) | Media `b2+b3` | `RH` / `T` / `U` / `V` |
|---|---:|---:|---:|---|
| **0) Proxy del blend `0.52185` LB** | `0.4542` | `0.4182` | `0.4362` | `0.614` / `0.600` / `0.314` / `0.216` |
| **1) `Nuestras`: `e45` vs `e25` vs `50/50`** | `0.4542` | `0.4182` | `0.4362` | `e45` ganó dentro del blend en 3 h UTC (`e25` dio `0.4351`) |
| **2) Diego `resnet=e45`, `cross=50/50 (30+45)`** | `0.4550` | `0.4199` | `0.4375` | `0.616` / `0.601` / `0.316` / `0.218` |
| **3) Ridge `r_fut` vs `r_mday_clean`** | `0.4550` | `0.4199` | `0.4375` | `r_fut` mantuvo ventaja (`0.4375` vs `0.4373`) |
| **4) + `AndesMultiDayThermoUNetV3` (`w=0.20 termo, 0.10 viento`)** | `0.4551` | `0.4217` | `0.4384` | **`0.619`** / `0.601` / `0.316` / `0.218` |
| **5) Final + `AndesWindNet` 2 seeds (`α=0.06`)** | **`0.4551`** | **`0.4218`** | **`0.4384`** | **`0.619` / `0.601` / `0.316` / `0.218`** |

---

## 4. Qué puedes hacer tú ahora desde tu laptop

### Opción A — Cero GPU (~1 min): Mezclar tu `paquete_blend_G` completo + `paquete_v3_diego.zip`
Tú tienes **9 semillas** de `diego_resnet_e45` y **18 semillas** de `diego_cross` (`9` + `9`), mientras nosotros corrimos con 4 y 3+3. Juntando tu `cand_G` completo con nuestro `paquete_v3_diego.zip` deberías superar incluso el **`0.4384`**:

1. Descomprime `paquete_v3_diego.zip` dentro de tu carpeta `paquete_blend_G/` (agrega `thermo_unet_v3_*` y `wind_*` en `oof/` y `preds/` sin pisar nada).
2. Aplica exactamente la receta ganadora validada en `b2 + b3`:
   ```python
   # P_candG_base = 0.65 * Diego_fijo + 0.20 * Nuestras + 0.15 * r_fut
   w = np.array([0.20, 0.20, 0.10, 0.10], dtype=np.float32).reshape(1, 1, 1, 4)  # RH, T, U, V
   P = (0.65 - 0.75 * w) * Diego_fijo + (0.20 - 0.25 * w) * Nuestras + w * ThermoUNetV3 + 0.15 * r_fut
   P[..., 2:] = 0.94 * P[..., 2:] + 0.06 * WindNet_2seeds
   P[..., 0] = np.clip(P[..., 0], 0.0, 100.0)
   ```

### Opción B — Con GPU en tu RTX 4060 Laptop (el mayor salto extra posible)
**No repitas** `42, 101, 202, 303` de `ThermoUNetV3` ni `42, 101` de `WindNet`. Lo que más suma ahora es:

1. **Entrenar 4–6 semillas nuevas de `AndesMultiDayThermoUNetV3`** (`404, 505, 606, 707...`):
   - **Por qué:** 1 semilla sola da `~0.382`, pero 3 semillas juntas saltaron a **`0.4095 / 0.4043`** (`+0.026`). Bajar su varianza con más semillas `full` es el camino más seguro para poder subir su peso de `0.20` a `0.25–0.30`.
   - **Cómo correrlo en tu laptop:**
     1. Asegúrate de tener `data/` (`train.npz, test.npz, static.npz`) y el repo en rama `ft/modelo_ml`.
     2. Abre `train/colas/v3_common.py` y cambia `OUT_V3 = r"C:\Temp\chacra_3080\v3"` por la ruta de tu preferencia (o crea `C:\Temp\chacra_3080\v3`).
     3. En `train/colas/v3_step3_thermo_unet.py`:
        - Si solo quieres más semillas `full` (aprox. ~10 min/semilla en 4060 Laptop), deja `val_seeds = []` (o comenta el loop `Step 3B` y `Step 3D`) y pon:
          `full_seeds = [404, 505, 606, 707]`
        - Ejecuta:
          ```powershell
          .venv\Scripts\python train/colas/v3_step3_thermo_unet.py
          ```
     4. Promedia las 4 semillas de `paquete_v3_diego.zip` (`42, 101, 202, 303`) + tus nuevas semillas (`404..707`) antes de aplicar la fórmula de la Opción A.

2. **Idea extra si sobra tiempo antes del 8 dic (`AndesWindUNetV3`):**
   - Hoy `U=0.316` y `V=0.218` son las variables con más margen. Usar la misma U-Net multi-día (`AndesMultiDayThermoUNetV3`) pero entrenada **solo con pérdida de viento `(U, V)`** (`WindLoss`, 2 salidas) atacaría viento con mucha mayor diversidad que `AndesWindNet`.

---

## 5. Archivos nuevos en el repo (`train/colas/`)
- `train/colas/v3_common.py` — evaluación `3h UTC` en `b2`/`b3` y features multi-día `24h/72h/120h`.
- `train/colas/v3_step1_fast_fams.py` — regeneración `Nuestras_e25` y Ridge `r_fut` / `r_multiday_thermo`.
- `train/colas/v3_step2_diego_anchors.py` — anclas `diego_resnet_e45` y `diego_cross_e45` + OOFs completos.
- `train/colas/v3_step3_thermo_unet.py` — `AndesMultiDayThermoUNetV3` y `AndesWindNet`.
- `train/colas/v3_step4_superblend.py` — escalera completa de validación `b2 + b3` y armado del CSV final.