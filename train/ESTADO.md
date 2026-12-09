# Estado del modelo (4 dic 2026)

Competencia Kaggle `hackathon-ia-pucp-2026`: downscaling GFS 17x13 → WRF 70x35 de RH, T, U, V.
Métrica: 1 − media por variable de RMSE / RMSE de la climatología horaria. Cierre: **8 dic 2026, 23:59 Lima**.

## Dónde estamos

| | Local (b2+b3, cada 3 h) | Kaggle |
|---|---|---|
| Diego, 3 semillas | 0.4260 | **0.51683** (medido) |
| Blend Santiago + Diego (`submission_4.csv`) | — | **0.51877** (medido, mejor subido, 7°) |
| `cand_E` (receta base) | 0.4355 | ~0.5235 estimado |
| `cand_F` (resnet 45 épocas) | 0.4365 | ~0.524 estimado |
| **`cand_G` (recomendado)** | **0.4369** (b2 0.4546, b3 0.4193) | **~0.5245 estimado** (0.521–0.528) |

Top del LB al 4 dic: 0.534, 0.526, 0.522.

**Estimación de Kaggle:** LB ≈ 0.51683 + k · (local − 0.4260), con k entre 0.4 y 1.0 (central 0.7). Hay un solo punto
de calibración; cada vez que se suba un candidato con score local conocido, anotar su LB y recalibrar k.

## Receta de cand_G

```
P = 0.65 · Diego_fijo + 0.20 · Nuestras + 0.15 · Ridge
```

- **Diego_fijo**: sus 4 familias con SUS pesos por variable (sin reajustar):

  | | resnet | cross | gru | ridge |
  |---|---|---|---|---|
  | RH | 0.20 | 0.50 | 0.30 | 0 |
  | T | 0.35 | 0.40 | 0.25 | 0 |
  | U | 0.40 | 0.35 | 0.15 | 0.10 |
  | V | 0.35 | 0.35 | 0.20 | 0.10 |

  - resnet = `diego_resnet_e45` (45 épocas en vez de 30; 9 semillas full)
  - cross = mitad `diego_cross` (9 full) y mitad `diego_cross_e45` (9 full)
  - gru = `diego_gru` (2 full), ridge = `diego_ridge` (1 full)
- **Nuestras**: promedio simple de `hl45_ema_f3`, `hl45_ema`, `dec3dil_ema`, `unet64` (CNN/U-Net de `exp.py`).
- **Ridge**: `r_fut__3__2__1_0_1_2_3` (`ridge.py`, PCA del GFS con horas −3..+3).

Pesos fijos y simples a propósito: los pesos ajustados (Caruana) en un bloque no generalizan al otro.

## Reproducir cand_G

### Con el paquete de predicciones (sin GPU, ~1 min)

Las predicciones no van a GitHub (pesan GB). Pedir `paquete_blend_G.zip` (~450 MB) por Drive o Dataset privado de Kaggle,
descomprimir y correr desde la raíz del repo (con `data/` bajado de Kaggle):

```
python train/blend_receta.py --alpha 0.2 --w_extra 0.15 --resnet diego_resnet_e45 --cross diego_cross diego_cross_e45 --dir <ruta>/paquete_blend_G --out train/cand_G.csv
```

Debe imprimir `media b2+b3: 0.4369`. El paquete tiene, por modelo, el promedio de sus semillas
(`preds/<m>_s0.npy` test, `oof/<m>_s0_b2.npy` y `_b3.npy` validación); se probó que reproduce cand_G idéntico.
Se genera con `python train/empaquetar.py --out ../paquete_blend_G --zip`.

### Desde cero (GPU, varias horas; tiempos en RTX 4060 Laptop)

Datos: `kaggle competitions download -c hackathon-ia-pucp-2026` y descomprimir en `data/` (train.npz, test.npz,
static.npz, sample_submission.csv). Cada uno usa su propio `kaggle.json`; nunca va al repo.

```
# Diego (diego_train.py usa su código tal cual, extraído a diego_lib.py)
python train/diego_train.py --fam resnet --seed 42 --mode full --epochs 45 --tag _e45          # ~6 min; semillas 42 101 202 303 404 505 606 707 808
python train/diego_train.py --fam resnet --seed 42 --mode val --block 3 --epochs 45 --tag _e45 # ~5 min; bloques 2 y 3
python train/diego_train.py --fam cross  --seed 42 --mode full                                  # y con --epochs 45 --tag _e45 (~9 min)
python train/diego_train.py --fam gru    --seed 42 --mode full                                  # semillas 42 101
python train/diego_train.py --fam ridge  --seed 0  --mode full
# Nuestras CNN (full) y el ridge
python train/exp.py --queue train/colas/noche_full.txt
python train/ridge.py --name r_fut__3__2__1_0_1_2_3 --pcs 128 --lam 300 --hl 45 --lagset=-3,-2,-1,0,1,2,3 --folds full
```

Las colas completas que se usaron están en `train/noche.sh` y `train/colas/variantes*.sh`. Las validaciones de nuestras
CNN salen de `exp.py` con `--folds 0,1,2,3` (configuraciones en `train/runs_v2.csv`, última columna).

## Cómo validar (regla para aceptar un cambio)

- Bloques de 14 días que empiezan 2024-04-02, 04-30, 05-28 y 06-16, con margen de 2 días a cada lado fuera del entrenamiento.
  Se usan los **bloques 2 y 3** (los más parecidos al test de julio).
- Se evalúa solo en horas múltiplos de 3 (igual que Kaggle). Referencia: climatología horaria del train sin el bloque ni el margen.
- Formato de predicciones: `train/oof/<m>_s<seed>_b<k>.npy` (validación) y `train/preds/<m>_s<seed>.npy` (test, modelo con
  todo el train); float32 (n, 70, 35, 4), unidades reales, RH T U V, fila 0 = sur.
- **Un cambio entra solo si mejora en los dos bloques**, comparando con las mismas semillas, y medido dentro del blend
  (no solo el modelo suelto). Decidir con validación local, no probando en el LB público (es solo 30 % del test).

## Qué aprendimos

- Más semillas ya no suma: pasar Diego de 3 a 9 semillas da +0.0014.
- Correlación de errores: resnet vs cross 0.98–0.99; nuestras CNN vs Diego 0.93–0.95; ridge 0.80–0.86.
  **Lo que suma es tener modelos distintos**, no más de lo mismo.
- Entrenar más épocas a resnet y cross de Diego (45 en vez de 30) suma ~+0.001 cada uno dentro del blend; 60 épocas no mejora a 45.

## Descartado (probado con la regla de dos bloques)

| Idea | Resultado |
|---|---|
| Recencia (vida media 45 días) en resnet de Diego | −0.006 en b2 |
| Resnet más ancho (96) | −0.006 en b2 |
| Boosting por píxel (`gbm.py`, HistGradientBoosting) | 0.30 solo; resta al blend con cualquier peso |
| Boosting en espacio PCA | ayuda RH en b3, resta en b2 |
| Pesos ajustados (Caruana) o por variable | no generalizan entre bloques |
| Pesos por zona (altitud, norte/sur) | −0.004 a −0.006 |
| Suavizado temporal, mezclar con climatología, más ridge del mismo tipo | no suman |
| Corregir el sesgo medio del blend | el sesgo de RH cambia de signo entre bloques (+1.9 / −2.6) |
| Escalar la anomalía respecto a la climatología | el factor óptimo cambia entre bloques |
| Corregir con el error reciente | el error persiste 1–3 días, pero a 5+ días resta −0.01 a −0.04 |

## Siguientes pasos sugeridos

- **Con GPU** (3080 o Kaggle/Colab gratis):
  - Probar 45 épocas en nuestras CNN (`exp.py --epochs 45`, hoy 25); son el 20 % del blend.
  - Familia nueva con las features de Diego (ventana ±9 h, base GFS corregida por elevación, exposición, pesos por
    covariate shift) y otra arquitectura (U-Net). Es lo único que puede dar un salto, porque suma diversidad.
- **Sin GPU**: blends con el paquete; entregables del 8 dic (notebook reproducible, README, `REPORTE_PRODUCTO.md`,
  `requirements.txt` con versiones).
- **Submissions**: una sola persona sube; anotar junto a cada envío su score local para recalibrar la estimación.
  Guardar 2–3 envíos para el último día.

## Archivos de `train/`

| Archivo | Para qué |
|---|---|
| `exp.py` | Arnés de nuestras CNN/U-Net (data en VRAM, colas con `--queue`). |
| `ridge.py` | Ridge sobre PCA del GFS (CPU). |
| `diego_lib.py`, `diego_train.py` | Código de Diego como módulo; entrena una familia con una semilla (`--mode full` o `val`). |
| `blend_receta.py` | **Blend actual** (receta fija) y escritura del CSV. |
| `empaquetar.py` | Arma el paquete de predicciones para otra PC. |
| `blend2.py` | Caruana en b2+b3 con `--check` entre bloques (exploración). |
| `blend_diego.py`, `make_submission.py`, `blend_csv.py` | Blends anteriores (primer blend con Diego, promedio de CSVs). |
| `gbm.py` | Boosting por píxel (descartado, de referencia). |
| `noche.sh`, `colas/` | Colas de entrenamiento usadas. |
| `runs_v2.csv` | Registro de cada corrida: scores por bloque y configuración. |

No se tocan `models/` ni `app/` desde aquí (la app y sus pesos van en `ft/Modelo_V2`).
