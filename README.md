# ChacraEscudo 3K

Monitor agroclimático a 3 km para las chacras de la Cordillera Blanca y la sierra de Áncash.

ChacraEscudo 3K toma el pronóstico global GFS (celdas de unos 27 km) y lo lleva a una grilla de 3 km con un modelo de IA entrenado para la Hackathon IA PUCP 2026. Con ese pronóstico revisa, para cada chacra registrada, qué cultivo va a cruzar sus límites de temperatura, humedad o viento en las próximas 48 horas, a qué hora y por cuánto tiempo.

| | |
|---|---|
| Video pitch | https://youtu.be/QDQVF6KQxjo |
| Equipo | Diego Aliaga Celi, Santiago Gabriel López Alva, Fernando Alonso Lezama Rodriguez |
| Competencia | [hackathon-ia-pucp-2026](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026) en Kaggle |
| Score Kaggle (público) | 0.52646, con el CSV que genera `train/submission_notebook.ipynb` |
| Reporte del producto | [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md) |

## Contenido

1. [Para quién es](#para-quién-es)
2. [Cómo funciona](#cómo-funciona)
3. [Instalación y uso](#instalación-y-uso)
4. [El modelo](#el-modelo)
5. [Reproducir la submission de Kaggle](#reproducir-la-submission-de-kaggle)
6. [Estructura del repositorio](#estructura-del-repositorio)
7. [Datos y referencia](#datos-y-referencia)

## Para quién es

Pequeños y medianos agricultores de Áncash, y técnicos de cooperativas agrarias, que siembran varios cultivos en la misma chacra: papa, maíz choclo, arveja, haba, lechuga, zanahoria, fresa, palta y arándano.

Un pronóstico de 27 km promedia en una sola celda un valle agrícola y un nevado, así que no muestra el clima real de cada terreno. ChacraEscudo 3K baja el pronóstico a 3 km, ubica la chacra en su celda y compara la curva hora por hora con los límites de cada cultivo.

Evalúa cinco riesgos:

| Riesgo | Cuándo se activa |
|---|---|
| Helada | La temperatura baja del mínimo del cultivo. Distingue helada negra (aire seco), blanca (aire húmedo) y advectiva (con viento). |
| Golpe de calor | La temperatura supera el máximo del cultivo, con humedad baja. |
| Viento fuerte | La velocidad del viento supera el límite del cultivo. |
| Hongos o rancha | Humedad mayor a 85 % por varias horas con temperatura templada (10 a 20 °C). |
| Nevada o granizada | Chacras sobre 3,600 m, con temperatura de 2 °C o menos y humedad mayor a 88 %. |

Cada cultivo trae límites por defecto. El agricultor puede cambiarlos según su variedad o etapa, y la app ajusta la evaluación según la cobertura que use: campo abierto, malla cortaviento o microtúnel.

## Cómo funciona

1. **Pronóstico GFS.** El servidor descarga de Open-Meteo el GFS para la grilla de la competencia (17 x 13 puntos; humedad relativa, temperatura y viento U, V). Lo guarda en caché por 2 horas en `app/cache/gfs_cache.json` para no repetir descargas.
2. **Downscaling a 3 km.** `app/infer_pytorch.py` carga los pesos de `models/modelo.pt` y produce la grilla de 70 x 35 celdas de 3 km. Si faltan los pesos, la data o Python, la app usa un motor físico de respaldo basado en el relieve e indica qué motor usó.
3. **Evaluación por chacra.** Cada chacra registrada (ubicación, cultivos, límites y cobertura) se cruza con el pronóstico de su celda de 3 km.
4. **Resultado.** La interfaz muestra un mapa con la capa de 3 km, el panel de datos de la chacra y un semáforo por cultivo con la hora y la duración de cada riesgo.

Para probar la app sin internet o mostrar casos extremos hay tres escenarios de demostración: helada negra y advectiva, golpe de calor con ráfagas, y rancha con nevada sobre 3,600 m.

## Instalación y uso

Requisitos:

- Node.js 18 o superior. El servidor no tiene dependencias externas, así que no hace falta `npm install`.
- Python 3.10 o superior, para la inferencia con el modelo y para entrenar.
- Conexión a internet, para el pronóstico en vivo y la búsqueda de lugares.

**1. Clonar el repositorio e instalar las librerías de Python**

```bash
git clone https://github.com/Gablol2006/HackatonTrivilines2.git
cd HackatonTrivilines2
python -m venv .venv
.venv\Scripts\activate          # en Linux o macOS: source .venv/bin/activate
pip install -r requirements.txt
```

**2. Bajar la data oficial a `data/`**

El modelo necesita `data/static.npz` (relieve y coordenadas) y, la primera vez, `data/train.npz` para calcular la normalización, que luego queda guardada en `models/norm_stats.npz`. Bájala desde la pestaña *Data* de la competencia o con la API de Kaggle:

```bash
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/
```

**3. Levantar la app**

```bash
node app/server.js
```

Abre http://localhost:3000. En Windows, `iniciar_demo.bat` hace lo mismo y abre el navegador.

Opciones:

| Variable | Uso | Por defecto |
|---|---|---|
| `PORT` | Puerto del servidor | `3000` |
| `PYTHON_BIN` | Python que corre la inferencia, por ejemplo `.venv\Scripts\python.exe` | `python` |

Si activaste el entorno virtual en la misma terminal antes de levantar el servidor, no hace falta `PYTHON_BIN`.

Para correr las pruebas de la app:

```bash
node app/test_demo.js
```

## El modelo

El problema es de downscaling: pasar del GFS (17 x 13, unos 27 km) a la grilla WRF (70 x 35, 3 km) en cuatro variables: humedad relativa (RH), temperatura (T) y viento (U, V). La métrica de la competencia es 1 menos el promedio, sobre las cuatro variables, del RMSE dividido entre el RMSE de la climatología: predecir la climatología da 0.

La submission final es un ensamble de varias familias, entrenadas todas solo con la data oficial:

| Familia | Qué es |
|---|---|
| Redes de Diego | ResNet, cross-attention, GRU y ridge, con ventana temporal del GFS, relieve y corrección por altura |
| CNN propias | Cinco variantes de CNN y U-Net sobre el GFS y el relieve |
| Ridge con horas futuras | Regresión ridge sobre componentes principales, con horas del GFS antes y después |
| ThermoUNet v3 | U-Net con memoria de varios días del GFS, una parametrización termodinámica de la humedad (Clausius-Clapeyron) y atributos del relieve; promediada sobre 40 semillas |
| Especialistas por hora | ThermoUNet entrenada con más peso en la pérdida a las 00 UTC o a las 03 UTC |

Las familias se mezclan con pesos por variable. A las 00 y 03 UTC entran además los especialistas de esa hora. La humedad se recorta al rango de 0 a 100 %.

**Validación.** Usamos dos bloques temporales de 14 días, nunca un split aleatorio: del 28 de mayo al 10 de junio (b2) y del 16 al 29 de junio de 2024 (b3), con 2 días de margen y solo horas múltiplos de 3, como en la submission. Un cambio entraba a la receta solo si mejoraba en los dos bloques.

| | b2 | b3 |
|---|---|---|
| Redes de Diego con sus pesos | 0.51039 | 0.49767 |
| Ensamble base | 0.52130 | 0.49997 |
| + ThermoUNet | 0.52149 | 0.50171 |
| + especialistas de 00 UTC | 0.52321 | 0.50319 |
| **Receta final** (+ especialistas de 03 UTC) | **0.52324** | **0.50394** |

En el leaderboard público de Kaggle, el CSV que genera el notebook obtuvo 0.52646.

## Reproducir la submission de Kaggle

Todo está en [`train/submission_notebook.ipynb`](train/submission_notebook.ipynb). Corrido de principio a fin, usa solo la data oficial, entrena con semillas fijas, valida en b2 y b3 y escribe:

- `train/salida/submission.csv`: la submission final.
- `train/salida/submission_conservadora.csv`: la variante conservadora, que solo cambia las 03 UTC.

Al inicio del notebook se configura:

| Opción | Valores |
|---|---|
| `MODO` | `'completo'` reproduce la receta final (unas 14 horas en una RTX 4060 de 8 GB). `'rapido'` usa menos semillas (unas 4 horas), pensado para Kaggle o Colab. |
| `REENTRENAR` | `False` salta los modelos que ya tienen predicciones guardadas, así que el notebook se puede retomar si se corta. `True` entrena todo de nuevo. |

En Kaggle o Colab el notebook clona este repositorio y toma la data de `/kaggle/input` o de la API de Kaggle. Las salidas guardadas en el notebook vienen de una corrida local que reutilizó los modelos ya entrenados con esos mismos comandos.

El notebook llama a estos scripts de `train/`:

| Script | Entrena |
|---|---|
| `diego_train.py` y `diego_lib.py` | Redes de Diego |
| `exp.py` | CNN propias |
| `ridge.py` | Ridge con horas futuras |
| `v3/thermo_semillas.py` | ThermoUNet v3 y los especialistas por hora |

## Estructura del repositorio

```text
app/
  server.js              servidor web y API (Node.js)
  engine/                cliente GFS, downscaling, relieve, umbrales por cultivo, geocodificación
  public/                interfaz web (mapa Leaflet)
  infer_pytorch.py       inferencia con models/modelo.pt
  gfs_forecast.py        descarga del GFS en el formato del modelo (Python)
  storage/chacras.json   chacras registradas
  test_demo.js           pruebas de la app
models/                  pesos que carga la app
train/
  submission_notebook.ipynb   notebook reproducible de la submission final
  diego_train.py, diego_lib.py, exp.py, ridge.py, v3/   scripts que usa el notebook
  starter_notebook.ipynb      notebook base de la organización
data/                    data oficial de Kaggle (no se sube a GitHub)
iniciar_demo.bat         arranque de la app en Windows
REPORTE_PRODUCTO.md      reporte del producto
```

`train/ESTADO.md`, `PARA_SANTIAGO_V3.md` y `ficha_proyecto_chacraescudo_3k.md` son notas internas del equipo.

## Datos y referencia

- Para entrenar y para Kaggle se usó solo la data oficial de la competencia. El GFS de Open-Meteo se usa solo en el producto.
- Ni el repositorio ni el código contienen claves de API.
- Convenciones de la data: variables en el orden RH (%), T (K), U y V (m/s). En el GFS la fila 0 es el norte; en el WRF y el relieve, el sur. Las horas están en UTC (hora de Perú = UTC - 5).

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
