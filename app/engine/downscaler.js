"use strict";

const fs = require("fs");
const os = require("os");
const path = require("path");
const { execFile } = require("child_process");
const { parseUtcCompact } = require("./gfs_client");

const ROOT_DIR = path.resolve(__dirname, "..", "..");
const ENSEMBLE_WEIGHTS_PATH = path.join(ROOT_DIR, "models", "ensemble_v3.pt");
const MODEL_WEIGHTS_PATH = path.join(ROOT_DIR, "models", "modelo.pt");
const STATIC_NPZ_PATH = path.join(ROOT_DIR, "data", "static.npz");
const PY_INFER_SCRIPT = path.resolve(__dirname, "..", "infer_pytorch.py");

function buildBilinearMapping(staticGrid) {
  // GFS lats van de norte (-7.25) a sur (-11.25). Invertimos eje latitud para interpolar sur->norte.
  const gfsLatsAsc = [...staticGrid.gfsLats].reverse();
  const gfsLons = staticGrid.gfsLons;

  const rowMap = staticGrid.wrfLats.map((lat) => {
    const clamped = Math.max(gfsLatsAsc[0], Math.min(gfsLatsAsc[gfsLatsAsc.length - 1], lat));
    let i0 = 0;
    for (let k = 0; k < gfsLatsAsc.length - 1; k++) {
      if (clamped >= gfsLatsAsc[k] && clamped <= gfsLatsAsc[k + 1]) {
        i0 = k;
        break;
      }
    }
    const i1 = Math.min(gfsLatsAsc.length - 1, i0 + 1);
    const span = gfsLatsAsc[i1] - gfsLatsAsc[i0] || 1;
    const di = (clamped - gfsLatsAsc[i0]) / span;
    return {
      rTop: gfsLatsAsc.length - 1 - i1,
      rBot: gfsLatsAsc.length - 1 - i0,
      di
    };
  });

  const colMap = staticGrid.wrfLons.map((lon) => {
    const clamped = Math.max(gfsLons[0], Math.min(gfsLons[gfsLons.length - 1], lon));
    let j0 = 0;
    for (let k = 0; k < gfsLons.length - 1; k++) {
      if (clamped >= gfsLons[k] && clamped <= gfsLons[k + 1]) {
        j0 = k;
        break;
      }
    }
    const j1 = Math.min(gfsLons.length - 1, j0 + 1);
    const span = gfsLons[j1] - gfsLons[j0] || 1;
    const dj = (clamped - gfsLons[j0]) / span;
    return { j0, j1, dj };
  });

  return { rowMap, colMap };
}

function interpolateGfsToWrf(gfsGrid, mapping) {
  const { rowMap, colMap } = mapping;
  const rows = rowMap.length;
  const cols = colMap.length;
  const out = new Array(rows);

  for (let r = 0; r < rows; r++) {
    const { rTop, rBot, di } = rowMap[r];
    const rowArr = new Array(cols);
    for (let c = 0; c < cols; c++) {
      const { j0, j1, dj } = colMap[c];
      const A = gfsGrid[rBot][j0];
      const B = gfsGrid[rBot][j1];
      const C = gfsGrid[rTop][j0];
      const D = gfsGrid[rTop][j1];
      const cell = new Float32Array(4);
      for (let v = 0; v < 4; v++) {
        const ab = A[v] * (1 - dj) + B[v] * dj;
        const cd = C[v] * (1 - dj) + D[v] * dj;
        cell[v] = ab * (1 - di) + cd * di;
      }
      rowArr[c] = cell;
    }
    out[r] = rowArr;
  }
  return out;
}

function computeTopographicFeatures(staticGrid) {
  const { rows, cols, dem, demSmooth } = staticGrid;
  const laplacian = Array.from({ length: rows }, () => new Float32Array(cols));
  const slopeMag = Array.from({ length: rows }, () => new Float32Array(cols));
  const slopeX = Array.from({ length: rows }, () => new Float32Array(cols));
  const slopeY = Array.from({ length: rows }, () => new Float32Array(cols));

  for (let r = 0; r < rows; r++) {
    const rPrev = Math.max(0, r - 1);
    const rNext = Math.min(rows - 1, r + 1);
    for (let c = 0; c < cols; c++) {
      const cPrev = Math.max(0, c - 1);
      const cNext = Math.min(cols - 1, c + 1);

      const dzdx = (dem[r][cNext] - dem[r][cPrev]) / 6000;
      const dzdy = (dem[rNext][c] - dem[rPrev][c]) / 6000;
      slopeX[r][c] = dzdx;
      slopeY[r][c] = dzdy;
      slopeMag[r][c] = Math.hypot(dzdx, dzdy);

      const neighAvg = 0.25 * (dem[rPrev][c] + dem[rNext][c] + dem[r][cPrev] + dem[r][cNext]);
      laplacian[r][c] = neighAvg - dem[r][c];
    }
  }

  return { dem, demSmooth, laplacian, slopeMag, slopeX, slopeY };
}

function resolvePythonCommand() {
  if (process.env.PYTHON_BIN && String(process.env.PYTHON_BIN).trim()) {
    return String(process.env.PYTHON_BIN).trim();
  }
  const winVenv = path.join(ROOT_DIR, ".venv", "Scripts", "python.exe");
  if (fs.existsSync(winVenv)) return winVenv;
  const nixVenv = path.join(ROOT_DIR, ".venv", "bin", "python");
  if (fs.existsSync(nixVenv)) return nixVenv;
  return "python";
}

function safeUnlink(filePath) {
  try {
    if (filePath && fs.existsSync(filePath)) fs.unlinkSync(filePath);
  } catch (_) {}
}

function tryPythonInference(Xw, times, gfsFull = null) {
  return new Promise((resolve) => {
    const hasEnsemble = fs.existsSync(ENSEMBLE_WEIGHTS_PATH);
    const hasLegacy = fs.existsSync(MODEL_WEIGHTS_PATH) && fs.existsSync(STATIC_NPZ_PATH);
    if ((!hasEnsemble && !hasLegacy) || !fs.existsSync(PY_INFER_SCRIPT)) {
      resolve(null);
      return;
    }

    const uid = `${process.pid}_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    const tmpIn = path.join(os.tmpdir(), `amachay_py_in_${uid}.json`);
    const tmpOut = path.join(os.tmpdir(), `amachay_py_out_${uid}.json`);

    const payload =
      gfsFull && Array.isArray(gfsFull.Xfull) && Array.isArray(gfsFull.timesFull)
        ? {
            Xw,
            times,
            Xfull: gfsFull.Xfull,
            timesFull: gfsFull.timesFull,
            targetOffset: gfsFull.targetOffset || 0,
            targetLen: gfsFull.targetLen || times.length
          }
        : { Xw, times };

    try {
      fs.writeFileSync(tmpIn, JSON.stringify(payload), "utf8");
    } catch (writeErr) {
      console.warn("[Amachay ML] No se pudo escribir input temporal:", writeErr.message);
      resolve(null);
      return;
    }

    const pyCmd = resolvePythonCommand();
    execFile(
      pyCmd,
      [PY_INFER_SCRIPT, tmpIn, tmpOut],
      { timeout: 90000, maxBuffer: 10 * 1024 * 1024 },
      (err, _stdout, stderr) => {
        try {
          if (err || !fs.existsSync(tmpOut)) {
            console.warn(
              "[Amachay ML] Fallback a motor físico:",
              err ? err.message : "sin archivo de salida",
              stderr ? stderr.trim() : ""
            );
            resolve(null);
            return;
          }
          const result = JSON.parse(fs.readFileSync(tmpOut, "utf8"));
          if (result && Array.isArray(result.Y)) {
            resolve({
              Y: result.Y,
              backend: result.backend || "pytorch_kaggle_weights",
              backendLabel: result.backendLabel || "Modelo PyTorch",
              device: result.device || null
            });
          } else {
            resolve(null);
          }
        } catch (parseErr) {
          console.warn("[Amachay ML] Error leyendo salida Python:", parseErr.message);
          resolve(null);
        } finally {
          safeUnlink(tmpIn);
          safeUnlink(tmpOut);
        }
      }
    );
  });
}

function getEngineStatus() {
  const hasEnsemble = fs.existsSync(ENSEMBLE_WEIGHTS_PATH);
  const hasWeights = fs.existsSync(MODEL_WEIGHTS_PATH);
  const hasStaticNpz = fs.existsSync(STATIC_NPZ_PATH);
  if (hasEnsemble) {
    return {
      ensemblePresent: true,
      pytorchWeightsPresent: hasWeights,
      staticNpzPresent: hasStaticNpz,
      activeBackend: "pytorch_ensemble_v3",
      backendLabel: "Ensamble IA v3 (submission_notebook.ipynb · ThermoUNetV3 + ResNetV2 + CNN/U-Net + Ridge · LB 0.52646)",
      weightsPath: "models/ensemble_v3.pt"
    };
  }
  return {
    ensemblePresent: false,
    pytorchWeightsPresent: hasWeights,
    staticNpzPresent: hasStaticNpz,
    activeBackend: hasWeights && hasStaticNpz ? "pytorch_or_physics_fallback" : "chacraescudo_physics_3k_v1",
    backendLabel:
      hasWeights && hasStaticNpz
        ? "Modelo PyTorch (models/modelo.pt) + Motor Físico DEM"
        : "Motor Super-Resolución Topográfica 3 km (DEM + Ventana 3h GFS)",
    weightsPath: "models/modelo.pt"
  };
}

async function runDownscaling(Xw, times, staticGrid, scenarioId = "live", gfsFull = null) {
  const t0 = performance.now();
  const mapping = buildBilinearMapping(staticGrid);
  const topo = computeTopographicFeatures(staticGrid);
  const H = Xw.length;
  const { rows, cols } = staticGrid;

  const Y27k = new Array(H);
  for (let h = 0; h < H; h++) {
    Y27k[h] = interpolateGfsToWrf(Xw[h][2], mapping);
  }

  const pyRes = await tryPythonInference(Xw, times, gfsFull);
  let Y3k = pyRes ? pyRes.Y : null;
  let usedBackend = pyRes ? pyRes.backend : "topographic_downscaler_3k";
  let usedBackendLabel = pyRes
    ? pyRes.backendLabel
    : "Motor Super-Resolución Topográfica 3 km (DEM + Ventana 3h GFS)";

  if (!Y3k) {
    usedBackend = "topographic_downscaler_3k";
    Y3k = new Array(H);

    for (let h = 0; h < H; h++) {
      const gfsT0 = Y27k[h];
      const gfsTm1 = interpolateGfsToWrf(Xw[h][1], mapping);
      const dt = parseUtcCompact(times[h]);
      const localHour = (dt.getUTCHours() + 19) % 24;

      const isNightCooling = localHour >= 22 || localHour <= 6;
      const isAfternoon = localHour >= 11 && localHour <= 17;
      const nightStrength = isNightCooling
        ? Math.cos((((localHour <= 6 ? localHour + 24 : localHour) - 29) / 8) * (Math.PI / 2))
        : 0;
      const dayStrength = isAfternoon ? Math.sin(((localHour - 10) / 8) * Math.PI) : 0;

      const grid3k = new Array(rows);
      for (let r = 0; r < rows; r++) {
        const rowOut = new Array(cols);
        for (let c = 0; c < cols; c++) {
          const [rh27, t27K, u27, v27] = gfsT0[r][c];
          const [, tPrevK, uPrev, vPrev] = gfsTm1[r][c];

          const dTdt = t27K - tPrevK;
          const dWdt = Math.hypot(u27 - uPrev, v27 - vPrev);
          const elev = topo.dem[r][c];
          const dElev = elev - topo.demSmooth[r][c];
          const valleyDepth = Math.min(450, Math.max(0, topo.laplacian[r][c]));

          // 1. Corrección vertical por gradiente adiabático (-6.5 °C / km) respecto al relieve suavizado de 27 km
          let t3K = t27K - 0.0065 * dElev;

          // En temporales húmedos altoandinos (isoterma 0 °C baja), las cabeceras >= 3,600 m enfrían adicionalmente
          if (scenarioId === "rancha_nevada" && elev >= 3550) {
            t3K -= ((elev - 3300) / 1000) * 6.5;
          } else if (scenarioId === "rancha_nevada" && elev < 3350) {
            // Valles orientales y bajos se mantienen templados (10-18 °C) favoreciendo rancha con RH alta
            t3K += 3.2;
          }

          // 2. Microclima de drenaje catabático nocturno en fondos de valle y pampas cuando cielo está seco
          const drynessFactor = Math.max(0.2, Math.min(1.4, (75 - rh27) / 35));
          if (nightStrength > 0) {
            const coldPool = Math.min(3.8, (valleyDepth / 220) * 1.9 * drynessFactor) * nightStrength;
            const highPampa = elev > 3400 ? ((elev - 3400) / 500) * 1.1 * nightStrength : 0;
            t3K -= coldPool + highPampa + (dTdt < 0 ? 0.25 * Math.abs(dTdt) : 0);
          }

          // 3. Calentamiento solar diferencial en valles interandinos (< 2,900 m) durante la tarde
          if (dayStrength > 0) {
            const valleyWarming = elev < 2900 ? ((2900 - elev) / 700) * 2.6 * dayStrength : 0;
            const ridgeCooling = elev > 4000 ? ((elev - 4000) / 1000) * 1.2 * dayStrength : 0;
            t3K += valleyWarming - ridgeCooling;
          }

          if (scenarioId === "helada_negra" && isNightCooling && elev >= 2500) {
            t3K -= 1.3 * nightStrength;
          } else if (scenarioId === "calor_viento" && isAfternoon && elev < 2900) {
            t3K += 1.0 * dayStrength;
          }

          // 4. Ajuste de Humedad Relativa acoplado a cambio de temperatura + vertiente oriental
          const deltaTC = t3K - t27K;
          const eastCanalization = staticGrid.wrfLons[c] > -77.38 ? 4.5 : 0;
          let rh3 = rh27 - 2.3 * deltaTC + eastCanalization + (elev > 3550 && rh27 > 75 ? 3.5 : 0);
          if (scenarioId === "rancha_nevada") {
            rh3 = Math.max(rh3, 86 + (staticGrid.wrfLons[c] > -77.38 ? 4 : 0));
          }
          rh3 = Math.max(15, Math.min(99.5, rh3));

          // 5. Aceleración orográfica y canalización del viento (U, V)
          const speedBoost = 1 + Math.min(0.85, topo.slopeMag[r][c] * 2.1 + (elev > 3300 ? 0.22 : 0.05));
          const valleyBreeze = dayStrength * 0.9 - nightStrength * 0.5;
          const u3 = u27 * speedBoost - topo.slopeX[r][c] * 2.4 + (dWdt > 0.4 ? 0.3 * Math.sign(u27) : 0);
          const v3 = v27 * speedBoost + valleyBreeze - topo.slopeY[r][c] * 1.8;

          rowOut[c] = [
            Number(rh3.toFixed(2)),
            Number(t3K.toFixed(2)),
            Number(u3.toFixed(2)),
            Number(v3.toFixed(2))
          ];
        }
        grid3k[r] = rowOut;
      }
      Y3k[h] = grid3k;
    }
  }

  const inferenceMs = Math.round(performance.now() - t0);
  return {
    Y3k,
    Y27k,
    inferenceMs,
    usedBackend,
    usedBackendLabel
  };
}

module.exports = {
  runDownscaling,
  getEngineStatus
};