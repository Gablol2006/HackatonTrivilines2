"use strict";

const assert = require("assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { createAppServer } = require("./server");

async function runTests() {
  const tmpStorage = path.join(os.tmpdir(), `chacraescudo_test_${Date.now()}.json`);
  const seed = fs.readFileSync(path.resolve(__dirname, "storage", "chacras.json"), "utf8");
  fs.writeFileSync(tmpStorage, seed, "utf8");

  const { server } = createAppServer({ storagePath: tmpStorage });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port;
  const baseUrl = `http://127.0.0.1:${port}`;

  try {
    // 1. Static assets
    for (const p of ["/", "/styles.css", "/app.js", "/onboarding.js", "/vendor/leaflet/leaflet.js", "/vendor/leaflet/leaflet.css"]) {
      const res = await fetch(`${baseUrl}${p}`);
      assert.strictEqual(res.status, 200, `Expected 200 for ${p}`);
      const txt = await res.text();
      assert(txt.length > 100, `Empty body for ${p}`);
    }

    // 2. Meta
    const metaRes = await fetch(`${baseUrl}/api/meta`);
    assert.strictEqual(metaRes.status, 200);
    const meta = await metaRes.json();
    assert.strictEqual(meta.grid.rows, 70);
    assert.strictEqual(meta.grid.cols, 35);
    assert.strictEqual(meta.crops.length, 9);
    assert.strictEqual(meta.presets.length, 6);

    const presetsById = Object.fromEntries(meta.presets.map((p) => [p.id, p]));

    // 3. CRUD Chacras + Persistencia en disco
    const list1 = await (await fetch(`${baseUrl}/api/chacras`)).json();
    assert(list1.chacras.length >= 1);

    const createRes = await fetch(`${baseUrl}/api/chacras`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        nombre: "Parcela Test",
        agricultor: "Tester PUCP",
        row: presetsById.carhuaz.row,
        col: presetsById.carhuaz.col,
        crops: [{ cropId: "fresa", etapa: "Cosecha", cobertura: "campo_abierto", customThresholds: null }]
      })
    });
    assert.strictEqual(createRes.status, 201);
    const created = await createRes.json();
    const newId = created.chacra.id;

    // Modificar umbral
    const putRes = await fetch(`${baseUrl}/api/chacras/${encodeURIComponent(newId)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        crops: [{ cropId: "fresa", etapa: "Cosecha", cobertura: "microtunel", customThresholds: { tmin_c: -2.0, tmax_c: 29.0, rh_max: 86, rh_horas: 5, viento_max: 8.0 } }]
      })
    });
    assert.strictEqual(putRes.status, 200);
    const persisted = JSON.parse(fs.readFileSync(tmpStorage, "utf8"));
    const savedFarm = persisted.find((f) => f.id === newId);
    assert(savedFarm && savedFarm.crops[0].customThresholds.tmin_c === -2.0, "Custom threshold did not persist");

    // Registrar acción en campo
    const actRes = await fetch(`${baseUrl}/api/chacras/${encodeURIComponent(newId)}/acciones`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ detalle: "Microtúnel cerrado" })
    });
    assert.strictEqual(actRes.status, 201);

    // Eliminar chacra de prueba
    const delRes = await fetch(`${baseUrl}/api/chacras/${encodeURIComponent(newId)}`, { method: "DELETE" });
    assert.strictEqual(delRes.status, 200);

    // 4. Pronósticos y detección de los 5 riesgos
    // 4a. Helada (Catac / Recuay en escenario helada_negra)
    const evHelada = await (
      await fetch(`${baseUrl}/api/evaluar`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario: "helada_negra",
          horas: 48,
          row: presetsById.catac_recuay.row,
          col: presetsById.catac_recuay.col,
          crops: [{ cropId: "papa" }]
        })
      })
    ).json();
    const heladaRisk = evHelada.evaluation.cropsEvaluated[0].riesgos.helada;
    assert(heladaRisk.nivel === "rojo" || heladaRisk.nivel === "ambar", `Expected helada alert, got ${heladaRisk.nivel}`);

    // 4b. Calor + Viento (Caraz en escenario calor_viento)
    const evCalorViento = await (
      await fetch(`${baseUrl}/api/evaluar`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario: "calor_viento",
          horas: 48,
          row: presetsById.caraz.row,
          col: presetsById.caraz.col,
          crops: [{ cropId: "lechuga" }, { cropId: "maiz_choclo" }]
        })
      })
    ).json();
    const calorRisk = evCalorViento.evaluation.cropsEvaluated[0].riesgos.calor;
    const vientoRisk = evCalorViento.evaluation.cropsEvaluated[1].riesgos.viento;
    assert(calorRisk.nivel === "rojo" || calorRisk.nivel === "ambar", `Expected calor alert, got ${calorRisk.nivel}`);
    assert(vientoRisk.nivel === "rojo" || vientoRisk.nivel === "ambar", `Expected viento alert, got ${vientoRisk.nivel}`);

    // 4c. Rancha (Chavín en escenario rancha_nevada)
    const evRancha = await (
      await fetch(`${baseUrl}/api/evaluar`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario: "rancha_nevada",
          horas: 48,
          row: presetsById.chavin.row,
          col: presetsById.chavin.col,
          crops: [{ cropId: "papa" }]
        })
      })
    ).json();
    const ranchaRisk = evRancha.evaluation.cropsEvaluated[0].riesgos.rancha;
    assert(ranchaRisk.nivel === "rojo" || ranchaRisk.nivel === "ambar", `Expected rancha alert, got ${ranchaRisk.nivel}`);

    // 4d. Nevada > 3,600 m (Olleros Alto en escenario rancha_nevada)
    const evNevada = await (
      await fetch(`${baseUrl}/api/evaluar`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario: "rancha_nevada",
          horas: 48,
          row: presetsById.olleros_alto.row,
          col: presetsById.olleros_alto.col,
          crops: [{ cropId: "papa" }]
        })
      })
    ).json();
    const nevadaRisk = evNevada.evaluation.cropsEvaluated[0].riesgos.nevada;
    assert(nevadaRisk.nivel === "rojo" || nevadaRisk.nivel === "ambar", `Expected nevada alert, got ${nevadaRisk.nivel}`);

    // 4e. Verificar temperatura realista de golpe de calor en Caraz (26-34.5 °C)
    const carazMax = evCalorViento.evaluation.summary.tMax3k;
    assert(carazMax >= 26 && carazMax <= 34.5, `Expected realistic Caraz T_max (26..34.5), got ${carazMax}`);

    // 4f. Verificar efecto real de Cobertura (microtúnel baja tmin_c en 2.5 °C) y priorización más temprana
    const evCob = await (
      await fetch(`${baseUrl}/api/evaluar`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario: "helada_negra",
          horas: 48,
          row: presetsById.carhuaz.row,
          col: presetsById.carhuaz.col,
          crops: [
            { cropId: "palto", cobertura: "campo_abierto" },
            { cropId: "fresa", cobertura: "microtunel" },
            { cropId: "haba", cobertura: "campo_abierto" }
          ]
        })
      })
    ).json();
    const fresaEval = evCob.evaluation.cropsEvaluated.find((c) => c.cropId === "fresa");
    assert.strictEqual(fresaEval.thresholds.tmin_c, -1.5, `Expected fresa microtunel tmin_c = -1.5, got ${fresaEval.thresholds.tmin_c}`);
    const redIdxs = evCob.evaluation.cropsEvaluated
      .filter((c) => c.riesgoPrincipal && c.riesgoPrincipal.nivel === "rojo")
      .map((c) => c.riesgoPrincipal.horaInicioIdx);
    if (redIdxs.length > 0) {
      assert.strictEqual(
        evCob.evaluation.summary.anticipationHours,
        Math.min(...redIdxs),
        "anticipationHours must match earliest red alert"
      );
    }

    // 5. Endpoint pronóstico mapa y demSmooth
    const pronRes = await fetch(`${baseUrl}/api/pronostico?scenario=helada_negra&horas=24`);
    assert.strictEqual(pronRes.status, 200);
    const pron = await pronRes.json();
    assert.strictEqual(pron.maps.layers3k.tmin.length, 70);
    assert.strictEqual(pron.maps.layers3k.tmin[0].length, 35);
    assert.strictEqual(pron.maps.demSmooth.length, 70);
    assert.strictEqual(pron.maps.demSmooth[0].length, 35);

    // 6. Endpoints de geolocalización y validación de dominio 3 km
    const geoIn = await (await fetch(`${baseUrl}/api/geo/resolver?lat=-9.28&lon=-77.64`)).json();
    assert.strictEqual(geoIn.inDomain, true, "Carhuaz debe estar dentro del dominio 3 km");
    assert(Array.isArray(geoIn.cellBounds) && geoIn.cellBounds.length === 2);

    const geoOut = await (await fetch(`${baseUrl}/api/geo/resolver?lat=-12.046&lon=-77.042`)).json();
    assert.strictEqual(geoOut.inDomain, false, "Lima debe marcarse fuera del dominio 3 km");

    const badFarmRes = await fetch(`${baseUrl}/api/chacras`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ nombre: "Fuera", lat: -12.046, lon: -77.042 })
    });
    assert.strictEqual(badFarmRes.status, 400, "Debe rechazar chacra fuera del dominio 3 km");

    console.log("ALL TESTS PASSED");
    console.log({
      helada: `${heladaRisk.nivel} (${heladaRisk.subtipo}, ${heladaRisk.valorExtremo})`,
      calor: `${calorRisk.nivel} (${calorRisk.valorExtremo})`,
      viento: `${vientoRisk.nivel} (${vientoRisk.valorExtremo})`,
      rancha: `${ranchaRisk.nivel} (${ranchaRisk.subtipo}, ${ranchaRisk.valorExtremo})`,
      nevada: `${nevadaRisk.nivel} (${nevadaRisk.subtipo}, ${nevadaRisk.valorExtremo})`,
      inferenceMs: pron.inferenceMs
    });
  } finally {
    server.close();
    if (fs.existsSync(tmpStorage)) fs.unlinkSync(tmpStorage);
  }
}

runTests().catch((err) => {
  console.error("TEST FAILED:", err);
  process.exit(1);
});