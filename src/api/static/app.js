"use strict";

const state = {
  metadata: null,
  snapshot: null,
  drift: null,
};

function renderStateBanner(container, type, message, onRetry = null) {
  const cssClass = type === "error" ? "state-error" : type === "loading" ? "state-loading" : "state-empty";
  container.innerHTML = "";
  const box = document.createElement("div");
  box.className = `state-banner ${cssClass}`;
  const span = document.createElement("span");
  span.textContent = message;
  box.appendChild(span);

  if (onRetry) {
    const btn = document.createElement("button");
    btn.className = "btn btn-secondary";
    btn.textContent = "Reintentar";
    btn.addEventListener("click", onRetry);
    box.appendChild(btn);
  }
  container.appendChild(box);
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

function renderHealth(health) {
  const badge = document.getElementById("health-badge");
  const ok = health.status === "OK" && health.integridad_sha256_ok;
  badge.className = `badge ${ok ? "badge-success" : "badge-danger"}`;
  badge.textContent = `${health.status} · ${health.modelo_clasificacion} (${health.region_objetivo}) · SHA256 ${ok ? "OK" : "FAIL"}`;
}

function renderKpis(meta, snapshot) {
  const container = document.getElementById("kpi-container");
  const ev = meta.evidencia;
  const testM = ev.metricas_test_clasificacion;
  const regM = ev.metricas_test_regresion;
  const items = [
    {
      label: "Campeón Clasificación",
      value: ev.campeon_clasificacion,
      hint: `AP Test: ${testM.AP.toFixed(3)} | ROC-AUC: ${testM.ROC_AUC.toFixed(3)}`,
    },
    {
      label: "Campeón Regresión Z",
      value: ev.campeon_regresion,
      hint: `Skill vs Clim: ${(regM.skill_test * 100).toFixed(1)}% | r=${regM.corr_test.toFixed(3)}`,
    },
    {
      label: "Latencia Local p95",
      value: `${ev.p95_latencia_ms.toFixed(2)} ms`,
      hint: `Umbral alerta: ${meta.contract.umbral_alerta}`,
    },
    {
      label: "Celdas en Alerta / BFS",
      value: snapshot ? `${snapshot.total_alertas_rojas} / ${snapshot.propagacion_bfs.total_nodos_alcanzados}` : "--",
      hint: snapshot ? `Escenario ${snapshot.fecha_observada} (${snapshot.modo_foco})` : "Ejecuta evaluación",
    },
  ];

  container.innerHTML = items
    .map(
      (it) => `
      <article class="card">
        <div class="kpi-label">${it.label}</div>
        <div class="kpi-value" title="${it.value}">${it.value}</div>
        <div class="kpi-hint">${it.hint}</div>
      </article>`
    )
    .join("");
}

function renderSpatialMap(allCells, snapshot) {
  const svg = document.getElementById("map-svg");
  const predMap = new Map((snapshot?.predicciones || []).map((p) => [p.celda, p]));
  const bfsMap = new Map((snapshot?.propagacion_bfs?.nodos || []).map((n) => [n.celda, n]));

  const nodesSvg = allCells
    .map((c) => {
      const pred = predMap.get(c.celda);
      const bfs = bfsMap.get(c.celda);
      let fill = "#1e293b";
      if (pred) {
        if (pred.nivel_alerta === "ALERTA_ROJA") fill = "#ef4444";
        else if (pred.nivel_alerta === "VIGILANCIA") fill = "#f59e0b";
        else fill = "#10b981";
      }
      const stroke = bfs ? "#38bdf8" : "#0f172a";
      const strokeWidth = bfs ? "0.18" : "0.05";
      // Invertimos latitud para que el norte quede arriba en el sistema SVG
      const y = -c.latitud - 19.0;
      const x = c.longitud;
      const tip = `Celda ${c.celda} (${c.region}) | prob=${pred ? pred.probabilidad_extremo : "N/A"} | BFS=${bfs ? "Nivel " + bfs.nivel_bfs : "No"}`;
      return `<rect x="${x - 0.45}" y="${y - 0.45}" width="0.9" height="0.9" fill="${fill}" stroke="${stroke}" stroke-width="${strokeWidth}"><title>${tip}</title></rect>`;
    })
    .join("");

  svg.setAttribute("viewBox", "-82.5 -19.5 15 20");
  svg.innerHTML = nodesSvg;
  const badgeFocos = document.getElementById("badge-focos");
  badgeFocos.textContent = snapshot ? `${snapshot.propagacion_bfs.celdas_foco.length} foco(s)` : "Sin escenario";
}

function renderBfsTree(snapshot) {
  const container = document.getElementById("bfs-tree-container");
  const totalBadge = document.getElementById("badge-bfs-total");

  if (!snapshot || !snapshot.propagacion_bfs) {
    totalBadge.textContent = "0 nodos";
    renderStateBanner(container, "empty", "No hay resultados BFS todavía. Selecciona una fecha y ejecuta la evaluación.");
    return;
  }

  const bfs = snapshot.propagacion_bfs;
  totalBadge.textContent = `${bfs.total_nodos_alcanzados} nodos alcanzados`;

  function buildNodeHtml(node) {
    const childrenHtml = (node.hijos || []).map(buildNodeHtml).join("");
    return `
      <div class="bfs-node">
        <strong>Nivel ${node.nivel_bfs} · Celda #${node.celda}</strong>
        (${node.latitud}, ${node.longitud}) [${node.region}] — Riesgo propagado: <strong>${(node.riesgo_propagado * 100).toFixed(1)}%</strong>
        ${childrenHtml ? `<div class="bfs-children">${childrenHtml}</div>` : ""}
      </div>`;
  }

  const macroHtml = (bfs.arbol_jerarquico.macroregiones || [])
    .map(
      (m) => `
      <div class="bfs-node">
        <strong>Macroregión: ${m.etiqueta}</strong>
        <div class="bfs-children">${m.focos.map(buildNodeHtml).join("")}</div>
      </div>`
    )
    .join("");

  container.innerHTML = macroHtml;
}

function renderModelsTable(comparacion) {
  const container = document.getElementById("models-table-container");
  if (!comparacion || comparacion.length === 0) {
    renderStateBanner(container, "empty", "No se encontraron métricas comparativas de modelos.");
    return;
  }
  const rows = comparacion
    .map(
      (r) => `
      <tr>
        <td title="${r.modelo}">${r.modelo}</td>
        <td>${Number(r.ap_val).toFixed(3)}</td>
        <td>${Number(r.ap_test).toFixed(3)}</td>
        <td>${Number(r.roc_auc_test).toFixed(3)}</td>
        <td>${Number(r.f1_test).toFixed(3)}</td>
        <td>${Number(r.umbral).toFixed(2)}</td>
        <td>${(Number(r.tasa_alertas_test) * 100).toFixed(1)}%</td>
      </tr>`
    )
    .join("");
  container.innerHTML = `
    <table class="data-table">
      <thead>
        <tr><th>Modelo</th><th>AP Val</th><th>AP Test</th><th>AUC Test</th><th>F1 Test</th><th>Umbral</th><th>% Alertas</th></tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>`;
}

function renderDrift(drift) {
  const container = document.getElementById("drift-container");
  const badge = document.getElementById("badge-drift-status");
  if (!drift) {
    renderStateBanner(container, "empty", "Pulsa 'Auditar Deriva PSI' para inspeccionar estabilidad de datos.");
    return;
  }
  const cls = drift.estado_global === "ESTABLE" ? "badge-success" : drift.estado_global === "DERIVA_MODERADA" ? "badge-warning" : "badge-danger";
  badge.className = `badge ${cls}`;
  badge.textContent = `${drift.estado_global} (PSI max=${drift.psi_maximo})`;

  const rows = drift.variables
    .map(
      (v) => `
      <tr>
        <td>${v.variable}</td>
        <td>${v.psi.toFixed(4)}</td>
        <td>${v.estado}</td>
      </tr>`
    )
    .join("");
  container.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Variable</th><th>PSI (${drift.periodo_evaluado})</th><th>Estado</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

async function runScenarioEvaluation() {
  const banner = document.getElementById("global-state-container");
  const fecha = document.getElementById("select-fecha").value;
  const region = document.getElementById("select-region").value;
  const depth = Number(document.getElementById("input-bfs-depth").value || 3);

  renderStateBanner(banner, "loading", `Evaluando escenario ${fecha} en ${region} con propagación BFS (profundidad=${depth})...`);
  try {
    const snap = await fetchJson("/api/v1/alerts/snapshot-bfs", {
      method: "POST",
      body: JSON.stringify({ fecha_observada: fecha, region, profundidad_bfs: depth }),
    });
    state.snapshot = snap;
    banner.innerHTML = "";
    renderKpis(state.metadata, snap);
    renderSpatialMap(state.metadata.celdas, snap);
    renderBfsTree(snap);
  } catch (err) {
    renderStateBanner(banner, "error", `Error al evaluar escenario: ${err.message}`, runScenarioEvaluation);
  }
}

async function runDriftAudit() {
  const container = document.getElementById("drift-container");
  renderStateBanner(container, "loading", "Calculando PSI respecto a referencia de entrenamiento...");
  try {
    const drift = await fetchJson("/api/v1/monitoring/drift?anio_inicio=2017&anio_fin=2025");
    state.drift = drift;
    renderDrift(drift);
  } catch (err) {
    renderStateBanner(container, "error", `Error auditando deriva: ${err.message}`, runDriftAudit);
  }
}

async function bootstrap() {
  const banner = document.getElementById("global-state-container");
  renderStateBanner(banner, "loading", "Cargando contrato MLOps y metadata del sistema...");
  try {
    const [health, meta] = await Promise.all([fetchJson("/health"), fetchJson("/api/v1/metadata")]);
    state.metadata = meta;
    renderHealth(health);
    renderModelsTable(meta.comparacion_modelos);

    const selectFecha = document.getElementById("select-fecha");
    const fechas = meta.fechas_disponibles || [];
    selectFecha.innerHTML = fechas
      .slice()
      .reverse()
      .map((f) => `<option value="${f}">${f}</option>`)
      .join("");
    if (fechas.includes("2023-02-01")) {
      selectFecha.value = "2023-02-01";
    }

    banner.innerHTML = "";
    renderKpis(meta, null);
    renderSpatialMap(meta.celdas, null);
    renderBfsTree(null);
    await Promise.all([runScenarioEvaluation(), runDriftAudit()]);
  } catch (err) {
    renderStateBanner(banner, "error", `No se pudo inicializar el dashboard: ${err.message}`, bootstrap);
  }
}

document.getElementById("btn-evaluar").addEventListener("click", runScenarioEvaluation);
document.getElementById("btn-drift").addEventListener("click", runDriftAudit);
window.addEventListener("DOMContentLoaded", bootstrap);
