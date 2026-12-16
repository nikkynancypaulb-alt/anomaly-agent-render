let currentDataset = "edge_iiotset";
let currentSensitivity = "balanced";
let currentSamples = [];
let currentFeatures = [];
let isApplyingPreset = false;

function setScenarioStatusLabel(isCustom, scenarioText = "") {
  const statusEl = document.getElementById("sampleScenario");
  if (!statusEl) return;
  statusEl.textContent = isCustom
    ? "Scenario: Custom Input (Manual Values)"
    : `Scenario: ${scenarioText}`;
}

function bindFeatureEditListeners() {
  document.querySelectorAll(".feat-input").forEach((inp) => {
    const onManualEdit = () => {
      if (isApplyingPreset) return;
      const select = document.getElementById("sampleSelect");
      if (select && select.value !== "custom") {
        select.value = "custom";
      }
      setScenarioStatusLabel(true);
    };
    inp.addEventListener("input", onManualEdit);
    inp.addEventListener("change", onManualEdit);
  });
}

function populateScenarioDropdown(samples) {
  const select = document.getElementById("sampleSelect");
  select.innerHTML = "";

  // Always include "Custom Input" for every benchmark
  const customOpt = document.createElement("option");
  customOpt.value = "custom";
  customOpt.textContent = "Custom Input";
  select.appendChild(customOpt);

  samples.forEach((s, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = s.label;
    select.appendChild(opt);
  });
}

async function loadDataset(dsId) {
  currentDataset = dsId;
  document.querySelectorAll(".ds-tab").forEach((btn) => {
    const active = btn.dataset.ds === dsId;
    btn.className = active
      ? "ds-tab px-3.5 py-2 rounded-lg text-sm font-medium border transition bg-emerald-500 text-slate-950 border-emerald-400"
      : "ds-tab px-3.5 py-2 rounded-lg text-sm font-medium border transition bg-slate-800/80 text-slate-300 border-slate-700 hover:border-slate-500";
  });

  const res = await fetch(`/api/datasets/${dsId}`);
  const data = await res.json();

  currentFeatures = data.features || [];
  document.getElementById("dsTitle").textContent = data.name;
  document.getElementById("dsDomain").textContent = data.domain;
  document.getElementById("dsDesc").textContent = data.description;
  document.getElementById("metricAcc").textContent = `${(data.metrics.accuracy * 100).toFixed(1)}%`;
  document.getElementById("metricF1").textContent = `${(data.metrics.f1 * 100).toFixed(1)}%`;
  document.getElementById("metricFar").textContent = `${(data.metrics.far * 100).toFixed(1)}%`;
  document.getElementById("metricZd").textContent = `${(data.metrics.zero_day_recall * 100).toFixed(1)}%`;

  currentSamples = data.samples || [];
  populateScenarioDropdown(currentSamples);

  const select = document.getElementById("sampleSelect");
  if (currentSamples.length > 0) {
    select.value = "0";
    applySample(0);
    await runAnalysis();
  } else {
    select.value = "custom";
    applySample("custom");
  }
}

function renderFeatureGrid(featureEntries) {
  const container = document.getElementById("featureInputs");
  container.innerHTML = "";
  featureEntries.forEach(([feat, val]) => {
    const wrap = document.createElement("div");
    wrap.className = "bg-slate-950 border border-slate-800 rounded-lg p-2";
    wrap.innerHTML = `
      <label class="block text-[11px] text-slate-400 truncate" title="${feat}">${feat}</label>
      <input type="number" step="0.01" min="0" max="1" data-feat="${feat}" value="${val}"
        class="feat-input w-full mt-1 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-white" />
    `;
    container.appendChild(wrap);
  });
  bindFeatureEditListeners();
}

function applySample(selection) {
  if (selection === "custom") {
    const existingInputs = Array.from(document.querySelectorAll(".feat-input"));
    if (existingInputs.length > 0) {
      // Keep whatever values the user already entered or adjusted
      const entries = existingInputs.map((inp) => [inp.dataset.feat, parseFloat(inp.value) || 0.0]);
      isApplyingPreset = true;
      renderFeatureGrid(entries);
      isApplyingPreset = false;
    } else if (currentFeatures.length > 0) {
      const entries = currentFeatures.map((feat) => [feat, 0.1]);
      isApplyingPreset = true;
      renderFeatureGrid(entries);
      isApplyingPreset = false;
    }
    setScenarioStatusLabel(true);
    return;
  }

  const index = parseInt(selection, 10);
  const sample = currentSamples[index];
  if (!sample) return;

  setScenarioStatusLabel(false, sample.scenario);
  isApplyingPreset = true;
  renderFeatureGrid(Object.entries(sample.features));
  isApplyingPreset = false;
}

async function runAnalysis() {
  const features = {};
  document.querySelectorAll(".feat-input").forEach((inp) => {
    features[inp.dataset.feat] = parseFloat(inp.value) || 0.0;
  });

  const btn = document.getElementById("analyzeBtn");
  btn.textContent = "Analyzing Flow...";
  btn.disabled = true;

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset: currentDataset,
        sensitivity_mode: currentSensitivity,
        features,
      }),
    });
    const out = await res.json();
    renderResult(out);
  } finally {
    btn.textContent = "Run Anomaly-Agent Inference";
    btn.disabled = false;
  }
}

function renderResult(out) {
  const isMal = out.prediction === "Malicious";
  const badge = document.getElementById("verdictBadge");
  badge.textContent = isMal ? `MALICIOUS (${out.attack_type})` : "BENIGN";
  badge.className = isMal ? "text-xl font-bold text-rose-400" : "text-xl font-bold text-emerald-400";

  document.getElementById("verdictConf").textContent = `${(out.confidence * 100).toFixed(1)}%`;
  document.getElementById("agentExplanation").textContent = out.explanation;

  const clfGrid = document.getElementById("classifierGrid");
  clfGrid.innerHTML = "";
  Object.entries(out.classifier_votes).forEach(([name, info]) => {
    const card = document.createElement("div");
    card.className = "bg-slate-950 border border-slate-800 rounded-lg p-2.5";
    card.innerHTML = `
      <div class="text-xs font-semibold text-slate-300">${name}</div>
      <div class="text-sm font-bold ${info.prediction === "Benign" ? "text-emerald-400" : "text-amber-300"}">${info.prediction}</div>
      <div class="text-[11px] text-slate-400">Conf: ${(info.confidence * 100).toFixed(1)}%</div>
    `;
    clfGrid.appendChild(card);
  });

  const shapBars = document.getElementById("shapBars");
  shapBars.innerHTML = "";
  const maxAbs = Math.max(...out.shap_features.map((s) => Math.abs(s.shap_value)), 0.05);
  out.shap_features.slice(0, 6).forEach((s) => {
    const pct = Math.min(100, Math.round((Math.abs(s.shap_value) / maxAbs) * 100));
    const positive = s.shap_value >= 0;
    const row = document.createElement("div");
    row.innerHTML = `
      <div class="flex justify-between text-xs mb-1">
        <span class="text-slate-200 font-medium">${s.feature} <span class="text-slate-400">(= ${s.value})</span></span>
        <span class="${positive ? "text-rose-400" : "text-emerald-400"} font-mono">${s.shap_value >= 0 ? "+" : ""}${s.shap_value.toFixed(4)}</span>
      </div>
      <div class="w-full bg-slate-950 h-2 rounded-full overflow-hidden border border-slate-800">
        <div class="h-full ${positive ? "bg-rose-500" : "bg-emerald-500"}" style="width: ${pct}%"></div>
      </div>
    `;
    shapBars.appendChild(row);
  });

  const traceList = document.getElementById("traceList");
  traceList.innerHTML = "";
  out.reasoning_trace.forEach((t) => {
    const li = document.createElement("li");
    li.className = "bg-slate-950 border border-slate-800 rounded-lg p-2.5";
    li.innerHTML = `<span class="text-emerald-400 font-semibold">Step ${t.step} [${t.phase}]:</span> ${t.detail}`;
    traceList.appendChild(li);
  });

  const kbBox = document.getElementById("kbBox");
  kbBox.innerHTML = out.retrieved_knowledge
    .map((k) => `<div><span class="font-semibold text-slate-100">${k.id}:</span> ${k.summary}</div>`)
    .join("");

  const ltmBox = document.getElementById("ltmBox");
  ltmBox.innerHTML = out.memory_matches
    .map((m) => `<div><span class="font-semibold text-slate-100">${m.case_id} (${m.attack_type}):</span> ${m.resolution}</div>`)
    .join("");

  document.getElementById("jsonOutput").textContent = JSON.stringify(out.final_json, null, 2);
}

function renderDeviceCards(devices, isThreat) {
  if (!devices || devices.length === 0) {
    return `<p class="text-xs text-slate-400">No ${isThreat ? "threat" : "safe"} devices detected in this file.</p>`;
  }
  return devices
    .map((d) => {
      const borderClass = isThreat ? "border-rose-500/30" : "border-emerald-500/30";
      const titleClass = isThreat ? "text-rose-300" : "text-emerald-300";
      return `
        <div class="bg-slate-900 border ${borderClass} rounded-lg p-3 space-y-1">
          <div class="flex items-center justify-between">
            <span class="text-xs font-bold ${titleClass}">${d.device_id}</span>
            <span class="text-[11px] font-mono text-slate-300">Peak Risk: ${(d.max_risk_score * 100).toFixed(1)}%</span>
          </div>
          <p class="text-xs text-slate-300">${d.reason}</p>
          <div class="text-[11px] text-slate-400">
            Flows: ${d.flows_analyzed} (Threat: ${d.threat_flows}, Safe: ${d.safe_flows}) •
            ${isThreat ? `Threats: ${d.detected_threats.join(", ")}` : `Top Features: ${d.key_features.join(", ")}`}
          </div>
        </div>
      `;
    })
    .join("");
}

document.getElementById("uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById("trafficFileInput");
  if (!fileInput.files || fileInput.files.length === 0) {
    alert("Please select a CSV, log, or PCAP/text traffic file first.");
    return;
  }

  const btn = document.getElementById("uploadAnalyzeBtn");
  btn.textContent = "Classifying Devices...";
  btn.disabled = true;

  try {
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    fd.append("dataset", currentDataset);
    fd.append("sensitivity_mode", currentSensitivity);

    const res = await fetch("/api/upload-dataset", {
      method: "POST",
      body: fd,
    });
    const data = await res.json();

    const sumEl = document.getElementById("uploadSummary");
    sumEl.textContent = data.summary;
    sumEl.classList.remove("hidden");

    document.getElementById("deviceResultsGrid").classList.remove("hidden");
    document.getElementById("safeCountBadge").textContent = data.safe_count;
    document.getElementById("threatCountBadge").textContent = data.threat_count;
    document.getElementById("safeDevicesList").innerHTML = renderDeviceCards(data.safe_devices, false);
    document.getElementById("threatDevicesList").innerHTML = renderDeviceCards(data.threat_devices, true);
  } finally {
    btn.textContent = "Upload & Classify Devices";
    btn.disabled = false;
  }
});

document.getElementById("downloadSampleCsvBtn").addEventListener("click", () => {
  const header = ["device_id", ...currentFeatures];
  const rows = [
    ["192.168.1.10", "0.20", "0.18", "0.22", "0.15", "0.19", "0.24", "0.21", "0.17"],
    ["192.168.1.11", "0.23", "0.20", "0.19", "0.16", "0.21", "0.22", "0.25", "0.18"],
    ["192.168.1.45", "0.91", "0.86", "0.88", "0.79", "0.65", "0.84", "0.42", "0.77"],
    ["192.168.1.88", "0.85", "0.30", "0.92", "0.83", "0.71", "0.80", "0.31", "0.68"],
  ];
  const csvContent = [header.join(","), ...rows.map((r) => r.join(","))].join("\n");
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${currentDataset}_sample_devices.csv`;
  a.click();
  URL.revokeObjectURL(url);
});

document.querySelectorAll(".ds-tab").forEach((btn) => {
  btn.addEventListener("click", () => loadDataset(btn.dataset.ds));
});

document.getElementById("sampleSelect").addEventListener("change", (e) => {
  if (e.target.value === "custom") {
    applySample("custom");
    return;
  }
  applySample(e.target.value);
  runAnalysis();
});

document.querySelectorAll(".sens-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    currentSensitivity = btn.dataset.mode;
    document.querySelectorAll(".sens-btn").forEach((b) => {
      const active = b.dataset.mode === currentSensitivity;
      b.className = active
        ? "sens-btn px-2 py-2 rounded-lg text-xs font-medium border border-emerald-400 bg-emerald-500/20 text-emerald-300"
        : "sens-btn px-2 py-2 rounded-lg text-xs font-medium border border-slate-700 bg-slate-800 text-slate-300";
    });
    runAnalysis();
  });
});

document.getElementById("analyzeBtn").addEventListener("click", runAnalysis);

window.addEventListener("DOMContentLoaded", () => {
  loadDataset("edge_iiotset");
});
