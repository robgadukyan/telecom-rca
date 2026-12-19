const caseSelect = document.querySelector("#scenario");
const ticket = document.querySelector("#ticket");
const button = document.querySelector("#analyze");
const alertBox = document.querySelector("#alert");
let selectedCase = null;
let pageOffset = 0;
let totalCases = 0;
const pageSize = 100;

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || data.error || `Request failed (${response.status})`);
  return data;
}

function showError(message) {
  alertBox.textContent = message;
  alertBox.hidden = false;
}

function hideError() {
  alertBox.hidden = true;
  alertBox.textContent = "";
}

function renderChart(series) {
  const chart = document.querySelector("#chart");
  const names = Object.keys(series);
  const width = 900;
  const height = 175;
  const padding = { left: 28, right: 12, top: 12, bottom: 24 };
  const colors = ["#3974bd", "#68a6d8", "#8ec6c0", "#9eaad0", "#b4bfd1"];
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;
  const x = (i, length) => padding.left + (i / (length - 1)) * plotWidth;
  let svg = `<svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">`;
  for (let i = 0; i <= 4; i += 1) {
    const yy = padding.top + (i / 4) * plotHeight;
    svg += `<line x1="${padding.left}" y1="${yy}" x2="${width - padding.right}" y2="${yy}" stroke="#edf0f5" />`;
  }
  names.forEach((name, channelIndex) => {
    const values = series[name];
    const lo = Math.min(...values);
    const span = Math.max(...values) - lo || 1;
    const points = values.map((value, i) => {
      const y = padding.top + (1 - (value - lo) / span) * plotHeight;
      return `${x(i, values.length)},${y}`;
    }).join(" ");
    svg += `<polyline fill="none" stroke="${colors[channelIndex % colors.length]}" stroke-width="2" stroke-linejoin="round" points="${points}" />`;
  });
  chart.innerHTML = `${svg}</svg>`;
  document.querySelector("#chart-legend").innerHTML = names.map((name, i) =>
    `<span><i style="background:${colors[i % colors.length]}"></i>${name}</span>`
  ).join("");
}

function renderEvidence(items) {
  document.querySelector("#evidence").innerHTML = items.map((item) => {
    const score = Math.max(0, Math.min(1, item.implicated));
    return `
      <div class="evidence-row">
        <label>${item.channel}</label>
        <div class="bar"><div style="width:${Math.round(score * 100)}%"></div></div>
        <small>${Math.round(score * 100)}%</small>
      </div>
    `;
  }).join("");
}

function renderMatches(matches) {
  document.querySelector("#matches").innerHTML = matches.map((item, index) => `
    <div class="match">
      <div class="rank">${String(index + 1).padStart(2, "0")}</div>
      <div>
        <strong>#${item.uid} · ${item.cause}</strong>
        <span>${item.description || `${item.zone || "Unknown zone"} · ${item.application}`}</span>
      </div>
      <div class="match-score">${Math.round(item.similarity * 100)}%</div>
    </div>
  `).join("");
}

function render(data) {
  const analysis = data.analysis;
  document.querySelector("#primary-cause").textContent = analysis.hypotheses[0].cause;
  document.querySelector("#confidence").textContent = `${Math.round(analysis.confidence * 100)}%`;
  document.querySelector("#action-label").textContent = `Operator action: ${analysis.action}`;
  document.querySelector("#explanation").textContent = analysis.explanation;
  document.querySelector("#remediation").textContent =
    analysis.remediation.resolution || "No remediation ticket was available for this diagnosis.";
  renderChart(data.chart);
  renderEvidence(analysis.key_channels);
  renderMatches(analysis.retrieved_cases);
}

async function selectCase() {
  selectedCase = await request(`/api/demo/cases/${caseSelect.value}`);
  ticket.value = selectedCase.description || "";
  hideError();
  render(selectedCase);
}

async function analyze() {
  if (!selectedCase) return;
  button.disabled = true;
  button.firstChild.textContent = "Analyzing incident ";
  hideError();
  try {
    const data = await request("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        window: selectedCase.window,
        context: selectedCase.context,
        description: ticket.value,
      }),
    });
    render(data);
  } catch (error) {
    showError(error.message);
  } finally {
    button.disabled = false;
    button.firstChild.textContent = "Analyze incident ";
  }
}

async function loadCases() {
  try {
    const data = await request(`/api/demo/cases?limit=${pageSize}&offset=${pageOffset}`);
    totalCases = data.total;
    caseSelect.replaceChildren();
    data.items.forEach((item) => {
      const option = document.createElement("option");
      option.value = item.uid;
      option.textContent = `#${item.uid} · ${item.zone || "unknown zone"} · ${item.application}`;
      caseSelect.append(option);
    });
    if (!data.items.length) throw new Error("The trained demo fold contains no held-out cases.");
    document.querySelector("#case-count").textContent = totalCases;
    const first = pageOffset + 1;
    const last = Math.min(pageOffset + data.items.length, totalCases);
    document.querySelector("#case-page").textContent = `${first}–${last} of ${totalCases}`;
    document.querySelector("#previous-page").disabled = pageOffset === 0;
    document.querySelector("#next-page").disabled = last >= totalCases;
    await selectCase();
  } catch (error) {
    showError(error.message);
  }
}

async function checkHealth() {
  try {
    const health = await request("/api/health");
    const status = document.querySelector("#memory-status");
    const label = document.querySelector("#memory-label");
    status.classList.toggle("offline", health.status !== "ready");
    label.textContent = health.status === "ready" ? "Case memory online" : "Model training required";
  } catch (error) {
    showError(error.message);
  }
}

caseSelect.addEventListener("change", () => selectCase().catch((error) => showError(error.message)));
document.querySelector("#previous-page").addEventListener("click", () => {
  pageOffset = Math.max(0, pageOffset - pageSize);
  loadCases();
});
document.querySelector("#next-page").addEventListener("click", () => {
  if (pageOffset + pageSize < totalCases) {
    pageOffset += pageSize;
    loadCases();
  }
});
button.addEventListener("click", analyze);
checkHealth();
loadCases();
