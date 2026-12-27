(() => {
  const state = {
    streamEvents: [],
    batchResults: [],
    batchFilter: "ALL",
    streamTimer: null,
    streaming: false,
  };

  // DOM refs
  const engineStatus = document.getElementById("engineStatus");
  const kpiTotal = document.getElementById("kpiTotal");
  const kpiApproved = document.getElementById("kpiApproved");
  const kpiReviewed = document.getElementById("kpiReviewed");
  const kpiBlocked = document.getElementById("kpiBlocked");
  const kpiAvgRisk = document.getElementById("kpiAvgRisk");

  const streamTableBody = document.getElementById("streamTableBody");
  const btnToggleStream = document.getElementById("btnToggleStream");
  const riskChart = document.getElementById("riskChart");

  const csvDropzone = document.getElementById("csvDropzone");
  const csvFileInput = document.getElementById("csvFileInput");
  const batchMeta = document.getElementById("batchMeta");
  const batchSummaryText = document.getElementById("batchSummaryText");
  const batchTableBody = document.getElementById("batchTableBody");
  const btnExportCsv = document.getElementById("btnExportCsv");

  const singleForm = document.getElementById("singleForm");
  const singleResultContent = document.getElementById("singleResultContent");

  const drawer = document.getElementById("detailDrawer");
  const drawerBackdrop = document.getElementById("drawerBackdrop");
  const drawerTxId = document.getElementById("drawerTxId");
  const drawerTitle = document.getElementById("drawerTitle");
  const drawerBody = document.getElementById("drawerBody");

  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => {
        t.classList.remove("active");
        t.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      document.getElementById(`panel-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "stream") drawRiskChart();
    });
  });

  // Health check
  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      engineStatus.textContent = `Engine: Online (${data.model.training_samples} train samples)`;
      engineStatus.classList.remove("pill-muted");
      engineStatus.classList.add("pill-ok");
    } catch {
      engineStatus.textContent = "Engine: Offline";
    }
  }

  function updateKPIs(items) {
    const total = items.length;
    const approved = items.filter((e) => e.decision === "APPROVE").length;
    const reviewed = items.filter((e) => e.decision === "REVIEW").length;
    const blocked = items.filter((e) => e.decision === "BLOCK").length;
    const avg = total ? (items.reduce((s, e) => s + e.risk_score, 0) / total).toFixed(1) : "0.0";
    kpiTotal.textContent = total;
    kpiApproved.textContent = approved;
    kpiReviewed.textContent = reviewed;
    kpiBlocked.textContent = blocked;
    kpiAvgRisk.textContent = avg;
  }

  function decisionColor(decision) {
    if (decision === "BLOCK") return "#ef4444";
    if (decision === "REVIEW") return "#f59e0b";
    return "#10b981";
  }

  function renderTableRow(ev) {
    const tx = ev.transaction;
    const geo = tx.country_mismatch ? `${tx.billing_country} → ${tx.ip_country}` : tx.billing_country;
    const reason = (ev.summary_reasons && ev.summary_reasons[0]) || "Normal baseline";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${tx.transaction_id}</strong></td>
      <td>${tx.merchant}<div class="muted">${tx.merchant_category}</div></td>
      <td>$${Number(tx.amount).toFixed(2)}</td>
      <td>${geo}${tx.country_mismatch ? ' <span class="text-block">●</span>' : ""}</td>
      <td class="muted">${ev.breakdown.rules_score} / ${ev.breakdown.anomaly_score} / ${ev.breakdown.ml_score}</td>
      <td><span class="score-pill" style="color:${decisionColor(ev.decision)}">${ev.risk_score}</span></td>
      <td><span class="badge badge-${ev.decision}">${ev.decision}</span></td>
      <td>${reason}</td>
    `;
    tr.addEventListener("click", () => openDrawer(ev));
    return tr;
  }

  function renderStreamTable() {
    streamTableBody.innerHTML = "";
    if (!state.streamEvents.length) {
      streamTableBody.innerHTML = `<tr class="empty-row"><td colspan="8">Click <strong>Start Stream</strong> or inject a transaction to begin live scoring.</td></tr>`;
      return;
    }
    state.streamEvents.slice(0, 50).forEach((ev) => streamTableBody.appendChild(renderTableRow(ev)));
    updateKPIs(state.streamEvents);
    drawRiskChart();
  }

  function drawRiskChart() {
    const ctx = riskChart.getContext("2d");
    const w = riskChart.width;
    const h = riskChart.height;
    ctx.clearRect(0, 0, w, h);

    // Threshold bands
    const y70 = h - (70 / 100) * (h - 24) - 12;
    const y40 = h - (40 / 100) * (h - 24) - 12;

    ctx.strokeStyle = "rgba(239,68,68,0.35)";
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(0, y70);
    ctx.lineTo(w, y70);
    ctx.stroke();

    ctx.strokeStyle = "rgba(245,158,11,0.35)";
    ctx.beginPath();
    ctx.moveTo(0, y40);
    ctx.lineTo(w, y40);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#64748b";
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillText("70 (Block)", 8, y70 - 4);
    ctx.fillText("40 (Review)", 8, y40 - 4);

    const pts = state.streamEvents.slice(0, 40).reverse();
    if (!pts.length) return;

    const stepX = pts.length > 1 ? (w - 40) / (pts.length - 1) : 0;

    ctx.strokeStyle = "#3b82f6";
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((ev, i) => {
      const x = 20 + i * stepX;
      const y = h - (ev.risk_score / 100) * (h - 24) - 12;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    pts.forEach((ev, i) => {
      const x = 20 + i * stepX;
      const y = h - (ev.risk_score / 100) * (h - 24) - 12;
      ctx.fillStyle = decisionColor(ev.decision);
      ctx.beginPath();
      ctx.arc(x, y, 4.5, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  async function fetchStreamEvent(bias = "normal") {
    try {
      const res = await fetch(`/api/stream/next?bias=${encodeURIComponent(bias)}`);
      const ev = await res.json();
      state.streamEvents.unshift(ev);
      if (state.streamEvents.length > 100) state.streamEvents.pop();
      renderStreamTable();
    } catch (err) {
      console.error("Stream fetch failed", err);
    }
  }

  btnToggleStream.addEventListener("click", () => {
    state.streaming = !state.streaming;
    if (state.streaming) {
      btnToggleStream.textContent = "Pause Stream";
      fetchStreamEvent("normal");
      state.streamTimer = setInterval(() => fetchStreamEvent("normal"), 1800);
    } else {
      btnToggleStream.textContent = "Start Stream";
      clearInterval(state.streamTimer);
    }
  });

  document.getElementById("btnInjectFraud").addEventListener("click", () => fetchStreamEvent("fraud"));
  document.getElementById("btnInjectLegit").addEventListener("click", () => fetchStreamEvent("legit"));
  document.getElementById("btnClearStream").addEventListener("click", () => {
    state.streamEvents = [];
    renderStreamTable();
  });

  // CSV Batch Upload
  async function uploadCsvFile(file) {
    const formData = new FormData();
    formData.append("file", file);
    batchTableBody.innerHTML = `<tr class="empty-row"><td colspan="8">Scoring ${file.name}...</td></tr>`;
    try {
      const res = await fetch("/api/batch", { method: "POST", body: formData });
      if (!res.ok) {
        const err = await res.json();
        batchTableBody.innerHTML = `<tr class="empty-row"><td colspan="8">${err.detail || "Upload failed."}</td></tr>`;
        return;
      }
      const data = await res.json();
      state.batchResults = data.results || [];
      state.batchFilter = "ALL";
      document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c.dataset.filter === "ALL"));
      batchMeta.classList.remove("hidden");
      const s = data.summary;
      batchSummaryText.textContent = `${data.filename}: ${s.total} rows · ${s.blocked} blocked · ${s.reviewed} review · ${s.approved} approved · Avg risk ${s.avg_risk}`;
      btnExportCsv.disabled = !state.batchResults.length;
      renderBatchTable();
      updateKPIs(state.batchResults);
    } catch {
      batchTableBody.innerHTML = `<tr class="empty-row"><td colspan="8">Network error while scoring CSV.</td></tr>`;
    }
  }

  function renderBatchTable() {
    batchTableBody.innerHTML = "";
    const filtered = state.batchResults.filter((r) => state.batchFilter === "ALL" || r.decision === state.batchFilter);
    if (!filtered.length) {
      batchTableBody.innerHTML = `<tr class="empty-row"><td colspan="8">No matching transactions for this filter.</td></tr>`;
      return;
    }
    filtered.forEach((ev) => batchTableBody.appendChild(renderTableRow(ev)));
  }

  csvFileInput.addEventListener("change", (e) => {
    if (e.target.files[0]) uploadCsvFile(e.target.files[0]);
  });

  ["dragover", "dragenter"].forEach((evName) => {
    csvDropzone.addEventListener(evName, (e) => {
      e.preventDefault();
      csvDropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evName) => {
    csvDropzone.addEventListener(evName, (e) => {
      e.preventDefault();
      csvDropzone.classList.remove("dragover");
    });
  });
  csvDropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files[0]) uploadCsvFile(e.dataTransfer.files[0]);
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      state.batchFilter = chip.dataset.filter;
      document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c === chip));
      renderBatchTable();
    });
  });

  btnExportCsv.addEventListener("click", () => {
    const header = ["transaction_id", "merchant_category", "amount", "billing_country", "ip_country", "risk_score", "decision", "rules_score", "anomaly_score", "ml_score", "primary_reason"];
    const lines = [header.join(",")];
    state.batchResults.forEach((ev) => {
      const tx = ev.transaction;
      const reason = ((ev.summary_reasons && ev.summary_reasons[0]) || "").replace(/,/g, ";");
      lines.push([
        tx.transaction_id, tx.merchant_category, tx.amount, tx.billing_country, tx.ip_country,
        ev.risk_score, ev.decision, ev.breakdown.rules_score, ev.breakdown.anomaly_score, ev.breakdown.ml_score,
        `"${reason}"`
      ].join(","));
    });
    const blob = new Blob([lines.join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "fraudguard_scored_results.csv";
    a.click();
    URL.revokeObjectURL(url);
  });

  // Single Transaction Form & Presets
  function setFormValues(obj) {
    Object.entries(obj).forEach(([k, v]) => {
      const el = singleForm.elements[k];
      if (!el) return;
      if (el.type === "checkbox") el.checked = Boolean(v);
      else el.value = v;
    });
  }

  document.getElementById("presetLegit").addEventListener("click", () => setFormValues({
    merchant_category: "groceries", amount: 64.5, user_avg_amount: 72, tx_count_1h: 1, tx_count_24h: 2,
    distance_from_home_km: 8.5, hour_of_day: 14, device_age_days: 220, account_age_days: 600,
    billing_country: "US", ip_country: "US", failed_attempts_1h: 0,
    avs_mismatch: false, cvv_mismatch: false, is_disposable_email: false,
  }));

  document.getElementById("presetReview").addEventListener("click", () => setFormValues({
    merchant_category: "electronics", amount: 420, user_avg_amount: 110, tx_count_1h: 3, tx_count_24h: 7,
    distance_from_home_km: 380, hour_of_day: 23, device_age_days: 2.0, account_age_days: 150,
    billing_country: "US", ip_country: "US", failed_attempts_1h: 1,
    avs_mismatch: true, cvv_mismatch: false, is_disposable_email: false,
  }));

  document.getElementById("presetFraud").addEventListener("click", () => setFormValues({
    merchant_category: "gift_cards", amount: 1150, user_avg_amount: 85, tx_count_1h: 8, tx_count_24h: 16,
    distance_from_home_km: 2600, hour_of_day: 2, device_age_days: 0.2, account_age_days: 210,
    billing_country: "US", ip_country: "NG", failed_attempts_1h: 4,
    avs_mismatch: true, cvv_mismatch: true, is_disposable_email: true,
  }));

  function buildExplanationHtml(ev) {
    const tx = ev.transaction;
    const color = decisionColor(ev.decision);
    const b = ev.breakdown;

    const rulesHtml = ev.triggered_rules.length
      ? ev.triggered_rules.map((r) => `
          <div class="rule-card sev-${r.severity}">
            <strong>[${r.id}] ${r.name} (+${r.weight})</strong>
            <span class="muted">${r.detail}</span>
          </div>`).join("")
      : `<div class="muted">No deterministic fraud rules triggered.</div>`;

    const maxImpact = Math.max(0.5, ...ev.top_features.map((f) => Math.abs(f.impact)));
    const featsHtml = ev.top_features.map((f) => {
      const pct = Math.min(100, (Math.abs(f.impact) / maxImpact) * 100);
      const barCol = f.direction === "risk" ? "#ef4444" : "#10b981";
      return `
        <div class="feat-row">
          <span>${f.label} <span class="muted">(${f.value})</span></span>
          <div class="feat-bar"><div style="width:${pct}%;background:${barCol};"></div></div>
          <span style="text-align:right;color:${barCol};font-variant-numeric:tabular-nums;">${f.impact >= 0 ? "+" : ""}${f.impact.toFixed(2)}</span>
        </div>`;
    }).join("");

    return `
      <div class="score-hero">
        <div>
          <span class="muted">Final Risk Score</span>
          <div class="score-big" style="color:${color}">${ev.risk_score}</div>
        </div>
        <span class="badge badge-${ev.decision}" style="font-size:13px;padding:6px 14px;">${ev.decision}</span>
      </div>

      <div>
        <h3 style="margin:0 0 10px;font-size:14px;">Ensemble Layer Breakdown</h3>
        <div class="layer-bar">
          <div class="layer-bar-top"><span>Deterministic Rules (40%)</span><strong>${b.rules_score}</strong></div>
          <div class="bar-track"><div class="bar-fill" style="width:${b.rules_score}%;background:#f59e0b;"></div></div>
        </div>
        <div class="layer-bar">
          <div class="layer-bar-top"><span>Isolation Forest Anomaly (25%)</span><strong>${b.anomaly_score}</strong></div>
          <div class="bar-track"><div class="bar-fill" style="width:${b.anomaly_score}%;background:#8b5cf6;"></div></div>
        </div>
        <div class="layer-bar">
          <div class="layer-bar-top"><span>Supervised ML Model (35%)</span><strong>${b.ml_score}</strong></div>
          <div class="bar-track"><div class="bar-fill" style="width:${b.ml_score}%;background:#3b82f6;"></div></div>
        </div>
      </div>

      <div>
        <h3 style="margin:0 0 10px;font-size:14px;">Triggered Rules (${ev.triggered_rules.length})</h3>
        ${rulesHtml}
      </div>

      <div>
        <h3 style="margin:0 0 10px;font-size:14px;">Top ML Risk Drivers</h3>
        ${featsHtml}
      </div>

      <div class="kv-grid">
        <div class="kv-item"><span>Amount / Avg</span>$${tx.amount.toFixed(2)} / $${tx.user_avg_amount.toFixed(2)}</div>
        <div class="kv-item"><span>Category</span>${tx.merchant_category}</div>
        <div class="kv-item"><span>Velocity (1h / 24h)</span>${tx.tx_count_1h} / ${tx.tx_count_24h}</div>
        <div class="kv-item"><span>Geo (Bill / IP)</span>${tx.billing_country} / ${tx.ip_country}</div>
        <div class="kv-item"><span>Distance</span>${tx.distance_from_home_km} km</div>
        <div class="kv-item"><span>Device / Account Age</span>${tx.device_age_days}d / ${tx.account_age_days}d</div>
      </div>
    `;
  }

  singleForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(singleForm);
    const payload = {
      merchant_category: fd.get("merchant_category"),
      amount: Number(fd.get("amount")),
      user_avg_amount: Number(fd.get("user_avg_amount")),
      tx_count_1h: Number(fd.get("tx_count_1h")),
      tx_count_24h: Number(fd.get("tx_count_24h")),
      distance_from_home_km: Number(fd.get("distance_from_home_km")),
      hour_of_day: Number(fd.get("hour_of_day")),
      device_age_days: Number(fd.get("device_age_days")),
      account_age_days: Number(fd.get("account_age_days")),
      billing_country: String(fd.get("billing_country")).toUpperCase(),
      ip_country: String(fd.get("ip_country")).toUpperCase(),
      failed_attempts_1h: Number(fd.get("failed_attempts_1h")),
      avs_mismatch: singleForm.elements.avs_mismatch.checked ? 1 : 0,
      cvv_mismatch: singleForm.elements.cvv_mismatch.checked ? 1 : 0,
      is_disposable_email: singleForm.elements.is_disposable_email.checked ? 1 : 0,
    };

    singleResultContent.innerHTML = `<div class="muted">Scoring transaction...</div>`;
    try {
      const res = await fetch("/api/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const ev = await res.json();
      singleResultContent.className = "drawer-body";
      singleResultContent.style.padding = "12px 0 0";
      singleResultContent.innerHTML = buildExplanationHtml(ev);
    } catch {
      singleResultContent.innerHTML = `<div class="text-block">Failed to reach /api/score.</div>`;
    }
  });

  function openDrawer(ev) {
    drawerTxId.textContent = ev.transaction.transaction_id;
    drawerTitle.textContent = `${ev.transaction.merchant} · $${ev.transaction.amount.toFixed(2)}`;
    drawerBody.innerHTML = buildExplanationHtml(ev);
    drawer.classList.remove("hidden");
    drawerBackdrop.classList.remove("hidden");
  }

  function closeDrawer() {
    drawer.classList.add("hidden");
    drawerBackdrop.classList.add("hidden");
  }

  document.getElementById("btnCloseDrawer").addEventListener("click", closeDrawer);
  drawerBackdrop.addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeDrawer();
  });

  checkHealth();
})();
