(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (v) =>
    String(v ?? "").replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));

  const els = {
    healthDot: $("healthDot"),
    healthText: $("healthText"),
    exampleSelect: $("exampleSelect"),
    sourceText: $("sourceText"),
    summaryLength: $("summaryLength"),
    factBudget: $("factBudget"),
    summarizeBtn: $("summarizeBtn"),
    errorBox: $("errorBox"),
    emptyState: $("emptyState"),
    loadingState: $("loadingState"),
    resultsBox: $("resultsBox"),
    summaryBadges: $("summaryBadges"),
    summaryMetrics: $("summaryMetrics"),
    finalSummaryText: $("finalSummaryText"),
    countClaims: $("countClaims"),
    countFacts: $("countFacts"),
    tabClaims: $("tab-claims"),
    tabFacts: $("tab-facts"),
    tabCoverage: $("tab-coverage"),
    tabJson: $("tab-json"),
  };

  let examplesMap = new Map();

  async function init() {
    try {
      const h = await fetch("/api/health").then((r) => r.json());
      els.healthText.textContent = `${h.status} · ${h.model_id}`;
    } catch {
      els.healthDot.style.background = "#ea6962";
      els.healthText.textContent = "offline";
    }

    try {
      const items = await fetch("/api/examples").then((r) => r.json());
      items.forEach((ex) => {
        examplesMap.set(ex.document_id, ex.source_text);
        const opt = document.createElement("option");
        opt.value = ex.document_id;
        opt.textContent = ex.label;
        els.exampleSelect.appendChild(opt);
      });
    } catch {}
  }

  els.exampleSelect.addEventListener("change", () => {
    const txt = examplesMap.get(els.exampleSelect.value);
    if (txt) els.sourceText.value = txt;
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.tab;
      ["claims", "facts", "coverage", "json"].forEach((k) => {
        $("tab-" + k).hidden = k !== target;
      });
    });
  });

  function badgeClass(status) {
    if (status === "supported") return "badge-green";
    if (status === "contradicted") return "badge-red";
    return "badge-yellow";
  }

  function renderResult(data) {
    const r = data.result;
    const ratio = data.source_text.length
      ? `${Math.round((r.final_summary.length / data.source_text.length) * 100)}% len`
      : "—";

    els.summaryBadges.innerHTML = [
      `<span class="badge badge-blue">${esc(r.language)} · ${esc(r.scripts.join("+") || "Unknown")}</span>`,
      ...Object.entries(r.verification.status_counts).map(
        ([k, v]) => `<span class="badge ${badgeClass(k)}">${esc(k)}: ${v}</span>`
      ),
    ].join("");

    els.summaryMetrics.innerHTML = [
      `<span>run: ${esc(r.run_id)}</span>`,
      `<span>critical_cov: ${Math.round(r.coverage.critical_fact_coverage * 100)}%</span>`,
      `<span>quant_pres: ${Math.round(r.coverage.quantitative_preservation_rate * 100)}%</span>`,
      `<span>compression: ${ratio}</span>`,
      `<span>latency: ${r.latency_ms} ms</span>`,
    ].join("");

    els.finalSummaryText.textContent = r.final_summary || "—";

    els.countClaims.textContent = String(r.verification.claim_results.length);
    els.tabClaims.innerHTML = r.verification.claim_results
      .map(
        (c) => `
      <div class="record-row">
        <div class="summary-head">
          <strong>${esc(c.claim_text)}</strong>
          <span class="badge ${badgeClass(c.status)}">${esc(c.status)}</span>
        </div>
        <div class="metrics-strip mono">
          <span>numeric: ${c.numeric_ok ? "ok" : "fail"}</span>
          <span>polarity: ${c.polarity_ok ? "ok" : "fail"}</span>
          <span>matched: ${esc(c.matched_fact_ids.join(", ") || "none")}</span>
        </div>
        <div style="font-size:0.85rem;color:#a89984">${esc(c.reason)}</div>
      </div>`
      )
      .join("");

    els.countFacts.textContent = String(r.source_facts.length);
    els.tabFacts.innerHTML = r.source_facts
      .map(
        (f) => `
      <div class="record-row">
        <div class="summary-head">
          <span class="mono">${esc(f.fact_id)} · salience ${f.salience}</span>
          <span class="badge badge-blue">${esc(f.polarity)} / ${esc(f.modality)}</span>
        </div>
        <div>${esc(f.statement)}</div>
      </div>`
      )
      .join("");

    els.tabCoverage.innerHTML = `
      <div class="record-row">
        <div><strong>Source Completeness:</strong> ${Math.round(r.coverage.source_completeness_ratio * 100)}%</div>
        <div><strong>Critical Fact Coverage:</strong> ${Math.round(r.coverage.critical_fact_coverage * 100)}%</div>
        <div><strong>Quantitative Preservation:</strong> ${Math.round(r.coverage.quantitative_preservation_rate * 100)}%</div>
        <div style="margin-top:0.5rem"><strong>Pipeline Stages:</strong>
          <pre class="mono" style="margin:0.35rem 0 0">${esc(JSON.stringify(r.stage_statuses, null, 2))}</pre>
        </div>
      </div>`;

    els.tabJson.textContent = JSON.stringify(data, null, 2);
  }

  els.summarizeBtn.addEventListener("click", async () => {
    const source_text = els.sourceText.value.trim();
    if (!source_text) {
      els.errorBox.hidden = false;
      els.errorBox.textContent = "Please enter source text first.";
      return;
    }
    els.errorBox.hidden = true;
    els.emptyState.hidden = true;
    els.resultsBox.hidden = true;
    els.loadingState.hidden = false;
    els.summarizeBtn.disabled = true;

    try {
      const resp = await fetch("/api/summarize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_text,
          summary_length: els.summaryLength.value,
          fact_budget: Number(els.factBudget.value || 6),
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Request failed");
      renderResult(data);
      els.resultsBox.hidden = false;
    } catch (err) {
      els.errorBox.hidden = false;
      els.errorBox.textContent = err.message || String(err);
    } finally {
      els.loadingState.hidden = true;
      els.summarizeBtn.disabled = false;
    }
  });

  init();
})();
