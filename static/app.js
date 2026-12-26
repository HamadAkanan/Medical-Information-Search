(() => {
  const MODE_HINTS = {
    keyword: "Ranks documents using fitted TF-IDF vectors & cosine similarity.",
    boolean: "Exact set matching: term1 AND term2, term1 OR term2, term1 AND NOT term2, NOT term1.",
    phrase: 'Matches words adjacent and in exact order, e.g. "symptoms of diabetes".',
    proximity: "Matches two terms within k positions in either order, e.g. diabetes NEAR/5 treatment.",
  };

  let evalData = null;
  let compressionLoaded = false;
  let indexLoaded = false;
  let refLoaded = false;

  const escapeHtml = (str) =>
    String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");

  function highlightSnippet(text, terms) {
    let safe = escapeHtml(text);
    if (!terms || !terms.length) return safe;
    const unique = [...new Set(terms.map((t) => String(t).trim()).filter((t) => t.length >= 2))];
    unique.sort((a, b) => b.length - a.length);
    for (const term of unique) {
      const esc = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const re = new RegExp(`\\b(${esc})\\b`, "gi");
      safe = safe.replace(re, '<mark class="hl">$1</mark>');
    }
    return safe;
  }

  function showAlert(el, message, type = "error") {
    el.textContent = message;
    el.className = `alert alert-${type}`;
    el.classList.remove("hidden");
  }

  function hideAlert(el) {
    el.classList.add("hidden");
  }

  // Tab navigation
  function switchTab(tabId) {
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    const target = document.getElementById(`tab-${tabId}`);
    if (target) target.classList.add("active");
    const activeBtn = document.querySelector(`.nav-btn[data-tab="${tabId}"]`);
    if (activeBtn) activeBtn.classList.add("active");
    document.getElementById("mainNav").classList.remove("open");

    if (tabId === "reformulation" && !refLoaded) runReformulation();
    if (tabId === "index" && !indexLoaded) loadTextAndIndex(false);
    if (tabId === "compression" && !compressionLoaded) loadCompression();
    if (tabId === "evaluation" && !evalData) loadEvaluation();
  }

  document.querySelectorAll("[data-tab]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.preventDefault();
      switchTab(el.dataset.tab);
    });
  });

  document.getElementById("navToggle").addEventListener("click", () => {
    document.getElementById("mainNav").classList.toggle("open");
  });

  // Search mode hint & toggle visibility
  const searchMode = document.getElementById("searchMode");
  const reformulateWrap = document.getElementById("reformulateToggleWrap");
  const modeHint = document.getElementById("modeHint");

  function syncModeUI() {
    const mode = searchMode.value;
    modeHint.textContent = MODE_HINTS[mode] || "";
    reformulateWrap.classList.toggle("hidden", mode !== "keyword");
  }
  searchMode.addEventListener("change", syncModeUI);
  syncModeUI();

  // Search submit
  async function runSearch() {
    const query = document.getElementById("searchInput").value;
    const mode = searchMode.value;
    const top_k = Number(document.getElementById("topK").value || 5);
    const reformulate = document.getElementById("reformulateToggle").checked;
    const alertEl = document.getElementById("searchAlert");
    const metaEl = document.getElementById("searchMeta");
    const listEl = document.getElementById("searchResults");

    hideAlert(alertEl);
    metaEl.classList.add("hidden");
    listEl.innerHTML = "";

    try {
      const resp = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, mode, top_k, reformulate }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        showAlert(alertEl, data.error || "Invalid query syntax.", "error");
        return;
      }

      const metaParts = [
        `<strong>${data.total_matches}</strong> match${data.total_matches === 1 ? "" : "es"}`,
        `(showing ${data.showing})`,
      ];
      if (data.mode === "keyword" && data.reformulation && data.reformulation.applied) {
        metaParts.push(
          `· <span class="term-pill">Revised: ${escapeHtml(data.effective_query)}</span>`
        );
      } else if (data.mode === "phrase" && data.trace) {
        metaParts.push(
          `· Candidate docs intersected: <strong>${data.trace.candidate_count}</strong>`
        );
      } else if (data.mode === "proximity" && data.trace) {
        metaParts.push(
          `· Max distance: <strong>${data.trace.max_distance}</strong> tokens`
        );
      }
      metaEl.innerHTML = metaParts.join(" ");
      metaEl.classList.remove("hidden");

      if (!data.results.length) {
        showAlert(alertEl, data.message || "No matching documents found.", "info");
        return;
      }

      listEl.innerHTML = data.results
        .map((item) => {
          const badges = [`<span class="badge-cat">${escapeHtml(item.category)}</span>`];
          if (typeof item.score === "number") {
            badges.unshift(`<span class="badge-score">Score ${item.score.toFixed(4)}</span>`);
          }
          if (typeof item.min_distance === "number") {
            badges.unshift(`<span class="badge-soft-green">Distance ${item.min_distance}</span>`);
          }
          if (Array.isArray(item.positions) && item.positions.length) {
            badges.push(`<span class="badge-soft">pos [${item.positions.join(", ")}]</span>`);
          }
          return `
            <article class="result-card">
              <div class="result-head">
                <h3 class="result-title"><span class="doc-id">${escapeHtml(item.doc_id)}</span>${escapeHtml(item.title)}</h3>
                <div class="result-badges">${badges.join("")}</div>
              </div>
              <p class="result-snippet">${highlightSnippet(item.snippet, data.highlight_terms)}</p>
            </article>
          `;
        })
        .join("");
    } catch (err) {
      showAlert(alertEl, "Could not reach the Python search server.", "error");
    }
  }

  document.getElementById("searchForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runSearch();
  });

  document.querySelectorAll(".chip[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("searchInput").value = btn.dataset.q;
      searchMode.value = btn.dataset.mode;
      document.getElementById("reformulateToggle").checked = btn.dataset.ref === "true";
      syncModeUI();
      runSearch();
    });
  });

  // Reformulation tab
  async function runReformulation() {
    const query = document.getElementById("refInput").value;
    const alertEl = document.getElementById("refAlert");
    const contentEl = document.getElementById("refContent");
    hideAlert(alertEl);

    try {
      const resp = await fetch("/api/reformulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, top_k: 5 }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        contentEl.classList.add("hidden");
        showAlert(alertEl, data.error || "Please enter a valid query.", "error");
        return;
      }
      refLoaded = true;
      const exp = data.reformulation;
      document.getElementById("refOriginal").textContent = exp.original_query;
      document.getElementById("refRevised").textContent = exp.revised_query;

      const addedLine = document.getElementById("refAddedLine");
      if (exp.applied) {
        addedLine.innerHTML =
          `<span class="chip-label">Added synonyms:</span>` +
          exp.mappings
            .map((m) => `<span class="term-pill">${escapeHtml(m.from)} → +${escapeHtml(m.to)}</span>`)
            .join("");
      } else {
        addedLine.innerHTML = `<span class="badge-soft">No synonym expansion applies; original query used unchanged.</span>`;
      }

      const renderMini = (items, highlightNew) =>
        items.length
          ? items
              .map(
                (r) => `
            <div class="mini-rank-item ${highlightNew && r.newly_added ? "highlighted" : ""}">
              <div class="mini-rank-left">
                <strong>${escapeHtml(r.doc_id)}</strong>
                <span class="mini-rank-title" title="${escapeHtml(r.title)}">${escapeHtml(r.title)}</span>
              </div>
              <span class="mini-rank-score">${r.score.toFixed(4)}</span>
            </div>`
              )
              .join("")
          : `<p class="tiny-note">No matches returned.</p>`;

      document.getElementById("refBaselineList").innerHTML = renderMini(data.baseline, false);
      document.getElementById("refRevisedList").innerHTML = renderMini(data.revised, true);
      contentEl.classList.remove("hidden");
    } catch (err) {
      showAlert(alertEl, "Failed to run reformulation comparison.", "error");
    }
  }

  document.getElementById("refForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runReformulation();
  });

  document.querySelectorAll(".ref-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("refInput").value = btn.dataset.q;
      runReformulation();
    });
  });

  // Text & Index tab
  async function loadTextAndIndex(verifyReload = false) {
    const body = {
      doc_id: document.getElementById("idxDocId").value,
      query: document.getElementById("idxQuery").value,
      term: document.getElementById("idxTerm").value,
      phrase: document.getElementById("idxPhrase").value,
      verify_reload: verifyReload,
    };
    const resp = await fetch("/api/text_index", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!data.ok) return;
    indexLoaded = true;

    document.getElementById("idxDocTitle").textContent = `${data.document.doc_id} · ${data.document.title}`;
    document.getElementById("idxDocCat").textContent = data.document.category;
    document.getElementById("idxDocSnippet").textContent = data.document.snippet;

    const sw = data.stopword_comparison;
    document.getElementById("idxKeptCount").textContent = sw.doc_kept_count;
    document.getElementById("idxRemCount").textContent = sw.doc_removed_count;
    document.getElementById("idxPct").textContent = sw.doc_reduction_pct;
    document.getElementById("idxDocKept").textContent = sw.doc_kept_preview.map((x) => `${x.term}[${x.pos}]`).join(", ");
    document.getElementById("idxDocRem").textContent = sw.doc_removed_preview.map((x) => `${x.term}[${x.pos}]`).join(", ");
    document.getElementById("idxQKept").textContent = sw.kept_terms_str || "—";
    document.getElementById("idxQRem").textContent = sw.removed_terms_str || "—";
    document.getElementById("idxMatchKept").textContent = sw.exact_match_kept ? "Yes" : "No";
    document.getElementById("idxMatchRem").textContent = sw.exact_match_removed ? "Yes" : "No";
    document.getElementById("idxExplanation").textContent = sw.explanation;

    const pl = data.postings_lookup;
    document.getElementById("idxPostTerm").textContent = pl.raw_term;
    document.getElementById("idxPostKey").textContent = pl.stemmed_key || "—";
    document.getElementById("idxPostDf").textContent = pl.doc_frequency;
    document.getElementById("idxPostingsTable").innerHTML = pl.entries.length
      ? pl.entries
          .map(
            (e) =>
              `<div class="posting-row"><strong>${escapeHtml(e.doc_id)}</strong><span>[${e.positions.join(", ")}]</span></div>`
          )
          .join("")
      : `<p class="tiny-note">Term not found in positional index.</p>`;

    const tr = data.phrase_trace;
    document.getElementById("idxTracePhrase").textContent = `"${tr.phrase}"`;
    document.getElementById("idxTraceCands").textContent = tr.candidate_count;
    document.getElementById("idxTraceCounts").innerHTML = Object.entries(tr.term_postings_counts)
      .map(([t, c]) => `<span class="badge-soft">${escapeHtml(t)}: ${c} docs</span>`)
      .join("");
    document.getElementById("idxTraceMatches").textContent = tr.matches.length ? tr.matches.join(", ") : "None";

    const reloadBox = document.getElementById("reloadResultBox");
    if (data.reload_verification) {
      const rv = data.reload_verification;
      reloadBox.innerHTML =
        `<strong>${rv.identical_results && rv.index_equal ? "Verified!" : "Mismatch detected"}</strong> ` +
        `Before reload: [${rv.matches_before.join(", ") || "none"}] · ` +
        `After reload: [${rv.matches_after.join(", ") || "none"}] · ` +
        `Index dict equal: <strong>${rv.index_equal ? "True" : "False"}</strong> (${rv.json_size_bytes.toLocaleString()} bytes JSON).`;
      reloadBox.classList.remove("hidden");
    } else {
      reloadBox.classList.add("hidden");
    }
  }

  document.getElementById("indexForm").addEventListener("submit", (e) => {
    e.preventDefault();
    loadTextAndIndex(false);
  });
  document.getElementById("verifyReloadBtn").addEventListener("click", () => loadTextAndIndex(true));

  // Compression tab
  async function loadCompression() {
    const resp = await fetch("/api/compression");
    const data = await resp.json();
    if (!data.ok) return;
    compressionLoaded = true;

    const pctWidth = data.original_bytes > 0 ? Math.max(4, (data.compressed_bytes / data.original_bytes) * 100) : 0;
    document.getElementById("barCompressed").style.width = `${pctWidth.toFixed(1)}%`;
    document.getElementById("valOriginal").textContent = `${data.original_kb} KB (${data.original_bytes.toLocaleString()} B)`;
    document.getElementById("valCompressed").textContent = `${data.compressed_kb} KB (${data.compressed_bytes.toLocaleString()} B)`;
    document.getElementById("compVocab").textContent = data.vocabulary_size.toLocaleString();
    document.getElementById("compDocs").textContent = data.documents_count;
    document.getElementById("compRatio").textContent = `${data.compression_ratio}:1`;
    document.getElementById("compSaved").textContent = `${data.space_saving_pct}%`;
    document.getElementById("compVerifyBanner").textContent = data.verified_equal
      ? "Lossless check passed — decompressed gzip index matches the original dictionary exactly."
      : "Warning: restored index did not match the original.";
    document.getElementById("compSmallNote").textContent = data.small_file_note;
  }

  // Evaluation tab
  function outcomeClass(outcome) {
    if (outcome === "Improved") return "outcome-improved";
    if (outcome === "Query drift") return "outcome-drift";
    return "outcome-unchanged";
  }

  function renderEvalDetail(qid) {
    const q = evalData.queries.find((x) => x.query_id === qid) || evalData.queries[0];
    document.querySelectorAll("#evalTableBody tr").forEach((tr) => {
      tr.classList.toggle("selected-row", tr.dataset.qid === q.query_id);
    });

    document.getElementById("evalDetailTitle").textContent = `${q.query_id} · "${q.query_text}"`;
    const badge = document.getElementById("evalOutcomeBadge");
    badge.textContent = q.outcome;
    badge.className = `outcome-badge ${outcomeClass(q.outcome)}`;

    document.getElementById("evalInfoNeed").textContent = q.information_need;
    document.getElementById("evalRule").textContent = q.relevance_rule;
    document.getElementById("evalRelCount").textContent = q.relevant_count;
    document.getElementById("evalNotes").textContent = q.notes;

    const renderEvalList = (items) =>
      items
        .map(
          (r) => `
        <div class="mini-rank-item ${r.relevant ? "highlighted" : ""}">
          <div class="mini-rank-left">
            <strong>${escapeHtml(r.doc_id)}</strong>
            <span class="mini-rank-title" title="${escapeHtml(r.title)}">${escapeHtml(r.title)}</span>
          </div>
          <span class="mini-rank-score">${r.relevant ? "Relevant" : r.score.toFixed(3)}</span>
        </div>`
        )
        .join("");

    document.getElementById("evalBaseList").innerHTML = renderEvalList(q.baseline_top5);
    document.getElementById("evalRefList").innerHTML = renderEvalList(q.reformulated_top5);
    document.getElementById("evalDetailCard").classList.remove("hidden");
  }

  async function loadEvaluation() {
    const resp = await fetch("/api/evaluation");
    const data = await resp.json();
    if (!data.ok) return;
    evalData = data;

    document.getElementById("meanBaseP").textContent = data.means.baseline.precision.toFixed(3);
    document.getElementById("meanRefP").textContent = data.means.reformulated.precision.toFixed(3);
    document.getElementById("meanBaseR").textContent = data.means.baseline.recall.toFixed(3);
    document.getElementById("meanRefR").textContent = data.means.reformulated.recall.toFixed(3);
    document.getElementById("meanBaseF").textContent = data.means.baseline.f1.toFixed(3);
    document.getElementById("meanRefF").textContent = data.means.reformulated.f1.toFixed(3);

    const tbody = document.getElementById("evalTableBody");
    tbody.innerHTML = data.queries
      .map(
        (q) => `
        <tr data-qid="${escapeHtml(q.query_id)}">
          <td><strong>${escapeHtml(q.query_id)}</strong></td>
          <td>${escapeHtml(q.query_text)}</td>
          <td>${q.added_terms.length ? q.added_terms.map((t) => `+${escapeHtml(t)}`).join(", ") : "—"}</td>
          <td>${q.baseline.precision.toFixed(2)} / ${q.baseline.recall.toFixed(2)} / ${q.baseline.f1.toFixed(2)}</td>
          <td><strong>${q.reformulated.precision.toFixed(2)} / ${q.reformulated.recall.toFixed(2)} / ${q.reformulated.f1.toFixed(2)}</strong></td>
          <td><span class="outcome-badge ${outcomeClass(q.outcome)}">${escapeHtml(q.outcome)}</span></td>
        </tr>`
      )
      .join("");

    tbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => renderEvalDetail(tr.dataset.qid));
    });

    if (data.queries.length) renderEvalDetail("Q3");
  }
})();
