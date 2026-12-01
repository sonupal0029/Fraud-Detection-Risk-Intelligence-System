"use strict";
/* Fraud Risk Console: plain JavaScript, no libraries, no network calls except our own /api. All data is set with
   textContent (never innerHTML), so nothing coming from the server can inject markup. */

const $ = (s, r = document) => r.querySelector(s);
const view = $("#view");
const state = { meta: null, examples: [], page: "check", lastCheck: null };

function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") el.setAttribute("style", v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
}
const svg = (tag, attrs, ...kids) => {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
};

async function api(path, opts = {}) {
  const res = await fetch("/api" + path, {
    method: opts.method || "GET", headers: { "Content-Type": "application/json" },
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  let data = null;
  try { data = await res.json(); } catch (e) { /* ignore */ }
  if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status})`);
  return data;
}
function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), 3200);
}
const inr = (v) => "INR " + Number(v).toLocaleString("en-IN", { maximumFractionDigits: 0 });
const pct = (v, d = 1) => (Number(v) * 100).toFixed(d) + "%";
const FEATURE_LABELS = {
  amount_inr: "Payment amount", log_amount: "Payment size", amount_to_avg_ratio: "Amount vs usual", is_new_device: "New device",
  is_new_payee: "New payee", is_new_city: "New city", hour: "Time of day", is_night: "Night-time", is_weekend: "Weekend",
  txn_count_last_1h: "Payments in last hour", txn_count_last_24h: "Payments in last 24h", amount_sum_last_24h: "Money sent in 24h",
  cust_avg_amount_prior: "Customer's usual amount", cust_txn_count_prior: "Past payments", time_since_last_txn_sec: "Time since last payment",
  is_cold_start: "New customer", day_of_week: "Day of week",
};
const label = (f) => FEATURE_LABELS[f] || f.replace(/_/g, " ");
const VERDICT = {
  Low: ["Looks legitimate", "Nothing unusual was found. Approve as normal."],
  Medium: ["Some risk", "A few things look unusual. Extra verification (such as an OTP) is suggested."],
  High: ["Suspicious", "Several signals point to possible fraud. A fraud analyst should review it."],
  Critical: ["Very suspicious", "Strong fraud signals. A temporary hold is recommended, pending an analyst's decision."],
};
const COLORS = { Low: "#16a34a", Medium: "#d97706", High: "#ea580c", Critical: "#dc2626" };

/* ---------- reusable pieces ---------- */
function gauge(score, cat, width = 210) {
  const len = Math.PI * 80, v = Math.max(0, Math.min(100, score));
  return svg("svg", { viewBox: "0 0 200 126", class: "gauge", style: `width:${width}px`, role: "img", "aria-label": `Risk score ${Math.round(v)} out of 100, ${cat}` },
    svg("path", { d: "M20 100 A80 80 0 0 1 180 100", fill: "none", stroke: "#e8edf5", "stroke-width": 16, "stroke-linecap": "round" }),
    svg("path", { d: "M20 100 A80 80 0 0 1 180 100", fill: "none", stroke: COLORS[cat], "stroke-width": 16, "stroke-linecap": "round", "stroke-dasharray": `${(len * v) / 100} ${len}` }),
    svg("text", { x: 100, y: 88, "text-anchor": "middle", "font-size": 40, "font-weight": 800, fill: "#0f172a" }, Math.round(v)),
    svg("text", { x: 100, y: 112, "text-anchor": "middle", "font-size": 12, fill: "#64748b" }, "risk score out of 100"));
}
const tag = (cat) => h("span", { class: `tag t-${cat}`, text: cat });

function assessment(a, opts = {}) {
  const [title, sentence] = VERDICT[a.risk_category];
  return h("div", {},
    h("div", { class: "res-head" }, gauge(a.risk_score, a.risk_category, opts.small ? 170 : 210),
      h("div", { class: "verdict" }, tag(a.risk_category), h("h2", { class: `c-${a.risk_category}`, text: title }),
        h("p", { text: sentence }),
        h("p", { class: "hint", text: `The model estimates a ${pct(a.fraud_probability)} chance that this payment is fraud.` }))),
    h("div", { class: "action" }, h("b", { text: "Recommended action" }), a.recommended_action),
    h("div", { class: "sec" }, h("h3", { text: "Why the system says this" }),
      h("ul", { class: "reasons" }, (a.top_signals.length ? a.top_signals : ["No unusual signals were found."]).map((s) =>
        h("li", { class: s.startsWith("RULE:") ? "rule" : a.top_signals.length ? "" : "none", text: s })))),
    a.facts && a.facts.length ? h("div", { class: "sec" }, h("h3", { text: "What the system noticed" }),
      h("div", { class: "facts" }, a.facts.map((f) => h("div", { class: "fact" + (f.flag ? " flag" : "") }, h("span", { text: f.label }), h("b", { text: f.value }))))) : null,
    h("div", { class: "meta" },
      h("span", { text: `Confidence: ${a.confidence || "n/a"}${a.confidence_notes ? " (" + a.confidence_notes + ")" : ""}` }),
      a.latency_ms != null ? h("span", { text: `Scored in ${Number(a.latency_ms).toFixed(0)} ms` }) : null,
      h("span", { text: `Transaction ${a.transaction_id}` })),
    h("p", { class: "disc", text: "This is a recommendation from a model trained on simulated data. It is not proof of fraud. A human analyst makes the decision." }));
}

/* ---------- page: check a payment ---------- */
function pageCheck() {
  const out = h("div", { class: "card" });
  const showEmpty = () => out.replaceChildren(h("div", { class: "empty" }, h("div", {},
    h("div", { class: "big", text: "🛡️" }), h("h2", { text: "Enter a payment to check it" }),
    h("p", { text: "Fill in the form or pick one of the examples, then press “Check this payment”." }))));
  const f = {};
  const field = (name, text, el, hint) => { f[name] = el; return h("div", {}, h("label", { for: "f_" + name, text }), el, hint ? h("div", { class: "hint", text: hint }) : null); };
  const input = (name, ph, type = "text") => h("input", { id: "f_" + name, name, placeholder: ph, type, autocomplete: "off" });
  const typeSel = h("select", { id: "f_txn_type" }, ["P2P", "P2M", "BILL_PAY"].map((t) => h("option", { value: t, text: { P2P: "Person to person (P2P)", P2M: "Person to merchant (P2M)", BILL_PAY: "Bill payment" }[t] })));
  f.txn_type = typeSel;
  const errBox = h("div");
  const btn = h("button", { class: "btn block", type: "submit", text: "Check this payment" });
  const fill = (e) => {
    f.transaction_id.value = "";
    f.customer_id.value = e.customer_id; f.payee_id.value = e.payee_id; f.amount_inr.value = e.amount_inr; f.txn_type.value = e.txn_type;
    f.device_id.value = e.device_id || ""; f.city.value = e.city || ""; f.timestamp.value = (e.timestamp || "").slice(0, 16);
  };
  const chips = h("div", { class: "chips" }, state.examples.map((e) => h("button", { type: "button", class: "chip", title: e.description, text: e.label, onclick: () => { fill(e); errBox.replaceChildren(); toast(e.description); } })));
  const form = h("form", { class: "card", novalidate: true, onsubmit: async (ev) => {
    ev.preventDefault(); errBox.replaceChildren(); btn.disabled = true; btn.textContent = "Checking…";
    const body = { transaction_id: f.transaction_id.value.trim(), customer_id: f.customer_id.value.trim(), payee_id: f.payee_id.value.trim(), amount_inr: parseFloat(f.amount_inr.value),
      txn_type: f.txn_type.value, device_id: f.device_id.value.trim(), city: f.city.value.trim(), timestamp: f.timestamp.value ? f.timestamp.value + ":00" : "" };
    try {
      if (!body.customer_id || !body.payee_id || !(body.amount_inr > 0)) throw new Error("Please fill in customer, payee and a positive amount.");
      const a = await api("/check", { method: "POST", body });
      state.lastCheck = a; renderResult(a); refreshBadge();
    } catch (e) { errBox.replaceChildren(h("div", { class: "err", text: e.message })); }
    btn.disabled = false; btn.textContent = "Check this payment";
  } },
    h("h2", { text: "Payment details" }), h("p", { class: "sub", text: "Use the example buttons to see how it works." }), chips,
    field("transaction_id", "Transaction ID (optional)", input("transaction_id", "e.g. TXN000001"), "Enter your own unique ID or leave blank to generate one automatically."),
    field("customer_id", "Customer ID", input("customer_id", "e.g. CUST00000"), "Use an ID from the simulated data. A new ID is treated as a new customer."),
    field("payee_id", "Paying to (payee ID)", input("payee_id", "e.g. PAY00001")),
    h("div", { class: "row2" }, field("amount_inr", "Amount (INR)", input("amount_inr", "e.g. 2500", "number")), field("txn_type", "Payment type", typeSel)),
    h("div", { class: "row2" }, field("device_id", "Device (optional)", input("device_id", "e.g. DEV00000-A")), field("city", "City (optional)", input("city", "e.g. Mumbai"))),
    field("timestamp", "Date and time (optional)", input("timestamp", "", "datetime-local"), "Leave empty to use the day after the simulated history."),
    errBox, btn);
  function renderResult(a) {
    const kids = [assessment(a)];
    if (a.is_alert) kids.push(h("div", { class: "sec" }, h("button", { class: "btn ghost", type: "button", text: "Open investigation and decision →", onclick: () => openCase(a.transaction_id) })));
    out.replaceChildren(...kids);
  }
  if (state.lastCheck) renderResult(state.lastCheck); else showEmpty();
  return h("div", { class: "grid g2" }, form, out);
}

/* ---------- page: overview ---------- */
async function pageOverview() {
  const [s, alerts] = await Promise.all([api("/stats"), api("/alerts?status=open&limit=50")]);
  const flagged = s.by_category.High.transactions + s.by_category.Critical.transactions;
  const max = Math.sqrt(Math.max(1, ...Object.values(s.by_category).map((c) => c.transactions)));
  const kpi = (n, l, cls = "") => h("div", { class: `card kpi ${cls}` }, h("div", { class: "n", text: Number(n).toLocaleString() }), h("div", { class: "l", text: l }));
  return h("div", { class: "grid" },
    h("div", { class: "grid g4" }, kpi(s.total, "Payments checked"), kpi(s.open_alerts, "Open alerts"), kpi(flagged, "High or Critical"),
      kpi(s.by_category.Critical.transactions, "Critical", "crit")),
    h("div", { class: "grid gcols" },
      h("div", { class: "card bars" }, h("h2", { text: "Payments by risk level" }), h("p", { class: "sub", text: "Payments and their total value per level. Bar lengths use a square-root scale so the small, risky groups stay visible." }),
        ["Critical", "High", "Medium", "Low"].map((c) => { const v = s.by_category[c];
          return h("div", { class: "brow" }, tag(c), h("div", { class: "track" }, h("div", { class: `fill f-${c}`, style: `width:${v.transactions ? Math.max(3, (Math.sqrt(v.transactions) / max) * 100) : 0}%` })),
            h("span", { text: `${v.transactions.toLocaleString()} · ${inr(v.value_inr)}` })); })),
      h("div", { class: "card" }, h("h2", { text: "Most urgent alerts" }), h("p", { class: "sub", text: "Highest risk first. Click one to review." }),
        h("div", { class: "list" }, alerts.slice(0, 5).map(alertItem)), alerts.length ? h("p", {}, h("a", { href: "#/alerts", text: "See all alerts →" })) : h("p", { class: "hint", text: "No open alerts." }))));
}

function alertItem(a) {
  return h("button", { class: "item", type: "button", onclick: () => openCase(a.transaction_id) },
    h("div", { class: `score s-${a.risk_category}`, text: Math.round(a.risk_score) }),
    h("div", {}, h("div", { class: "t" }, tag(a.risk_category), " ", a.transaction_id), h("div", { class: "d", text: `${a.customer} · ${a.top_signal || "see details"}` })),
    h("div", {}, h("div", { class: "amt", text: inr(a.amount_inr) }), h("div", { class: "status", text: a.status })));
}

/* ---------- page: alerts ---------- */
async function pageAlerts() {
  let status = "open", cat = "All";
  const box = h("div", { class: "list" });
  const chips = h("div", { class: "chips" });
  async function load() {
    const rows = await api(`/alerts?status=${status}&limit=200`);
    const shown = rows.filter((r) => cat === "All" || r.risk_category === cat);
    chips.replaceChildren(
      ...[["open", "Open"], ["all", "All (incl. reviewed)"]].map(([k, t]) => h("button", { class: "chip" + (status === k ? " on" : ""), type: "button", text: t, onclick: () => { status = k; load(); } })),
      h("span", { style: "width:14px" }),
      ...["All", "Critical", "High"].map((c) => h("button", { class: "chip" + (cat === c ? " on" : ""), type: "button", text: c, onclick: () => { cat = c; load(); } })));
    box.replaceChildren(...(shown.length ? shown.map(alertItem) : [h("div", { class: "card empty" }, h("div", {}, h("div", { class: "big", text: "✅" }), h("h2", { text: "Nothing here" }), h("p", { text: "No alerts match this filter." })))]));
  }
  await load();
  return h("div", {}, h("p", { class: "sub", text: "Payments the system flagged as High or Critical risk. Open one to see the evidence, run the investigation and record a decision." }), chips, box);
}

/* ---------- case drawer ---------- */
const drawer = $("#drawer"), drawerBg = $("#drawerBg");
function closeCase() { drawer.hidden = true; drawerBg.hidden = true; }
drawerBg.addEventListener("click", closeCase);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeCase(); });

async function openCase(id) {
  drawer.hidden = false; drawerBg.hidden = false;
  drawer.replaceChildren(h("button", { class: "close", text: "Close ✕", onclick: closeCase }), h("p", {}, h("span", { class: "spin" }), "Loading case…"));
  try {
    const [a, expl, inv] = await Promise.all([api(`/transactions/${id}`), api(`/explanation/${id}`), api(`/investigation/${id}`)]);
    const invBox = h("div", { class: "card sec" });
    const renderInv = (r) => {
      if (!r || !r.summary) {
        invBox.replaceChildren(h("h2", { text: "Investigation" }), h("p", { class: "sub", text: "Five read-only agents gather the customer's history, weigh the evidence and cite the bank's policy. They cannot block or approve anything." }),
          h("button", { class: "btn", type: "button", text: "Run investigation", onclick: async (ev) => {
            ev.target.disabled = true; ev.target.replaceChildren(h("span", { class: "spin" }), "Investigating…");
            try { renderInv(await api(`/investigate/${id}`, { method: "POST" })); } catch (e) { toast(e.message); ev.target.disabled = false; ev.target.textContent = "Run investigation"; }
          } }));
        return;
      }
      const rec = r.recommendation || {};
      invBox.replaceChildren(h("h2", { text: "Investigation report" }),
        h("p", { text: r.summary }),
        h("div", { class: "sec" }, h("h3", { text: "Explanation" }), h("p", { text: r.explanation }), h("p", { class: "hint", text: r.explanation_source === "llm" ? "Written by a language model and checked by guardrails." : "Written from a fixed template (no language model used)." })),
        h("div", { class: "sec" }, h("h3", { text: "Evidence" }), h("ul", { class: "reasons" }, (r.evidence || []).map((e) => h("li", { text: e.statement })))),
        h("div", { class: "sec" }, h("h3", { text: "Recommended next steps" }), h("p", { text: rec.recommended_action || "" }), h("ul", {}, (rec.next_steps || []).map((s) => h("li", { text: s })))),
        (rec.policy_references || []).length ? h("p", { class: "hint", text: "Policy: " + rec.policy_references.map((p) => p.title).join(" · ") }) : null,
        h("div", { class: "sec" }, h("h3", { text: "Limitations" }), h("ul", {}, (r.limitations || []).map((s) => h("li", { text: s })))),
        r.review ? h("div", { class: "decision-ok", text: `Reviewed by ${r.review.reviewer}: ${r.review.decision.replace(/_/g, " ")}. “${r.review.notes}”` }) : decisionForm(r));
    };
    function decisionForm(r) {
      const sel = h("select", {}, (state.meta.decisions).map((d) => h("option", { value: d, text: d })));
      const who = h("input", { placeholder: "Your name", autocomplete: "name" });
      const notes = h("textarea", { rows: 3, placeholder: "Short justification (at least 5 characters)" });
      const fraud = h("select", {}, [["", "Not sure"], ["yes", "Yes, confirmed fraud"], ["no", "No, legitimate"]].map(([v, t]) => h("option", { value: v, text: t })));
      const err = h("div");
      return h("div", { class: "sec" }, h("h3", { text: "Your decision (a human decides)" }),
        h("label", { text: "Decision" }), sel, h("label", { text: "Is it fraud?" }), fraud, h("label", { text: "Reviewer" }), who, h("label", { text: "Notes" }), notes, err,
        h("button", { class: "btn block", type: "button", text: "Record decision", onclick: async (ev) => {
          ev.target.disabled = true; err.replaceChildren();
          try { const res = await api(`/decision/${id}`, { method: "POST", body: { decision: sel.value, reviewer: who.value, notes: notes.value, confirmed_fraud: fraud.value } });
            toast("Decision recorded"); renderInv(res); refreshBadge();
          } catch (e) { err.replaceChildren(h("div", { class: "err", text: e.message })); ev.target.disabled = false; }
        } }));
    }
    renderInv(inv && inv.summary ? inv : null);
    const explCard = expl && expl.top_contributions && expl.top_contributions.length ? (() => {
      const m = Math.max(...expl.top_contributions.map((c) => Math.abs(c.contribution)));
      return h("div", { class: "card sec" }, h("h2", { text: "What pushed the score" }),
        h("p", { class: "sub", text: "Red bars raised the fraud estimate, green bars lowered it (Shapley values on the fraud model)." }),
        expl.top_contributions.map((c) => { const w = (Math.abs(c.contribution) / m) * 50;
          return h("div", { class: "dv" }, h("div", {}, label(c.feature), h("div", { class: "dbar" }, h("div", { class: "mid" }),
            h("i", { class: c.contribution > 0 ? "up" : "down", style: c.contribution > 0 ? `left:50%;width:${w}%` : `right:50%;width:${w}%` }))),
            h("span", { class: "hint", text: (c.contribution > 0 ? "+" : "") + c.contribution.toFixed(2) })); }));
    })() : null;
    drawer.replaceChildren(h("button", { class: "close", text: "Close ✕", onclick: closeCase }),
      h("h2", { text: `Case ${a.transaction_id}` }), h("p", { class: "sub", text: `${a.customer_id} · ${inr(a.amount_inr)} · ${a.txn_type}` }),
      h("div", { class: "card" }, assessment(a, { small: true })), explCard, invBox);
  } catch (e) { drawer.replaceChildren(h("button", { class: "close", text: "Close ✕", onclick: closeCase }), h("div", { class: "err", text: e.message })); }
}

/* ---------- page: models ---------- */
async function pageModels() {
  const t = await api("/models");
  const cmp = t["Model comparison (test set)"] || [], bands = t["Risk bands"] || [];
  const best = cmp.length ? cmp.reduce((a, b) => (a.test_cost <= b.test_cost ? a : b)).model : null;
  const nice = { logistic_regression: "Logistic regression", random_forest: "Random forest", isolation_forest: "Isolation forest (no labels)", xgboost: "XGBoost" };
  return h("div", { class: "grid" },
    h("div", { class: "card" }, h("h2", { text: "Model comparison (held-out test set)" }),
      h("p", { class: "sub", text: "Simulated data, only 73 fraud cases in the test set, so treat small differences with caution. The highlighted row has the lowest business cost." }),
      cmp.length ? h("div", { style: "overflow:auto" }, h("table", {}, h("thead", {}, h("tr", {}, ["Model", "PR-AUC", "Precision", "Recall", "False alarms", "Cost saving"].map((c) => h("th", { text: c })))),
        h("tbody", {}, cmp.map((r) => h("tr", { class: r.model === best ? "win" : "" },
          h("td", { text: (nice[r.model] || r.model) + (r.model === best ? "  ★" : "") }), h("td", { text: r.test_pr_auc.toFixed(3) }), h("td", { text: pct(r.test_precision) }),
          h("td", { text: pct(r.test_recall) }), h("td", { text: `${r.test_fp} (${pct(r.test_fpr, 2)})` }), h("td", { text: r.test_cost_saving_pct.toFixed(1) + "%" })))))) :
        h("p", { class: "hint", text: "Run python -m src.models.train --dataset upi to create this table." })),
    h("div", { class: "card bars" }, h("h2", { text: "How well do the risk levels separate fraud?" }),
      h("p", { class: "sub", text: "On the test set. “Fraud rate” is the share of payments in that level that were truly fraud." }),
      bands.length ? ["Critical", "High", "Medium", "Low"].map((c) => { const r = bands.find((b) => b.category === c); if (!r) return null;
        return h("div", { class: "brow" }, tag(c), h("div", { class: "track" }, h("div", { class: `fill f-${c}`, style: `width:${Math.max(1, r.fraud_rate_pct)}%` })),
          h("span", { text: `${r.fraud_rate_pct.toFixed(r.fraud_rate_pct < 1 ? 2 : 1)}% fraud · ${r.transactions.toLocaleString()} txns` })); }) : h("p", { class: "hint", text: "No risk-band report found. Run python -m src.risk.build_engine --dataset upi." })));
}

/* ---------- page: how it works ---------- */
function pageHow() {
  const steps = [["You enter a payment", "Customer, payee, amount, type, device, city and time."],
    ["It is validated", "Bad input (negative amounts, odd characters, impossible dates) is rejected at the door."],
    ["The customer's habits are looked up", "Usual amount, devices, cities and how many payments they made recently."],
    ["The ML model estimates the fraud chance", "A random forest gives the probability; an isolation forest says how unusual the payment is."],
    ["The risk engine turns it into a score and a level", "0 to 100, then Low, Medium, High or Critical, with plain-language reasons."],
    ["Safety rules can raise the level", "For example, any payment 50x the customer's average and over INR 20,000 is reviewed. Rules can never lower a level."],
    ["Agents prepare a case", "Five read-only agents collect evidence and cite policy. They cannot block or approve."],
    ["A person decides", "The analyst's name and reason are saved in a tamper-evident log."]];
  const gl = [["Fraud probability", "How likely the model thinks the payment is fraud."], ["Risk score", "That probability on an easy 0-100 scale."],
    ["Precision", "Of the payments flagged, how many were really fraud."], ["Recall", "Of all real fraud, how much was caught."],
    ["PR-AUC", "One number (0 to 1) for how well fraud is separated from normal payments; fair for rare events."], ["Shapley values", "How much each fact pushed the score up or down."]];
  return h("div", { class: "grid" },
    h("div", { class: "rule-box" }, h("h2", { text: "Four rules this system follows" }), h("ul", {}, [
      "The ML model owns the probability. Rules can only raise a risk level; AI text can only explain.", "Humans decide. No part of the software blocks or approves a payment.",
      "All data here is simulated. Results show the engineering works, not real-world accuracy.", "Every report states what was and was not verified."].map((t) => h("li", { text: t })))),
    h("div", { class: "card" }, h("h2", { text: "What happens to a payment" }), h("p", { class: "sub", text: "About 15 to 22 milliseconds per payment on a small test machine." }), h("div", { class: "steps" }, steps.map(([t, d]) => h("div", { class: "step" }, h("div", {}, h("b", { text: t }), h("span", { text: d })))))),
    h("div", { class: "card" },h("h2", { text: "Plain-language glossary" }),h("dl", { class: "gl" },...gl.map(([k, v]) => [h("dt", { text: k }),h("dd", { text: v })]).flat())));
}

/* ---------- router ---------- */
const PAGES = { check: ["Check a payment", pageCheck], overview: ["Overview", pageOverview], alerts: ["Alerts", pageAlerts], models: ["Models", pageModels], how: ["How it works", pageHow] };
async function route() {
  const key = (location.hash.replace(/^#\//, "") || "check").split("?")[0];
  const [title, fn] = PAGES[key] || PAGES.check;
  closeCase(); state.page = key; $("#pageTitle").textContent = title; document.title = title + " · Fraud Risk Console";
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("on", a.dataset.page === key));
  $("#side").classList.remove("open");
  view.replaceChildren(h("p", {}, h("span", { class: "spin" }), "Loading…"));
  try { view.replaceChildren(await fn()); } catch (e) { view.replaceChildren(h("div", { class: "err", text: e.message })); }
}
async function refreshBadge() {
  try { const s = await api("/stats"); const b = $("#alertBadge"); b.textContent = s.open_alerts; b.hidden = !s.open_alerts; } catch (e) { /* ignore */ }
}
$("#menuBtn").addEventListener("click", () => $("#side").classList.toggle("open"));
window.addEventListener("hashchange", route);
(async function init() {
  try {
    [state.meta, state.examples] = await Promise.all([api("/meta"), api("/examples")]);
    $("#modeLabel").textContent = state.meta.mode;
  } catch (e) { view.replaceChildren(h("div", { class: "err", text: "Cannot reach the server: " + e.message })); return; }
  refreshBadge(); route();
})();
