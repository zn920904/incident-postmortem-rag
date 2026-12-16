"use strict";
// Page for the post-mortem service. Everything that came from the service (answers, section
// text, titles, error details) is inserted with textContent, never as HTML: model output and
// document text are data. The API key lives in this variable only, never in browser storage.

let apiKey = "";
const NO_MATCH = "No incidents match the selected filters.";
const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function pill(text, kind) {
  return el("span", "pill " + (kind || "neutral"), text);
}

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (apiKey) headers["X-API-Key"] = apiKey;
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    method: options.method || "GET",
    headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
  });
  let body = null;
  try {
    body = await response.json();
  } catch (_) {
    body = null;
  }
  return { status: response.status, body };
}

function describeError(status, body) {
  const detail = body && body.detail;
  const text = typeof detail === "string" ? detail
    : Array.isArray(detail) ? detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
    : detail ? JSON.stringify(detail) : "";
  if (status === 401) {
    return "The API key is missing or wrong. Paste only the value after API_KEY= in .env (no quotes), then press Enter.";
  }
  if (status === 422) return "Check the question and filters: " + text;
  if (status === 503) return "The service can't answer right now: " + text;
  return "Request failed (HTTP " + status + ")" + (text ? ": " + text : "");
}

function showError(message) {
  const box = $("error");
  box.textContent = message;
  box.hidden = !message;
}

function setBusy(busy) {
  $("search-btn").disabled = busy;
  $("ask-btn").disabled = busy;
}

// ------------------------------------------------------------------ service state

async function checkReady() {
  const target = $("ready");
  try {
    const { status, body } = await api("/ready");
    if (status === 200) {
      target.className = "pill ok";
      target.textContent = "ready";
      target.title = "";
      return;
    }
    const checks = (body && body.detail) || {};
    const failing = Object.keys(checks).filter((name) => !(checks[name] && checks[name].ok));
    target.className = "pill bad";
    target.textContent = "not ready";
    target.title = "failing: " + (failing.join(", ") || "unknown");
  } catch (_) {
    target.className = "pill bad";
    target.textContent = "unreachable";
  }
}

async function loadFilters() {
  const { status, body } = await api("/filters");
  if (status !== 200) {
    showError(describeError(status, body));
    return false;
  }
  const select = $("service");
  const chosen = select.value;
  select.replaceChildren();
  const services = Object.entries(body.services || {});
  const total = Object.values(body.severity || {}).reduce((a, b) => a + b, 0);
  select.append(new Option("All services (" + total + " incidents)", ""));
  for (const [name, count] of services) {
    select.append(new Option(name + " (" + count + ")", name));
  }
  select.value = services.some(([name]) => name === chosen) ? chosen : "";
  return true;
}

async function loadAlerts() {
  const footer = $("alerts");
  try {
    const { status, body } = await api("/metrics");
    if (status !== 200) {
      footer.textContent = "Alerts: " + describeError(status, body);
      return;
    }
    footer.replaceChildren();
    footer.append(document.createTextNode("Alerts firing: "));
    const firing = body.alerts_firing || [];
    if (firing.length === 0) footer.append(pill("none", "ok"));
    for (const name of firing) footer.append(pill(name, "bad"));
    const w = body.window || {};
    const t = body.totals || {};
    footer.append(document.createTextNode(
      " · window " + (w.size || 0) + "/" + (w.capacity || 0) + " requests (rules start at " + (w.min_requests || 0) +
      ") · since start: " + (t.requests || 0) + " requests, " + (t.errors || 0) + " errors, " +
      (t.refused || 0) + " refused"));
  } catch (_) {
    footer.textContent = "Alerts: the service is unreachable.";
  }
}

function keyState(text, kind) {
  const target = $("key-state");
  target.className = "pill " + kind;
  target.textContent = text;
}

async function useKey() {
  const typed = $("api-key").value.trim();
  if (typed === apiKey && $("key-state").textContent === "accepted") return;
  apiKey = typed;
  showError("");
  if (!apiKey) return keyState("no key", "neutral");
  keyState("checking", "neutral");
  try {
    if (await loadFilters()) {
      keyState("accepted", "ok");
      await loadAlerts();
    } else {
      keyState("rejected", "bad");
    }
  } catch (_) {
    keyState("unchecked", "warn");
    showError("The service is unreachable.");
  }
}

// ------------------------------------------------------------------ sections

function sectionItem(sectionId, meta) {
  const item = el("details");
  const summary = el("summary");
  summary.append(document.createTextNode(sectionId + " "));
  const metaSpan = el("span", "meta", meta ? "· " + meta : "");
  summary.append(metaSpan);
  const text = el("div", "text", "Loading…");
  item.append(summary, text);
  let loaded = false;
  item.addEventListener("toggle", async () => {
    if (!item.open || loaded) return;
    loaded = true;
    try {
      const { status, body } = await api("/sections/" + encodeURIComponent(sectionId));
      if (status !== 200) {
        text.textContent = describeError(status, body);
        loaded = false;
        return;
      }
      text.textContent = body.text;
      if (!meta) metaSpan.textContent = "· " + body.title + " · " + body.heading;
    } catch (_) {
      text.textContent = "The service is unreachable.";
      loaded = false;
    }
  });
  return item;
}

function showList(blockId, titleId, listId, title, items) {
  $(titleId).textContent = title;
  $(listId).replaceChildren(...items);
  $(blockId).hidden = false;
}

function resetResults() {
  showError("");
  $("status").replaceChildren();
  for (const id of ["answer-block", "results-block", "context-block"]) $(id).hidden = true;
}

// ------------------------------------------------------------------ requests

function readRequest() {
  const question = $("question").value.trim();
  if (!apiKey) return { error: "Paste the API key and press Enter first." };
  if (question.length < 3) return { error: "Enter a question of at least 3 characters." };
  const request = { question };
  const service = $("service").value;
  if (service) request.services = [service];
  const severity = [...document.querySelectorAll("#severity input:checked")].map((box) => box.value);
  if (severity.length) request.severity = severity;
  return { request };
}

function scopePill(body) {
  return body.incidents_in_scope === null || body.incidents_in_scope === undefined
    ? pill("all incidents")
    : pill(body.incidents_in_scope + (body.incidents_in_scope === 1 ? " incident" : " incidents") + " in scope");
}

async function quickSearch() {
  const { request, error } = readRequest();
  resetResults();
  if (error) return showError(error);
  setBusy(true);
  try {
    const { status, body } = await api("/search", { method: "POST", body: request });
    if (status !== 200) return showError(describeError(status, body));
    const sections = body.sections || [];
    $("status").append(
      pill(sections.length ? "found" : "no match", sections.length ? "ok" : "warn"),
      pill("retrieval " + body.retrieval_ms + " ms"), scopePill(body));
    showList("results-block", "results-title", "results",
      "Best sections (" + sections.length + ")",
      sections.map((s) => sectionItem(s.section_id,
        s.title + " · " + s.heading + " · score " + Number(s.score).toFixed(3))));
  } catch (_) {
    showError("The service is unreachable.");
  } finally {
    setBusy(false);
  }
}

async function generateAnswer(event) {
  event.preventDefault();
  const { request, error } = readRequest();
  resetResults();
  if (error) return showError(error);
  setBusy(true);
  const started = Date.now();
  const waiting = pill("generating… 0 s");
  $("status").append(waiting);
  const timer = setInterval(() => {
    waiting.textContent = "generating… " + Math.round((Date.now() - started) / 1000) + " s";
  }, 1000);
  try {
    const { status, body } = await api("/ask", { method: "POST", body: request });
    clearInterval(timer);
    $("status").replaceChildren();
    if (status !== 200) {
      showError(describeError(status, body));
      return;
    }
    if (body.incidents_in_scope === 0 && body.answer === NO_MATCH) {
      $("status").append(pill("no match", "warn"), scopePill(body));
      $("answer").textContent = body.answer;
      $("answer-block").hidden = false;
      return;
    }
    $("status").append(body.refused ? pill("refused", "warn") : pill("answered", "ok"),
      pill("retrieval " + body.retrieval_ms + " ms"),
      pill("generation " + (body.generation_ms / 1000).toFixed(1) + " s"));
    if (body.top_score !== null) $("status").append(pill("top score " + Number(body.top_score).toFixed(2)));
    $("status").append(scopePill(body));
    if (body.invalid_citations.length) {
      $("status").append(pill(body.invalid_citations.length + " citation(s) outside the context", "bad"));
    }
    $("answer").textContent = body.answer;
    $("answer-block").hidden = false;
    if (body.citations.length) {
      showList("results-block", "results-title", "results", "Citations (" + body.citations.length + ")",
        body.citations.map((id) => sectionItem(id)));
    }
    if (body.context_sections.length) {
      const incidents = new Set(body.context_sections.map((id) => id.split("#")[0]));
      showList("context-block", "context-title", "context",
        "Context given to the model (" + body.context_sections.length + " section" +
        (body.context_sections.length === 1 ? "" : "s") + " from " +
        incidents.size + " incident" + (incidents.size === 1 ? "" : "s") + ")",
        body.context_sections.map((id) => sectionItem(id)));
    }
  } catch (_) {
    clearInterval(timer);
    $("status").replaceChildren();
    showError("The service is unreachable.");
  } finally {
    setBusy(false);
    loadAlerts();
  }
}

document.addEventListener("DOMContentLoaded", () => {
  checkReady();
  $("api-key").addEventListener("change", useKey);
  $("key-form").addEventListener("submit", (e) => {
    e.preventDefault();
    useKey();
  });
  $("search-btn").addEventListener("click", quickSearch);
  $("query").addEventListener("submit", generateAnswer);
});
