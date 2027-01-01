/* kgirl Nexus Studio — the shell around the console: decks, Atrium, command line, and the Studio views.
   Loads after app.js and before init(); shares its helpers ($, S, get, post, toast, HOOKS, VIEW_LOADERS).
   Text from models, files and services goes in through textContent only. */
"use strict";

/* ---------------------------------------------------------------- small helpers */

function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el[k] = v;
    else if (k === "data") Object.assign(el.dataset, v);
    else if (k in el && typeof v !== "string") el[k] = v;
    else el.setAttribute(k === "className" ? "class" : k, v === true ? "" : v);
  }
  el.append(...kids.filter(x => x !== null && x !== undefined));
  return el;
}
const fail = (e) => toast(e.message, true);
const guard = (fn) => (...a) => Promise.resolve().then(() => fn(...a)).catch(fail);
const store = {
  read(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } },
  write(key, v) { try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* private mode or full: not fatal */ } },
};

function saveFile(name, text, mime) {
  const a = h("a", { href: URL.createObjectURL(new Blob([text], { type: mime || "text/plain;charset=utf-8" })), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  toast(`saved ${name}`);
}

/* One in-page dialog for a line of text or a yes/no. Resolves to the text, true, or null when cancelled. */
function askLine({ title, text = "", value, ok = "ok" }) {
  const input = $("line-input"), modal = $("line-modal"), back = document.activeElement;
  $("line-title").textContent = title;
  $("line-text").textContent = text;
  $("line-ok").textContent = ok;
  input.classList.toggle("hidden", value === undefined);
  input.value = value ?? "";
  modal.classList.remove("hidden");
  (value === undefined ? $("line-cancel") : input).focus();
  return new Promise((resolve) => {
    const close = (v) => {
      modal.classList.add("hidden");
      modal.onkeydown = $("line-form").onsubmit = $("line-cancel").onclick = null;
      back?.focus?.();
      resolve(v);
    };
    $("line-form").onsubmit = (e) => { e.preventDefault(); close(value === undefined ? true : input.value); };
    $("line-cancel").onclick = () => close(null);
    modal.onkeydown = (e) => { if (e.key === "Escape") { e.stopPropagation(); close(null); } };
  });
}

/* Start a job and wait for its end; `onEvent` sees its live events. Survives a job that ends before the POST returns. */
async function runJob(path, body, onEvent, onStart) {
  const { job } = await post(path, body);
  onStart?.(job);
  return new Promise((resolve, reject) => {
    const settle = (j) => (j.status === "error" || j.status === "interrupted" ? reject(new Error(j.error || j.status)) : resolve(j));
    const seen = new Set();
    const relay = (ev) => { if (!ev.seq || !seen.has(ev.seq)) { seen.add(ev.seq); onEvent?.(ev); } };
    HOOKS.jobEvent[job] = relay;
    HOOKS.jobEnd[job] = settle;
    for (const ev of S.jobs[job]?.events || []) relay(ev);
    const known = S.jobs[job]?.status;
    if (known && known !== "running") {
      delete HOOKS.jobEvent[job]; delete HOOKS.jobEnd[job];
      get("/api/jobs/" + job).then(settle, reject);
    }
  });
}

/* ---------------------------------------------------------------- decks: the one list of views */

const DECKS = [
  ["I", "Converse", [
    ["chat", "Chat", "kgirl itself: memory, tools, your workspace"],
    ["engines", "Engines", "straight to a model, streamed, nothing in between"],
    ["archive", "Archive", "every saved output, searchable and reusable"]]],
  ["II", "Models", [
    ["nexus", "Nexus", "routes, weights, quants, reasoning and self-learning"],
    ["council", "Council", "mix the hot-swap voices and route a prompt"],
    ["evals", "Eval gates", "what each mesh passed, and the checks behind it"]]],
  ["III", "Build", [
    ["specialists", "Specialists", "a sandboxed swarm on one precise goal"],
    ["forge", "Forge", "spec to code, long-form writing, skills"],
    ["builder", "Builder", "the full candidate matrix for a spec"],
    ["packages", "Packages", "built wheels and Arch packages, with checksums"]]],
  ["IV", "Knowledge", [
    ["memory", "Memory", "what kgirl remembers, and the rules it follows"],
    ["atlas", "Atlas", "search and question every indexed repo"],
    ["matrix", "Matrix", "the vector space, drawn and queried"],
    ["helix", "Helix", "budgeted runs with a versioned state"],
    ["holo", "Holo", "overlapping stores with provenance"],
    ["vaults", "Vaults", "SSD, HDD, lab and worktrees, read-only"]]],
  ["V", "Operate", [
    ["vitals", "Vitals", "metabolism, GPU, health checks"],
    ["services", "Tools", "every tool kgirl has, with a form for each"],
    ["lanes", "Lanes", "which agents are working, and on what"],
    ["pocket", "Pocket", "the phone node and its backups"],
    ["rescue", "Rescue", "stale work found across products"]]],
  ["VI", "Reference", [
    ["repo", "Repo & labs", "every layer of the repo, and its runnable labs"],
    ["capabilities", "Capabilities", "what is installed and allowed right now"]]],
];
const VIEW_INFO = Object.fromEntries(DECKS.flatMap(([num, deck, views], i) =>
  views.map(([id, name, why]) => [id, { id, name, why, num, deck, index: i + 1 }])));

function buildRail() {
  DECKS.forEach(([num, deck, views], i) => {
    const group = h("div", { data: { deck: i + 1 } },
      h("button", { className: "deck-head", title: `Alt+${i + 1}`, onclick: () => cycleDeck(i) },
        h("span", { className: "num", text: num }), h("span", { text: deck })));
    views.forEach(([id, name, why], n) => group.append(
      h("button", { className: "nav", title: why, data: { view: id } },
        h("span", { className: "tw", "aria-hidden": "true", text: n === views.length - 1 ? " └─" : " ├─" }), name)));
    $("rail-decks").append(group);

    const card = h("div", { className: "deck-card", data: { deck: i + 1 } },
      h("div", { className: "deck-head" }, h("span", { className: "num", text: num }), h("span", { text: deck })));
    views.forEach(([id, name, why]) => card.append(
      h("button", { className: "go", onclick: () => switchView(id) }, h("b", { text: name }), h("span", { text: why }))));
    $("atrium-decks").append(card);
  });
  for (const v of Object.values(VIEW_INFO)) {
    $("view-" + v.id).prepend(h("div", { className: "view-title-row" },
      h("span", { className: "view-num", text: v.num }), h("h1", { className: "view-title", text: v.name }),
      h("span", { className: "view-why", text: v.why })));
  }
}

function cycleDeck(i) {
  const ids = DECKS[i][2].map(v => v[0]);
  switchView(ids[(ids.indexOf(S.activeView) + 1) % ids.length]);      // -1 + 1 = 0: arriving lands on the first
}

HOOKS.view.push((name) => {
  document.body.dataset.deck = VIEW_INFO[name]?.index || 1;
  document.title = VIEW_INFO[name] ? `${VIEW_INFO[name].name} · kgirl` : "kgirl Nexus Studio";
  if (location.hash.slice(1) !== name) history.pushState(null, "", "#" + name);
  $("main").scrollTop = 0;
  toggleRail(false);
});
window.addEventListener("popstate", () => switchView(location.hash.slice(1) || "atrium"));

function toggleRail(open) {
  $("rail").classList.toggle("open", open);
  $("rail-toggle").setAttribute("aria-expanded", String(open));
}

/* ---------------------------------------------------------------- telemetry: status line and temple */

const D = { over: null, evals: null, tools: null, transcript: store.read("kgirl_engines_v1", []), engineJob: null,
            arc: null, vault: "kgirl_build", vaFile: null, palette: [], palAt: 0 };

async function pollOverview() {
  try { D.over = await get("/api/studio/overview"); } catch { D.over = null; }
  if (S.activeView === "atrium") { try { D.daemon = await get("/api/daemon"); } catch { D.daemon = null; } }
  renderStatus();
  if (S.activeView === "atrium") renderAtrium();
}

function gauges() {
  const t = D.over?.telemetry, g = t?.gpu, d = t?.disks || {};
  const disk = (x) => (x?.mounted ? [100 * x.used_gb / x.total_gb, `${Math.round(x.used_gb)}/${Math.round(x.total_gb)}G`] : [null, "absent"]);
  const on = g?.available;
  return [
    ["GPU", ...(on ? [g.util_pct, `${Math.round(g.util_pct)}%`] : [null, "absent"]), 101],
    ["VRAM", ...(on ? [100 * g.vram_used_mib / g.vram_total_mib, `${(g.vram_used_mib / 1024).toFixed(1)}/${(g.vram_total_mib / 1024).toFixed(0)}G`] : [null, "absent"]), 97],
    ["HEAT", ...(on ? [g.temp_c, `${Math.round(g.temp_c)}°C`] : [null, "absent"]), 85],
    ["RAM", ...(t?.ram?.total_gb ? [100 * t.ram.used_gb / t.ram.total_gb, `${Math.round(t.ram.used_gb)}/${Math.round(t.ram.total_gb)}G`] : [null, "absent"]), 90],
    ["SSD", ...disk(d.ssd_vault), 90],
    ["HDD", ...disk(d.hdd_vault), 90],
  ];
}

function services() {
  const s = D.over?.services || {}, c = s.council?.data;
  return [
    ["Qwen4", s.qwen4?.up, "35B-A3B", "engines"],
    ["Council", s.council?.up, c ? `session ${c.session_num}${c.experimental ? ", experimental" : ""}` : "", "council"],
    ["Ollama", s.ollama?.up, `${(s.ollama?.models || []).length} models`, "nexus"],
  ];
}

/* The shared daemon and the helpers it starts: Pixel (phone), Vault and router. */
function background() {
  const d = D.daemon, edge = d?.running ? Object.entries(d.edge_resources?.resources || {}) : [];
  return [["Daemon", !!d?.running, d?.running ? `${d.connected_clients || 0} clients connected` : "start it with: kgirl daemon start", "lanes", d?.running ? "running" : "stopped"],
    ...edge.map(([n, r]) => [n === "pocket" ? "Pixel" : n[0].toUpperCase() + n.slice(1), r.state === "started" || r.state === "running",
      r.reason || "", n === "pocket" ? "pocket" : "vitals", r.state || "unknown"])];
}

function renderStatus() {
  $("sl-services").replaceChildren(...services().map(([n, up]) =>
    h("span", { className: "lamp " + (up ? "up" : "down"), title: up ? "answering" : "not answering", text: n })));
  $("sl-tele").replaceChildren(...gauges().slice(0, 4).filter(([, v]) => v !== null).map(([n, v, label, hot]) =>
    h("span", { className: v >= hot ? "hot" : "", text: `${n} ${label}` })));
}

/* The temple: six fluted columns, one per gauge, filled from the base. A column past its limit is marked "!". */
function renderTemple() {
  const W = 78, mid = W / 2, ROWS = 10, CELL = 12, IN = 3;
  const lines = [];
  const centre = (s, w = W) => { const l = Math.max(0, Math.floor((w - s.length) / 2)); return " ".repeat(l) + s + " ".repeat(Math.max(0, w - l - s.length)); };
  const put = (...parts) => lines.push(parts);
  const text = { 2: "KGIRL", 3: "N E X V S", 4: new Date().toLocaleDateString(undefined, { weekday: "long", month: "long", day: "numeric" }) };
  for (let r = 0; r < 6; r++) {
    const gap = 12 * r, left = mid - 6 * (r + 1);
    put([" ".repeat(left) + "__.--'", "t-dim"], [centre(text[r] || "", gap), r === 4 ? "" : "t-hi"], ["'--.__", "t-dim"]);
  }
  put(["╔" + "═".repeat(W - 2) + "╗", ""]);
  const up = services().map(([n, ok]) => `${ok ? "●" : "○"} ${n}`).join("  ▐▐▐  ");
  put(["║", ""], [centre(up, W - 2), "t-hi"], ["║", ""]);
  put(["╚" + "═".repeat(W - 2) + "╝", ""]);
  const cols = gauges();
  const row = (fn) => put([" ".repeat(IN), ""], ...cols.map((c, i) => [centre(fn(c), CELL), c[1] === null ? "t-dim" : "k" + (i + 1)]));
  row(() => "▄▟█████▙▄"); row(() => "▀┬┬┬┬┬▀");
  for (let r = ROWS; r > 0; r--) {
    row(([, v]) => { const lit = v !== null && v / 100 * ROWS >= r - 0.5; return lit ? "│▓▓▓▓▓│" : "│┊ ┊ ┊│"; });
  }
  row(() => "▄┴┴┴┴┴▄"); row(() => "▀▀▀▀▀▀▀▀▀");
  put(["  " + "═".repeat(W - 4), ""]);
  put([" " + "═".repeat(W - 2), ""]);
  row(([n, v, , hot]) => (v !== null && v >= hot ? `${n} !` : n));
  row(([, , label]) => label);
  $("temple").replaceChildren(...lines.flatMap(parts => [...parts.map(([s, cls]) => h("b", { className: cls, text: s })), "\n"]));
  $("temple").setAttribute("aria-label", cols.map(([n, , label]) => `${n} ${label}`).join(", "));
}

function renderAtrium() {
  renderTemple();
  $("atrium-services").replaceChildren(...[...services(), ...background()].map(([n, up, note, view, state]) =>
    h("button", { onclick: () => switchView(view) }, h("span", { className: "lamp " + (up ? "up" : "down"), text: n }),
      h("span", { className: "main side", text: note }), h("span", { className: "side", text: state || (up ? "answering" : "not answering") }))));
}

async function loadAtrium() {
  renderAtrium();
  $("oracle-q").focus({ preventScroll: true });
  const box = $("atrium-outputs");
  const { items } = await get("/api/studio/history?limit=6");
  box.replaceChildren(...items.map(it => h("button", { onclick: () => { D.arc = it; switchView("archive"); } },
    h("span", { className: "main", text: it.title }), h("span", { className: "side", text: it.ts.slice(5, 16) }))));
  if (!items.length) box.replaceChildren(h("p", { className: "hint", text: "Replies from the engines, council and checks are kept here." }));
}

/* ---------------------------------------------------------------- command line (Ctrl+K) */

function commands() {
  const c = [];
  const add = (what, name, why, run) => c.push({ what, name, why, run });
  add("view", "Atrium", "home: live telemetry and the six decks", () => switchView("atrium"));
  for (const v of Object.values(VIEW_INFO)) add("view", v.name, v.why, () => switchView(v.id));
  add("do", "New conversation", "start a fresh chat with kgirl", () => { switchView("chat"); $("conv-new").click(); });
  add("do", "Undo workspace edit", "revert kgirl's last file change", () => $("ws-undo").click());
  add("do", "Show workspace diff", "everything kgirl changed this session", () => $("ws-diff").click());
  add("do", "Recent jobs", "open the job drawer", () => toggleDrawer(true));
  add("do", "Live feed", "show or hide the event stream", () => $("feed-toggle").click());
  add("do", "RGB lighting", "cycle, still, off", cycleRgb);
  add("do", "Copy last answer", "", () => copyText(S.lastAnswer, "latest answer"));
  add("do", "Keyboard shortcuts", "", () => $("shortcuts-btn").click());
  add("run", "Nexus status", "full cockpit report", () => runSubsystem("nexus", "status"));
  add("run", "Audit trajectories", "Soup, chats, journal, life", () => runSubsystem("nexus", "trajectories"));
  add("run", "Preview self-learning", "dry run, changes nothing", () => runSubsystem("nexus", "learn_preview"));
  add("run", "Verify EFL", "E01 to E12", () => $("nexus-efl-verify").click());
  for (const m of ["fast", "light", "code", "reason", "deep"]) {
    add("route", `Chat route: ${m}`, "switch kgirl's chat model", guard(async () => {
      toast((await post("/api/models", { action: "situation", situation: m, role: "chat" })).text); refreshTopbarRoutes(); }));
  }
  for (const t of D.over?.tools || []) add("check", t, "allow-listed check", () => { switchView("evals"); runCheck(t).catch(fail); });
  for (const t of D.tools || []) add("tool", t.name, t.description || "", () => { switchView("services"); openTool(t); });
  return c;
}

/* Every character in order; runs of characters and word starts score higher, long names slightly lower. */
function score(q, s) {
  s = s.toLowerCase();
  let at = -1, pts = 0;
  for (const ch of q) {
    const i = s.indexOf(ch, at + 1);
    if (i < 0) return -1;
    pts += i === at + 1 ? 3 : /[\s_\-:]/.test(s[i - 1] || " ") ? 2 : 0;
    at = i;
  }
  return pts + (s.startsWith(q) ? 6 : 0) - s.length / 50;
}

function renderPalette() {
  const raw = $("palette-q").value.trim(), q = raw.toLowerCase().replace(/\s+/g, "");
  let hits = commands();
  if (q) {
    hits = hits.map(c => ({ ...c, pts: Math.max(score(q, c.name), c.why.toLowerCase().includes(raw.toLowerCase()) ? 1 : -1) }))
      .filter(c => c.pts >= 0).sort((a, b) => b.pts - a.pts).slice(0, 30);
    const ask = [
      { what: "ask", name: "Ask kgirl", why: raw, run: () => askKgirl(raw) },
      { what: "ask", name: "Ask Qwen4", why: raw, run: () => askEngine(raw) },
      { what: "find", name: "Search code", why: raw, run: () => { switchView("atlas"); $("atlas-q").value = raw; atlasSearch(); } },
      { what: "find", name: "Search memory", why: raw, run: () => { $("soup-q").value = raw; switchView("memory"); } },
      { what: "find", name: "Search archive", why: raw, run: () => { $("arc-q").value = raw; switchView("archive"); } },
    ];
    hits = /\s/.test(raw) ? [...ask, ...hits] : [...hits, ...ask];       // a sentence is a question; a word is a command
  }
  D.palette = hits;
  D.palAt = 0;
  $("palette-list").replaceChildren(...hits.map((c, i) => h("div", { className: "pal", role: "option", id: "pal-" + i,
    onclick: () => runPalette(i), onmousemove: () => markPalette(i) },
  h("span", { className: "what", text: c.what }), h("span", { className: "name", text: c.name }), h("span", { className: "why", text: c.why }))));
  markPalette(0);
}

function markPalette(i) {
  D.palAt = i;
  [...$("palette-list").children].forEach((el, n) => el.setAttribute("aria-selected", String(n === i)));
  $("palette-q").setAttribute("aria-activedescendant", "pal-" + i);
}

function openPalette() {
  if (anyModalOpen()) return;
  $("palette").classList.remove("hidden");
  $("palette-q").value = "";
  renderPalette();
  $("palette-q").focus();
  if (!D.tools) get("/api/mcp/tools").then(t => { D.tools = t; if (!$("palette").classList.contains("hidden")) renderPalette(); }).catch(() => {});
}
const closePalette = () => $("palette").classList.add("hidden");
function runPalette(i) { const c = D.palette[i]; closePalette(); if (c) guard(c.run)(); }

function askKgirl(text) {
  switchView("chat");
  // loadChat() picks the conversation; send only after it has settled so the turn is not drawn over.
  return loadChat().then(() => { $("chat-input").value = text; return sendChat(); });
}
function askEngine(text) { switchView("engines"); $("eng-input").value = text; return sendEngine(); }

/* ---------------------------------------------------------------- RGB */

function setRgb(mode) {
  document.documentElement.dataset.rgb = mode;
  $("rgb-toggle").textContent = "rgb: " + mode;
  store.write("kgirl_rgb", mode);
}
function cycleRgb() { const m = ["cycle", "still", "off"]; setRgb(m[(m.indexOf(document.documentElement.dataset.rgb) + 1) % 3]); }

/* ---------------------------------------------------------------- engines */

function engineTurn(t) {
  const body = h("div", { className: "content" });
  body.innerHTML = renderContent(t.content);                       // renderContent escapes first
  const el = h("div", { className: "turn " + t.role },
    h("div", { className: "meta", text: t.meta || t.role }),
    t.reasoning ? h("details", { className: "think" }, h("summary", { text: "reasoning" }), h("pre", { text: t.reasoning })) : null, body);
  el.append(h("div", { className: "turn-actions" },
    h("button", { text: "copy", onclick: () => copyText(t.content, "message") }),
    h("button", { text: "reuse", onclick: () => { $("eng-input").value = t.content; $("eng-input").focus(); } }),
    t.role === "assistant" ? h("button", { text: "save", onclick: () => saveFile("kgirl-reply.txt", t.content) }) : null,
    t.reasoning ? h("button", { text: "copy reasoning", onclick: () => copyText(t.reasoning, "reasoning") }) : null));
  return el;
}

function drawEngine() {
  const log = $("eng-log");
  log.replaceChildren(...D.transcript.map(engineTurn));
  if (!D.transcript.length) log.append(h("p", { className: "hint", text: "No messages yet. Pick an engine and say something." }));
  log.scrollTop = log.scrollHeight;
}

function fillEngines() {
  const s = D.over?.services, sel = $("eng-backend"), keep = sel.value;
  if (!s) return;
  sel.replaceChildren(h("option", { value: "qwen4", text: "Qwen4-35B-A3B" + (s.qwen4.up ? "" : " (not answering)") }),
    ...s.ollama.models.map(m => h("option", { value: m, text: m })));
  if ([...sel.options].some(o => o.value === keep)) sel.value = keep;
}

function engineKpis(m) {
  const n = (v, unit) => (v === null || v === undefined ? "–" : `${v} ${unit}`);
  const rows = [["first token", n(m?.first_token_ms, "ms")], ["total", n(m?.ms, "ms")], ["decode", n(m?.decode_tps, "t/s")],
    ["prefill", n(m?.prefill_tps, "t/s")], ["drafts kept", m?.draft_n ? `${Math.round(100 * m.draft_accepted / m.draft_n)}%` : "–"],
    ["stopped by", m?.finish || "–"]];
  $("eng-kpis").replaceChildren(...rows.flatMap(([k, v]) => [h("dt", { text: k }), h("dd", { text: v })]));
}

async function sendEngine() {
  const prompt = $("eng-input").value.trim();
  if (!prompt || D.engineJob) return;
  const backend = $("eng-backend").value, log = $("eng-log");
  const history = $("eng-context").checked ? D.transcript.filter(t => !t.failed).map(({ role, content }) => ({ role, content })) : [];
  D.engineJob = "starting";
  D.transcript.push({ role: "user", content: prompt, meta: `you to ${backend}` });
  $("eng-input").value = "";
  drawEngine();
  const text = h("div", { className: "content" }), thought = h("pre"), meta = h("div", { className: "meta", text: backend });
  const think = h("details", { className: "think hidden", open: true }, h("summary", { text: "reasoning" }), thought);
  log.append(h("div", { className: "turn assistant streaming" }, meta, think, text));
  $("eng-send").disabled = true;
  $("eng-stop").classList.remove("hidden");
  let raw = "";
  const follow = (fn) => { const end = log.scrollHeight - log.scrollTop - log.clientHeight < 60; fn(); if (end) log.scrollTop = log.scrollHeight; };
  follow(() => {});
  log.scrollTop = log.scrollHeight;
  try {
    const job = await runJob("/api/studio/chat", { backend, prompt, history, system: $("eng-system").value, thinking: $("eng-think").checked,
      max_tokens: Number($("eng-max").value) || 1024, temperature: Number($("eng-temp").value) || 0 }, (ev) => follow(() => {
      if (ev.type === "delta") { raw += ev.text; text.innerHTML = renderContent(raw); }
      else if (ev.type === "reasoning") { think.classList.remove("hidden"); thought.textContent += ev.text; }
      else if (ev.text) meta.textContent = `${backend} · ${ev.text}`;
    }), (id) => { D.engineJob = id; });
    const r = job.result;
    engineKpis(r.metrics);
    S.lastAnswer = r.text;
    const cut = r.metrics.finish === "length" ? " · cut at max tokens" : r.metrics.finish === "cancelled" ? " · stopped" : "";
    D.transcript.push({ role: "assistant", content: r.text || "(empty reply)", reasoning: r.reasoning, failed: !r.text,
      meta: `${r.backend}${r.metrics.decode_tps ? ` · ${r.metrics.decode_tps} t/s` : ""}${cut}${r.archived ? "" : " · not archived"}` });
  } catch (e) {
    D.transcript.push({ role: "assistant", content: raw ? `${raw}\n\n[stopped: ${e.message}]` : e.message, meta: `${backend} · failed`, failed: true });
  } finally {
    D.engineJob = null;
    $("eng-send").disabled = false;
    $("eng-stop").classList.add("hidden");
    store.write("kgirl_engines_v1", D.transcript.slice(-200));
    drawEngine();
  }
}

const transcriptMd = () => D.transcript.map(t => `### ${t.meta || t.role}\n\n${t.content}` +
  (t.reasoning ? `\n\n> **Reasoning**\n> ${t.reasoning.replace(/\n/g, "\n> ")}` : "")).join("\n\n---\n\n");

function toEngine(text) { switchView("engines"); $("eng-input").value = text; $("eng-input").focus(); }

/* ---------------------------------------------------------------- archive */

async function loadArchive() {
  const kind = $("arc-kind").value;
  const d = await get("/api/studio/history?" + new URLSearchParams({ kind, q: $("arc-q").value.trim(), limit: "300" }));
  $("arc-kind").replaceChildren(h("option", { value: "all", text: `all kinds (${d.total})` }),
    ...Object.entries(d.kinds).sort().map(([k, n]) => h("option", { value: k, text: `${k.replace(/_/g, " ")} (${n})` })));
  $("arc-kind").value = kind in d.kinds ? kind : "all";
  $("arc-meta").textContent = `${d.items.length} of ${d.total} saved outputs, kept in ${d.archive_path}`;
  D.arcItems = d.items;
  $("arc-list").replaceChildren(...d.items.map(it => h("button", { className: "reader-item", data: { id: it.id }, onclick: () => showArchive(it) },
    it.title, h("small", { text: `${it.kind.replace(/_/g, " ")} · ${it.ts} · ${it.content.length.toLocaleString()} chars` }))));
  if (!d.items.length) $("arc-list").append(h("p", { className: "hint", text: d.total ? "Nothing matches that search." : "Nothing saved yet." }));
  const pick = d.items.find(it => it.id === D.arc?.id) || d.items[0];
  if (pick) showArchive(pick);
}

function showArchive(it) {
  D.arc = it;
  $("arc-title").textContent = it.title;
  $("arc-text").textContent = it.content;
  $("arc-text").scrollTop = 0;
  $("arc-list").querySelectorAll(".reader-item").forEach(b => b.classList.toggle("on", b.dataset.id === it.id));
}

/* ---------------------------------------------------------------- council */

function parseBlend(active) {
  return Object.fromEntries(String(active || "").split("+").map(p => p.split(":")).filter(p => p.length === 2).map(([k, v]) => [k, Number(v)]));
}

async function loadCouncil() {
  await pollOverview();
  const c = D.over?.services.council, d = c?.data;
  const chips = d ? [d.active, `session ${d.session_num}`, `holo ${d.holo_mode}`, d.ready_for_production ? "ready for production" : "experimental: on hold"]
    : ["the council on :8091 is not answering"];
  $("cn-chips").replaceChildren(...chips.map(t => h("span", { className: "chip", text: t })));
  for (const id of ["cn-apply", "cn-session", "cn-route"]) $(id).disabled = !d;
  if (!d) { loadFlash1214().catch(() => {}); return; }
  const voices = d.loaded_voices || [], blend = parseBlend(d.active);
  $("cn-voices").replaceChildren(...[...voices, "base"].map(v => h("button", { className: "btn", text: v, onclick: guard(() => swapVoice({ voice: v })) })));
  $("cn-mix").replaceChildren(...voices.map(v => {
    const start = blend[v] ?? (d.active === v ? 1 : 0);
    const out = h("output", { text: start.toFixed(2) });
    return h("label", { className: "mix-row" }, v, h("input", { type: "range", min: "0", max: "1", step: "0.05", value: String(start), data: { voice: v },
      oninput: (e) => { out.textContent = Number(e.target.value).toFixed(2); } }), out);
  }));
  loadFlash1214().catch(() => {});
}

async function loadFlash1214() {
  const [st, ld] = await Promise.all([
    get("/api/studio/flash1214/status"),
    get("/api/studio/flash1214/ledger"),
  ]);
  const chips = st.available
    ? [
        `vessel: ${st.active_vessel_id || "none"}`,
        `fp: ${(st.active_fingerprint || "—").slice(0, 12)}`,
        `in-flight: ${st.in_flight_count}`,
        ld.verified ? `ledger OK (${ld.length})` : "ledger CHECK",
        st.production_hold ? "production_hold=true" : "hold=off",
        st.memory_pressure ? `mem: ${st.memory_pressure.pressure_level} (${st.memory_pressure.used_gib}/${st.memory_pressure.os_visible_gib} GiB)` : null,
      ].filter(Boolean)
    : ["flash1214 unavailable in this process", "production_hold=true"];
  $("f12-chips").replaceChildren(...chips.map(t => h("span", { className: "chip", text: t })));
  const off = !st.available;
  for (const id of ["f12-swap-flash", "f12-swap-qwen", "f12-rollback"]) $(id).disabled = off;
  $("f12-out").textContent = JSON.stringify({ status: st, ledger_head: ld.head || null, recent_events: (ld.events || []).slice(-6) }, null, 2);
}

async function swapFlash1214(targetVesselId) {
  const r = await post("/api/studio/flash1214/swap", { target_vessel_id: targetVesselId, operation_id: `studio-swap-${Date.now()}` });
  $("f12-out").textContent = JSON.stringify(r, null, 2);
  toast(`flash1214 swap: ${r.status}`);
  await loadFlash1214();
}

async function rollbackFlash1214() {
  const r = await post("/api/studio/flash1214/rollback", { operation_id: `studio-rb-${Date.now()}` });
  $("f12-out").textContent = JSON.stringify(r, null, 2);
  toast(`flash1214 rollback: ${r.status}`);
  await loadFlash1214();
}

async function swapVoice(body) {
  const r = await post("/api/studio/council/swap", body);
  $("cn-out").textContent = JSON.stringify(r, null, 2);
  toast(`now speaking: ${r.active}`);
  setTimeout(() => loadCouncil().catch(fail), 2100);               // the overview is cached for two seconds
}

async function routeCouncil() {
  const box = $("cn-verdict"), btn = $("cn-route");
  btn.disabled = true;
  box.replaceChildren(h("p", { className: "hint", text: "routing…" }));
  try {
    const r = (await runJob("/api/studio/council/route", { prompt: $("cn-prompt").value, use_qwen4: $("cn-fuse").checked })).result;
    const rows = [[r.chosen_op ? "decision" : "council", r.chosen_op || r.mesh_op, "big"],
      ["council said", `${r.mesh_op} (${Math.round(100 * r.mesh_conf)}% sure)`], r.qwen4_op ? ["Qwen4 said", r.qwen4_op] : null,
      r.action ? ["policy", String(r.action).replace(/_/g, " ").toLowerCase()] : null, ["voice", r.active]].filter(Boolean);
    box.replaceChildren(h("dl", { className: "verdict" }, ...rows.flatMap(([k, v, cls]) => [h("dt", { text: k }), h("dd", { text: v, className: cls })])),
      h("pre", { className: "render", text: JSON.stringify(r, null, 2) }));
  } catch (e) { box.replaceChildren(h("p", { className: "conflict", text: e.message })); }
  finally { btn.disabled = false; }
}

async function trainCouncil() {
  const yes = await askLine({ title: "Run a training session?", ok: "train",
    text: "This trains every voice for 36 steps and changes the live council's LoRA weights. It can take several minutes." });
  if (!yes) return;
  $("cn-session").disabled = true;
  $("cn-out").textContent = "training…";
  try { $("cn-out").textContent = JSON.stringify((await runJob("/api/studio/council/session", { steps_per_voice: 36, kd_weight: 0.25 })).result, null, 2); }
  catch (e) { $("cn-out").textContent = e.message; }
  finally { loadCouncil().catch(fail); }
}

/* ---------------------------------------------------------------- eval gates */

async function loadEvals() {
  D.evals = await get("/api/studio/evals");
  const frac = (x) => (x?.n ? [x.ok / x.n, `${x.ok}/${x.n}`] : [null, "–"]);
  const num = (v) => (v === null || v === undefined ? [null, "–"] : [Number(v), String(v)]);
  const cols = [
    ["Stage 2", (d) => frac(d.stage2_op_routing)],
    ["OOD", (d) => num(d.ood_60?.mesh_only_acc), (v) => v >= 0.85],
    ["OOD fused", (d) => num(d.ood_60?.selective_fused_acc)],
    ["OOD ECE", (d) => num(d.ood_60?.ece_T1 ?? d.ood_60?.ece), (v) => v <= 0.08],
    ["HC errors", (d) => num(d.ood_60?.telemetry?.high_conf_errors), (v) => v === 0],
    ["Blind", (d) => num(d.blind_final_36?.mesh_only_acc)],
    ["Blind ECE", (d) => num(d.blind_final_36?.ece_T1 ?? d.blind_final_36?.ece), (v) => v <= 0.08],
    ["Paraphrase", (d) => frac(d.paraphrase_holdout_120), (v) => v >= 110 / 120],
    ["Fresh v7", (d) => frac(d.v7_fresh_blind_54)],
    ["Fresh v8", (d) => frac(d.v8_fresh_blind_54)],
    ["G4 ρ", (d) => num(d.shadow_g4_48?.rho_vs_all_rules_v2 ?? d.shadow_g4_48?.rho_changed), (v) => v <= 0.25],
  ];
  $("ev-table").replaceChildren(h("thead", {}, h("tr", {}, h("th", { text: "mesh" }), ...cols.map(([n]) => h("th", { text: n })))),
    h("tbody", {}, ...Object.entries(D.evals.versions).reverse().map(([ver, d]) => h("tr", {}, h("td", {}, h("b", { text: ver })),
      ...cols.map(([, read, gate]) => {
        const [v, label] = read(d), ok = gate && v !== null ? gate(v) : null;
        return h("td", { className: ok === null ? "" : ok ? "gate-ok" : "gate-no", text: ok === null ? label : `${label} ${ok ? "✓" : "✗"}` });
      })))));
  const s = D.evals.soak_2h, k = s?.sustained;
  $("ev-soak").replaceChildren(...(k ? [`2 h soak: ${k.ok.toLocaleString()} ok, ${k.errors} errors`, `peak ${k.peak_temp_c}°C`, `${Math.round(k.peak_vram_mb).toLocaleString()} MB VRAM`]
    : ["no soak summary on disk"]).map(t => h("span", { className: "chip", text: t })));
  if (!D.over) await pollOverview();
  $("ev-checks").replaceChildren(...(D.over?.tools || []).map(t => h("button", { className: "btn", text: t.replace(/_/g, " "), onclick: guard(() => runCheck(t)) })));
}

async function runCheck(name) {
  $("ev-out").textContent = `running ${name}…`;
  try {
    const r = (await runJob("/api/studio/check", { name })).result;
    $("ev-out").textContent = `${name}: exit ${r.exit_code} in ${(r.ms / 1000).toFixed(1)} s\n\n${r.text}`;
  } catch (e) { $("ev-out").textContent = `${name} could not run: ${e.message}`; }
  arrive("evals");
}

/* ---------------------------------------------------------------- packages */

async function loadPackages() {
  const d = await get("/api/studio/artifacts");
  $("pk-repo").textContent = d.repo;
  $("pk-list").replaceChildren(...d.files.map(f => {
    const arch = f.name.endsWith(".pkg.tar.zst");
    return h("div", { className: "panel" }, h("h2", { text: f.name }),
      h("div", { className: "pk-path", text: f.path }), h("div", { className: "pk-path", text: `sha256 ${f.sha256}` }),
      h("div", { className: "row" }, h("span", { className: "hint inline", text: `${fmtBytes(f.bytes)} · built ${new Date(f.mtime * 1000).toLocaleString()}` }),
        h("div", { className: "spacer" }),
        arch ? h("button", { className: "btn accent", text: "copy install command", onclick: () => copyText(`sudo pacman -U '${f.path}'`, "install command") }) : null,
        h("button", { className: "btn ghost", text: "copy path", onclick: () => copyText(f.path, "path") }),
        h("button", { className: "btn ghost", text: "copy checksum", onclick: () => copyText(f.sha256, "checksum") })));
  }));
  if (!d.files.length) $("pk-list").append(h("p", { className: "hint", text: "No wheel, sdist or Arch package has been built in this checkout yet." }));
}

/* ---------------------------------------------------------------- vaults */

async function loadVaults() {
  const roots = await get("/api/studio/vaults");
  if (!roots.some(r => r.id === D.vault && r.mounted)) D.vault = roots.find(r => r.mounted)?.id;
  $("va-roots").replaceChildren(...roots.map(r => h("button", { className: "tile", title: r.path, disabled: !r.mounted, "aria-pressed": String(r.id === D.vault),
    data: { id: r.id }, onclick: () => { D.vault = r.id; loadVaults().catch(fail); if ($("va-q").value.trim()) searchVault().catch(fail); } },
  r.id.replace(/_/g, " "), h("small", { text: r.mounted ? `${r.count} entries at the top` : "not mounted" }))));
}

async function searchVault() {
  const query = $("va-q").value.trim() || "*", vault = D.vault, list = $("va-list");
  list.replaceChildren(h("p", { className: "hint", text: "searching…" }));
  let d;
  try { d = await post("/api/studio/vault/search", { vault, query }); }
  catch (e) { list.replaceChildren(h("p", { className: "hint", text: e.message })); return; }
  $("va-meta").textContent = `${d.count}${d.capped ? "+" : ""} files${d.capped ? "; type more to narrow it" : ""}` +
    (d.timed_out ? ". The disk was slow, so the search stopped after 8 seconds and may be incomplete." : "");
  list.replaceChildren(...d.hits.map(path => {
    const at = path.lastIndexOf("/");
    const b = h("button", { className: "reader-item", onclick: guard(async () => {
      list.querySelectorAll(".on").forEach(x => x.classList.remove("on"));
      b.classList.add("on");
      $("va-title").textContent = path;
      D.vaFile = null;
      try { D.vaFile = await post("/api/studio/vault/read", { vault, path }); $("va-text").textContent = D.vaFile.content; }
      catch (e) { $("va-text").textContent = e.message; }
      $("va-text").scrollTop = 0;
    }) }, path.slice(at + 1), at > 0 ? h("small", { text: path.slice(0, at) }) : null);
    return b;
  }));
  if (!d.hits.length) list.append(h("p", { className: "hint", text: "No file name matches." }));
}

/* ---------------------------------------------------------------- tools: a form per tool, from its schema */

async function loadTools() {
  D.tools = await get("/api/mcp/tools");
  const q = $("mcp-q").value.trim().toLowerCase(), families = new Map();
  const shown = D.tools.filter(t => !q || `${t.name} ${t.description || ""}`.toLowerCase().includes(q));
  for (const t of shown) {
    const fam = t.name.split("_")[0];
    if (!families.has(fam)) families.set(fam, []);
    families.get(fam).push(t);
  }
  $("mcp-count").textContent = `${shown.length} of ${D.tools.length}`;
  $("mcp-list").replaceChildren(...[...families].flatMap(([fam, tools]) => [h("h2", { className: "mcp-family", text: fam }),
    ...tools.map(t => h("button", { className: "mcp-tool", onclick: () => openTool(t) },
      h("span", { className: "name", text: t.name }), h("span", { className: "desc", text: t.description || "" })))]));
}

function openTool(t) {
  S.mcpTool = t;
  $("mcp-call-name").textContent = t.name;
  $("mcp-call-desc").textContent = t.description || "";
  $("mcp-result").textContent = "";
  const need = new Set(t.inputSchema?.required || []), form = $("mcp-form"), readers = {};
  const sync = () => {
    const args = {};
    for (const [k, read] of Object.entries(readers)) { const v = read(); if (v !== undefined) args[k] = v; }
    $("mcp-args").value = JSON.stringify(args, null, 2);
  };
  form.replaceChildren(...Object.entries(t.inputSchema?.properties || {}).map(([k, p]) => {
    let el, wide = false;
    if (p.enum || p.type === "boolean") {
      const opts = p.enum || [true, false];
      el = h("select", {}, h("option", { value: "", text: "default" }), ...opts.map(o => h("option", { value: String(o), text: String(o) })));
      readers[k] = () => (el.value === "" ? undefined : p.enum ? opts.find(o => String(o) === el.value) : el.value === "true");
    } else if (p.type === "number" || p.type === "integer") {
      el = h("input", { type: "number", step: p.type === "integer" ? "1" : "any" });
      readers[k] = () => (el.value === "" ? undefined : Number(el.value));
    } else if (p.type === "array" || p.type === "object") {
      wide = true;
      const list = p.type === "array" && (p.items?.type || "string") === "string";
      el = h("textarea", { rows: "2", placeholder: list ? "one per line" : "JSON" });
      readers[k] = () => {
        const raw = el.value.trim();
        if (!raw) return undefined;
        if (list) return raw.split("\n").map(x => x.trim()).filter(Boolean);
        try { const v = JSON.parse(raw); el.setCustomValidity(""); return v; } catch { el.setCustomValidity("not valid JSON"); return undefined; }
      };
    } else {
      wide = /^(goal|spec|content|text|question|search|replace|query|command|message|body)$/.test(k);
      el = wide ? h("textarea", { rows: "2" }) : h("input", {});
      readers[k] = () => (el.value === "" ? undefined : el.value);
    }
    el.oninput = sync;
    return h("label", { className: "field" + (wide ? " wide" : ""), title: p.description || "" },
      h("span", { className: need.has(k) ? "req" : "", text: k.replace(/_/g, " ") }), el);
  }));
  if (!form.children.length) form.append(h("p", { className: "hint", text: "This tool takes no arguments." }));
  sync();
  $("mcp-call").classList.remove("hidden");
  $("main").scrollTop = 0;
  form.querySelector("input, select, textarea")?.focus();
}

/* ---------------------------------------------------------------- wiring */

Object.assign(VIEW_LOADERS, {
  atrium: loadAtrium,
  engines: async () => { drawEngine(); if (!D.over) await pollOverview(); fillEngines(); $("eng-input").focus(); },
  archive: loadArchive, council: loadCouncil, evals: loadEvals, packages: loadPackages, vaults: loadVaults, services: loadTools,
});

function onEnter(id, fn) { $(id).onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); guard(fn)(); } }; }

function wire() {
  $("kgirl-logo").onclick = () => switchView("atrium");
  $("rail-toggle").onclick = () => toggleRail(!$("rail").classList.contains("open"));
  $("rgb-toggle").onclick = cycleRgb;
  $("palette-open").onclick = openPalette;
  $("palette-q").oninput = renderPalette;
  $("palette-q").onkeydown = (e) => {
    const n = D.palette.length, step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (step && n) { e.preventDefault(); markPalette((D.palAt + step + n) % n); $("pal-" + D.palAt).scrollIntoView({ block: "nearest" }); }
    else if (e.key === "Enter") { e.preventDefault(); runPalette(D.palAt); }
    else if (e.key === "Escape") { e.stopPropagation(); closePalette(); }
    else if (e.key === "Tab") e.preventDefault();
  };
  $("palette").onclick = (e) => { if (e.target === $("palette")) closePalette(); };
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if ($("palette").classList.contains("hidden")) openPalette(); else closePalette();
    } else if (e.altKey && !e.ctrlKey && !e.metaKey && /^Digit[0-6]$/.test(e.code) && !anyModalOpen()) {
      e.preventDefault();
      const n = Number(e.code.slice(5));
      if (n) cycleDeck(n - 1); else switchView("atrium");
    }
  });

  $("oracle").onsubmit = (e) => { e.preventDefault(); const t = $("oracle-q").value.trim(); if (t) { $("oracle-q").value = ""; guard(askKgirl)(t); } };
  $("oracle-engine").onclick = guard(() => { const t = $("oracle-q").value.trim(); $("oracle-q").value = ""; if (t) return askEngine(t); switchView("engines"); });

  $("eng-send").onclick = guard(sendEngine);
  onEnter("eng-input", sendEngine);
  $("eng-stop").onclick = guard(async () => { if (D.engineJob && D.engineJob !== "starting") await post(`/api/jobs/${D.engineJob}/cancel`); });
  $("eng-copy").onclick = () => copyText(transcriptMd(), "conversation");
  $("eng-md").onclick = () => saveFile("kgirl-conversation.md", transcriptMd(), "text/markdown;charset=utf-8");
  $("eng-json").onclick = () => saveFile("kgirl-conversation.json", JSON.stringify(D.transcript, null, 2), "application/json");
  $("eng-clear").onclick = () => { if (D.engineJob) return toast("wait for the reply, or stop it first", true);
    D.transcript = []; store.write("kgirl_engines_v1", []); drawEngine(); toast("cleared here; replies stay in the Archive"); };
  $("eng-paste").onclick = async () => {
    try { $("eng-input").value += await navigator.clipboard.readText(); } catch { toast("the browser blocked the clipboard: press Ctrl+V in the box", true); }
    $("eng-input").focus();
  };
  engineKpis(null);

  $("arc-load").onclick = guard(loadArchive);
  $("arc-kind").onchange = guard(loadArchive);
  onEnter("arc-q", loadArchive);
  $("arc-export").onclick = () => saveFile("kgirl-archive.json", JSON.stringify(D.arcItems || [], null, 2), "application/json");
  $("arc-copy").onclick = () => copyText(D.arc?.content, "output");
  $("arc-dl").onclick = () => (D.arc ? saveFile(`kgirl-${D.arc.kind}-${D.arc.id}.txt`, D.arc.content) : toast("select an output first", true));
  $("arc-chat").onclick = () => (D.arc ? toEngine(D.arc.content) : toast("select an output first", true));

  $("cn-refresh").onclick = guard(loadCouncil);
  $("cn-apply").onclick = guard(() => swapVoice({ voice: "blend", blend: Object.fromEntries([...$("cn-mix").querySelectorAll("input")].map(i => [i.dataset.voice, Number(i.value)])) }));
  $("cn-session").onclick = guard(trainCouncil);
  $("cn-route").onclick = guard(routeCouncil);
  $("f12-refresh").onclick = guard(loadFlash1214);
  $("f12-swap-flash").onclick = guard(() => swapFlash1214("flash1214-working-form-v1"));
  $("f12-swap-qwen").onclick = guard(() => swapFlash1214("tauls-qwen4-mesh-v8"));
  $("f12-rollback").onclick = guard(rollbackFlash1214);

  $("ev-refresh").onclick = guard(loadEvals);
  $("ev-copy").onclick = () => copyText([...$("ev-table").rows].map(r => [...r.cells].map(c => c.textContent).join("\t")).join("\n"), "table");
  $("pk-refresh").onclick = guard(loadPackages);

  $("va-go").onclick = guard(searchVault);
  onEnter("va-q", searchVault);
  $("va-copy").onclick = () => copyText(D.vaFile?.content, "file");
  $("va-dl").onclick = () => (D.vaFile ? saveFile(D.vaFile.path.split("/").pop(), D.vaFile.content) : toast("open a file first", true));
  $("va-chat").onclick = () => (D.vaFile ? toEngine(`From ${D.vaFile.path}:\n\n${D.vaFile.content}`) : toast("open a file first", true));

  $("mcp-q").oninput = guard(loadTools);

  $("nexus-learn-dry").onclick = () => runSubsystem("nexus", "learn_preview");
  $("nexus-checkpoint").onclick = () => runSubsystem("nexus", "checkpoint");
  $("nexus-learn").onclick = guard(async () => {
    if (await askLine({ title: "Run self-learning?", ok: "run", text: "The gates may promote, retire or merge memory fragments. A gate that lowers utility rolls itself back. Preview it first if you are unsure." }))
      return runSubsystem("nexus", "learn");
  });
}

buildRail();
wire();
setRgb(store.read("kgirl_rgb", "cycle"));
pollOverview();
setInterval(() => { if (!document.hidden) pollOverview(); }, 5000);
