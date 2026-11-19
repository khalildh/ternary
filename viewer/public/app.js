const $ = (id) => document.getElementById(id),
  root = "traces/delegate/";
const esc = (s) =>
  String(s).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const pretty = (x) => JSON.stringify(x, null, 2),
  phaseName = (p) =>
    ["Begin", "Block 1", "Block 2 / skill", "Block 3", "Block 4", "Finish"][p];
let manifest,
  catalogue,
  tick = 50,
  request = 0,
  live = false;
const cache = new Map();
async function get(path) {
  if (cache.has(path)) return cache.get(path);
  const r = await fetch(root + path);
  if (!r.ok) throw Error(`Trace unavailable (${r.status})`);
  const bytes = await r.arrayBuffer();
  if (path !== "manifest.json" && manifest.files[path]) {
    const hash = Array.from(
      new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
      (b) => b.toString(16).padStart(2, "0"),
    ).join("");
    if (hash !== manifest.files[path]) throw Error("Trace hash mismatch");
  }
  const x = JSON.parse(new TextDecoder().decode(bytes));
  cache.set(path, x);
  if (cache.size > 12) cache.delete(cache.keys().next().value);
  return x;
}
const option = (v, label) => `<option value="${esc(v)}">${esc(label)}</option>`;
function nodes() {
  const matches = catalogue.nodes.filter(
    (n) => n.component === $("component").value,
  );
  $("node").innerHTML = matches
    .map((n) =>
      option(
        n.id,
        `${n.name} · ${n.op} · ${n.gates.toLocaleString()} gates${n.captured_wires.length ? " · recorded" : ""}`,
      ),
    )
    .join("");
  $("node").value = (
    matches.find((n) => n.captured_wires.includes(5258124)) ||
    matches.find((n) => n.captured_wires.length) ||
    matches[0]
  ).id;
  selectNode();
}
function selectNode() {
  $("gate-offset").value = "";
  const n = catalogue.nodes.find((n) => n.id === Number($("node").value)),
    gate = catalogue.selection.find((g) => g.node === n.id);
  $("element").value = gate?.element ?? 0;
  $("element").max =
    n.shape.reduce((s, a) => s + a.reduce((v, x) => v * x, 1), 0) - 1;
  render();
}
function lines(s) {
  return `<div class="metadata">${esc(s.file)} · SHA ${esc(s.sha256.slice(0, 12))}</div><pre>${s.lines.map((l) => `${l.line}  ${esc(l.text)}`).join("\n")}</pre>`;
}
async function render(liveData) {
  const version = ++request;
  try {
    tick = Math.max(1, Math.min(manifest.timeline.length, tick));
    $("tick").value = tick;
    $("tick-label").textContent = `Tick ${tick} / ${manifest.timeline.length}`;
    const ctx = manifest.timeline[tick - 1].context;
    $("context").textContent =
      `${phaseName(ctx.phase)} · position ${ctx.at} · latched actor ${ctx.ctx_owner} · context address ${ctx.ctx_address}. Begin context is the previous latch until this tick executes.`;
    document
      .querySelectorAll("#timeline button")
      .forEach((b, i) => b.classList.toggle("active", i + 1 === tick));
    const name = String(tick).padStart(4, "0");
    const [base, changed] = await Promise.all([
      get(`baseline/${name}.json`),
      get(`intervention/${name}.json`),
    ]);
    if (version !== request) return;
    const current =
        liveData || ($("variant").value === "baseline" ? base : changed),
      node = catalogue.nodes.find((n) => n.id === Number($("node").value)),
      element = Number($("element").value);
    const gate =
        liveData?.selection[0] ||
        catalogue.selection.find(
          (g) => g.node === node.id && g.element === element,
        ),
      values = gate && current.details.find((d) => d.wire === gate.wire);
    $("node-info").innerHTML =
      `<p class="metadata">${esc(node.kind)} provenance<br>Shape ${esc(pretty(node.shape))}<br>${node.id === 674 ? `Head ${Math.floor(element / 160)} · key position ${element % 160}<br>` : ""}${node.gates.toLocaleString()} scalar gates<br>Source tensor ${esc(node.base)} · ${esc(node.base_op)}</p>`;
    $("tensor-title").textContent = `${node.var} · ${node.base_op}`;
    $("status").textContent =
      `${liveData ? "Live computation" : "Verified replay"} · all ${current.parity.raw_scalars.toLocaleString()} state/observer scalars equal across three backends · ${current.parity.internal_scalars} selected native SSA values checked.`;
    if (!values) {
      $("tensor").innerHTML =
        `<p>This tensor element is not in the bounded replay capture. ${live ? "Use live capture for this element." : "A live server with the pinned artifact bundle can capture additional elements."}</p>`;
      $("gate").innerHTML =
        `<p>${node.gates.toLocaleString()} gates belong to this source operation. They are not downloaded into the browser.</p>`;
      $("native").innerHTML =
        "<p>No statement or value is fabricated for an uncaptured element.</p>";
      $("comparison").innerHTML = "";
      return;
    }
    $("tensor").innerHTML =
      `<div class="metadata">${esc(gate.base)}[${gate.element >= 0 ? gate.element : "lowering intermediate"}] · shape ${esc(gate.shape.map((x) => x.join(" × ")).join(", "))}</div><div class="value">${esc(values.structured ?? "intermediate")}</div><p>${values.structured === undefined ? "A lowering intermediate, without an identical high-level boundary." : "Independently evaluated in the structured graph."}</p><pre>${esc(gate.structured_source.file)}:${gate.structured_source.line}\n${esc(gate.structured_source.text)}</pre>${values.structured_inputs ? `<details><summary>Structured inputs (first 8 values)</summary><pre>${esc(pretty(values.structured_inputs))}</pre></details>` : ""}`;
    $("gate").innerHTML =
      `<div class="metadata">Gate ${gate.row.toLocaleString()} · wire ${gate.wire.toLocaleString()}</div><div class="value">${esc(values.lowered)}</div><pre>L = ${esc(values.left.sum)}\nG = ${esc(values.gate.sum)}\nL × max(G, 0)\nnatural predicate: ${values.natural_open}\nselected predicate: ${values.selected_open}</pre><details><summary>Actual operand values</summary><pre>${esc(pretty({ left: values.left.operands, gate: values.gate.operands }))}</pre></details>`;
    $("native").innerHTML =
      `<div class="value">${esc(values.native)}</div><div class="metadata">Read from native SSA cell v[${gate.wire}] after successful execution.</div>${lines(gate.source)}${gate.source.helper ? `<details><summary>Shared arithmetic helper</summary>${lines(gate.source.helper)}</details>` : ""}`;
    const b = base.details.find((x) => x.wire === gate.wire),
      c = changed.details.find((x) => x.wire === gate.wire);
    $("comparison").innerHTML =
      `<table><thead><tr><th>Boundary</th><th>Baseline</th><th>Intervention</th></tr></thead><tbody>${["structured", "lowered", "native"].map((k) => `<tr><td>${k}</td><td>${esc(b?.[k] ?? "not in replay")}</td><td class="${b?.[k] !== c?.[k] ? "change" : ""}">${esc(c?.[k] ?? "not in replay")}</td></tr>`).join("")}</tbody></table><p>${base.output_sha256 === changed.output_sha256 ? "Complete tick outputs agree between variants." : "The intervention has propagated to the tick output."} First divergence: tick ${manifest.first_divergence_tick}. ${manifest.first_behavior_divergence_at === null ? "No token/actor/forced-decision divergence in this completed conversation." : `First behavioral divergence: position ${manifest.first_behavior_divergence_at}.`}</p>`;
  } catch (e) {
    $("status").textContent = e.message;
    $("status").classList.add("error");
  }
}
function move(d) {
  let t = tick + d,
    p = $("phase").value;
  while (
    t >= 1 &&
    t <= manifest.timeline.length &&
    p !== "all" &&
    manifest.timeline[t - 1].context.phase !== Number(p)
  )
    t += d;
  if (t >= 1 && t <= manifest.timeline.length) {
    tick = t;
    render();
  }
}
async function initialize() {
  manifest = await get("manifest.json");
  if (manifest.format !== "synchronized-computation-v1")
    throw Error("Unsupported trace version");
  catalogue = await get("catalogue.json");
  $("mode").textContent = "Verified precomputed replay";
  $("component").innerHTML = [
    ...new Set(catalogue.nodes.map((n) => n.component)),
  ]
    .sort()
    .map((n) => option(n, n))
    .join("");
  $("component").value = "attn.mix";
  $("tick").max = manifest.timeline.length;
  $("timeline").innerHTML = manifest.timeline
    .map(
      (t) =>
        `<button aria-label="Tick ${t.tick}: ${phaseName(t.context.phase)}" title="Tick ${t.tick}: ${phaseName(t.context.phase)}" class="${t.equal_across_variants ? "" : "changed"}"></button>`,
    )
    .join("");
  document.querySelectorAll("#timeline button").forEach(
    (b, i) =>
      (b.onclick = () => {
        tick = i + 1;
        render();
      }),
  );
  $("coverage").textContent =
    `${manifest.coverage.gates.toLocaleString()} gates · ${manifest.coverage.nodes} tensor operations. ${manifest.coverage.captured_gates} representative gates and their operands recorded; all ${manifest.coverage.verified_ticks} ticks verified.`;
  $("identity").textContent = pretty(manifest.identity);
  $("conversation").innerHTML = manifest.summaries.baseline.actors
    .map(
      (a) =>
        `<div class="actor"><strong>Actor ${a.owner}</strong><div class="tokens">${a.tokens.map(esc).join(" ")}</div></div>`,
    )
    .join("");
  $("outcome").innerHTML =
    `<p>${esc(manifest.intervention.operation)}</p><p>${esc(manifest.intervention.semantics)}</p><p>After tick ${manifest.propagation?.decision_tick ?? 54}, BOOK_B − BOOK_A logit margin: ${esc(manifest.propagation?.book_margin.baseline ?? "not recorded")} baseline; ${esc(manifest.propagation?.book_margin.intervention ?? "not recorded")} intervention.</p><table><tr><th>Run</th><th>Answer</th><th>Halted</th></tr>${Object.entries(
      manifest.summaries,
    )
      .map(
        ([k, v]) =>
          `<tr><td>${k}</td><td>${v.answer.map(esc).join(" ")}</td><td>${v.halted}</td></tr>`,
      )
      .join(
        "",
      )}</table><h2>Mid-layer skill events</h2><pre>${esc(pretty(manifest.summaries.baseline.skill_events))}</pre><p>Preserved behavior with changed internal values is a measured behavioral null, not evidence of global dispensability.</p>`;
  nodes();
  try {
    const r = await fetch("/api/status");
    if (r.ok) {
      live = (await r.json()).live;
      $("live").disabled = !live;
      if (live) $("mode").textContent = "Replay · live capture available";
    }
  } catch {}
}
$("tick").oninput = (e) => {
  tick = Number(e.target.value);
  render();
};
$("previous").onclick = () => move(-1);
$("next").onclick = () => move(1);
$("divergence").onclick = () => {
  tick = manifest.first_divergence_tick || 1;
  render();
};
$("component").onchange = nodes;
$("node").onchange = selectNode;
$("element").onchange = () => render();
$("variant").onchange = () => render();
$("phase").onchange = () => {
  if (
    $("phase").value !== "all" &&
    manifest.timeline[tick - 1].context.phase !== Number($("phase").value)
  )
    move(1);
};
$("live").onclick = async () => {
  const button = $("live");
  const selectionKey = JSON.stringify([
    tick,
    $("variant").value,
    $("node").value,
    $("element").value,
    $("gate-offset").value,
  ]);
  button.disabled = true;
  button.textContent = "Computing…";
  try {
    const r = await fetch("/api/tick", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tick,
        variant: $("variant").value,
        node: Number($("node").value),
        element: Number($("element").value),
        gate:
          $("gate-offset").value === "" ? null : Number($("gate-offset").value),
      }),
    });
    const data = await r.json();
    if (!r.ok) throw Error(data.error);
    if (
      selectionKey ===
      JSON.stringify([
        tick,
        $("variant").value,
        $("node").value,
        $("element").value,
        $("gate-offset").value,
      ])
    )
      await render(data);
  } catch (e) {
    $("status").textContent = e.message;
  } finally {
    button.disabled = false;
    button.textContent = "Compute this tick live";
  }
};
initialize().catch((e) => {
  $("status").textContent = e.message;
  $("status").classList.add("error");
});
