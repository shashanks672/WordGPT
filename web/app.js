"use strict";

const $ = (id) => document.getElementById(id);
const all = (selector) => Array.from(document.querySelectorAll(selector));
const el = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
};
const paths = {
  panel: "M4 4h16v16H4z M10 4v16 M10 10h10",
  columns: "M3 4h7v16H3z M14 4h7v16h-7z",
  history: "M3 5v5h5 M3.4 10a9 9 0 1 1 .8 6 M12 7v5l3 2",
  moon: "M20.7 14A9 9 0 0 1 10 3.3 9 9 0 1 0 20.7 14Z",
  sun: "M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0",
  github:
    "M9 22v-3.5c-4 1.3-4-2.2-6-2.5m12 6v-3.5c0-1.3-.3-2-1-2.5 3.3-.4 6.7-1.6 6.7-7 0-1.3-.5-2.6-1.5-3.5.2-.9.2-2-.2-3.5 0 0-1.3-.3-4 1a14 14 0 0 0-6 0C6.3 1.7 5 2 5 2c-.5 1.5-.5 2.6-.2 3.5A5 5 0 0 0 3.3 9c0 5.4 3.4 6.6 6.7 7-.7.5-1 1.2-1 2.5",
  external: "M6 18 18 6M6 6h12v12",
  pen: "M4 16 17 3a2 2 0 0 1 3 3L7 19l-5 2z M14 6l4 4M12 21h9",
  shuffle: "M3 6h3c5 0 7 12 12 12h3m-3-3 3 3-3 3M3 18h3c2 0 3-1 4-3m4-6c1-2 2-3 4-3h3m-3-3 3 3-3 3",
  copy: "M9 9h12v12H9z M5 15H3V3h12v2",
  trash: "M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7",
  plus: "M5 12h14M12 5v14",
  spark: "M10 4c1 6 2 8 8 9-6 1-7 3-8 9-1-6-2-8-8-9 6-1 7-3 8-9zM19 2v6m-3-3h6",
  stop: "M6 6h12v12H6z",
  layers: "m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5",
  info: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v5m0-9v.5",
  sliders: "M3 5h5m4 0h9M8 3h4v4H8z M3 12h11m4 0h3m-7-2h4v4h-4z M3 19h3m4 0h11M6 17h4v4H6z",
  reset: "M3 4v6h6 M3 10a9 9 0 1 1 2 8",
  dice: "M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2M7 7h.2M17 7h.2M12 12h.2M7 17h.2M17 17h.2",
  cpu: "M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  chevron: "m9 6 6 6-6 6",
  x: "M5 5l14 14M5 19 19 5",
};
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const path = document.createElementNS(svg.namespaceURI, "path");
  path.setAttribute("d", paths[name]);
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  for (const [attr, val] of Object.entries({
    stroke: "currentColor",
    "stroke-width": 1.8,
    fill: "none",
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
  }))
    path.setAttribute(attr, val);
  svg.append(path);
  return svg;
}
all("[data-icon]").forEach((n) => n.replaceWith(icon(n.dataset.icon)));

// Draw the dotted ribbon once per resize, never in the inference loop.
function ribbon() {
  const canvas = $("wave");
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  const ratio = Math.min(devicePixelRatio, 2);
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const start = w * (w < 820 ? 0.56 : 0.42);
  for (let band = 0; band < 42; band++) {
    const v = band / 41;
    ctx.fillStyle = "hsl(" + (247 + 20 * v) + " 90% " + (63 + 10 * v) + "%)";
    for (let x = start; x < w; x += 4.7) {
      const t = (x - start) / (w - start);
      const y =
        h *
        (0.51 + 0.26 * Math.sin(t * 10.6 + v * 2.5 - 1) + 0.29 * (v - 0.5) - 0.12 * Math.cos(7 * t - 3 * v));
      ctx.globalAlpha = Math.min(1, t * 3.3) * (0.18 + 0.64 * (1 - v));
      ctx.beginPath();
      ctx.arc(x, y, 0.65 + 0.58 * (1 - v), 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
new ResizeObserver(ribbon).observe($("wave"));

const examples = [
  "The stars above the ocean",
  "The future of artificial intelligence",
  "A small robot",
  "The wind in the forest",
  "The moon",
  "The ocean at dawn",
];
const controls = [
  ["temperature", "Temperature", 0.1, 2, 0.05, 0.85, "Higher values spread probability across more words."],
  ["top_k", "Top-k", 1, 100, 1, 20, "Keep the k highest scoring words."],
  ["top_p", "Top-p", 0.05, 1, 0.05, 0.9, "Keep enough of the ranked words to reach this probability mass."],
  [
    "limit",
    "Max new tokens",
    1,
    64,
    1,
    15,
    "Stop after this many new tokens, or after two sentences with Mini.",
  ],
];
let engine,
  page,
  snapshot,
  run,
  inspectionId = 0,
  timer,
  toastTimer;
let mode = "sample",
  view = "choices",
  generated = [],
  comparison = null;
let historyRuns = [],
  persistent = false;
const historyKey = "wordgpt.runs.v1";
try {
  const saved = JSON.parse(localStorage.getItem(historyKey) || "[]");
  if (Array.isArray(saved)) historyRuns = saved.slice(0, 30);
  document.documentElement.classList.toggle("dark", localStorage.getItem("wordgpt.theme") === "dark");
  persistent = true;
} catch {
  /* Private or local-file browsing can disable storage. */
}

function toast(text) {
  clearTimeout(toastTimer);
  $("toast").textContent = text;
  $("toast").hidden = false;
  toastTimer = setTimeout(() => ($("toast").hidden = true), 2300);
}
function error(message = "") {
  $("error").textContent = message;
  $("error").hidden = !message;
}
function themeIcon() {
  $("theme").replaceChildren(icon(document.documentElement.classList.contains("dark") ? "sun" : "moon"));
}
themeIcon();
$("theme").onclick = () => {
  const dark = document.documentElement.classList.toggle("dark");
  themeIcon();
  try {
    localStorage.setItem("wordgpt.theme", dark ? "dark" : "light");
  } catch {}
};

for (const [key, name, min, max, step, initial, help] of controls) {
  const group = el("div", undefined, "range");
  const row = el("div", undefined, "row");
  const label = el("label", name),
    input = el("input"),
    output = el("output");
  label.htmlFor = key;
  group.title = help;
  output.setAttribute("for", key);
  Object.assign(input, { type: "range", min, max, step, value: initial, id: key });
  input.oninput = () => {
    updateControls();
    refresh();
  };
  row.append(label, output);
  group.append(row, input);
  $("sliders").append(group);
}

function settings() {
  return {
    mode,
    seed: Number($("seed").value),
    top_k: Number($("top_k").value),
    top_p: Number($("top_p").value),
    temperature: Number($("temperature").value),
  };
}
function applySettings(options) {
  mode = options.mode;
  for (const key of ["seed", ...controls.map((c) => c[0])]) $(key).value = options[key];
  updateControls();
}
function updateControls() {
  const greedy = mode === "greedy" && page !== "compare";
  for (const [key, , min, max, step] of controls) {
    const range = $(key);
    range.previousElementSibling.lastElementChild.value = Number(range.value).toFixed(step < 1 ? 2 : 0);
    range.style.setProperty("--value", (100 * (range.value - min)) / (max - min) + "%");
    range.disabled = !!run || (greedy && key !== "limit");
  }
  for (const button of all("[data-mode]")) {
    button.setAttribute("aria-pressed", button.dataset.mode === mode);
    button.disabled = !!run;
  }
  $("random").disabled = $("seed").disabled = !!run || greedy;
  $("reset").disabled = $("example").disabled = $("clear").disabled = !!run;
  $("prompt").readOnly = !!run;
  $("edit").disabled = !!run;
  $("add").disabled = !!run || !snapshot;
  $("generate").disabled = !run && (!engine || !$("prompt").value.trim());
  $("generate").replaceChildren(
    icon(run ? "stop" : page === "compare" ? "columns" : "spark"),
    run ? "Stop" : page === "compare" ? "Compare" : "Generate",
  );
}
all("[data-mode]").forEach(
  (button) =>
    (button.onclick = () => {
      mode = button.dataset.mode;
      updateControls();
      refresh();
    }),
);
$("reset").onclick = () => {
  applySettings({ mode: "sample", seed: 7, ...Object.fromEntries(controls.map((c) => [c[0], c[5]])) });
  refresh();
};
$("seed").onchange = () => {
  $("seed").value = Math.max(0, Math.min(2147483647, Math.trunc(Number($("seed").value) || 0)));
  refresh();
};
$("random").onclick = () => {
  $("seed").value = Math.floor(Math.random() * 100000);
  refresh();
};

function draw() {
  const chart = $("chart");
  chart.replaceChildren();
  all("[data-view]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.view === view));
  if (!snapshot) {
    chart.append(
      el(
        "p",
        $("prompt").value.trim() ? "Computing predictions…" : "Enter a prompt to inspect the model.",
        "hint",
      ),
    );
    return;
  }
  const { choices, tokens, attention } = snapshot;
  if (view === "choices") {
    for (const [i, choice] of choices.entries()) {
      const row = el("button", undefined, "prediction");
      const bar = el("div", undefined, "track"),
        fill = el("div", undefined, "fill");
      fill.style.width = (100 * choice.probability) / choices[0].probability + "%";
      fill.style.opacity = 1 - i * 0.09;
      bar.append(fill);
      row.title = "Append “" + choice.word + "”";
      row.disabled = !!run;
      row.onclick = () => append(choice);
      row.append(
        el("b", choice.word),
        bar,
        el("span", (100 * choice.probability).toFixed(1) + "%", "measure"),
        icon("plus"),
      );
      chart.append(row);
    }
    chart.append(
      el(
        "p",
        mode === "greedy"
          ? "Greedy always selects the highest-scoring word."
          : "Select a word to append it. Bars are relative to the top probability after sampling filters.",
        "hint",
      ),
    );
  } else if (view === "tokens") {
    for (const { id, word } of tokens) {
      const badge = el("span", word, "badge" + (id ? "" : " unknown"));
      badge.append(el("small", id ? "#" + id : "UNK · 0"));
      chart.append(badge);
    }
    chart.append(
      el("p", "These are the token IDs in the current context window. Punctuation gets its own ID.", "hint"),
    );
  } else {
    const grid = el("div", undefined, "heat");
    const labels = tokens.slice(-attention.length).map((t) => t.word);
    grid.style.gridTemplateColumns = "85px repeat(" + labels.length + ", minmax(23px, 1fr))";
    grid.append(el("span"));
    labels.forEach((word, i) => {
      const label = el("span", String(i + 1), "attention-label");
      label.title = word;
      grid.append(label);
    });
    const hint = el(
      "p",
      "Last layer, averaged across heads. Hover or focus a cell to see its weight.",
      "hint",
    );
    attention.forEach((row, i) => {
      grid.append(el("span", i + 1 + " · " + labels[i], "attention-label"));
      row.forEach((p, j) => {
        const cell = el("div", undefined, "heat-cell");
        cell.style.opacity = i < j ? 0 : 0.06 + 0.94 * Math.sqrt(p);
        if (j <= i) {
          cell.title = labels[i] + " → " + labels[j] + " · " + (100 * p).toFixed(2) + "%";
          cell.tabIndex = 0;
          cell.setAttribute("aria-label", cell.title);
          cell.onfocus = cell.onmouseenter = () => (hint.textContent = cell.title);
        }
        grid.append(cell);
      });
    });
    chart.append(grid, hint);
    if (tokens.length > 16)
      chart.append(
        el("p", "Showing the last 16 positions. Earlier words can also receive attention.", "hint"),
      );
  }
}
all("[data-view]").forEach(
  (b) =>
    (b.onclick = () => {
      view = b.dataset.view;
      draw();
    }),
);

function output() {
  const hasText = generated.length > 0 && page === "playground";
  $("prompt").hidden = hasText;
  $("edit").hidden = $("completion").hidden = !hasText;
  $("prefix").textContent = $("prompt").value.trimEnd();
  $("continuation").textContent = WordGPT.join(generated.map((g) => g.word));
}
function showStats(result) {
  const { unknown, total, tokens } = result;
  $("count").textContent = tokens.length + " / " + engine.info.context + " tokens";
  const warnings = [];
  if (unknown)
    warnings.push(
      unknown +
        " unknown " +
        (unknown === 1 ? "token" : "tokens") +
        " mapped to <UNK>. Try an example for better results.",
    );
  if (total > tokens.length)
    warnings.push("Only the most recent " + tokens.length + " tokens are in context.");
  $("warning").textContent = warnings.join(" ");
  $("warning").hidden = !warnings.length;
}
function request(items, options = settings()) {
  return engine.step({ prompt: $("prompt").value, generated: items.map((g) => g.id), ...options });
}
async function inspect(id) {
  try {
    const response = await request(generated);
    if (id !== inspectionId) return;
    snapshot = response;
    showStats(response);
    draw();
    updateControls();
  } catch (e) {
    if (id === inspectionId) error(e.message);
  }
}
function refresh() {
  const id = ++inspectionId;
  clearTimeout(timer);
  snapshot = null;
  error();
  if (page === "compare") showPair(null);
  $("warning").hidden = true;
  if ($("prompt").value.length > 1000) {
    error("Shorten the prompt to 1,000 characters.");
    output();
    draw();
    updateControls();
    return;
  }
  if (!$("prompt").value.trim()) $("count").textContent = "0 tokens";
  else if (engine && page !== "history") timer = setTimeout(() => inspect(id), 95);
  output();
  draw();
  updateControls();
}
function newPrompt(text) {
  generated = [];
  $("prompt").value = text;
  refresh();
}
$("prompt").oninput = () => {
  generated = [];
  refresh();
};
$("example").onclick = () => newPrompt(examples[(examples.indexOf($("prompt").value) + 1) % examples.length]);
$("clear").onclick = () => {
  newPrompt("");
  $("prompt").focus();
};
$("edit").onclick = () => {
  newPrompt($("prefix").textContent + $("continuation").textContent);
  $("prompt").focus();
};
$("copy").onclick = async () => {
  const text = comparison
    ? ["sampled", "greedy"].map((k) => $(k).textContent).join("\n\n")
    : $("prompt").hidden
      ? $("completion").textContent
      : $("prompt").value;
  try {
    await navigator.clipboard.writeText(text);
    toast("Copied to clipboard");
  } catch {
    const box = el("textarea");
    box.value = text;
    document.body.append(box);
    box.select();
    const copied = document.execCommand?.("copy");
    box.remove();
    toast(copied ? "Copied to clipboard" : "Select the text to copy it.");
  }
};

function showPair(pair) {
  comparison = pair;
  for (const key of ["sampled", "greedy"]) {
    const target = $(key);
    if (!pair) target.textContent = key === "sampled" ? "Your settings" : "Most likely token at each step";
    else
      target.replaceChildren(
        $("prompt").value.trimEnd(),
        el("span", WordGPT.join(pair[key].map((t) => t.word)), "result"),
      );
  }
}
function append({ id, word }) {
  if (!snapshot || run) return;
  generated.push({ id, word });
  saveRun();
  rollContext();
  refresh();
}
$("add").onclick = () => append(snapshot);

function rollContext() {
  if (generated.length >= 64) {
    $("prompt").value = $("prompt").value.trimEnd() + WordGPT.join(generated.map((g) => g.word));
    generated = [];
  }
}
function stop() {
  if (run) run.abort();
  run = null;
  updateControls();
}
async function generate() {
  if (run) {
    stop();
    if (page === "playground") refresh();
    return;
  }
  if (!engine || !$("prompt").value.trim() || page === "history") return;
  if (!$("seed").checkValidity()) {
    $("seed").reportValidity();
    return;
  }
  if ($("prompt").value.length > 1000) {
    error("Shorten the prompt to 1,000 characters.");
    return;
  }
  clearTimeout(timer);
  ++inspectionId;
  error();
  run = new AbortController();
  const job = run,
    options = settings(),
    limit = Number($("limit").value);
  const compare = page === "compare";
  const streams = compare ? { sampled: [], greedy: [] } : { single: generated };
  const done = new Set();
  const start = generated.length;
  if (compare) showPair(streams);
  updateControls();
  draw();
  try {
    for (let i = 0; i < limit && !job.signal.aborted; i++) {
      for (const [key, items] of Object.entries(streams)) {
        if (done.has(key)) continue;
        const response = await request(items, {
          ...options,
          mode: compare ? (key === "sampled" ? "sample" : "greedy") : options.mode,
        });
        if (job.signal.aborted) return;
        items.push({ id: response.id, word: response.word });
        if (
          items.length >= 64 ||
          (engine.info.name === "WordGPT Mini" &&
            items.slice(compare ? 0 : start).filter((t) => t.word === ".").length >= 2)
        )
          done.add(key);
        if (!compare) {
          snapshot = response;
          draw();
          output();
          $("count").textContent = i + 1 + " generated";
        }
      }
      if (compare) showPair(streams);
      if (done.size === Object.keys(streams).length) break;
      await new Promise((resolve) => setTimeout(resolve, 65));
    }
    if (job.signal.aborted) return;
    saveRun();
    if (!compare) rollContext();
    toast(compare ? "Comparison saved" : "Generation complete");
  } catch (e) {
    if (!job.signal.aborted) error(e.message);
  } finally {
    if (run === job) {
      stop();
      if (!compare) {
        output();
        snapshot = null;
        updateControls();
        draw();
        inspect(++inspectionId);
      }
    }
  }
}
$("generate").onclick = generate;
document.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey) && !$("dialog").open) {
    event.preventDefault();
    generate();
  }
});

function persist() {
  try {
    localStorage.setItem(historyKey, JSON.stringify(historyRuns));
  } catch {
    persistent = false;
  }
}
function saveRun() {
  historyRuns.unshift(
    structuredClone({
      date: Date.now(),
      name: engine.info.name,
      prompt: $("prompt").value,
      generated,
      comparison,
      options: { ...settings(), limit: Number($("limit").value) },
    }),
  );
  historyRuns.length = Math.min(30, historyRuns.length);
  persist();
}
function renderHistory() {
  $("runs").replaceChildren();
  $("clearHistory").disabled = !historyRuns.length;
  $("storage").textContent = persistent
    ? "Up to 30 recent runs are saved in this browser."
    : "Storage is unavailable. Runs last for this session only.";
  if (!historyRuns.length)
    $("runs").append(el("p", "No runs yet. Generate some text to save your first experiment.", "hint"));
  historyRuns.forEach((entry, index) => {
    const card = el("div", undefined, "run");
    const head = el("div", undefined, "row"),
      actions = el("div", undefined, "row");
    const label = entry.comparison ? "Comparison" : entry.options.mode === "sample" ? "Sampling" : "Greedy";
    head.append(el("strong", entry.name + " · " + label), el("time", new Date(entry.date).toLocaleString()));
    for (const items of entry.comparison ? Object.values(entry.comparison) : [entry.generated]) {
      const line = el("p", entry.prompt);
      if (entry.comparison)
        line.prepend(el("strong", items === entry.comparison.sampled ? "Sampling · " : "Greedy · "));
      line.append(el("span", WordGPT.join(items.map((g) => g.word)), "result"));
      card.append(line);
    }
    const remove = el("button", "Delete", "plain small");
    remove.onclick = () => {
      historyRuns.splice(index, 1);
      persist();
      renderHistory();
    };
    const restore = el("button", "Restore", "secondary");
    restore.onclick = () => {
      if (!engine) return;
      const target = entry.comparison ? "compare" : "playground";
      location.hash = target;
      navigate(target);
      applySettings(entry.options);
      newPrompt(entry.prompt);
      if (entry.name !== engine.info.name) {
        toast("Different model loaded. Restored prompt and settings only.");
      } else if (entry.comparison) showPair(structuredClone(entry.comparison));
      else {
        generated = structuredClone(entry.generated);
        rollContext();
        refresh();
      }
    };
    const buttons = el("div", undefined, "actions");
    buttons.append(remove, restore);
    actions.append(
      el(
        "small",
        "Temperature " +
          entry.options.temperature +
          " · Top-k " +
          entry.options.top_k +
          " · Top-p " +
          entry.options.top_p +
          " · Seed " +
          entry.options.seed,
      ),
      buttons,
    );
    card.prepend(head);
    card.append(actions);
    $("runs").append(card);
  });
}
function modal(title, ...nodes) {
  $("dialogTitle").textContent = title;
  $("body").replaceChildren(...nodes);
  $("dialog").showModal();
}
$("clearHistory").onclick = () => {
  const confirm = el("button", "Clear history", "primary");
  confirm.onclick = () => {
    historyRuns = [];
    persist();
    renderHistory();
    $("dialog").close();
  };
  modal(
    "Clear all runs?",
    el("p", "This will remove the saved prompts and completions from this browser."),
    confirm,
  );
};
$("close").onclick = () => $("dialog").close();
$("model").onclick = $("architecture").onclick = () => {
  if (!engine) return;
  const m = engine.info;
  const rows = [
    ["Parameters", m.params],
    ["Vocabulary", m.vocab],
    ["Context window", m.context + " tokens"],
    ["Transformer layers", m.layers],
    ["Heads per layer", m.heads],
    ["Embedding width", m.width],
  ].map(([k, v]) => {
    const row = el("div", undefined, "row stat");
    row.append(el("span", k), el("strong", v.toLocaleString("en-US")));
    return row;
  });
  modal(
    m.name,
    el(
      "p",
      m.name === "WordGPT Mini"
        ? "A small decoder trained on synthetic scenes. Try the examples to stay within its vocabulary. Generation stops after two sentences or the token limit."
        : "A word-level decoder loaded from your local PyTorch checkpoint.",
    ),
    ...rows,
    el(
      "p",
      "WordGPT uses causal self-attention and shared input and output embeddings. It completes text and can repeat itself or invent details.",
    ),
  );
};
$("help").onclick = () =>
  modal(
    "Reading the inspector",
    el(
      "p",
      "Next token shows up to six choices after filtering. Temperature changes the spread. Top-k limits candidates by rank and top-p keeps enough of them to reach the requested probability mass.",
    ),
    el(
      "p",
      "Attention shows how much weight each row gives to the words in each column. Darker cells mean higher weights. Attention alone cannot explain a prediction.",
    ),
    el(
      "p",
      "Token IDs show the words the model sees. Unknown words share ID 0. The model can only use its most recent context window.",
    ),
  );

const pages = {
  playground: ["Text playground", "Generate text and explore how a Transformer predicts the next word."],
  compare: ["Compare decoding", "See how sampling and greedy decoding continue the same prompt."],
  history: ["Run history", "Revisit your prompts, continuations and settings."],
};
function navigate(target) {
  if (!Object.hasOwn(pages, target)) target = "playground";
  if (page === target) return;
  stop();
  page = target;
  const [title, subtitle] = pages[page];
  $("title").textContent = title;
  $("subtitle").textContent = subtitle;
  document.title = "WordGPT · " + title;
  for (const link of all("nav a")) {
    if (link.hash === "#" + page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("workspace").hidden = page === "history";
  $("historyPanel").hidden = page !== "history";
  $("inspector").hidden = $("add").hidden = $("decoding").hidden = page === "compare";
  $("comparison").hidden = page !== "compare";
  comparison = null;
  if (page === "history") renderHistory();
  if (page === "compare") generated = [];
  refresh();
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", () => navigate(location.hash.slice(1)));

async function init() {
  navigate(location.hash.slice(1));
  try {
    let info;
    if (
      !document.documentElement.hasAttribute("data-offline") &&
      (location.protocol === "http:" || location.protocol === "https:")
    ) {
      const response = await fetch("./api/info");
      if (response.ok && response.headers.get("content-type")?.includes("application/json"))
        info = await response.json();
      else if (!response.ok && response.status !== 404) throw Error("Model service unavailable.");
    }
    if (info) {
      engine = {
        info,
        async step(payload) {
          const result = await fetch("./api/step", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
            signal: run?.signal,
          });
          if (!result.ok) throw Error("Prediction failed. Check the prompt and model service.");
          return result.json();
        },
      };
    } else engine = WordGPT.create(WORDGPT_WEIGHTS);
    $("modelName").textContent = engine.info.name;
    $("backend").textContent = info ? "Connected to PyTorch" : "Running in browser";
    refresh();
  } catch (e) {
    $("modelName").textContent = "Model unavailable";
    $("backend").textContent = "Could not connect";
    error(e.message);
  }
}
init();
