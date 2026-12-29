const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const { JSDOM } = require("jsdom");
const { setTimeout: delay } = require("node:timers/promises");
const source = (file) => fs.readFileSync(path.join(__dirname, "../web", file), "utf8");

function setup(t, html = source("index.html")) {
  const dom = new JSDOM(html, {
    runScripts: "outside-only",
    url: "https://wordgpt.test/",
  });
  t.after(() => dom.window.close());
  const errors = [];
  const { window } = dom;
  // Simulate a static host with no API. Layout and canvas are outside jsdom's scope.
  Object.assign(window, {
    fetch: async () => ({ ok: false, status: 404 }),
    ResizeObserver: class {
      observe() {}
    },
    scrollTo() {},
    structuredClone,
  });
  window.addEventListener("error", (event) => errors.push(event.message));
  t.after(() => assert.deepEqual(errors, []));
  for (const script of window.document.scripts) {
    const file = script.getAttribute("src");
    vm.runInContext(file ? source(file) : script.textContent, dom.getInternalVMContext(), {
      filename: file || "inline.js",
    });
  }
  const $ = (id) => window.document.getElementById(id);
  const q = (selector) => window.document.querySelector(selector);
  return { window, $, q };
}

async function until(predicate) {
  for (let i = 0; i < 150; i++) {
    if (predicate()) return;
    await delay(20);
  }
  assert.fail("Timed out waiting for UI");
}

test("initial probabilities, manual token selection, attention and IDs", async (t) => {
  const { $, q } = setup(t);
  await until(() => q(".prediction"));
  assert.equal($("backend").textContent, "Running in browser");
  assert.equal(q(".prediction b").textContent, "fade");
  assert.equal(q(".measure").textContent, "20.5%");
  q(".prediction").click();
  await until(() => $("count").textContent.startsWith("6 /"));
  assert.equal($("completion").textContent, "The stars above the ocean fade");
  q('[data-view="attention"]').click();
  assert.equal($("chart").querySelectorAll(".heat-cell").length, 36);
  q('[data-view="tokens"]').click();
  assert.equal($("chart").querySelectorAll(".badge").length, 6);
  $("edit").click();
  assert.equal($("prompt").value, "The stars above the ocean fade");
});

test("greedy settings, seed reset, empty and unknown prompts, stop", async (t) => {
  const { $, q, window } = setup(t);
  await until(() => q(".prediction"));
  q('[data-mode="greedy"]').click();
  assert.ok($("temperature").disabled && $("random").disabled);
  await until(() => q(".measure")?.textContent === "100.0%");
  $("reset").click();
  assert.equal($("seed").value, "7");
  $("clear").click();
  assert.ok($("generate").disabled);
  $("prompt").value = "UnknownWord ".repeat(33);
  $("prompt").dispatchEvent(new window.Event("input"));
  await until(() => !$("warning").hidden);
  assert.match($("warning").textContent, /33 unknown/);
  assert.match($("warning").textContent, /most recent 32/);
  $("example").click();
  $("generate").click();
  await until(() => $("continuation").textContent.length);
  $("generate").click();
  const partial = $("completion").textContent;
  await delay(200);
  assert.equal($("completion").textContent, partial);
  assert.equal($("generate").textContent, "Generate");
});

test("generates, compares methods, restores a run and deletes it", async (t) => {
  const { $, q, window } = setup(t);
  await until(() => q(".prediction"));
  $("generate").click();
  await until(() => $("generate").textContent === "Generate");
  const text = $("completion").textContent;
  assert.equal(
    text,
    "The stars above the ocean glow in the dark as night falls. For a moment everything is quiet.",
  );
  window.location.hash = "compare";
  await until(() => !$("comparison").hidden);
  $("generate").click();
  await until(() => $("generate").textContent === "Compare");
  assert.equal($("sampled").textContent, text);
  assert.notEqual($("sampled").textContent, $("greedy").textContent);
  window.location.hash = "history";
  await until(() => q(".run"));
  assert.equal($("runs").childElementCount, 2);
  q(".run .plain").click();
  assert.equal($("runs").childElementCount, 1);
  q(".run .secondary").click();
  await until(() => !$("completion").hidden);
  assert.equal($("completion").textContent, text);
});

test("standalone distribution needs no external scripts, styles or API", async (t) => {
  const { execFileSync } = require("node:child_process");
  const html = execFileSync(
    process.env.PYTHON || "python3",
    ["-c", "from export_demo import build; print(build())"],
    { cwd: path.join(__dirname, "../src"), encoding: "utf8" },
  );
  const { $, q } = setup(t, html);
  assert.equal(q("script[src],link[rel=stylesheet]"), null);
  assert.ok(q("style").textContent.includes(".prediction"));
  await until(() => q(".prediction"));
  $("add").click();
  assert.equal($("completion").textContent, "The stars above the ocean glow");
});
