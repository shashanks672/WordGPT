/* Offline CPU inference for the small PyTorch export. No CDN or model service. */
"use strict";

const WordGPT = (() => {
  function softmax(values) {
    const max = Math.max(...values);
    const exps = values.map((v) => Math.exp(v - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((v) => v / sum);
  }

  function gelu(x) {
    // Gaussian CDF via the Abramowitz & Stegun 7.1.26 approximation to erf.
    const a = Math.abs(x) / Math.SQRT2;
    const t = 1 / (1 + 0.3275911 * a);
    const poly =
      ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return 0.5 * x * (1 + Math.sign(x) * (1 - poly * Math.exp(-a * a)));
  }

  function dot(x, y, offset = 0) {
    let result = 0;
    for (let i = 0; i < x.length; i++) result += x[i] * y[offset + i];
    return result;
  }

  function uniform(seed, step) {
    let n = (seed + (step + 1) * 0x9e3779b9) >>> 0;
    n = Math.imul(n ^ (n >>> 16), 0x21f0aaad);
    n = Math.imul(n ^ (n >>> 15), 0x735a2d97);
    return ((n ^ (n >>> 15)) >>> 0) / 4294967296;
  }

  function distribution(logits, options) {
    const ranked = Array.from(logits, (score, id) => ({ id, score }))
      .slice(2)
      .sort((a, b) => b.score - a.score)
      .slice(0, options.top_k);
    if (options.mode === "greedy") return [{ id: ranked[0].id, probability: 1 }];
    const probs = softmax(ranked.map((t) => t.score / options.temperature));
    let mass = 0;
    let count = 0;
    while (count < probs.length && mass < options.top_p) mass += probs[count++];
    return ranked.slice(0, count).map(({ id }, i) => ({ id, probability: probs[i] / mass }));
  }

  function create({ config, vocab, tensors }) {
    const { width, heads, layers, context } = config;
    const dim = width / heads;
    const ids = new Map(vocab.map((word, i) => [word, i]));
    const weights = {};
    let params = 0;
    for (const [key, [scale, encoded]] of Object.entries(tensors)) {
      const bytes = Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
      weights[key] = Float32Array.from(new Int8Array(bytes.buffer), (x) => x * scale);
      params += bytes.length;
    }

    function norm(x, name) {
      const mean = x.reduce((a, b) => a + b, 0) / width;
      const variance = x.reduce((a, v) => a + (v - mean) ** 2, 0) / width;
      const inv = 1 / Math.sqrt(variance + 1e-5);
      return x.map((v, i) => (v - mean) * inv * weights[name + ".weight"][i] + weights[name + ".bias"][i]);
    }

    function linear(x, name) {
      const w = weights[name + ".weight"];
      return weights[name + ".bias"].map((b, i) => b + dot(x, w, i * x.length));
    }

    function forward(input) {
      const embedding = weights["token_embedding.weight"];
      let rows = input.map((id, t) =>
        embedding
          .subarray(id * width, (id + 1) * width)
          .map((v, i) => v + weights["position_embedding.weight"][t * width + i]),
      );
      let attention;
      for (let layer = 0; layer < layers; layer++) {
        const key = "blocks." + layer + ".";
        const qkv = rows.map((row) => linear(norm(row, key + "ln1"), key + "attention.qkv"));
        attention = rows.map(() => Array(rows.length).fill(0));
        rows = rows.map((row, t) => {
          const values = new Float32Array(width);
          for (let h = 0; h < heads; h++) {
            const start = h * dim;
            const query = qkv[t].subarray(start, start + dim);
            const scores = [];
            // Causal mask: only keys up to, and including, this position.
            for (let j = 0; j <= t; j++) {
              scores.push(dot(query, qkv[j], width + start) / Math.sqrt(dim));
            }
            softmax(scores).forEach((weight, j) => {
              attention[t][j] += weight / heads;
              for (let k = start; k < start + dim; k++) {
                values[k] += weight * qkv[j][2 * width + k];
              }
            });
          }
          const projected = linear(values, key + "attention.proj");
          const residual = row.map((v, i) => v + projected[i]);
          const hidden = linear(norm(residual, key + "ln2"), key + "feed_forward.network.0");
          const out = linear(hidden.map(gelu), key + "feed_forward.network.2");
          return residual.map((v, i) => v + out[i]);
        });
      }
      const last = norm(rows.at(-1), "ln_f");
      const logits = vocab.map((_, i) => dot(last, embedding, i * width));
      return { logits, attention: attention.slice(-16).map((row) => row.slice(-16)) };
    }

    function step({ prompt, generated, ...options }) {
      const words = prompt.match(/[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]/gu) || [];
      if (!words.length) throw Error("Enter a prompt first.");
      const all = words
        .map((word) => ({ word, id: ids.get(word) ?? 0 }))
        .concat(generated.map((id) => ({ word: vocab[id], id })));
      const tokens = all.slice(-context);
      const { logits, attention } = forward(tokens.map((t) => t.id));
      const ranked = distribution(logits, options);
      let draw = uniform(options.seed, generated.length);
      const { id } = ranked.find((t) => (draw -= t.probability) < 0) || ranked.at(-1);
      return {
        id,
        word: vocab[id],
        total: all.length,
        unknown: all.filter((t) => !t.id).length,
        tokens,
        attention,
        choices: ranked.slice(0, 6).map((t) => ({ ...t, word: vocab[t.id] })),
      };
    }

    return {
      step,
      info: { name: "WordGPT Mini", params, heads, layers, context, width, vocab: vocab.length },
    };
  }

  function join(words) {
    return words.map((word) => (/^[.,!?;:%)]$/.test(word) ? "" : " ") + word).join("");
  }
  return { create, join };
})();
