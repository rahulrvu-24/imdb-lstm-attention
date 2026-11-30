// Inference for the three recurrent models and the TF-IDF baseline, in plain JavaScript.
// It mirrors imdb_lstm/text.py, truncate.py, models.py and the scikit-learn baseline,
// and tests/test_web.py checks it against the Keras models.

const TAG = /<[^>]+>/g;
const TOKEN = /[a-z0-9]+(?=n't)|n't|'[a-z]+|[a-z0-9]+|[!?]/g;
const NAMED = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " " };

export function unescapeHtml(s) {
  return s.replace(/&(#[xX][0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);/g, (m, e) => {
    if (e[0] === "#") {
      const code = e[1] === "x" || e[1] === "X" ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
      try { return String.fromCodePoint(code); } catch { return m; }
    }
    return NAMED[e] ?? m;
  });
}

export function cleanText(text) {
  return unescapeHtml(String(text ?? ""))
    .replace(TAG, " ").replace(/ /g, " ").replace(/\s+/g, " ").trim();
}

export function tokenize(text) {
  const s = cleanText(text).toLowerCase().replace(/’/g, "'").replace(/`/g, "'");
  return s.match(TOKEN) ?? [];
}

export function truncate(tokens, maxLen, mode) {
  if (tokens.length <= maxLen) return tokens.slice();
  if (mode === "head") return tokens.slice(0, maxLen);
  const head = Math.floor(maxLen / 2);
  return tokens.slice(0, head).concat(tokens.slice(tokens.length - (maxLen - head)));
}

// float16 -> float32 lookup table
const HALF = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const sign = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    t[h] = e === 0 ? sign * 2 ** -14 * (f / 1024)
      : e === 31 ? (f ? NaN : sign * Infinity)
      : sign * 2 ** (e - 15) * (1 + f / 1024);
  }
  return t;
})();

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

function toFloat32(view, dtype) {
  if (dtype !== "float16") return view;
  const out = new Float32Array(view.length);
  for (let i = 0; i < view.length; i++) out[i] = HALF[view[i]];
  return out;
}

export class RecurrentModel {
  constructor(arch, meta, buffer) {
    this.arch = arch;
    this.h = meta.hidden;
    this.half = meta.dtype === "float16";
    const raw = this.half ? new Uint16Array(buffer) : new Float32Array(buffer);
    this.t = {};
    for (const { name, shape, offset } of meta.tensors) {
      const size = shape.reduce((a, b) => a * b, 1);
      const view = raw.subarray(offset, offset + size);
      // the embedding stays float16 and is decoded one row at a time
      this.t[name] = { shape, data: name === "embedding" ? view : toFloat32(view, meta.dtype) };
    }
    this.dim = this.t.embedding.shape[1];
  }

  embed(id) {
    const d = this.dim, src = this.t.embedding.data, base = id * d, v = new Float32Array(d);
    for (let k = 0; k < d; k++) v[k] = this.half ? HALF[src[base + k]] : src[base + k];
    return v;
  }

  // Keras LSTM: z = x K + h R + b, gates i, f, c, o; returns the last state or every state.
  lstm(prefix, xs, keepAll) {
    const K = this.t[`${prefix}_kernel`].data, R = this.t[`${prefix}_recurrent`].data;
    const B = this.t[`${prefix}_bias`].data, h = this.h, H4 = 4 * h, inDim = this.dim;
    let hs = new Float64Array(h);
    const cs = new Float64Array(h), z = new Float64Array(H4), outs = [];
    for (const x of xs) {
      for (let j = 0; j < H4; j++) z[j] = B[j];
      for (let k = 0; k < inDim; k++) {
        const xk = x[k];
        if (xk === 0) continue;
        const row = k * H4;
        for (let j = 0; j < H4; j++) z[j] += xk * K[row + j];
      }
      for (let k = 0; k < h; k++) {
        const hk = hs[k];
        if (hk === 0) continue;
        const row = k * H4;
        for (let j = 0; j < H4; j++) z[j] += hk * R[row + j];
      }
      const next = new Float64Array(h);
      for (let j = 0; j < h; j++) {
        const i = sigmoid(z[j]), f = sigmoid(z[h + j]), g = Math.tanh(z[2 * h + j]);
        const o = sigmoid(z[3 * h + j]);
        cs[j] = f * cs[j] + i * g;
        next[j] = o * Math.tanh(cs[j]);
      }
      hs = next;
      if (keepAll) outs.push(next);
    }
    return keepAll ? outs : hs;
  }

  dense(x, name) {
    const W = this.t[`${name}_kernel`].data, b = this.t[`${name}_bias`].data;
    let z = b[0];
    for (let k = 0; k < x.length; k++) z += x[k] * W[k];
    return sigmoid(z);
  }

  forward(ids) {
    if (!ids.length) return null;
    const xs = ids.map((id) => this.embed(id));
    const n = xs.length;
    let feat, alpha = null;
    const concat = (a, b) => { const c = new Float64Array(a.length + b.length); c.set(a); c.set(b, a.length); return c; };
    if (this.arch === "lstm") {
      feat = this.lstm("fwd", xs, false);
    } else if (this.arch === "bilstm") {
      feat = concat(this.lstm("fwd", xs, false), this.lstm("bwd", xs.slice().reverse(), false));
    } else {
      const f = this.lstm("fwd", xs, true), bRev = this.lstm("bwd", xs.slice().reverse(), true);
      const seq = f.map((ft, t) => concat(ft, bRev[n - 1 - t]));
      const W = this.t.attn_W.data, bW = this.t.attn_b.data, v = this.t.attn_v.data;
      const d = seq[0].length, u = bW.length, scores = new Float64Array(n);
      for (let t = 0; t < n; t++) {
        let s = 0;
        for (let j = 0; j < u; j++) {
          let a = bW[j];
          for (let k = 0; k < d; k++) a += seq[t][k] * W[k * u + j];
          s += Math.tanh(a) * v[j];
        }
        scores[t] = s;
      }
      const max = Math.max(...scores);
      let sum = 0;
      alpha = new Float64Array(n);
      for (let t = 0; t < n; t++) { alpha[t] = Math.exp(scores[t] - max); sum += alpha[t]; }
      feat = new Float64Array(d);
      for (let t = 0; t < n; t++) {
        alpha[t] /= sum;
        for (let k = 0; k < d; k++) feat[k] += alpha[t] * seq[t][k];
      }
    }
    return { p: this.dense(feat, "sentiment"), stars: 1 + 9 * this.dense(feat, "rating"), alpha };
  }
}

export class TfidfBaseline {
  constructor(meta, buffer) {
    const n = meta.terms.length, f = new Float32Array(buffer);
    this.index = new Map(meta.terms.map((t, i) => [t, i]));
    this.idf = f.subarray(0, n);
    this.coef = f.subarray(n, 2 * n);
    this.b = meta.intercept;
    [this.minN, this.maxN] = meta.ngram_range;
    this.sublinear = meta.sublinear_tf;
  }

  prob(tokens) {
    const words = tokens.join(" ").toLowerCase().split(/\s+/).filter(Boolean);
    const counts = new Map();
    for (let n = this.minN; n <= this.maxN; n++) {
      for (let i = 0; i + n <= words.length; i++) {
        const idx = this.index.get(words.slice(i, i + n).join(" "));
        if (idx !== undefined) counts.set(idx, (counts.get(idx) || 0) + 1);
      }
    }
    let norm = 0;
    const vals = [];
    for (const [idx, c] of counts) {
      const v = (this.sublinear ? 1 + Math.log(c) : c) * this.idf[idx];
      vals.push([idx, v]);
      norm += v * v;
    }
    norm = Math.sqrt(norm);
    let z = this.b;
    if (norm > 0) for (const [idx, v] of vals) z += (v / norm) * this.coef[idx];
    return sigmoid(z);
  }
}

export const NAMES = {
  lstm: "LSTM", bilstm: "BiLSTM", bilstm_attention: "BiLSTM-Attention",
  tfidf: "TF-IDF + LogReg", ensemble: "BiLSTM-Attention + TF-IDF",
};

export class Predictor {
  constructor(config, vocab, models, baseline) {
    this.config = config;
    this.stoi = new Map(vocab.map((w, i) => [w, i]));
    this.models = models;
    this.baseline = baseline;
    this.maxLen = config.max_len;
    this.truncation = config.truncation;
    this.weight = config.ensemble_weight;
  }

  analyse(text) {
    const all = tokenize(text);
    if (!all.length) return null;
    const tokens = truncate(all, this.maxLen, this.truncation);
    const ids = tokens.map((w) => this.stoi.get(w) ?? 1);
    const results = {};
    let alpha = null;
    for (const [arch, model] of Object.entries(this.models)) {
      const out = model.forward(ids);
      results[arch] = { p: out.p, stars: out.stars };
      if (out.alpha) alpha = Array.from(out.alpha);
    }
    results.tfidf = { p: this.baseline.prob(tokens) };
    if (results.bilstm_attention) {
      results.ensemble = { p: this.weight * results.bilstm_attention.p + (1 - this.weight) * results.tfidf.p };
    }
    return { tokens, alpha, results, nTokens: all.length, truncated: all.length > this.maxLen };
  }
}

// fetchJSON(name) -> object, fetchBytes(name, onProgress) -> ArrayBuffer
export async function loadPredictor(fetchJSON, fetchBytes, onStep = () => {}) {
  const config = await fetchJSON("config.json");
  onStep("vocabulary");
  const vocab = await fetchJSON("vocab.json");
  const models = {};
  for (const [arch, meta] of Object.entries(config.models)) {
    onStep(NAMES[arch]);
    models[arch] = new RecurrentModel(arch, meta, await fetchBytes(meta.file));
  }
  onStep("TF-IDF baseline");
  const meta = await fetchJSON("baseline.json");
  const baseline = new TfidfBaseline(meta, await fetchBytes("baseline.bin"));
  return new Predictor(config, vocab, models, baseline);
}
