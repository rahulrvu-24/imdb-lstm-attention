// Runs app/web/model.js under Node on an exported folder; used by tests/test_web.py.
// usage: node tests/web_harness.mjs <space folder> <texts.json>
import { readFile } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [folder, textsFile] = process.argv.slice(2);
const model = await import(pathToFileURL(path.join(folder, "model.js")).href);
const fetchJSON = async (name) => JSON.parse(await readFile(path.join(folder, name), "utf8"));
const fetchBytes = async (name) => {
  const buf = await readFile(path.join(folder, name));
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
};
const predictor = await model.loadPredictor(fetchJSON, fetchBytes);
const texts = JSON.parse(await readFile(textsFile, "utf8"));
const out = texts.map((t) => {
  const r = predictor.analyse(t);
  return r && { tokens: r.tokens, alpha: r.alpha, results: r.results, truncated: r.truncated };
});
const tokenized = texts.map((t) => model.tokenize(t));
process.stdout.write(JSON.stringify({ out, tokenized }));
