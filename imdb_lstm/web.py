"""Build the browser version of the app and publish it as a free Static Space.

Hugging Face Spaces that run Python (Gradio, Docker) now need a paid plan; Static
Spaces are free. So the Space runs the models in the visitor's browser: this module
writes every model's weights as float16 binaries plus a JSON manifest, the
vocabulary and the TF-IDF baseline, next to the JavaScript app in ``app/web``.

    python -m imdb_lstm.web --from-hub rahulk05/imdb-lstm-attention --dest space \
        --push-space rahulk05/imdb-lstm-attention        # needs HF_TOKEN
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from imdb_lstm.inference import Predictor

WEB_SRC = Path(__file__).resolve().parents[1] / "app" / "web"
GITHUB = "https://github.com/rahulrvu-24/imdb-lstm-attention"


def model_tensors(arch: str, model) -> list[tuple[str, np.ndarray]]:
    """The weights the browser needs, by name, in Keras layout."""
    out = [("embedding", model.get_layer("embedding").get_weights()[0])]
    if arch == "lstm":
        k, r, b = model.get_layer("lstm").get_weights()
        out += [("fwd_kernel", k), ("fwd_recurrent", r), ("fwd_bias", b)]
    else:
        bi = model.get_layer("bilstm")
        for prefix, layer in (("fwd", bi.forward_layer), ("bwd", bi.backward_layer)):
            k, r, b = layer.get_weights()
            out += [(f"{prefix}_kernel", k), (f"{prefix}_recurrent", r), (f"{prefix}_bias", b)]
    if arch == "bilstm_attention":
        wk, wb, vk = model.get_layer("attention").get_weights()
        out += [("attn_W", wk), ("attn_b", wb), ("attn_v", vk)]
    for head in ("sentiment", "rating"):
        k, b = model.get_layer(head).get_weights()
        out += [(f"{head}_kernel", k), (f"{head}_bias", b)]
    return out


def write_tensors(tensors, path: Path, dtype: str = "float16") -> list[dict]:
    """Concatenate tensors into one little-endian binary; return the manifest."""
    manifest, offset = [], 0
    with open(path, "wb") as fh:
        for name, arr in tensors:
            data = np.ascontiguousarray(arr, dtype=np.dtype(dtype).newbyteorder("<"))
            fh.write(data.tobytes())
            manifest.append({"name": name, "shape": list(arr.shape), "offset": offset})
            offset += int(arr.size)
    return manifest


def build(predictor: Predictor, dest: str | Path, dtype: str = "float16",
          space_id: str | None = None) -> Path:
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(WEB_SRC, dest)

    models = {}
    for arch, model in predictor.models.items():
        file = f"model_{arch}.bin"
        models[arch] = {"file": file, "dtype": dtype,
                        "hidden": int(predictor.config["model_kwargs"]["hidden"]),
                        "tensors": write_tensors(model_tensors(arch, model), dest / file, dtype),
                        **predictor.config["models"].get(arch, {})}

    vec = predictor.baseline.vectorizer
    terms = [""] * len(vec.vocabulary_)
    for term, i in vec.vocabulary_.items():
        terms[i] = term
    np.concatenate([vec.idf_.astype("<f4"), predictor.baseline.coef.astype("<f4")]).tofile(
        dest / "baseline.bin")
    (dest / "baseline.json").write_text(json.dumps({
        "terms": terms, "intercept": predictor.baseline.intercept,
        "ngram_range": list(vec.ngram_range), "sublinear_tf": bool(vec.sublinear_tf)}),
        encoding="utf-8")
    (dest / "vocab.json").write_text(json.dumps(predictor.vocab.itos), encoding="utf-8")

    cfg = predictor.config
    (dest / "config.json").write_text(json.dumps({
        "max_len": predictor.max_len, "truncation": predictor.truncation,
        "embedding": cfg.get("embedding"), "ensemble_weight": predictor.weight,
        "headline": cfg.get("headline", []), "models": models,
        "examples": predictor.examples, "github": GITHUB, "space_id": space_id}, indent=1),
        encoding="utf-8")
    (dest / "README.md").write_text(SPACE_README, encoding="utf-8")
    return dest


SPACE_README = f"""---
title: IMDB LSTM vs BiLSTM vs Attention
emoji: 🎬
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: LSTM, BiLSTM and BiLSTM-Attention on IMDB, in your browser
---

# IMDB sentiment: LSTM vs BiLSTM vs BiLSTM-Attention

Three recurrent sentiment classifiers, a TF-IDF baseline and their ensemble, all
running in your browser: the weights are downloaded once and every prediction is
computed locally in JavaScript, with no server.

Code, training and the full report: {GITHUB}
"""


def push_space(folder: str | Path, space_id: str) -> str:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("set HF_TOKEN (a Hugging Face token with write access)")
    api = HfApi(token=token)
    api.create_repo(space_id, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=space_id, repo_type="space",
                      commit_message="Browser app with the trained models")
    url = f"https://huggingface.co/spaces/{space_id}"
    print(f"uploaded to {url}")
    return url


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m imdb_lstm.web")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--artifacts", help="local export folder")
    src.add_argument("--from-hub", metavar="HF_REPO", help="model repo on the Hub")
    parser.add_argument("--dest", default="space")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--push-space", metavar="SPACE_ID", default=None)
    args = parser.parse_args(argv)

    predictor = (Predictor(args.artifacts) if args.artifacts
                 else Predictor.from_hub(args.from_hub))
    folder = build(predictor, args.dest, args.dtype, args.push_space)
    size = sum(f.stat().st_size for f in folder.iterdir()) / 1e6
    print(f"built {folder} ({size:.1f} MB)")
    if args.push_space:
        push_space(folder, args.push_space)
    return 0


if __name__ == "__main__":
    sys.exit(main())
