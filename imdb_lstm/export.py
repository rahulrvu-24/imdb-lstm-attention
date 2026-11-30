"""Package the final models for the app and upload them to the Hugging Face Hub.

    python -m imdb_lstm.export --config configs/default.yaml --dest artifacts \
        [--push <hf-user>/imdb-lstm-attention]

Run after ``evaluate``. For each architecture it takes the final configuration's
best-validation seed. The folder holds the weights (no optimizer state), the
vocabulary, the TF-IDF baseline, the ensemble weight, a few robustness pairs for
the app's examples, the headline results and a model card. ``--push`` uploads it
to a Hub model repository using the ``HF_TOKEN`` environment variable.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

from imdb_lstm.config import Config
from imdb_lstm.train import Prepared, log, model_kwargs

NAMES = {"lstm": "LSTM", "bilstm": "BiLSTM", "bilstm_attention": "BiLSTM-Attention",
         "tfidf": "TF-IDF + LogReg", "ensemble": "BiLSTM-Attention + TF-IDF"}


def export(cfg: Config, dest: str | Path = "artifacts", reports: str | Path = "reports",
           n_examples: int = 12) -> Path:
    from imdb_lstm.models import build_model
    from imdb_lstm.vocab import Vocab

    out, dest, rep = Path(cfg.out_dir), Path(dest), Path(reports)
    p = Prepared(out)
    results_file = rep / "results.json"
    if not results_file.exists():
        raise SystemExit("run 'python -m imdb_lstm.evaluate' first")
    results = json.loads(results_file.read_text(encoding="utf-8"))
    runs = pd.DataFrame([json.loads(f.read_text(encoding="utf-8"))
                         for f in (out / "runs").glob("*.json")])
    dest.mkdir(parents=True, exist_ok=True)
    vocab = Vocab.load(p.vocab)
    kwargs = model_kwargs(cfg, len(vocab))

    models = {}
    for arch, group in results["final_runs"].items():
        best = runs[runs.group == group].sort_values("val_acc", ascending=False).iloc[0]
        model = build_model(arch, compile=False, **kwargs)
        model.load_weights(out / "weights" / f"{best.run_id}.weights.h5")
        model.save_weights(dest / f"{arch}.weights.h5")          # weights only, no optimizer
        models[arch] = {"run_id": best.run_id, "seed": int(best.seed),
                        "val_acc": float(best.val_acc), "test_acc": float(best.test_acc)}
        log(f"{arch}: {best.run_id} (test acc {100 * best.test_acc:.2f}%)")

    attn_seed = str(models.get("bilstm_attention", {}).get("seed"))
    config = {
        "model_kwargs": {k: v for k, v in kwargs.items() if k not in ("lr", "clipnorm")},
        "truncation": cfg.truncation,
        "max_len": cfg.max_len,
        "embedding": results["best_embedding"],
        "models": models,
        "ensemble_weight": results.get("ensemble_weights", {}).get(attn_seed, 0.5),
        "headline": results["headline"],
    }
    (dest / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    shutil.copy(p.vocab, dest / "vocab.json")
    import joblib

    save_baseline(joblib.load(p.baseline), dest)
    shutil.copy(results_file, dest / "results.json")

    pairs = pd.read_pickle(p.robust_pairs)
    picks = pd.concat([g.head(n_examples // 2) for _, g in pairs.groupby("source")])
    (dest / "examples.json").write_text(
        json.dumps(picks.to_dict("records"), indent=1, ensure_ascii=False), encoding="utf-8")
    (dest / "README.md").write_text(model_card(config, results), encoding="utf-8")
    log(f"exported to {dest}")
    return dest


def save_baseline(pipeline, dest: Path) -> None:
    """Store the TF-IDF baseline as plain arrays instead of a pickle, so the app can
    rebuild it with any scikit-learn version."""
    import numpy as np

    tfidf, logreg = pipeline.steps[0][1], pipeline.steps[-1][1]
    params = {k: tfidf.get_params()[k] for k in
              ("ngram_range", "min_df", "sublinear_tf", "token_pattern", "lowercase", "norm",
               "smooth_idf", "use_idf")}
    vocab = {term: int(i) for term, i in tfidf.vocabulary_.items()}
    (dest / "baseline_vocab.json").write_text(json.dumps({"params": params, "vocabulary": vocab}),
                                              encoding="utf-8")
    np.savez_compressed(dest / "baseline_arrays.npz", idf=tfidf.idf_,
                        coef=logreg.coef_[0], intercept=logreg.intercept_)


def model_card(config: dict, results: dict) -> str:
    rows = "\n".join(
        f"| {NAMES.get(h['model'], h['model'])} | {h['test_acc']:.2f}"
        + (f" ± {h['std']:.2f}" if h.get("std") is not None else "") + " |"
        for h in results["headline"])
    return f"""---
language: en
license: mit
library_name: keras
tags: [sentiment-analysis, lstm, attention, imdb]
datasets: [stanfordnlp/imdb]
metrics: [accuracy]
---

# IMDB sentiment: LSTM vs BiLSTM vs BiLSTM-Attention

Three recurrent sentiment classifiers trained on the official 25,000-review IMDB
training split (Maas et al., 2011) and tested on the 25,000 test reviews of other
movies. Code: https://github.com/rahulrvu-24/imdb-lstm-attention

| Model | Test accuracy (%, mean ± std over seeds) |
| --- | --- |
{rows}

- Embedding: {config['embedding']} (chosen on validation accuracy), {config['max_len']} tokens,
  {config['truncation']} truncation.
- Each model also predicts the review's 1-10 star rating.
- Files: `<arch>.weights.h5` (Keras 3), `vocab.json`, `baseline_vocab.json` +
  `baseline_arrays.npz` (TF-IDF + logistic regression as plain arrays), `config.json`,
  `examples.json` (robustness pairs).

**Limitations.** English movie reviews only; the training labels are polar (ratings
1-4 and 7-10), so mixed reviews have no training examples; accuracy drops on reviews
edited to flip their sentiment (see the repository's report).
"""


def push(folder: str | Path, repo_id: str) -> str:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("set HF_TOKEN (a Hugging Face token with write access)")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model",
                      commit_message="Upload final models")
    url = f"https://huggingface.co/{repo_id}"
    log(f"uploaded to {url}")
    return url


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m imdb_lstm.export")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--dest", default="artifacts")
    parser.add_argument("--push", metavar="HF_REPO", default=None)
    args = parser.parse_args(argv)
    cfg = Config.load(args.config, out_dir=args.out_dir)
    folder = export(cfg, args.dest, args.reports)
    if args.push:
        push(folder, args.push)
    return 0


if __name__ == "__main__":
    sys.exit(main())
