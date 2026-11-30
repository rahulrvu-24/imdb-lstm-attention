"""Prepare the data once, then train every model in the experiment grid.

    python -m imdb_lstm.train prepare --config configs/default.yaml
    python -m imdb_lstm.train run --config configs/default.yaml [--shard 0/2]
    python -m imdb_lstm.train all --config configs/default.yaml      # both, one GPU

``prepare`` writes everything the runs share to ``<out_dir>/prepared``: the
splits, the vocabulary, token-id matrices for each truncation, the embedding
matrices and the TF-IDF baseline's predictions.

``run`` trains one model per (architecture, embedding, truncation, seed) and
writes its metrics, predictions and weights. Finished runs are skipped, so a
stopped session resumes, and ``--shard i/n`` splits the runs across GPUs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from imdb_lstm.config import Config

SPLITS = ("train", "val", "test")
ROBUST = ("robust_orig", "robust_edit")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- run specs


@dataclass(frozen=True)
class RunSpec:
    arch: str
    embedding: str
    truncation: str
    seed: int

    @property
    def run_id(self) -> str:
        return f"{self.arch}__{self.embedding}__{self.truncation}__s{self.seed}"

    @property
    def group(self) -> str:
        """The run id without the seed: runs that differ only by seed."""
        return f"{self.arch}__{self.embedding}__{self.truncation}"


def plan_runs(cfg: Config) -> list[RunSpec]:
    """Main grid (every architecture x embedding, main truncation) + truncation ablation."""
    specs = [RunSpec(a, e, cfg.truncation, s)
             for e in cfg.embeddings for a in cfg.architectures for s in cfg.seeds]
    if cfg.ablation_truncation and cfg.ablation_truncation != cfg.truncation:
        specs += [RunSpec(a, cfg.ablation_embedding, cfg.ablation_truncation, s)
                  for a in cfg.architectures for s in cfg.seeds]
    return list(dict.fromkeys(specs))


def shard(specs: list[RunSpec], spec: str | None) -> list[RunSpec]:
    if not spec:
        return specs
    i, n = (int(x) for x in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"--shard must be i/n with 0 <= i < n, got {spec}")
    return specs[i::n]


# --------------------------------------------------------------------------- prepare


class Prepared:
    """Paths inside ``<out_dir>/prepared``."""

    def __init__(self, out_dir: str | Path):
        self.dir = Path(out_dir) / "prepared"

    def ids(self, truncation: str) -> Path:
        return self.dir / f"ids_{truncation}.npz"

    def embedding(self, name: str) -> Path:
        return self.dir / f"embedding_{name}.npy"

    labels = property(lambda self: self.dir / "labels.npz")
    vocab = property(lambda self: self.dir / "vocab.json")
    meta = property(lambda self: self.dir / "meta.json")
    baseline = property(lambda self: self.dir / "baseline.joblib")
    baseline_preds = property(lambda self: self.dir / "baseline_preds.npz")
    test_reviews = property(lambda self: self.dir / "test_reviews.pkl")
    robust_pairs = property(lambda self: self.dir / "robust_pairs.pkl")


def _cap(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if n is None or len(df) <= n:
        return df
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def prepare(cfg: Config) -> dict:
    import joblib

    from imdb_lstm import robustness
    from imdb_lstm.baseline import fit_baseline
    from imdb_lstm.data import load_split, load_unsup, train_val_split
    from imdb_lstm.embeddings import build_matrix, load_glove_vectors, train_word2vec
    from imdb_lstm.text import tokenize
    from imdb_lstm.truncate import truncate
    from imdb_lstm.vocab import Vocab

    p = Prepared(cfg.out_dir)
    p.dir.mkdir(parents=True, exist_ok=True)
    meta: dict = {"config": cfg.to_dict()}
    t0 = time.time()

    log("loading aclImdb ...")
    train_all = load_split(cfg.data_root, "train")
    test = load_split(cfg.data_root, "test")
    unsup = load_unsup(cfg.data_root)

    rdir = Path(cfg.robustness_dir)
    if not all((rdir / name).exists() for name in robustness.FILES):
        robustness.download(rdir)
    pairs = robustness.load_all(rdir)
    train_all, removed = robustness.remove_overlap(train_all, pairs)
    _, in_test = robustness.remove_overlap(test, pairs)
    meta["robust_overlap"] = {"removed_from_train": removed, "also_in_test": in_test}
    log(f"robustness pairs: {len(pairs)}; removed {removed} overlapping training reviews "
        f"({in_test} of the pair originals are official test reviews)")

    train, val = train_val_split(train_all, cfg.val_frac, cfg.split_seed)
    train = _cap(train, cfg.max_train, cfg.split_seed)
    val = _cap(val, cfg.max_train, cfg.split_seed)
    test = _cap(test, cfg.max_train, cfg.split_seed)
    unsup = _cap(unsup, None if cfg.max_train is None else 2 * cfg.max_train, cfg.split_seed)
    frames = {"train": train, "val": val, "test": test}
    meta["sizes"] = {k: len(v) for k, v in frames.items()} | {"unsup": len(unsup)}
    meta["movies_shared_train_val"] = len(set(train.movie_id) & set(val.movie_id) - {""})
    log(f"sizes: {meta['sizes']}")

    log("tokenising ...")
    tokens = {k: df.text.map(tokenize).tolist() for k, df in frames.items()}
    tokens["robust_orig"] = pairs.original_text.map(tokenize).tolist()
    tokens["robust_edit"] = pairs.edited_text.map(tokenize).tolist()
    unsup_tokens = unsup.text.map(tokenize).tolist()

    vocab = Vocab.build(tokens["train"], cfg.vocab_size)
    vocab.save(p.vocab)
    meta["vocab"] = {"size": len(vocab), "train_coverage": vocab.coverage(tokens["train"]),
                     "test_coverage": vocab.coverage(tokens["test"])}

    for trunc in cfg.truncations_used:
        arrays = {k: vocab.encode(tokens[k], cfg.max_len, trunc) for k in (*SPLITS, *ROBUST)}
        np.savez_compressed(p.ids(trunc), **arrays)

    lengths = {k: np.array([len(t) for t in tokens[k]]) for k in ("test", *ROBUST)}
    np.savez_compressed(
        p.labels,
        **{f"y_{k}": frames[k].label.to_numpy() for k in SPLITS},
        **{f"rating_{k}": frames[k].rating.to_numpy() for k in SPLITS},
        y_robust_orig=pairs.original_label.to_numpy(), y_robust_edit=pairs.edited_label.to_numpy(),
        **{f"len_{k}": v for k, v in lengths.items()},
    )
    test.assign(n_tokens=lengths["test"]).to_pickle(p.test_reviews)
    pairs.to_pickle(p.robust_pairs)

    meta["embedding_coverage"] = {}
    if "glove" in cfg.embeddings_used:
        if cfg.embed_dim != 300:
            raise ValueError("GloVe vectors are 300-dimensional; set embed_dim: 300")
        log("loading GloVe ...")
        vectors = load_glove_vectors(vocab, cfg.glove_path)
        matrix, cov = build_matrix(vocab, vectors, cfg.embed_dim, seed=cfg.split_seed)
        np.save(p.embedding("glove"), matrix)
        meta["embedding_coverage"]["glove"] = cov
        log(f"GloVe covers {100 * cov:.1f}% of the vocabulary")
    if "imdb_w2v" in cfg.embeddings_used:
        log(f"training word2vec on {len(tokens['train']) + len(unsup_tokens)} reviews ...")
        vectors = train_word2vec(tokens["train"] + unsup_tokens, vocab, dim=cfg.embed_dim,
                                 epochs=cfg.w2v_epochs, min_count=cfg.w2v_min_count,
                                 seed=cfg.split_seed, workers=os.cpu_count() or 2)
        matrix, cov = build_matrix(vocab, vectors, cfg.embed_dim, seed=cfg.split_seed)
        np.save(p.embedding("imdb_w2v"), matrix)
        meta["embedding_coverage"]["imdb_w2v"] = cov
        log(f"IMDB word2vec covers {100 * cov:.1f}% of the vocabulary")

    log("fitting the TF-IDF baseline ...")
    joined = {k: [" ".join(truncate(t, cfg.max_len, cfg.truncation)) for t in tokens[k]]
              for k in (*SPLITS, *ROBUST)}
    model, best_c, scores = fit_baseline(joined["train"], frames["train"].label,
                                         joined["val"], frames["val"].label)
    joblib.dump(model, p.baseline)
    np.savez_compressed(p.baseline_preds, **{
        k: model.predict_proba(joined[k])[:, 1] for k in ("val", "test", *ROBUST)})
    meta["baseline"] = {"best_c": best_c, "val_acc": {str(c): s for c, s in scores.items()}}
    log(f"baseline C={best_c}, validation accuracy {scores[best_c]:.4f}")

    meta["prepare_seconds"] = round(time.time() - t0)
    p.meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"prepared in {meta['prepare_seconds']} s -> {p.dir}")
    return meta


# --------------------------------------------------------------------------- run


def _early_stopping(patience: int):
    import keras

    class BestOnValidation(keras.callbacks.Callback):
        """Early stopping on the sentiment head's validation loss (CIE-3's rule),
        restoring the best epoch's weights, and timing each epoch."""

        def __init__(self):
            super().__init__()
            self.best, self.best_epoch, self.wait = np.inf, -1, 0
            self.best_weights, self.epoch_seconds, self._t = None, [], 0.0

        def on_epoch_begin(self, epoch, logs=None):
            self._t = time.time()

        def on_epoch_end(self, epoch, logs=None):
            self.epoch_seconds.append(time.time() - self._t)
            logs = logs or {}
            loss = logs.get("val_sentiment_loss", logs.get("val_loss"))
            if loss is not None and loss < self.best:
                self.best, self.best_epoch, self.wait = loss, epoch, 0
                self.best_weights = self.model.get_weights()
            else:
                self.wait += 1
                if self.wait >= patience:
                    self.model.stop_training = True

        def on_train_end(self, logs=None):
            if self.best_weights is not None:
                self.model.set_weights(self.best_weights)

    return BestOnValidation()


def model_kwargs(cfg: Config, vocab_size: int) -> dict:
    return dict(vocab_size=vocab_size, max_len=cfg.max_len, embed_dim=cfg.embed_dim,
                hidden=cfg.hidden, attn_units=cfg.attn_units, dropout=cfg.dropout,
                spatial_dropout=cfg.spatial_dropout, rating_weight=cfg.rating_weight,
                lr=cfg.lr, clipnorm=cfg.clipnorm)


def run_one(spec: RunSpec, cfg: Config) -> dict:
    import keras
    from sklearn.metrics import f1_score, roc_auc_score

    from imdb_lstm.models import build_model, stars_to_target, target_to_stars
    from imdb_lstm.vocab import Vocab

    out = Path(cfg.out_dir)
    p = Prepared(out)
    ids = np.load(p.ids(spec.truncation))
    lab = np.load(p.labels)
    vocab_size = len(Vocab.load(p.vocab))
    matrix = None if spec.embedding == "scratch" else np.load(p.embedding(spec.embedding))

    keras.utils.set_random_seed(spec.seed)
    model = build_model(spec.arch, embedding_matrix=matrix, **model_kwargs(cfg, vocab_size))

    def targets(split):
        return {"sentiment": lab[f"y_{split}"].astype("float32").reshape(-1, 1),
                "rating": stars_to_target(lab[f"rating_{split}"])}

    stopper = _early_stopping(cfg.patience)
    model.fit(ids["train"], targets("train"), validation_data=(ids["val"], targets("val")),
              epochs=cfg.max_epochs, batch_size=cfg.batch, callbacks=[stopper], verbose=2)

    preds = {}
    for split in ("val", "test", *ROBUST):
        out_ = model.predict(ids[split], batch_size=256, verbose=0)
        preds[split] = out_["sentiment"].reshape(-1)
        if split == "test":
            preds["test_stars"] = target_to_stars(out_["rating"])

    y_test = lab["y_test"]
    test_pred = (preds["test"] >= 0.5).astype(int)
    result = {
        "run_id": spec.run_id, "group": spec.group, "arch": spec.arch,
        "embedding": spec.embedding, "truncation": spec.truncation, "seed": spec.seed,
        "val_acc": float(((preds["val"] >= 0.5) == lab["y_val"]).mean()),
        "test_acc": float((test_pred == y_test).mean()),
        "test_f1": float(f1_score(y_test, test_pred)),
        "test_auc": float(roc_auc_score(y_test, preds["test"])),
        "test_star_mae": float(np.abs(preds["test_stars"] - lab["rating_test"]).mean()),
        "best_epoch": stopper.best_epoch + 1,
        "epochs_run": len(stopper.epoch_seconds),
        "sec_per_epoch": float(np.mean(stopper.epoch_seconds)),
        "params": int(model.count_params()),
    }

    for sub in ("runs", "preds", "weights"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "preds" / f"{spec.run_id}.npz", **preds)
    model.save_weights(out / "weights" / f"{spec.run_id}.weights.h5")
    (out / "runs" / f"{spec.run_id}.json").write_text(json.dumps(result, indent=2),
                                                     encoding="utf-8")
    keras.backend.clear_session()
    return result


def run_all(cfg: Config, shard_spec: str | None = None) -> list[dict]:
    specs = shard(plan_runs(cfg), shard_spec)
    done_dir = Path(cfg.out_dir) / "runs"
    results = []
    for i, spec in enumerate(specs, start=1):
        done = done_dir / f"{spec.run_id}.json"
        if done.exists():
            log(f"({i}/{len(specs)}) {spec.run_id}: done already, skipping")
            results.append(json.loads(done.read_text(encoding="utf-8")))
            continue
        log(f"({i}/{len(specs)}) {spec.run_id}: training ...")
        r = run_one(spec, cfg)
        log(f"({i}/{len(specs)}) {spec.run_id}: test acc {100 * r['test_acc']:.2f}%, "
            f"best epoch {r['best_epoch']}, {r['sec_per_epoch']:.0f} s/epoch")
        results.append(r)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m imdb_lstm.train")
    parser.add_argument("command", choices=["prepare", "run", "all", "plan"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--shard", default=None, help="i/n: run every n-th run from i")
    parser.add_argument("--glove-path", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--seeds", default=None, help="comma-separated, e.g. 42,7")
    args = parser.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    cfg = Config.load(args.config, glove_path=args.glove_path, out_dir=args.out_dir, seeds=seeds)

    if args.command == "plan":
        for spec in shard(plan_runs(cfg), args.shard):
            print(spec.run_id)
        return 0
    if args.command in ("prepare", "all"):
        prepare(cfg)
    if args.command in ("run", "all"):
        if not Prepared(cfg.out_dir).meta.exists():
            raise SystemExit("run 'prepare' first")
        run_all(cfg, args.shard)
    return 0


if __name__ == "__main__":
    sys.exit(main())
