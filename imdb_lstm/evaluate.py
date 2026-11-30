"""Turn the finished runs into the report: tables, significance tests and figures.

    python -m imdb_lstm.evaluate --config configs/default.yaml

Reads ``<out_dir>/runs``, ``preds``, ``weights`` and ``prepared``; writes
``reports/results.md``, ``reports/results.json``, CSV tables and ``reports/figures``.

What it answers:
1. accuracy of every architecture x embedding (mean +- std over seeds) vs TF-IDF;
2. whether averaging BiLSTM-Attention with TF-IDF beats both (weight set on validation);
3. McNemar tests between the final models;
4. head vs head+tail truncation, overall and on reviews longer than max_len;
5. accuracy by review length;
6. robustness on the contrast and counterfactual pairs (original vs edited);
7. attention erasure: does deleting the most-attended words flip predictions more
   often than deleting random words, or the baseline's strongest words?
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from imdb_lstm.config import Config
from imdb_lstm.robustness import score_pairs
from imdb_lstm.train import Prepared, log, model_kwargs

NAMES = {"lstm": "LSTM", "bilstm": "BiLSTM", "bilstm_attention": "BiLSTM-Attention",
         "tfidf": "TF-IDF + LogReg", "ensemble": "BiLSTM-Attention + TF-IDF"}
EMB_NAMES = {"scratch": "from scratch", "glove": "GloVe 300d", "imdb_w2v": "IMDB word2vec"}
COLORS = {"lstm": "#2a78d6", "bilstm": "#eb6834", "bilstm_attention": "#1baf7a",
          "tfidf": "#898781", "ensemble": "#6250d6"}


# --------------------------------------------------------------------------- statistics


def mcnemar(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """McNemar's test with continuity correction on two models' test predictions."""
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int((a_ok & ~b_ok).sum())        # A right, B wrong
    c = int((~a_ok & b_ok).sum())        # A wrong, B right
    if b + c == 0:
        return {"a_only": b, "b_only": c, "chi2": 0.0, "p": 1.0}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return {"a_only": b, "b_only": c, "chi2": chi2, "p": math.erfc(math.sqrt(chi2 / 2))}


def best_weight(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray) -> float:
    """Weight w in w*p_a + (1-w)*p_b with the best validation accuracy (ties -> 0.5)."""
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    accs = [(((w * p_a + (1 - w) * p_b) >= 0.5) == y).mean() for w in grid]
    best = max(accs)
    candidates = [w for w, a in zip(grid, accs) if a == best]
    return float(min(candidates, key=lambda w: abs(w - 0.5)))


def length_bucket(n_tokens: np.ndarray, max_len: int) -> np.ndarray:
    """Four buckets; with max_len 400: <=150, 151-300, 301-400, >400 (truncated)."""
    a, b = round(max_len * 3 / 8), round(max_len * 3 / 4)
    edges = [0, a, b, max_len, np.inf]
    labels = [f"<={a}", f"{a + 1}-{b}", f"{b + 1}-{max_len}", f">{max_len} (cut)"]
    return pd.cut(n_tokens, bins=edges, labels=labels, right=True).astype(str)


# --------------------------------------------------------------------------- erasure


def erase(ids: np.ndarray, positions: list[np.ndarray]) -> np.ndarray:
    """Delete the given positions from each row and re-pad at the end."""
    out = np.zeros_like(ids)
    for r, (row, drop) in enumerate(zip(ids, positions)):
        keep = np.ones(len(row), bool)
        keep[drop] = False
        kept = row[keep & (row != 0)]
        out[r, : len(kept)] = kept
    return out


def erasure_test(model, ids: np.ndarray, lexicon: np.ndarray | None, ks=(1, 3, 5, 10),
                 seed: int = 0) -> pd.DataFrame:
    """Flip rate after deleting k words chosen by attention, by the baseline's
    strongest words (``lexicon[id]`` = |weight|), or at random."""
    from imdb_lstm.models import attention_model

    rng = np.random.default_rng(seed)
    lengths = (ids != 0).sum(axis=1)
    keep = lengths > max(ks)          # at least one word must survive every deletion:
    ids, lengths = ids[keep], lengths[keep]   # an empty review breaks the cuDNN mask
    p0, alpha = attention_model(model).predict(ids, batch_size=256, verbose=0)
    p0 = p0.reshape(-1)
    rows = []
    for k in ks:
        choices = {
            "attention": [np.argsort(-a[:n])[:k] for a, n in zip(alpha, lengths)],
            "random": [rng.permutation(n)[:k] for n in lengths],
        }
        if lexicon is not None:
            choices["baseline words"] = [np.argsort(-lexicon[row[:n]], kind="stable")[:k]
                                         for row, n in zip(ids, lengths)]
        for method, pos in choices.items():
            p1 = model.predict(erase(ids, pos), batch_size=256, verbose=0)["sentiment"].reshape(-1)
            rows.append({"k": k, "method": method,
                         "flip_rate": float(((p0 >= 0.5) != (p1 >= 0.5)).mean() * 100),
                         "mean_abs_change": float(np.abs(p1 - p0).mean())})
    return pd.DataFrame(rows)


def baseline_lexicon(baseline, vocab) -> np.ndarray:
    """|logistic-regression weight| of each vocabulary word as a unigram (0 if unused)."""
    tfidf, logreg = baseline.steps[0][1], baseline.steps[-1][1]
    weights = np.abs(logreg.coef_[0])
    index = tfidf.vocabulary_
    return np.array([weights[index[w]] if w in index else 0.0 for w in vocab.itos])


# --------------------------------------------------------------------------- report


def load_runs(out_dir: Path) -> pd.DataFrame:
    files = sorted((out_dir / "runs").glob("*.json"))
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if not rows:
        raise SystemExit(f"no finished runs in {out_dir / 'runs'}")
    return pd.DataFrame(rows)


def fmt(mean: float, std: float | None = None) -> str:
    return f"{mean:.2f}" if std is None or np.isnan(std) else f"{mean:.2f} ± {std:.2f}"


def evaluate(cfg: Config, reports: str | Path = "reports", erasure_n: int = 2000) -> dict:
    import joblib

    out, rep = Path(cfg.out_dir), Path(reports)
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    p = Prepared(out)
    lab = np.load(p.labels)
    meta = json.loads(p.meta.read_text(encoding="utf-8"))
    base = np.load(p.baseline_preds)
    pairs = pd.read_pickle(p.robust_pairs)
    test_reviews = pd.read_pickle(p.test_reviews)
    y_val, y_test = lab["y_val"], lab["y_test"]

    runs = load_runs(out)
    runs.to_csv(rep / "runs.csv", index=False)
    pct = runs.assign(test_acc=runs.test_acc * 100, val_acc=runs.val_acc * 100)
    summary = (pct.groupby(["arch", "embedding", "truncation"])
               .agg(test_acc=("test_acc", "mean"), test_std=("test_acc", "std"),
                    val_acc=("val_acc", "mean"), star_mae=("test_star_mae", "mean"),
                    best_epoch=("best_epoch", "mean"), sec_per_epoch=("sec_per_epoch", "mean"),
                    params=("params", "first"), seeds=("seed", "count"))
               .reset_index())
    summary.to_csv(rep / "summary.csv", index=False)

    # 1. the final configuration: the embedding with the best mean validation accuracy
    main = summary[summary.truncation == cfg.truncation]
    best_emb = main.groupby("embedding").val_acc.mean().idxmax()
    final = {a: f"{a}__{best_emb}__{cfg.truncation}" for a in cfg.architectures
             if f"{a}__{best_emb}__{cfg.truncation}" in set(runs.group)}
    log(f"best embedding on validation: {best_emb}")

    def preds(run_id, key="test"):
        return np.load(out / "preds" / f"{run_id}.npz")[key]

    seeds = {a: sorted(runs[runs.group == g].seed) for a, g in final.items()}
    probs = {a: {s: preds(f"{g}__s{s}") for s in seeds[a]} for a, g in final.items()}

    # 2. ensemble with TF-IDF, weight chosen per seed on validation
    ens = {}
    if "bilstm_attention" in final:
        g = final["bilstm_attention"]
        for s in seeds["bilstm_attention"]:
            w = best_weight(preds(f"{g}__s{s}", "val"), base["val"], y_val)
            ens[s] = {k: w * preds(f"{g}__s{s}", k) + (1 - w) * base[k]
                      for k in ("test", "robust_orig", "robust_edit")}
            ens[s]["w"] = w

    def acc(prob):
        return float(((prob >= 0.5) == y_test).mean() * 100)

    headline = []
    for a in final:
        vals = [acc(v) for v in probs[a].values()]
        headline.append({"model": a, "test_acc": np.mean(vals), "std": np.std(vals, ddof=1)
                         if len(vals) > 1 else np.nan})
    headline.append({"model": "tfidf", "test_acc": acc(base["test"]), "std": np.nan})
    if ens:
        vals = [acc(e["test"]) for e in ens.values()]
        headline.append({"model": "ensemble", "test_acc": np.mean(vals),
                         "std": np.std(vals, ddof=1) if len(vals) > 1 else np.nan})
    headline = pd.DataFrame(headline)
    headline.to_csv(rep / "headline.csv", index=False)

    # 3. McNemar per seed
    def label(prob):
        return (prob >= 0.5).astype(int)

    tests = []
    comparisons = [("bilstm_attention", "bilstm"), ("bilstm", "lstm"),
                   ("bilstm_attention", "tfidf"), ("ensemble", "tfidf")]
    for a, b in comparisons:
        for s in seeds.get("bilstm_attention", seeds.get(next(iter(final)), [])):
            pa = ens[s]["test"] if a == "ensemble" and s in ens else probs.get(a, {}).get(s)
            pb = base["test"] if b == "tfidf" else probs.get(b, {}).get(s)
            if pa is None or pb is None:
                continue
            tests.append({"a": a, "b": b, "seed": s, **mcnemar(y_test, label(pa), label(pb)),
                          "acc_a": acc(pa), "acc_b": acc(pb)})
    tests = pd.DataFrame(tests)
    tests.to_csv(rep / "mcnemar.csv", index=False)

    # 4. truncation ablation
    long_mask = test_reviews.n_tokens.to_numpy() > cfg.max_len
    abl = []
    if cfg.ablation_truncation:
        for a in cfg.architectures:
            for trunc in (cfg.truncation, cfg.ablation_truncation):
                g = f"{a}__{cfg.ablation_embedding}__{trunc}"
                ids_ = runs[runs.group == g].run_id
                if ids_.empty:
                    continue
                ps = [preds(r) for r in ids_]
                abl.append({"arch": a, "truncation": trunc,
                            "test_acc": np.mean([acc(x) for x in ps]),
                            "long_acc": np.mean([((x[long_mask] >= 0.5) == y_test[long_mask]).mean()
                                                 * 100 for x in ps])})
    abl = pd.DataFrame(abl)
    abl.to_csv(rep / "truncation_ablation.csv", index=False)

    # 5. length buckets
    buckets = length_bucket(test_reviews.n_tokens.to_numpy(), cfg.max_len)
    models_for_buckets = {a: list(probs[a].values()) for a in final}
    models_for_buckets["tfidf"] = [base["test"]]
    if ens:
        models_for_buckets["ensemble"] = [e["test"] for e in ens.values()]
    blen = []
    for name, plist in models_for_buckets.items():
        for bname in pd.unique(buckets):
            m = buckets == bname
            accs = [((x[m] >= 0.5) == y_test[m]).mean() * 100 for x in plist]
            blen.append({"model": name, "bucket": bname, "reviews": int(m.sum()),
                         "acc": float(np.mean(accs))})
    blen = pd.DataFrame(blen)
    blen.to_csv(rep / "length_buckets.csv", index=False)

    # 6. robustness
    rob = []
    for name in [*final, "tfidf", "ensemble"]:
        if name == "tfidf":
            sets = [(base["robust_orig"], base["robust_edit"])]
        elif name == "ensemble":
            sets = [(e["robust_orig"], e["robust_edit"]) for e in ens.values()]
        else:
            g = final[name]
            sets = [(preds(f"{g}__s{s}", "robust_orig"), preds(f"{g}__s{s}", "robust_edit"))
                    for s in seeds[name]]
        if not sets:
            continue
        scored = pd.concat([score_pairs(pairs, o, e) for o, e in sets])
        mean = scored.groupby("source")[["original_acc", "edited_acc", "drop", "pair_acc"]].mean()
        for source, row in mean.iterrows():
            rob.append({"model": name, "source": source, **row.to_dict()})
    rob = pd.DataFrame(rob)
    rob.to_csv(rep / "robustness.csv", index=False)

    # 7. attention erasure on the best-validation seed of the final attention model
    erasure = pd.DataFrame()
    if "bilstm_attention" in final and erasure_n:
        from imdb_lstm.models import build_model
        from imdb_lstm.vocab import Vocab

        g = final["bilstm_attention"]
        best = runs[runs.group == g].sort_values("val_acc", ascending=False).iloc[0]
        vocab = Vocab.load(p.vocab)
        model = build_model("bilstm_attention", **model_kwargs(cfg, len(vocab)))
        model.load_weights(out / "weights" / f"{best.run_id}.weights.h5")
        ids = np.load(p.ids(cfg.truncation))["test"]
        pick = np.random.default_rng(0).choice(len(ids), size=min(erasure_n, len(ids)),
                                               replace=False)
        lexicon = baseline_lexicon(joblib.load(p.baseline), vocab)
        try:
            erasure = erasure_test(model, ids[pick], lexicon)
            erasure.to_csv(rep / "erasure.csv", index=False)
        except Exception as exc:  # the report and export must not depend on this test
            log(f"erasure test skipped: {exc.__class__.__name__}: {str(exc)[:200]}")
            erasure = pd.DataFrame()

    figures(rep / "figures", summary, headline, rob, blen, erasure, cfg)
    results = {
        "best_embedding": best_emb,
        "final_runs": final,
        "headline": headline.round(2).replace({np.nan: None}).to_dict("records"),
        "ensemble_weights": {str(s): e["w"] for s, e in ens.items()},
        "robust_overlap": meta.get("robust_overlap"),
        "embedding_coverage": meta.get("embedding_coverage"),
        "sizes": meta.get("sizes"),
    }
    (rep / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_markdown(rep / "results.md", results, summary, headline, tests, abl, blen, rob,
                   erasure, cfg)
    log(f"report written to {rep}")
    return results


def write_markdown(path, results, summary, headline, tests, abl, blen, rob, erasure, cfg):
    L = ["# Results", "",
         f"Test set: {results['sizes']['test']:,} official IMDB test reviews (movies unseen in "
         f"training). Means over seeds; ± is the standard deviation.", "",
         "## Headline", "", "| Model | Test accuracy (%) |", "| --- | --- |"]
    for r in headline.itertuples():
        L.append(f"| {NAMES[r.model]} | {fmt(r.test_acc, r.std)} |")
    L += ["", f"Neural models use the embedding with the best validation accuracy: "
          f"**{EMB_NAMES[results['best_embedding']]}**.", "",
          "## Every architecture × embedding", "",
          "| Architecture | Embedding | Truncation | Test acc (%) | Val acc (%) | Star MAE | "
          "Best epoch | s/epoch |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in summary.sort_values(["truncation", "arch", "embedding"]).itertuples():
        L.append(f"| {NAMES[r.arch]} | {EMB_NAMES[r.embedding]} | {r.truncation} | "
                 f"{fmt(r.test_acc, r.test_std)} | {r.val_acc:.2f} | {r.star_mae:.2f} | "
                 f"{r.best_epoch:.1f} | {r.sec_per_epoch:.0f} |")
    if not tests.empty:
        L += ["", "## McNemar tests (per seed)", "", "| A vs B | Seed | Acc A | Acc B | p |",
              "| --- | --- | --- | --- | --- |"]
        for r in tests.itertuples():
            L.append(f"| {NAMES[r.a]} vs {NAMES[r.b]} | {r.seed} | {r.acc_a:.2f} | "
                     f"{r.acc_b:.2f} | {r.p:.4f} |")
    if not abl.empty:
        L += ["", f"## Truncation: first {cfg.max_len} tokens vs first + last half", "",
              f"| Architecture | Truncation | Test acc (%) | Reviews > {cfg.max_len} tokens (%) |",
              "| --- | --- | --- | --- |"]
        for r in abl.itertuples():
            L.append(f"| {NAMES[r.arch]} | {r.truncation} | {r.test_acc:.2f} | {r.long_acc:.2f} |")
    if not rob.empty:
        L += ["", "## Robustness: original vs minimally edited reviews", "",
              "| Model | Set | Original acc | Edited acc | Drop | Both right |",
              "| --- | --- | --- | --- | --- | --- |"]
        for r in rob.itertuples():
            L.append(f"| {NAMES[r.model]} | {r.source} | {r.original_acc:.1f} | "
                     f"{r.edited_acc:.1f} | {r.drop:.1f} | {r.pair_acc:.1f} |")
    if not erasure.empty:
        L += ["", "## Attention erasure (BiLSTM-Attention)", "",
              "Share of predictions that flip after deleting k words.", "",
              "| k | Method | Flip rate (%) | Mean |Δp| |", "| --- | --- | --- | --- |"]
        for r in erasure.itertuples():
            L.append(f"| {r.k} | {r.method} | {r.flip_rate:.1f} | {r.mean_abs_change:.3f} |")
    L += ["", "## Accuracy by review length", "", "| Model | Bucket | Reviews | Acc (%) |",
          "| --- | --- | --- | --- |"]
    for r in blen.itertuples():
        L.append(f"| {NAMES[r.model]} | {r.bucket} | {r.reviews} | {r.acc:.2f} |")
    L += ["", "## Figures", "", "![accuracy](figures/accuracy.png)",
          "![robustness](figures/robustness.png)", "![length](figures/length.png)",
          "![erasure](figures/erasure.png)", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")


def figures(folder: Path, summary, headline, rob, blen, erasure, cfg) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "savefig.dpi": 150, "savefig.bbox": "tight"})

    # accuracy by architecture x embedding
    main = summary[summary.truncation == cfg.truncation]
    embs = [e for e in ("scratch", "glove", "imdb_w2v") if e in set(main.embedding)]
    archs = [a for a in ("lstm", "bilstm", "bilstm_attention") if a in set(main.arch)]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    width = 0.8 / max(len(archs), 1)
    for i, a in enumerate(archs):
        sub = main[main.arch == a].set_index("embedding").reindex(embs)
        x = np.arange(len(embs)) + (i - (len(archs) - 1) / 2) * width
        ax.bar(x, sub.test_acc, width, yerr=sub.test_std.fillna(0), color=COLORS[a],
               label=NAMES[a], capsize=3)
    for name, style in (("tfidf", "--"), ("ensemble", ":")):
        row = headline[headline.model == name]
        if not row.empty:
            ax.axhline(row.test_acc.iloc[0], color=COLORS[name], ls=style, lw=1.5,
                       label=f"{NAMES[name]} ({row.test_acc.iloc[0]:.2f}%)")
    ax.set_xticks(np.arange(len(embs)), [EMB_NAMES[e] for e in embs])
    lo = float(np.nanmin(main.test_acc)) if len(main) else 80
    hi = max(float(np.nanmax(main.test_acc + main.test_std.fillna(0))) if len(main) else 90,
             float(headline.test_acc.max()))
    ax.set_ylim(max(lo - 3, 50), min(hi + 1.5, 100))
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Test accuracy by embedding (mean ± std over seeds)", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              ncol=3)
    fig.savefig(folder / "accuracy.png")
    plt.close(fig)

    # robustness: original vs edited, per model, both sets pooled by mean
    if not rob.empty:
        agg = rob.groupby("model")[["original_acc", "edited_acc"]].mean()
        order = [m for m in ("lstm", "bilstm", "bilstm_attention", "tfidf", "ensemble")
                 if m in agg.index]
        fig, ax = plt.subplots(figsize=(7, 3.2))
        for i, m in enumerate(order):
            o, e = agg.loc[m, "original_acc"], agg.loc[m, "edited_acc"]
            ax.plot([o, e], [i, i], color=COLORS[m], lw=2)
            ax.scatter([o], [i], color=COLORS[m], s=40, zorder=3)
            ax.scatter([e], [i], facecolor="white", edgecolor=COLORS[m], s=40, zorder=3)
            ax.text(max(o, e) + 0.8, i, f"drop {o - e:.1f}", ha="left", va="center",
                    fontsize=8, color="#52514e")
        ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
        ax.set_xlim(right=float(agg.max().max()) + 8)
        ax.set_xlabel("Accuracy (%) — filled: original reviews, hollow: edited to flip the label")
        ax.set_title("Robustness on contrast and counterfactual pairs", loc="left")
        fig.savefig(folder / "robustness.png")
        plt.close(fig)

    # accuracy by length
    fig, ax = plt.subplots(figsize=(7, 3.5))
    order = list(pd.unique(blen.bucket))
    for m in pd.unique(blen.model):
        sub = blen[blen.model == m].set_index("bucket").reindex(order)
        ax.plot(order, sub.acc, marker="o", color=COLORS[m], label=NAMES[m])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xlabel("Review length (tokens)")
    ax.set_title("Accuracy by review length", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(folder / "length.png")
    plt.close(fig)

    # erasure
    if not erasure.empty:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        styles = {"attention": COLORS["bilstm_attention"], "baseline words": COLORS["tfidf"],
                  "random": "#c3c2b7"}
        for method, sub in erasure.groupby("method"):
            ax.plot(sub.k, sub.flip_rate, marker="o", color=styles.get(method, "#52514e"),
                    label=method)
        ax.set_xlabel("Words deleted (k)")
        ax.set_ylabel("Predictions flipped (%)")
        ax.set_title("Deleting the most-attended words", loc="left")
        ax.legend(frameon=False, fontsize=8)
        fig.savefig(folder / "erasure.png")
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m imdb_lstm.evaluate")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--erasure-n", type=int, default=2000)
    args = parser.parse_args(argv)
    cfg = Config.load(args.config, out_dir=args.out_dir)
    evaluate(cfg, args.reports, args.erasure_n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
