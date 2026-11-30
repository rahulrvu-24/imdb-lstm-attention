import json

import numpy as np
import pytest

from imdb_lstm.evaluate import best_weight, erase, length_bucket, mcnemar


def test_mcnemar_counts_disagreements():
    y = np.array([1, 1, 1, 1, 0, 0])
    a = np.array([1, 1, 1, 1, 0, 0])      # all right
    b = np.array([0, 0, 0, 1, 0, 0])      # 3 wrong where A is right
    r = mcnemar(y, a, b)
    assert (r["a_only"], r["b_only"]) == (3, 0)
    assert r["chi2"] == pytest.approx((3 - 1) ** 2 / 3)
    assert mcnemar(y, a, a)["p"] == 1.0


def test_best_weight_prefers_the_better_model():
    y = np.array([1, 0, 1, 0])
    good = np.array([0.9, 0.1, 0.8, 0.2])
    bad = np.array([0.1, 0.9, 0.2, 0.8])
    assert best_weight(good, bad, y) > 0.5
    assert best_weight(good, good, y) == 0.5            # tie -> equal weights


def test_erase_deletes_positions_and_repads():
    ids = np.array([[5, 6, 7, 8, 0, 0]])
    assert erase(ids, [np.array([1, 3])]).tolist() == [[5, 7, 0, 0, 0, 0]]


def test_erasure_never_empties_a_review():
    pytest.importorskip("tensorflow")
    from imdb_lstm.evaluate import erasure_test
    from imdb_lstm.models import build_model

    model = build_model("bilstm_attention", vocab_size=30, max_len=20, embed_dim=4, hidden=3,
                        attn_units=2)
    ids = np.zeros((3, 20), dtype="int32")
    ids[0, :3] = [5, 6, 7]                    # shorter than k = 10: left out
    ids[1, :15] = np.arange(2, 17)
    ids[2, :20] = np.arange(2, 22)
    res = erasure_test(model, ids, lexicon=np.linspace(0, 1, 30), ks=(1, 10))
    assert set(res.method) == {"attention", "random", "baseline words"}
    assert res.flip_rate.between(0, 100).all()


def test_length_buckets():
    b = length_bucket(np.array([10, 200, 350, 900]), 400)
    assert list(b) == ["<=150", "151-300", "301-400", ">400 (cut)"]


def test_full_report_on_synthetic_runs(tiny_cfg, tmp_path):
    pytest.importorskip("tensorflow")
    pytest.importorskip("gensim")
    pytest.importorskip("matplotlib")
    from imdb_lstm.evaluate import evaluate
    from imdb_lstm.train import prepare, run_all

    tiny_cfg.architectures = ["lstm", "bilstm", "bilstm_attention"]
    tiny_cfg.embeddings = ["scratch"]
    tiny_cfg.seeds = [1, 2]
    tiny_cfg.max_epochs = 1
    prepare(tiny_cfg)
    run_all(tiny_cfg)

    reports = tmp_path / "reports"
    results = evaluate(tiny_cfg, reports, erasure_n=20)
    assert results["best_embedding"] == "scratch"
    assert {r["model"] for r in results["headline"]} == {
        "lstm", "bilstm", "bilstm_attention", "tfidf", "ensemble"}
    for name in ("results.md", "summary.csv", "mcnemar.csv", "robustness.csv", "erasure.csv",
                 "truncation_ablation.csv", "length_buckets.csv", "figures/accuracy.png",
                 "figures/robustness.png", "figures/length.png", "figures/erasure.png"):
        assert (reports / name).exists(), name
    md = (reports / "results.md").read_text(encoding="utf-8")
    assert "BiLSTM-Attention + TF-IDF" in md and "McNemar" in md
    assert json.loads((reports / "results.json").read_text())["sizes"]["test"] == 40

    from imdb_lstm.export import export

    art = export(tiny_cfg, tmp_path / "artifacts", reports)
    names = {f.name for f in art.iterdir()}
    assert {"lstm.weights.h5", "bilstm.weights.h5", "bilstm_attention.weights.h5",
            "vocab.json", "baseline_vocab.json", "baseline_arrays.npz", "config.json",
            "examples.json", "results.json", "README.md"} <= names
    cfg_json = json.loads((art / "config.json").read_text())
    assert 0 <= cfg_json["ensemble_weight"] <= 1 and len(cfg_json["models"]) == 3
    # exported weights hold no optimizer state, so they are smaller than the run's
    run_file = (tmp_path / "out" / "weights" /
                f"{cfg_json['models']['lstm']['run_id']}.weights.h5")
    assert (art / "lstm.weights.h5").stat().st_size < run_file.stat().st_size
