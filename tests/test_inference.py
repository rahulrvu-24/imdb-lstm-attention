"""The exported models load and analyse reviews the way the app uses them."""

import sys
from pathlib import Path

import numpy as np
import pytest

from imdb_lstm.inference import highlight_html

pytest.importorskip("tensorflow")


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    pytest.importorskip("matplotlib")
    from conftest import build_synthetic

    from imdb_lstm.config import Config
    from imdb_lstm.evaluate import evaluate
    from imdb_lstm.export import export
    from imdb_lstm.train import prepare, run_all

    base = tmp_path_factory.mktemp("pipeline")
    root, rob = build_synthetic(base)
    cfg = Config(data_root=str(root), robustness_dir=str(rob), out_dir=str(base / "out"),
                 vocab_size=40, max_len=20, embed_dim=8, hidden=4, attn_units=4, max_epochs=1,
                 batch=16, seeds=[1], embeddings=["scratch"], ablation_truncation=None)
    prepare(cfg)
    run_all(cfg)
    evaluate(cfg, base / "reports", erasure_n=10)
    return export(cfg, base / "artifacts", base / "reports"), cfg


def test_predictor_analyses_a_review(artifacts):
    from imdb_lstm.inference import Predictor

    folder, _ = artifacts
    predictor = Predictor(folder)
    res = predictor.analyse("A great film, I loved it. " * 10)
    names = [v["model"] for v in res["verdicts"]]
    assert names == ["LSTM", "BiLSTM", "BiLSTM-Attention", "TF-IDF + LogReg",
                     "BiLSTM-Attention + TF-IDF"]
    assert res["truncated"] and len(res["tokens"]) == 20
    assert len(res["attention"]) == 20 and abs(sum(res["attention"]) - 1) < 1e-4
    assert all(1 <= v["stars"] <= 10 for v in res["verdicts"][:3])
    with pytest.raises(ValueError):
        predictor.analyse("   ")


def test_rebuilt_baseline_matches_the_trained_one(artifacts):
    import joblib

    from imdb_lstm.inference import TfidfBaseline
    from imdb_lstm.train import Prepared

    folder, cfg = artifacts
    original = joblib.load(Prepared(cfg.out_dir).baseline)
    texts = ["a great film", "boring dull plot and awful acting", "the movie"]
    assert np.allclose(TfidfBaseline(folder).predict_proba(texts),
                       original.predict_proba(texts)[:, 1], atol=1e-9)


def test_batch_predictions_have_every_model(artifacts):
    from imdb_lstm.inference import Predictor

    frame = Predictor(artifacts[0]).predict(["great fun", "awful", "dull dull dull"])
    assert len(frame) == 3
    for col in ("lstm_p", "bilstm_p", "bilstm_attention_p", "tfidf_p", "ensemble_p",
                "bilstm_attention_stars", "truncated"):
        assert col in frame


def test_app_builds(artifacts):
    pytest.importorskip("gradio")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    import app as space_app
    from imdb_lstm.inference import Predictor

    demo = space_app.build_demo(Predictor(artifacts[0]))
    assert demo is not None


def test_highlight_shades_only_above_uniform_attention():
    out = highlight_html(["good", "film", "<b>"], [0.6, 0.2, 0.2])
    assert "&lt;b&gt;" in out                                    # escaped
    assert "rgba(27,175,122,0.85)" in out and "rgba(27,175,122,0.00)" in out
    assert highlight_html([], None) == ""
