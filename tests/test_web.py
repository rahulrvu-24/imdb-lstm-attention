"""The browser app (app/web/model.js) reproduces the Keras models and the baseline."""

import json
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("tensorflow")
NODE = shutil.which("node")

TEXTS = [
    "A great film, I loved it. " * 12,                           # longer than max_len
    "awful dull plot and boring acting",
    "It's not great &amp; I didn’t love it!<br /><br />The story was fun though.",
    "unseenword anotherunseen film",
    "   ",
]


def run_js(folder, tmp_path):
    texts = tmp_path / "texts.json"
    texts.write_text(json.dumps(TEXTS), encoding="utf-8")
    out = subprocess.run([NODE, "tests/web_harness.mjs", str(folder), str(texts)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize("dtype, tol", [("float32", 1e-5), ("float16", 5e-3)])
def test_browser_matches_keras(artifacts, tmp_path, dtype, tol):
    from imdb_lstm.inference import Predictor
    from imdb_lstm.text import tokenize
    from imdb_lstm.web import build

    folder, _ = artifacts
    predictor = Predictor(folder)
    space = build(predictor, tmp_path / f"space_{dtype}", dtype)
    js = run_js(space, tmp_path)

    assert js["tokenized"] == [tokenize(t) for t in TEXTS]
    assert js["out"][-1] is None                                   # empty review
    for text, res in zip(TEXTS[:-1], js["out"][:-1]):
        py = predictor.analyse(text)
        assert res["tokens"] == py["tokens"] and res["truncated"] == py["truncated"]
        for v in py["verdicts"]:
            key = {"LSTM": "lstm", "BiLSTM": "bilstm", "BiLSTM-Attention": "bilstm_attention",
                   "TF-IDF + LogReg": "tfidf", "BiLSTM-Attention + TF-IDF": "ensemble"}[v["model"]]
            assert res["results"][key]["p"] == pytest.approx(v["p_positive"], abs=tol), key
            if v["stars"] is not None:
                assert res["results"][key]["stars"] == pytest.approx(v["stars"], abs=10 * tol)
        assert np.allclose(res["alpha"], py["attention"], atol=tol)


def test_space_folder_has_everything(artifacts, tmp_path):
    from imdb_lstm.inference import Predictor
    from imdb_lstm.web import build

    space = build(Predictor(artifacts[0]), tmp_path / "space")
    names = {f.name for f in space.iterdir()}
    assert {"index.html", "model.js", "ui.js", "config.json", "vocab.json", "baseline.json",
            "baseline.bin", "model_lstm.bin", "model_bilstm.bin", "model_bilstm_attention.bin",
            "README.md"} <= names
    assert "sdk: static" in (space / "README.md").read_text(encoding="utf-8")
    cfg = json.loads((space / "config.json").read_text(encoding="utf-8"))
    assert set(cfg["models"]) == {"lstm", "bilstm", "bilstm_attention"} and cfg["examples"]
