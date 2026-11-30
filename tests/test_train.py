"""End-to-end check of prepare + run on a small synthetic aclImdb (CPU, under a minute)."""

import json

import numpy as np
import pytest

from imdb_lstm.config import Config
from imdb_lstm.train import Prepared, RunSpec, plan_runs, shard


def test_plan_has_main_grid_plus_ablation(tiny_cfg):
    ids = [s.run_id for s in plan_runs(tiny_cfg)]
    assert len(ids) == 2 * 2 * 1 + 2 * 1
    assert "bilstm_attention__scratch__head__s1" in ids
    full = plan_runs(Config())
    assert len(full) == 27 + 9


def test_shards_cover_every_run_once():
    specs = plan_runs(Config())
    parts = shard(specs, "0/2") + shard(specs, "1/2")
    assert sorted(s.run_id for s in parts) == sorted(s.run_id for s in specs)
    with pytest.raises(ValueError):
        shard(specs, "2/2")


def test_prepare_then_run(tiny_cfg):
    pytest.importorskip("tensorflow")
    pytest.importorskip("gensim")
    from imdb_lstm.train import prepare, run_all

    meta = prepare(tiny_cfg)
    p = Prepared(tiny_cfg.out_dir)
    assert meta["sizes"]["test"] == 40 and meta["movies_shared_train_val"] == 0
    assert meta["robust_overlap"]["removed_from_train"] == 0
    ids = np.load(p.ids("head_tail"))
    assert ids["train"].shape[1] == 20 and ids["robust_orig"].shape == (3, 20)
    from imdb_lstm.vocab import Vocab

    n_words = len(Vocab.load(p.vocab))                 # fewer distinct words than vocab_size
    assert np.load(p.embedding("imdb_w2v")).shape == (n_words, 8)

    tiny_cfg.architectures = ["bilstm_attention"]
    tiny_cfg.embeddings = ["imdb_w2v"]
    tiny_cfg.ablation_truncation = None
    results = run_all(tiny_cfg)
    assert len(results) == 1
    r = results[0]
    assert r["run_id"] == "bilstm_attention__imdb_w2v__head_tail__s1"
    assert 0 <= r["test_acc"] <= 1 and 1 <= r["best_epoch"] <= 2
    out = p.dir.parent
    preds = np.load(out / "preds" / f"{r['run_id']}.npz")
    assert preds["test"].shape == (40,) and preds["robust_edit"].shape == (3,)
    assert (out / "weights" / f"{r['run_id']}.weights.h5").exists()

    # a second call skips the finished run
    again = run_all(tiny_cfg)
    assert again[0] == json.loads((out / "runs" / f"{r['run_id']}.json").read_text())


def test_run_spec_ids():
    s = RunSpec("lstm", "glove", "head", 7)
    assert s.run_id == "lstm__glove__head__s7" and s.group == "lstm__glove__head"


def test_cli_plan_honours_seeds_and_shard(capsys):
    from pathlib import Path

    from imdb_lstm.train import main

    cfg = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    assert main(["plan", "--config", str(cfg), "--seeds", "42", "--shard", "0/2"]) == 0
    ids = capsys.readouterr().out.split()
    assert len(ids) == 6 and all(i.endswith("__s42") for i in ids)    # 12 runs, half of them
