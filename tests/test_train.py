"""End-to-end check of prepare + run on a small synthetic aclImdb (CPU, under a minute)."""

import json
import random

import numpy as np
import pytest

from imdb_lstm.config import Config
from imdb_lstm.train import Prepared, RunSpec, plan_runs, shard

POS = ["great", "wonderful", "loved", "brilliant", "superb", "fun"]
NEG = ["awful", "boring", "hated", "dull", "terrible", "waste"]
FILLER = ["the", "film", "plot", "acting", "was", "and", "it", "story", "a", "movie"]


def review(rng, words):
    body = [rng.choice(FILLER) for _ in range(rng.randint(8, 30))]
    for _ in range(3):
        body.insert(rng.randrange(len(body)), rng.choice(words))
    return " ".join(body).capitalize() + ".<br /><br />Done."


def build_synthetic(base, n_train=40, n_test=20, n_unsup=30, seed=0):
    rng = random.Random(seed)
    root = base / "aclImdb"
    for split, n in (("train", n_train), ("test", n_test)):
        for folder, words, ratings in (("pos", POS, (7, 8, 9, 10)), ("neg", NEG, (1, 2, 3, 4))):
            d = root / split / folder
            d.mkdir(parents=True)
            urls = []
            offset = 0 if split == "train" else 5000
            for i in range(n):
                name = f"{i}_{rng.choice(ratings)}.txt"
                (d / name).write_text(review(rng, words), encoding="utf-8")
                urls.append(f"http://www.imdb.com/title/tt{i // 2 + offset:07d}/")
            (root / split / f"urls_{folder}.txt").write_text("\n".join(urls), encoding="utf-8")
    d = root / "train" / "unsup"
    d.mkdir()
    for i in range(n_unsup):
        (d / f"{i}_0.txt").write_text(review(rng, rng.choice([POS, NEG])), encoding="utf-8")
    (root / "train" / "urls_unsup.txt").write_text("\n".join("x" for _ in range(n_unsup)))

    rob = base / "robustness"
    rob.mkdir()
    head = "Sentiment\tText\n"
    (rob / "contrast_original.tsv").write_text(
        head + "Positive\tA great film.\nNegative\tA dull film.\n")
    (rob / "contrast_edited.tsv").write_text(
        head + "Negative\tA dull film.\nPositive\tA fun film.\n")
    (rob / "cad_original.tsv").write_text(head + "Negative\tHated it.\n")
    (rob / "cad_paired.tsv").write_text("Sentiment\tText\tbatch_id\nNegative\tHated it.\t1\n"
                                        "Positive\tLoved it.\t1\n")
    return root, rob


@pytest.fixture
def tiny_cfg(tmp_path):
    root, rob = build_synthetic(tmp_path)
    return Config(data_root=str(root), robustness_dir=str(rob), out_dir=str(tmp_path / "out"),
                  vocab_size=40, max_len=20, embed_dim=8, hidden=4, attn_units=4,
                  max_epochs=2, patience=1, batch=16, seeds=[1],
                  architectures=["lstm", "bilstm_attention"], embeddings=["scratch", "imdb_w2v"],
                  ablation_truncation="head", ablation_embedding="scratch",
                  w2v_epochs=1, w2v_min_count=1)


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
