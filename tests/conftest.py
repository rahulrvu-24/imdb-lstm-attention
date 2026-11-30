"""Shared fixtures: a miniature aclImdb folder, and a small synthetic one for training."""

import random
from pathlib import Path

import pytest

from imdb_lstm.config import Config

# (split, folder) -> list of (file id, rating, text); urls give each id its movie.
MINI = {
    ("train", "pos"): [(0, 9, "A wonderful film.<br /><br />Loved it."),
                       (1, 7, "Good fun, worth a watch."),
                       (2, 10, "A masterpiece of the genre.")],
    ("train", "neg"): [(0, 2, "Boring and far too long."),
                       (1, 4, "Not good at all."),
                       (2, 1, "The worst film this year.")],
    ("test", "pos"): [(0, 8, "Really enjoyed it."), (1, 7, "Pretty good.")],
    ("test", "neg"): [(0, 3, "Dull."), (1, 1, "Terrible.")],
    ("train", "unsup"): [(0, 0, "No idea what to think."), (1, 0, "Saw it twice.")],
}
MOVIES = {
    ("train", "pos"): ["tt0000001", "tt0000002", "tt0000003"],
    ("train", "neg"): ["tt0000001", "tt0000004", "tt0000005"],
    ("test", "pos"): ["tt0000010", "tt0000011"],
    ("test", "neg"): ["tt0000010", "tt0000012"],
    ("train", "unsup"): ["tt0000020", "tt0000021"],
}


def build_mini_aclimdb(base: Path) -> Path:
    root = base / "aclImdb"
    for (split, folder), reviews in MINI.items():
        d = root / split / folder
        d.mkdir(parents=True, exist_ok=True)
        for idx, rating, text in reviews:
            (d / f"{idx}_{rating}.txt").write_text(text, encoding="utf-8")
        urls = [f"http://www.imdb.com/title/{m}/usercomments" for m in MOVIES[(split, folder)]]
        (root / split / f"urls_{folder}.txt").write_text("\n".join(urls) + "\n", encoding="utf-8")
    return root


@pytest.fixture
def mini_aclimdb(tmp_path) -> Path:
    return build_mini_aclimdb(tmp_path)


# --------------------------------------------------------------------------- synthetic data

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


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    """A tiny trained, evaluated and exported pipeline (session-wide, about 40 s)."""
    pytest.importorskip("tensorflow")
    pytest.importorskip("matplotlib")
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
