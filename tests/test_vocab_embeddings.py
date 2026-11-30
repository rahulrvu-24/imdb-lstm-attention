import numpy as np
import pytest

from imdb_lstm.embeddings import build_matrix, find_glove, read_glove
from imdb_lstm.vocab import PAD, UNK, Vocab

DOCS = [["good", "film", "good"], ["bad", "film"], ["good", "plot"]]


def test_vocab_ranks_by_frequency_then_alphabet():
    v = Vocab.build(DOCS, size=5)                     # <pad>, <unk> + 3 words
    assert v.itos == ["<pad>", "<unk>", "good", "film", "bad"]
    assert v.ids(["good", "unseen"]) == [2, UNK]


def test_encode_truncates_and_post_pads():
    v = Vocab.build(DOCS, size=10)
    m = v.encode([["good", "film"], ["good", "bad", "film", "plot", "good"]], max_len=4)
    assert m.shape == (2, 4) and m.dtype == np.int32
    assert list(m[0]) == [v.stoi["good"], v.stoi["film"], PAD, PAD]
    # head_tail keeps the first 2 and last 2 tokens
    assert list(m[1]) == v.ids(["good", "bad", "plot", "good"])
    head = v.encode([["good", "bad", "film", "plot", "good"]], max_len=4, truncation="head")
    assert list(head[0]) == v.ids(["good", "bad", "film", "plot"])


def test_vocab_round_trip_and_coverage(tmp_path):
    v = Vocab.build(DOCS, size=4)
    v.save(tmp_path / "vocab.json")
    assert Vocab.load(tmp_path / "vocab.json").itos == v.itos
    assert v.coverage([["good", "bad"]]) == 0.5        # "bad" fell outside size 4


def test_build_matrix_fills_known_rows_and_zeros_padding():
    v = Vocab.build(DOCS, size=5)
    vectors = {"good": np.ones(3, np.float32), "bad": -np.ones(3, np.float32)}
    m, coverage = build_matrix(v, vectors, dim=3)
    assert m.shape == (5, 3) and coverage == pytest.approx(2 / 3)
    assert np.all(m[PAD] == 0) and np.all(m[v.stoi["good"]] == 1)
    with pytest.raises(ValueError):
        build_matrix(v, {"good": np.ones(4)}, dim=3)


def test_read_glove_keeps_only_wanted_words(tmp_path):
    f = tmp_path / "glove.txt"
    f.write_text("the 0.1 0.2\ngood 1.0 2.0\nbad -1 -2\n", encoding="utf-8")
    got = read_glove(f, {"good", "bad", "missing"})
    assert set(got) == {"good", "bad"} and got["good"].tolist() == [1.0, 2.0]
    assert find_glove(str(f)) == str(f)
    with pytest.raises(FileNotFoundError):
        find_glove(str(tmp_path / "nope.txt"))


def test_word2vec_learns_vectors_for_the_vocabulary():
    pytest.importorskip("gensim")
    from imdb_lstm.embeddings import train_word2vec

    docs = [["great", "film", "loved", "it"], ["awful", "film", "hated", "it"]] * 50
    v = Vocab.build(docs, size=8)
    vectors = train_word2vec(docs, v, dim=8, epochs=2, min_count=1, workers=1)
    assert set(vectors) == set(v.itos[2:]) and vectors["film"].shape == (8,)
