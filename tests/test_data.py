import io
import tarfile

import pandas as pd
import pytest

from imdb_lstm import data
from imdb_lstm.data import load_split, load_unsup, read_movie_ids, summarize, train_val_split


def test_load_split_reads_labels_ratings_and_movies(mini_aclimdb):
    train = load_split(mini_aclimdb, "train")
    assert len(train) == 6 and train.label.sum() == 3
    first_pos = train[train.review_id == "train_pos_0"].iloc[0]
    assert first_pos.text == "A wonderful film. Loved it."      # HTML removed
    assert first_pos.rating == 9 and first_pos.label == 1
    assert first_pos.movie_id == "tt0000001"
    assert set(train[train.label == 0].rating) == {1, 2, 4}


def test_load_unsup(mini_aclimdb):
    unsup = load_unsup(mini_aclimdb)
    assert list(unsup.columns) == ["review_id", "text", "movie_id"] and len(unsup) == 2


def test_missing_data_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download"):
        load_split(tmp_path, "train")


def test_read_movie_ids(tmp_path):
    f = tmp_path / "urls.txt"
    f.write_text("http://www.imdb.com/title/tt0453418/usercomments\nnot a url\n", encoding="utf-8")
    assert read_movie_ids(f) == ["tt0453418", ""]


def test_validation_split_keeps_each_movie_on_one_side():
    train = pd.DataFrame({
        "review_id": [f"r{i}" for i in range(200)],
        "movie_id": [f"tt{i // 4:07d}" for i in range(200)],    # 50 movies x 4 reviews
        "text": "x", "label": 0, "rating": 1, "split": "train",
    })
    tr, va = train_val_split(train, frac=0.2, seed=1)
    assert len(tr) + len(va) == 200 and 30 <= len(va) <= 50
    assert not set(tr.movie_id) & set(va.movie_id)


def test_summarize_reports_disjoint_movies(mini_aclimdb):
    s = summarize(mini_aclimdb)
    assert (s["train"], s["test"], s["unsup"]) == (6, 4, 2)
    assert s["movies_in_both"] == 0
    assert s["ratings"][7] == 2


def test_check_command_prints_counts(mini_aclimdb, capsys):
    assert data.main(["check", "--root", str(mini_aclimdb)]) == 0
    out = capsys.readouterr().out
    assert "train 6 (3 positive)" in out and "unsup 2" in out


def _tarball(entries):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, payload in entries:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def test_download_unpacks_a_tarball(tmp_path, monkeypatch):
    payload = _tarball([("aclImdb/train/pos/0_9.txt", b"Great."),
                        ("aclImdb/test/neg/0_1.txt", b"Bad.")])

    class Resp:
        headers = {"Content-Length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield payload

    monkeypatch.setattr(data.requests, "get", lambda *a, **k: Resp())
    root = data.download(tmp_path)
    assert (root / "train" / "pos" / "0_9.txt").read_text() == "Great."
    assert data.download(tmp_path) == root                      # second call is a no-op


def test_safe_extract_rejects_paths_outside_dest(tmp_path):
    bad = _tarball([("../evil.txt", b"x")])
    with tarfile.open(fileobj=io.BytesIO(bad), mode="r:gz") as tar:
        with pytest.raises(ValueError, match="unsafe"):
            data.safe_extract(tar, tmp_path / "out")
