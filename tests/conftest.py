"""Shared fixtures: a miniature aclImdb folder with the real layout."""

from pathlib import Path

import pytest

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
