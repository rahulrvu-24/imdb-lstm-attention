"""Load Stanford's Large Movie Review Dataset (aclImdb v1.0, Maas et al., 2011).

The Kaggle CSV used in CIE-3 holds these same 50,000 reviews with three things
removed. This loader brings them back:

- the official split: 25,000 train and 25,000 test reviews of *disjoint movies*, so no
  movie has reviews on both sides (a random split of the CSV mixes them);
- each review's 1-10 star rating, from its file name (negative <= 4, positive >= 7);
- 50,000 unlabelled reviews (``train/unsup``), used here to train IMDB word vectors.

Layout::

    aclImdb/{train,test}/{pos,neg}/<id>_<rating>.txt
    aclImdb/train/unsup/<id>_0.txt
    aclImdb/{train,test}/urls_{pos,neg}.txt, aclImdb/train/urls_unsup.txt
        line <id> = the IMDB page of the movie that review <id> is about

Usage::

    python -m imdb_lstm.data download --dest data
    python -m imdb_lstm.data check --root data/aclImdb
"""

from __future__ import annotations

import argparse
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import GroupShuffleSplit

from imdb_lstm.text import clean_text

ACLIMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
SPLITS = ("train", "test")
_FILE = re.compile(r"^(\d+)_(\d+)\.txt$")
_MOVIE = re.compile(r"(tt\d+)")


# --------------------------------------------------------------------------- reading


def read_movie_ids(urls_file: str | Path) -> list[str]:
    """``urls_*.txt`` -> one IMDB title id (``tt0453418``) per line, "" if none."""
    ids = []
    for line in Path(urls_file).read_text(encoding="utf-8").splitlines():
        match = _MOVIE.search(line)
        ids.append(match.group(1) if match else "")
    return ids


def _read_folder(folder: Path, urls_file: Path, split: str, name: str) -> list[dict]:
    movies = read_movie_ids(urls_file) if urls_file.exists() else []
    rows = []
    for path in sorted(folder.glob("*.txt")):
        match = _FILE.match(path.name)
        if not match:
            continue
        idx, rating = int(match.group(1)), int(match.group(2))
        rows.append(
            {
                "review_id": f"{split}_{name}_{idx}",
                "text": clean_text(path.read_text(encoding="utf-8", errors="replace")),
                "rating": rating,
                "movie_id": movies[idx] if idx < len(movies) else "",
                "split": split,
            }
        )
    return rows


def load_split(root: str | Path, split: str) -> pd.DataFrame:
    """Labelled reviews of one split: review_id, text, label (0/1), rating, movie_id, split."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    root = Path(root)
    frames = []
    for name, label in (("neg", 0), ("pos", 1)):
        rows = _read_folder(root / split / name, root / split / f"urls_{name}.txt", split, name)
        frame = pd.DataFrame(rows)
        frame["label"] = label
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    if df.empty or "text" not in df:
        raise FileNotFoundError(f"no reviews under {root / split}; run the download first")
    return df[["review_id", "text", "label", "rating", "movie_id", "split"]]


def load_unsup(root: str | Path) -> pd.DataFrame:
    """The 50,000 unlabelled training reviews: review_id, text, movie_id."""
    root = Path(root)
    rows = _read_folder(root / "train" / "unsup", root / "train" / "urls_unsup.txt",
                        "train", "unsup")
    if not rows:
        raise FileNotFoundError(f"no unlabelled reviews under {root / 'train' / 'unsup'}")
    return pd.DataFrame(rows)[["review_id", "text", "movie_id"]]


def train_val_split(
    train: pd.DataFrame, frac: float = 0.1, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out ``frac`` of the training reviews for validation, split by movie.

    Keeping each movie on one side mirrors the official train/test split, so the
    validation score is not inflated by a movie's other reviews sitting in training.
    """
    groups = train["movie_id"].where(train["movie_id"] != "", train["review_id"])
    splitter = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    train_idx, val_idx = next(splitter.split(train, groups=groups))
    return (train.iloc[train_idx].reset_index(drop=True),
            train.iloc[val_idx].reset_index(drop=True))


# --------------------------------------------------------------------------- download


def download(dest: str | Path = "data", url: str = ACLIMDB_URL) -> Path:
    """Download and unpack aclImdb into ``dest`` (skipped when already there)."""
    dest = Path(dest)
    root = dest / "aclImdb"
    if (root / "train" / "pos").is_dir() and (root / "test" / "neg").is_dir():
        print(f"already downloaded: {root}")
        return root
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "aclImdb_v1.tar.gz"
    if not archive.exists():
        _fetch(url, archive)
    print(f"unpacking {archive} ...")
    with tarfile.open(archive, "r:gz") as tar:
        safe_extract(tar, dest)
    return root


def _fetch(url: str, path: Path) -> None:
    partial = path.with_name(path.name + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        with partial.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    partial.replace(path)


def safe_extract(tar: tarfile.TarFile, dest: Path) -> None:
    """Extract only regular files and folders that stay inside ``dest``."""
    dest = Path(dest).resolve()
    members = []
    for member in tar.getmembers():
        target = (dest / member.name).resolve()
        if not (member.isfile() or member.isdir()):
            continue
        if dest != target and dest not in target.parents:
            raise ValueError(f"unsafe path in archive: {member.name}")
        members.append(member)
    if hasattr(tarfile, "data_filter"):
        tar.extractall(dest, members=members, filter="data")
    else:  # Python < 3.10.12 / 3.11.4
        tar.extractall(dest, members=members)  # members checked above


# --------------------------------------------------------------------------- summary


def summarize(root: str | Path) -> dict:
    """Counts and sanity checks printed by ``check``."""
    train, test = load_split(root, "train"), load_split(root, "test")
    unsup = load_unsup(root)
    both = set(train.movie_id) & set(test.movie_id) - {""}
    words = pd.concat([train.text, test.text]).str.split().str.len()
    ratings = pd.concat([train, test]).rating.value_counts().sort_index()
    return {
        "train": len(train),
        "test": len(test),
        "unsup": len(unsup),
        "train_positive": int(train.label.sum()),
        "test_positive": int(test.label.sum()),
        "ratings": {int(r): int(n) for r, n in ratings.items()},
        "movies_train": train.movie_id.nunique(),
        "movies_test": test.movie_id.nunique(),
        "movies_in_both": len(both),
        "median_words": float(np.median(words)),
        "over_400_words": float((words > 400).mean()),
    }


def _print_summary(s: dict) -> None:
    print(f"train {s['train']} ({s['train_positive']} positive)")
    print(f"test {s['test']} ({s['test_positive']} positive)")
    print(f"unsup {s['unsup']}")
    print("ratings:", ", ".join(f"{r}: {n}" for r, n in s["ratings"].items()))
    print(f"movies: {s['movies_train']} in train, {s['movies_test']} in test, "
          f"{s['movies_in_both']} in both")
    print(f"median length {s['median_words']:.0f} words; "
          f"{100 * s['over_400_words']:.1f}% longer than 400 words")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m imdb_lstm.data")
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="download and unpack aclImdb (about 84 MB)")
    dl.add_argument("--dest", default="data")
    ck = sub.add_parser("check", help="load every split and print counts")
    ck.add_argument("--root", default="data/aclImdb")
    args = parser.parse_args(argv)

    if args.command == "download":
        root = download(args.dest)
        print(f"done: {root}")
        return 0
    _print_summary(summarize(args.root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
