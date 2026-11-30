"""Robustness tests: IMDB reviews rewritten just enough to flip their sentiment.

Two public sets, both built on the same 488 IMDB test reviews:

- **Contrast sets** (Gardner et al., 2020): the paper's authors edited each review
  with as few changes as possible so that its label flips.
- **Counterfactual reviews** (Kaushik et al., 2020): crowd workers did the same.

A model that learned *which words appear* rather than *what the review says* scores
well on the originals and badly on the edits. Each pair is one original and one
edited review with opposite labels.

Usage::

    python -m imdb_lstm.robustness download --dest data/robustness
    python -m imdb_lstm.robustness check --dir data/robustness --root data/aclImdb
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from imdb_lstm.text import clean_text

_CONTRAST = "https://raw.githubusercontent.com/allenai/contrast-sets/main/IMDb/data"
_CAD = ("https://raw.githubusercontent.com/acmi-lab/counterfactually-augmented-data/"
        "master/sentiment")
FILES = {
    "contrast_original.tsv": f"{_CONTRAST}/test_original.tsv",
    "contrast_edited.tsv": f"{_CONTRAST}/test_contrast.tsv",
    "cad_paired.tsv": f"{_CAD}/combined/paired/test_paired.tsv",
    "cad_original.tsv": f"{_CAD}/orig/test.tsv",
}
SOURCES = ("contrast", "counterfactual")
_LABEL = {"negative": 0, "positive": 1}
_WORD = re.compile(r"[a-z0-9]+")


def download(dest: str | Path = "data/robustness") -> Path:
    """Fetch the four TSV files from the authors' GitHub repositories."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        path = dest / name
        if path.exists():
            continue
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        path.write_bytes(resp.content)
        print(f"  {name}: {len(resp.content) / 1e3:.0f} kB")
    return dest


def _read_tsv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
    df["label"] = df["Sentiment"].str.strip().str.lower().map(_LABEL)
    if df["label"].isna().any():
        raise ValueError(f"{path}: unexpected Sentiment values")
    df["text"] = df["Text"].map(clean_text)
    return df


def load_contrast(folder: str | Path) -> pd.DataFrame:
    """One row per pair: original text/label and edited text/label (rows are aligned)."""
    folder = Path(folder)
    orig = _read_tsv(folder / "contrast_original.tsv")
    edit = _read_tsv(folder / "contrast_edited.tsv")
    if len(orig) != len(edit):
        raise ValueError("contrast original and edited files differ in length")
    return _pairs("contrast", orig.text, orig.label, edit.text, edit.label)


def load_counterfactual(folder: str | Path) -> pd.DataFrame:
    """Pairs from ``test_paired.tsv``: each batch_id holds one original and its revision.

    The original is the row whose text is in ``orig/test.tsv``; when that is ambiguous
    (2 of 488 pairs), the first row of the batch, which is the original in the rest.
    """
    folder = Path(folder)
    paired = _read_tsv(folder / "cad_paired.tsv")
    originals = set(_read_tsv(folder / "cad_original.tsv").text.map(text_key))
    rows = []
    for _, batch in paired.groupby("batch_id", sort=False):
        if len(batch) != 2:
            continue
        is_orig = batch.text.map(text_key).isin(originals).to_numpy()
        first = 0 if is_orig.sum() != 1 else int(np.argmax(is_orig))
        o, e = batch.iloc[first], batch.iloc[1 - first]
        rows.append((o.text, o.label, e.text, e.label))
    o_text, o_label, e_text, e_label = zip(*rows)
    return _pairs("counterfactual", o_text, o_label, e_text, e_label)


def _pairs(source, o_text, o_label, e_text, e_label) -> pd.DataFrame:
    df = pd.DataFrame({
        "original_text": list(o_text), "original_label": list(o_label),
        "edited_text": list(e_text), "edited_label": list(e_label),
    })
    df = df[df.original_label != df.edited_label].reset_index(drop=True)
    df.insert(0, "pair_id", [f"{source}_{i}" for i in range(len(df))])
    df.insert(1, "source", source)
    return df.astype({"original_label": int, "edited_label": int})


def load_all(folder: str | Path) -> pd.DataFrame:
    return pd.concat([load_contrast(folder), load_counterfactual(folder)], ignore_index=True)


def text_key(text: str) -> str:
    """Compare reviews by their words only, so HTML, case and spacing don't matter."""
    return " ".join(_WORD.findall(clean_text(text).lower()))


def remove_overlap(df: pd.DataFrame, pairs: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop reviews that also appear in the robustness pairs (kept out of training)."""
    keys = set(pairs.original_text.map(text_key)) | set(pairs.edited_text.map(text_key))
    hit = df.text.map(text_key).isin(keys)
    return df[~hit].reset_index(drop=True), int(hit.sum())


def evaluate_pairs(
    pairs: pd.DataFrame, predict: Callable[[Sequence[str]], np.ndarray], threshold: float = 0.5
) -> pd.DataFrame:
    """Accuracy on originals, on edits, and on both at once, per source.

    ``predict`` maps a list of texts to P(positive). The drop from original to edited
    accuracy is the headline number: a robust model should hardly drop at all.
    """
    p_orig = np.asarray(predict(list(pairs.original_text)), dtype=float)
    p_edit = np.asarray(predict(list(pairs.edited_text)), dtype=float)
    return score_pairs(pairs, p_orig, p_edit, threshold)


def score_pairs(pairs: pd.DataFrame, p_orig: np.ndarray, p_edit: np.ndarray,
                threshold: float = 0.5) -> pd.DataFrame:
    """``evaluate_pairs`` for predictions that were already made."""
    ok_orig = (np.asarray(p_orig) >= threshold).astype(int) == pairs.original_label.to_numpy()
    ok_edit = (np.asarray(p_edit) >= threshold).astype(int) == pairs.edited_label.to_numpy()
    frame = pd.DataFrame({"source": pairs.source.to_numpy(), "orig": ok_orig, "edit": ok_edit})
    frame["both"] = frame.orig & frame.edit
    out = frame.groupby("source")[["orig", "edit", "both"]].mean() * 100
    out.loc["all"] = frame[["orig", "edit", "both"]].mean() * 100
    out["drop"] = out.orig - out.edit
    out["pairs"] = frame.groupby("source").size().reindex(out.index).fillna(len(frame))
    return out.rename(columns={"orig": "original_acc", "edit": "edited_acc",
                               "both": "pair_acc"}).reset_index()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m imdb_lstm.robustness")
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download")
    dl.add_argument("--dest", default="data/robustness")
    ck = sub.add_parser("check")
    ck.add_argument("--dir", default="data/robustness")
    ck.add_argument("--root", default=None, help="aclImdb folder, to report overlaps")
    args = parser.parse_args(argv)

    if args.command == "download":
        print(f"done: {download(args.dest)}")
        return 0
    pairs = load_all(args.dir)
    for source, n in pairs.source.value_counts().sort_index().items():
        print(f"{source}: {n} pairs")
    if args.root:
        from imdb_lstm.data import load_split

        for split in ("train", "test"):
            _, n = remove_overlap(load_split(args.root, split), pairs)
            print(f"aclImdb {split} reviews that also appear in the pairs: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
