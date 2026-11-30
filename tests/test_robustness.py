import numpy as np
import pandas as pd
import pytest

from imdb_lstm import robustness
from imdb_lstm.robustness import (
    evaluate_pairs,
    load_all,
    load_contrast,
    load_counterfactual,
    remove_overlap,
    text_key,
)


def write(path, rows, header="Sentiment\tText"):
    path.write_text(header + "\n" + "\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")


@pytest.fixture
def robust_dir(tmp_path):
    write(tmp_path / "contrast_original.tsv",
          [("Negative", "A terrible film.<br /><br />Awful acting."),
           ("Positive", '"Great" fun from start to end.')])
    write(tmp_path / "contrast_edited.tsv",
          [("Positive", "A terrific film.<br /><br />Fine acting."),
           ("Negative", '"Great" fun? Not from start to end.')])
    write(tmp_path / "cad_original.tsv",
          [("Negative", "It is pure trash."), ("Positive", "Loved every minute.")])
    write(tmp_path / "cad_paired.tsv",
          [("Negative", "It is pure trash.", "13"), ("Positive", "It is pure gold.", "13"),
           # here the revision comes first; the original is found by its text
           ("Negative", "Hated every minute.", "14"), ("Positive", "Loved every minute.", "14")],
          header="Sentiment\tText\tbatch_id")
    return tmp_path


def test_load_contrast_pairs_rows_and_cleans_html(robust_dir):
    df = load_contrast(robust_dir)
    assert len(df) == 2 and set(df.source) == {"contrast"}
    first = df.iloc[0]
    assert first.original_text == "A terrible film. Awful acting."
    assert (first.original_label, first.edited_label) == (0, 1)
    assert df.iloc[1].original_text.startswith('"Great"')    # quotes kept as text


def test_load_counterfactual_finds_the_original_in_each_batch(robust_dir):
    df = load_counterfactual(robust_dir).set_index("original_text")
    assert df.loc["It is pure trash.", "edited_text"] == "It is pure gold."
    assert df.loc["Loved every minute.", "edited_text"] == "Hated every minute."
    assert (df.original_label != df.edited_label).all()


def test_text_key_ignores_html_case_and_punctuation():
    assert text_key("Great<br />FILM!!") == text_key("great film") == "great film"


def test_remove_overlap_drops_reviews_seen_in_the_pairs(robust_dir):
    pairs = load_all(robust_dir)
    train = pd.DataFrame({"text": ["a terrible film awful acting", "Something else entirely."]})
    kept, removed = remove_overlap(train, pairs)
    assert removed == 1 and list(kept.text) == ["Something else entirely."]


def test_evaluate_pairs_measures_the_drop(robust_dir):
    pairs = load_all(robust_dir)

    def bag_of_words(texts):
        # "Positive" whenever a positive word appears: right on originals that use them,
        # wrong on edits that keep the word but flip the meaning.
        return np.array([1.0 if any(w in t.lower() for w in ("great", "loved", "gold",
                                                              "terrific")) else 0.0
                         for t in texts])

    res = evaluate_pairs(pairs, bag_of_words).set_index("source")
    assert res.loc["all", "pairs"] == 4
    assert res.loc["contrast", "original_acc"] == 100.0
    assert res.loc["contrast", "edited_acc"] == 50.0          # fooled by '"Great" ... Not'
    assert res.loc["contrast", "drop"] == 50.0
    assert res.loc["contrast", "pair_acc"] == 50.0


def test_download_writes_all_files(tmp_path, monkeypatch):
    class Resp:
        content = b"Sentiment\tText\nPositive\tok\n"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(robustness.requests, "get", lambda url, timeout: Resp())
    folder = robustness.download(tmp_path / "rb")
    assert sorted(p.name for p in folder.iterdir()) == sorted(robustness.FILES)


def test_check_command_reports_overlap(robust_dir, mini_aclimdb, capsys):
    assert robustness.main(["check", "--dir", str(robust_dir), "--root", str(mini_aclimdb)]) == 0
    out = capsys.readouterr().out
    assert "contrast: 2 pairs" in out and "counterfactual: 2 pairs" in out
    assert "aclImdb train reviews that also appear in the pairs: 0" in out
