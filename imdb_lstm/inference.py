"""Load the exported models and analyse a review: used by the app and for batch CSVs.

    from imdb_lstm.inference import Predictor
    predictor = Predictor.from_hub("<hf-user>/imdb-lstm-attention")   # or Predictor("artifacts")
    predictor.analyse("I expected to hate it, but it won me over.")
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from imdb_lstm.text import tokenize
from imdb_lstm.truncate import truncate
from imdb_lstm.vocab import Vocab

NAMES = {"lstm": "LSTM", "bilstm": "BiLSTM", "bilstm_attention": "BiLSTM-Attention",
         "tfidf": "TF-IDF + LogReg", "ensemble": "BiLSTM-Attention + TF-IDF"}


class TfidfBaseline:
    """The TF-IDF + logistic-regression baseline rebuilt from plain arrays."""

    def __init__(self, folder: str | Path):
        from sklearn.feature_extraction.text import TfidfVectorizer

        folder = Path(folder)
        meta = json.loads((folder / "baseline_vocab.json").read_text(encoding="utf-8"))
        arrays = np.load(folder / "baseline_arrays.npz")
        params = dict(meta["params"])
        params["ngram_range"] = tuple(params["ngram_range"])
        self.vectorizer = TfidfVectorizer(**params)
        self.vectorizer.vocabulary_ = meta["vocabulary"]
        self.vectorizer.idf_ = arrays["idf"]
        self.coef, self.intercept = arrays["coef"], float(arrays["intercept"][0])

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        z = self.vectorizer.transform(texts) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-np.asarray(z).reshape(-1)))


class Predictor:
    def __init__(self, folder: str | Path):
        from imdb_lstm.models import attention_model, build_model

        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.vocab = Vocab.load(folder / "vocab.json")
        self.max_len = self.config["max_len"]
        self.truncation = self.config["truncation"]
        kwargs = self.config["model_kwargs"]
        self.models = {}
        for arch in self.config["models"]:
            model = build_model(arch, compile=False, **kwargs)
            model.load_weights(folder / f"{arch}.weights.h5")
            self.models[arch] = model
        self.attention = (attention_model(self.models["bilstm_attention"])
                          if "bilstm_attention" in self.models else None)
        self.baseline = TfidfBaseline(folder)
        self.weight = float(self.config.get("ensemble_weight", 0.5))
        examples = folder / "examples.json"
        self.examples = (json.loads(examples.read_text(encoding="utf-8"))
                         if examples.exists() else [])

    @classmethod
    def from_hub(cls, repo_id: str, revision: str | None = None) -> Predictor:
        from huggingface_hub import snapshot_download

        return cls(snapshot_download(repo_id, revision=revision))

    def _encode(self, texts: list[str]) -> tuple[np.ndarray, list[list[str]], list[bool]]:
        tokens = [tokenize(t) for t in texts]
        kept = [truncate(t, self.max_len, self.truncation) for t in tokens]
        ids = self.vocab.encode(tokens, self.max_len, self.truncation)
        return ids, kept, [len(t) > self.max_len for t in tokens]

    def predict(self, texts: list[str]) -> pd.DataFrame:
        """P(positive) per model (and stars for the neural models) for many texts."""
        ids, kept, cut = self._encode(texts)
        out = {}
        for arch, model in self.models.items():
            res = model.predict(ids, batch_size=128, verbose=0)
            out[f"{arch}_p"] = res["sentiment"].reshape(-1)
            out[f"{arch}_stars"] = 1.0 + 9.0 * res["rating"].reshape(-1)
        out["tfidf_p"] = self.baseline.predict_proba([" ".join(k) for k in kept])
        if "bilstm_attention_p" in out:
            out["ensemble_p"] = (self.weight * out["bilstm_attention_p"]
                                 + (1 - self.weight) * out["tfidf_p"])
        frame = pd.DataFrame(out)
        frame["truncated"] = cut
        return frame

    def analyse(self, text: str) -> dict:
        """One review: every model's verdict, attention over the tokens the models saw."""
        if not text or not text.strip():
            raise ValueError("empty review")
        row = self.predict([text]).iloc[0]
        ids, kept, cut = self._encode([text])
        verdicts = []
        for name in [*self.models, "tfidf", "ensemble"]:
            if f"{name}_p" not in row:
                continue
            p = float(row[f"{name}_p"])
            stars = row.get(f"{name}_stars")
            verdicts.append({"model": NAMES[name], "label": "positive" if p >= 0.5 else "negative",
                             "p_positive": p,
                             "stars": None if stars is None or pd.isna(stars) else float(stars)})
        alpha = None
        if self.attention is not None:
            _, a = self.attention.predict(ids, verbose=0)
            alpha = a[0, : len(kept[0])].tolist()
        return {"verdicts": verdicts, "tokens": kept[0], "attention": alpha,
                "truncated": cut[0], "n_tokens": len(tokenize(text))}


def highlight_html(tokens: list[str], weights: list[float] | None) -> str:
    """Tokens shaded by attention relative to a uniform share (1/n), so a word is
    coloured only when it gets more than its fair share."""
    import html

    if not tokens:
        return ""
    if weights is None:
        return " ".join(html.escape(t) for t in tokens)
    w = np.asarray(weights, dtype=float)
    rel = np.clip((w * len(w) - 1.0) / max(float(w.max() * len(w) - 1.0), 1e-9), 0, 1)
    spans = []
    for tok, r in zip(tokens, rel):
        style = f"background: rgba(27,175,122,{0.85 * r:.2f}); border-radius: 3px; padding: 0 2px"
        spans.append(f'<span style="{style}" title="{w[len(spans)]:.3f}">{html.escape(tok)}</span>')
    return '<div style="line-height: 2">' + " ".join(spans) + "</div>"
