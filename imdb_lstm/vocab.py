"""Word vocabulary and the token-id matrices the models read.

Built from training reviews only (CIE-3's rule): index 0 is padding, index 1 stands
for any word outside the vocabulary.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from imdb_lstm.truncate import truncate

PAD, UNK = 0, 1


class Vocab:
    def __init__(self, words: Sequence[str]):
        self.itos = ["<pad>", "<unk>", *words]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, token_lists: Iterable[Sequence[str]], size: int) -> Vocab:
        """The ``size - 2`` most frequent words (ties broken alphabetically)."""
        counts = Counter(t for tokens in token_lists for t in tokens)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return cls([w for w, _ in ranked[: max(size - 2, 0)]])

    def ids(self, tokens: Sequence[str]) -> list[int]:
        return [self.stoi.get(t, UNK) for t in tokens]

    def encode(
        self, token_lists: Iterable[Sequence[str]], max_len: int, truncation: str = "head_tail"
    ) -> np.ndarray:
        """(n, max_len) int32 matrix, truncated as asked, padded with 0 at the end.

        Padding goes at the end (post-padding) so the LSTM's mask is right-padded,
        which lets TensorFlow use the fast cuDNN kernel.
        """
        token_lists = list(token_lists)
        out = np.zeros((len(token_lists), max_len), dtype=np.int32)
        for row, tokens in enumerate(token_lists):
            ids = self.ids(truncate(list(tokens), max_len, truncation))
            out[row, : len(ids)] = ids
        return out

    def coverage(self, token_lists: Iterable[Sequence[str]]) -> float:
        """Share of tokens that are in the vocabulary."""
        known = total = 0
        for tokens in token_lists:
            total += len(tokens)
            known += sum(t in self.stoi for t in tokens)
        return known / total if total else 0.0

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.itos[2:]), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Vocab:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
