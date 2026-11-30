"""Initial embedding matrices for the three settings compared.

- ``scratch``:  no matrix; Keras starts from random values (what CIE-3 did).
- ``glove``:    GloVe 6B 300d (Wikipedia + Gigaword, 400k words; Pennington et al., 2014).
- ``imdb_w2v``: word2vec trained here on the training reviews plus the 50,000
                unlabelled IMDB reviews, so the vectors know film-review language.

Words without a pretrained vector get small random values; the embedding stays
trainable in every setting.
"""

from __future__ import annotations

import glob
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from imdb_lstm.vocab import PAD, Vocab

GLOVE_FILE = "glove.6B.300d.txt"
GLOVE_GENSIM_NAME = "glove-wiki-gigaword-300"  # the same vectors via gensim's downloader


def find_glove(path: str | None = None) -> str | None:
    """The GloVe text file: the given path, or the first match under /kaggle/input."""
    if path:
        if not Path(path).exists():
            raise FileNotFoundError(f"GloVe file not found: {path}")
        return path
    hits = sorted(glob.glob(f"/kaggle/input/**/{GLOVE_FILE}", recursive=True))
    return hits[0] if hits else None


def read_glove(path: str | Path, wanted: set[str]) -> dict[str, np.ndarray]:
    """Vectors for the words in ``wanted`` from a GloVe .txt file (one word per line)."""
    vectors = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            word, _, rest = line.partition(" ")
            if word in wanted:
                vectors[word] = np.asarray(rest.split(), dtype=np.float32)
    return vectors


def load_glove_vectors(vocab: Vocab, path: str | None = None) -> dict[str, np.ndarray]:
    """GloVe vectors for the vocabulary, from a local file or gensim's downloader."""
    wanted = set(vocab.itos[2:])
    found = find_glove(path)
    if found:
        return read_glove(found, wanted)
    import gensim.downloader  # downloads ~376 MB once, then caches it

    kv = gensim.downloader.load(GLOVE_GENSIM_NAME)
    return {w: kv[w] for w in wanted if w in kv.key_to_index}


def train_word2vec(token_lists: Iterable[Sequence[str]], vocab: Vocab, dim: int = 300,
                   epochs: int = 5, min_count: int = 3, seed: int = 42,
                   workers: int = 4) -> dict[str, np.ndarray]:
    """Skip-gram word2vec on IMDB reviews; vectors for the vocabulary's words."""
    from gensim.models import Word2Vec

    sentences = [list(t) for t in token_lists]
    model = Word2Vec(sentences, vector_size=dim, window=5, min_count=min_count, sg=1,
                     negative=5, epochs=epochs, seed=seed, workers=workers)
    kv = model.wv
    return {w: kv[w] for w in vocab.itos[2:] if w in kv.key_to_index}


def build_matrix(vocab: Vocab, vectors: Mapping[str, np.ndarray], dim: int,
                 seed: int = 0) -> tuple[np.ndarray, float]:
    """(len(vocab), dim) matrix and the share of vocabulary words that had a vector.

    Missing words get N(0, sigma) noise, with sigma matched to the pretrained vectors
    so known and unknown rows start on the same scale. Row 0 (padding) is zero.
    """
    rng = np.random.default_rng(seed)
    known = [np.asarray(v, dtype=np.float32) for v in vectors.values()]
    sigma = float(np.std(np.stack(known))) if known else 0.1
    matrix = rng.normal(0.0, sigma, size=(len(vocab), dim)).astype(np.float32)
    hits = 0
    for i, word in enumerate(vocab.itos[2:], start=2):
        vec = vectors.get(word)
        if vec is None:
            continue
        if len(vec) != dim:
            raise ValueError(f"vector for {word!r} has {len(vec)} values, expected {dim}")
        matrix[i] = vec
        hits += 1
    matrix[PAD] = 0.0
    return matrix, hits / max(len(vocab) - 2, 1)
