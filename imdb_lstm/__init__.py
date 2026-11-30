"""LSTM vs BiLSTM vs BiLSTM-Attention sentiment classification on IMDB movie reviews.

The CIE-3 version learned embeddings from scratch on a random split of the Kaggle
CSV and lost to a TF-IDF baseline (89.71% vs 91.37%). This package retrains the same
three architectures on Stanford's original release of the reviews, with pretrained
embeddings, head+tail truncation and a star-rating head, and tests them on reviews
that people rewrote to flip the sentiment.
"""

__version__ = "0.1.0"

ARCHITECTURES = ("lstm", "bilstm", "bilstm_attention")
EMBEDDINGS = ("scratch", "glove", "imdb_w2v")
TRUNCATIONS = ("head", "head_tail")
LABELS = ("negative", "positive")  # index = label value
