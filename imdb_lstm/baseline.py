"""TF-IDF bigrams + logistic regression: the CIE-3 reference baseline (91.37%)."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

C_VALUES = (0.5, 1, 2, 4, 8)


def make_baseline(c: float = 1.0):
    """Unigrams and bigrams seen in at least 2 reviews, then logistic regression."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000,
                        sublinear_tf=True, token_pattern=r"\S+"),
        LogisticRegression(C=c, solver="liblinear"),
    )


def fit_baseline(train_texts, train_labels, val_texts, val_labels, c_values=C_VALUES):
    """Try each C, keep the one with the best validation accuracy (as in CIE-3).

    Returns (fitted model, best C, {C: validation accuracy}).
    """
    scores, best_c, best_model = {}, None, None
    for c in c_values:
        model = make_baseline(c).fit(train_texts, train_labels)
        scores[c] = model.score(val_texts, val_labels)
        if best_c is None or scores[c] > scores[best_c]:
            best_c, best_model = c, model
    return best_model, best_c, scores