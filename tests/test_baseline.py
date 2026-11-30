from imdb_lstm.baseline import fit_baseline

TRAIN = ["a great film", "great acting and a great plot", "loved it", "a wonderful story",
         "an awful film", "awful acting and a dull plot", "hated it", "a boring story"]
LABELS = [1, 1, 1, 1, 0, 0, 0, 0]


def test_baseline_picks_c_on_validation():
    _, best_c, scores = fit_baseline(TRAIN, LABELS, TRAIN, LABELS, c_values=(1, 8))
    assert set(scores) == {1, 8} and best_c in (1, 8)


def test_baseline_learns_the_obvious_words():
    model, _, _ = fit_baseline(TRAIN, LABELS, TRAIN, LABELS, c_values=(8,))
    p_positive = model.predict_proba(["great great film", "awful dull film"])[:, 1]
    assert p_positive[0] > 0.5 > p_positive[1]