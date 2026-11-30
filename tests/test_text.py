import math

from imdb_lstm.text import clean_text, tokenize


def test_clean_text_strips_html_breaks():
    raw = "A wonderful film.<br /><br />The acting was superb."
    assert clean_text(raw) == "A wonderful film. The acting was superb."


def test_clean_text_unescapes_entities_and_collapses_space():
    assert clean_text("Fish &amp; chips\n\n  were   &quot;ok&quot;") == 'Fish & chips were "ok"'


def test_clean_text_handles_missing_values():
    assert clean_text(None) == ""
    assert clean_text(math.nan) == ""


def test_tokenize_splits_contractions_like_glove():
    assert tokenize("I don't like it") == ["i", "do", "n't", "like", "it"]
    assert tokenize("It's great, isn't it?") == ["it", "'s", "great", "is", "n't", "it", "?"]


def test_tokenize_keeps_exclamations_and_numbers():
    assert tokenize("Awful!! 2/10") == ["awful", "!", "!", "2", "10"]


def test_tokenize_normalises_curly_apostrophes_and_html():
    assert tokenize("Didn’t<br />work") == ["did", "n't", "work"]
