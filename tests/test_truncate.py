import pytest

from imdb_lstm.truncate import truncate

TOKENS = list(range(10))

def test_short_reviews_are_unchanged():
    assert truncate([1, 2, 3], max_len=5) == [1, 2, 3]

def test_head_keeps_the_start():
    assert truncate(TOKENS, max_len=4, mode="head") == [0, 1, 2, 3]

def test_head_tail_keeps_both_ends():
    assert truncate(TOKENS, max_len=4, mode="head_tail") == [0, 1, 8, 9]

def test_odd_length_gives_the_extra_token_to_the_tail():
    assert truncate(TOKENS, max_len=5, mode="head_tail") == [0, 1, 7, 8, 9]

def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        truncate(TOKENS, max_len=4, mode="middle")