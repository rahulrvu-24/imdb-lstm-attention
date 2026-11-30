"""Text cleaning and tokenisation, shared by training, evaluation and the app.

The same functions run on training data and on a review pasted into the app, so
both are cleaned identically.
"""

from __future__ import annotations

import html
import math
import re

_TAG = re.compile(r"<[^>]+>")  # HTML such as <br /><br />, in 58% of IMDB reviews
_SPACE = re.compile(r"\s+")
# Contractions are split the way GloVe's tokenizer split them ("don't" -> "do" + "n't",
# "it's" -> "it" + "'s"), so they are found in the pretrained vocabulary. "!" and "?"
# are kept as tokens because they carry sentiment.
_TOKEN = re.compile(r"[a-z0-9]+(?=n't)|n't|'[a-z]+|[a-z0-9]+|[!?]")


def clean_text(text: object) -> str:
    """Strip HTML tags and entities and collapse whitespace.

    >>> clean_text("A wonderful film.<br /><br />The acting was superb.")
    'A wonderful film. The acting was superb.'
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    text = html.unescape(str(text))
    text = _TAG.sub(" ", text)
    text = text.replace(" ", " ")
    return _SPACE.sub(" ", text).strip()


def tokenize(text: object) -> list[str]:
    """Lower-case word tokens.

    >>> tokenize("I don't like it!! 2/10")
    ['i', 'do', "n't", 'like', 'it', '!', '!', '2', '10']
    """
    text = clean_text(text).lower().replace("’", "'").replace("`", "'")
    return _TOKEN.findall(text)
