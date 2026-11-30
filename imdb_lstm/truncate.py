"""Choose which tokens of a long review the models see."""

def truncate(tokens: list, max_len: int = 400, mode: str = "head_tail") -> list:
    """Shorten a token list to at most max_len tokens.

    mode="head":      keep the first max_len tokens (what CIE-3 did).
    mode="head_tail": keep the first half and the last half and drop the middle,
                      because reviewers state their verdict at the start and the end.
    """
    if len(tokens) <= max_len:
        return list(tokens)
    if mode == "head":
        return list(tokens[:max_len])
    if mode == "head_tail":
        head = max_len // 2
        tail = max_len - head
        return list(tokens[:head]) + list(tokens[-tail:])
    raise ValueError(f"unknown truncation mode: {mode!r}")