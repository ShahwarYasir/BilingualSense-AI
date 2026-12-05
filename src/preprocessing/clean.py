"""Conservative text normalisation shared by every model (baseline, ANN, BiLSTM, app).

Rules: keep negation words, punctuation like ! ? and emojis. We only remove noise
that cannot carry sentiment (URLs, mentions, repeated-letter stretching, spacing).
"""
import hashlib
import re
import unicodedata

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_REPEAT = re.compile(r"(.)\1{2,}")   # "sahiiiii" -> "sahii"
_SPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = _URL.sub(" <url> ", text)
    text = _MENTION.sub(" <user> ", text)
    text = _REPEAT.sub(r"\1\1", text)
    return _SPACE.sub(" ", text).strip()


def row_id(normalized: str) -> str:
    """Stable ID derived from the normalised text, so splits survive re-ordering."""
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]
