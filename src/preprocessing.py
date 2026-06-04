"""
Text preprocessing utilities for sentiment analysis.

NLTK resources are downloaded automatically at import time.
Every dependency is tested by USAGE (not by path lookup) so the
module works even when NLTK stores data as zip archives.
If a resource cannot be obtained the affected step is skipped
gracefully — the module never raises an ImportError or LookupError.
"""

import re
import string
import nltk

# ── Download all required NLTK resources upfront ─────────────────────────────

_NLTK_RESOURCES = [
    'punkt',
    'punkt_tab',
    'stopwords',
    'wordnet',
    'omw-1.4',
]

for _res in _NLTK_RESOURCES:
    try:
        nltk.download(_res, quiet=True)
    except Exception:
        pass  # network unavailable — fallbacks below handle it


# ── Test each capability by actually using it (not by path lookup) ────────────

def _test_tokenizer():
    try:
        from nltk.tokenize import word_tokenize
        word_tokenize('test sentence')
        return True
    except Exception:
        return False


def _test_stopwords():
    try:
        from nltk.corpus import stopwords
        _ = set(stopwords.words('english'))
        return True
    except Exception:
        return False


def _test_lemmatizer():
    try:
        from nltk.stem import WordNetLemmatizer
        WordNetLemmatizer().lemmatize('running')
        return True
    except Exception:
        return False


_CAN_TOKENIZE  = _test_tokenizer()
_CAN_STOP      = _test_stopwords()
_CAN_LEMMATIZE = _test_lemmatizer()

# Print a single consolidated status line (not per-resource spam)
_status = []
if not _CAN_TOKENIZE:
    _status.append('tokenizer(→whitespace fallback)')
if not _CAN_STOP:
    _status.append('stopwords(→disabled)')
if not _CAN_LEMMATIZE:
    _status.append('lemmatizer(→disabled)')

if _status:
    print(
        f"[preprocessing] NLTK degraded: {', '.join(_status)}. "
        "Run:  python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4"
    )


# ── Build live helpers ────────────────────────────────────────────────────────

if _CAN_STOP:
    from nltk.corpus import stopwords as _sw_corpus
    _STOP_WORDS = set(_sw_corpus.words('english'))
else:
    _STOP_WORDS = set()

if _CAN_LEMMATIZE:
    from nltk.stem import WordNetLemmatizer as _WNL
    _LEMMATIZER = _WNL()
else:
    _LEMMATIZER = None

if _CAN_TOKENIZE:
    from nltk.tokenize import word_tokenize as _word_tokenize
else:
    _word_tokenize = str.split   # whitespace fallback


# ── Preprocessing functions ───────────────────────────────────────────────────

def remove_urls(text: str) -> str:
    return re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)


def remove_html_tags(text: str) -> str:
    return re.sub(r'<.*?>', '', text)


def remove_punctuation(text: str) -> str:
    return text.translate(str.maketrans('', '', string.punctuation))


def remove_numbers(text: str) -> str:
    return re.sub(r'\d+', '', text)


def remove_extra_whitespace(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()


def preprocess_text(text, return_tokens=False):
    """
    Full text-cleaning pipeline:
      lowercase → strip URLs → strip HTML → strip punctuation →
      strip numbers → tokenize → keep alpha tokens →
      remove stopwords → lemmatize

    Each step degrades gracefully when its NLTK resource is missing.

    Args:
        text: Raw string input.
        return_tokens: If True, return list of tokens; else return joined string.
    """
    if not isinstance(text, str) or not text.strip():
        return [] if return_tokens else ''

    text = text.lower()
    text = remove_urls(text)
    text = remove_html_tags(text)
    text = remove_punctuation(text)
    text = remove_numbers(text)
    text = remove_extra_whitespace(text)

    tokens = _word_tokenize(text)
    tokens = [t for t in tokens if isinstance(t, str) and t.isalpha()]

    if _STOP_WORDS:
        tokens = [t for t in tokens if t not in _STOP_WORDS]

    if _LEMMATIZER is not None:
        try:
            tokens = [_LEMMATIZER.lemmatize(t) for t in tokens]
        except Exception:
            pass  # keep un-lemmatized tokens rather than crashing

    return tokens if return_tokens else ' '.join(tokens)


def batch_preprocess(texts, return_tokens=False):
    """Preprocess a list (or Series) of texts. Always returns a plain list."""
    return [preprocess_text(t, return_tokens=return_tokens) for t in texts]
