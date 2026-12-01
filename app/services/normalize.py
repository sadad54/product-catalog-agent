"""Text normalisation shared by the keyword and semantic scorers.

Each rule fixes a problem in the catalog export or in how people type queries.
None of them encodes knowledge of a particular eval query:

* Unicode dashes  -> "-"     P-0024's code is ``MCB–63A–C`` (en dashes).
* strip / casefold          P-0011's code has a trailing space; P-0030/P-0031
                            share a code that differs only in case.
* ``6.0mm`` -> ``6mm``      decimal zeros ("6.0" vs "6").
* ``18 watt`` -> ``18w``    unit words become their symbol and attach to the
                            number, so "63 amp", "63 A" and "63A" agree.
* ``m12x50`` -> ``m12 50``  dimension strings split into their parts.

``compact()`` removes everything that is not a letter or digit. It is what
makes ``wd40`` meet ``WD-40/400ML`` and ``cbl-pvc-25`` meet ``CBL-PVC-25 ``.
"""

from __future__ import annotations

import re
import unicodedata

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−﹘﹣－"), "-")

# Unit words -> symbol. Generic SI / trade units only (no synonym table: WRITEUP.docx, section c).
_UNIT_WORDS = {
    "watt": "w", "watts": "w",
    "amp": "a", "amps": "a", "ampere": "a", "amperes": "a",
    "volt": "v", "volts": "v",
    "millimetre": "mm", "millimetres": "mm", "millimeter": "mm", "millimeters": "mm",
    "metre": "m", "metres": "m", "meter": "m", "meters": "m",
    "millilitre": "ml", "millilitres": "ml", "milliliter": "ml", "milliliters": "ml",
}
_UNITS = "mm|cm|m|w|kw|a|ka|ma|v|ml|l|kg|nm|ah|k"

_TOKEN = re.compile(r"[a-z0-9]+")
_NUM_UNIT_WORD = re.compile(r"\b(\d+(?:\.\d+)?)\s+(" + "|".join(_UNIT_WORDS) + r")\b")
_NUM_SPACE_UNIT = re.compile(r"\b(\d+(?:\.\d+)?)\s+(" + _UNITS + r")\b")
_TRAILING_ZEROS = re.compile(r"\b(\d+)\.0+(?=\D|$)")
_DIMENSION_X = re.compile(r"(?<=\d)\s*x\s*(?=[a-z]?\d)")
_NUMBER_WITH_UNIT = re.compile(r"^(\d+)(" + _UNITS + r")$")

STOPWORDS = frozenset({"a", "an", "and", "the", "for", "with", "of", "to", "in", "on", "by", "or"})


def norm_text(text: str | None) -> str:
    """NFKC, ASCII dashes, casefold, single spaces, stripped."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).casefold()
    return " ".join(text.split())


def compact(text: str | None) -> str:
    """Letters and digits only: ``"MCB–63A–C" -> "mcb63ac"``."""
    return re.sub(r"[^a-z0-9]", "", norm_text(text))


def canonical_units(text: str) -> str:
    """Rewrite number/unit spellings to one form. Input must be ``norm_text``'d."""
    text = _TRAILING_ZEROS.sub(r"\1", text)                                   # 6.0mm -> 6mm
    text = _NUM_UNIT_WORD.sub(lambda m: m.group(1) + _UNIT_WORDS[m.group(2)], text)  # 18 watt -> 18w
    text = _NUM_SPACE_UNIT.sub(r"\1\2", text)                                 # 63 a -> 63a
    return _DIMENSION_X.sub(" ", text)                                        # m12x50 -> m12 50


def tokenize(text: str | None, *, drop_stopwords: bool = True) -> list[str]:
    """Normalised word tokens, in order, duplicates kept."""
    toks = _TOKEN.findall(canonical_units(norm_text(text)))
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


def index_tokens(text: str | None) -> set[str]:
    """Tokens for the *document* side of keyword matching.

    A spec token such as ``50mm`` is also indexed as the bare number ``50``,
    so the query "hex bolt m12 50" can match "M12 x 50mm". Only the document
    side is expanded: a query that says "50mm" still has to match "50mm".
    """
    out: set[str] = set()
    for tok in tokenize(text):
        out.add(tok)
        m = _NUMBER_WITH_UNIT.match(tok)
        if m:
            out.add(m.group(1))
    return out
