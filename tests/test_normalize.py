import pytest

from app.services.normalize import compact, index_tokens, norm_text, tokenize


@pytest.mark.parametrize("raw, expected", [
    ("MCB–63A–C", "mcb-63a-c"),   # en dashes (P-0024)
    ("CBL-PVC-25 ", "cbl-pvc-25"),          # trailing space (P-0011)
    ("  SW-2G-13A  ", "sw-2g-13a"),         # case
    ("Ａｂｃ", "abc"),                        # full-width, via NFKC
    (None, ""),
])
def test_norm_text(raw, expected):
    assert norm_text(raw) == expected


@pytest.mark.parametrize("a, b", [
    ("MCB–63A–C", "mcb-63a-c"),
    ("CBL-PVC-25 ", "cbl pvc 25"),
    ("SW-2G-13A", "sw-2g-13a"),
])
def test_compact_makes_variants_equal(a, b):
    assert compact(a) == compact(b)


def test_compact_lets_wd40_meet_its_code():
    assert compact("WD-40/400ML").startswith(compact("wd40"))


@pytest.mark.parametrize("query, expected", [
    ("18 watt led panel", ["18w", "led", "panel"]),
    ("mcb 63 amp c curve", ["mcb", "63a", "c", "curve"]),
    ("Armoured Cable 6.0mm", ["armoured", "cable", "6mm"]),
    ("63 A breaker", ["63a", "breaker"]),
    ("FST-HB-M12X50", ["fst", "hb", "m12", "50"]),
    ("Hex Bolt M12 x 50mm", ["hex", "bolt", "m12", "50mm"]),
    ("hard hat with vents", ["hard", "hat", "vents"]),
])
def test_tokenize_canonicalises_units(query, expected):
    assert tokenize(query) == expected


def test_index_tokens_also_index_the_bare_number():
    assert {"50mm", "50", "m12"} <= index_tokens("Hex Bolt M12 x 50mm")
    assert "50" not in set(tokenize("50mm")), "only the document side is expanded"
