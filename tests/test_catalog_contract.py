"""What CatalogService actually does, as opposed to what its signature says.

Each test asserts the *observed* (defective) behaviour and is named after it,
so this file is the evidence for WRITEUP.docx section b. If the vendor fixes a
defect, its test fails, and we know to revisit the workaround.
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from catalog import CatalogService, ProductNotFound
from eval.run_eval import load_queries, run_baseline


@pytest.fixture
def svc() -> CatalogService:
    return CatalogService()  # fresh per test: some tests mutate it on purpose


# --------------------------------------------------------------------------- S1..S10

def test_S1_category_filter_is_ignored(svc):
    hits = svc.search("cable", category="Plumbing")
    assert hits, "expected cable rows even though they are not Plumbing"
    assert {h["category"] for h in hits} != {"Plumbing"}
    assert any(h["category"] == "Cables & Wiring" for h in hits)


def test_S1_category_filter_with_unknown_category_still_returns_rows(svc):
    assert svc.search("cable", category="No Such Category")


async def test_S2_search_async_blocks_the_event_loop(svc, monkeypatch):
    """A ticker that should tick every 10 ms barely ticks while search_async runs."""
    original = svc._index.lookup

    def slow_lookup(q):
        time.sleep(0.3)  # stands in for a slow backend
        return original(q)

    monkeypatch.setattr(svc._index, "lookup", slow_lookup)
    ticks, done = 0, False

    async def ticker():
        nonlocal ticks
        while not done:
            ticks += 1
            await asyncio.sleep(0.01)

    async def search():
        nonlocal done
        await svc.search_async("cable")
        done = True

    await asyncio.gather(ticker(), search())
    assert ticks <= 3, f"loop ticked {ticks} times in 300 ms: it was not blocked"


def test_S3_legacy_paging_snaps_offset_to_page_start(svc):
    legacy = CatalogService(page_mode="legacy")
    assert legacy.search("cable", limit=5, offset=3) == legacy.search("cable", limit=5, offset=0)
    assert svc.search("cable", limit=5, offset=3) != svc.search("cable", limit=5, offset=0)


def test_S3_legacy_paging_never_runs_out(svc):
    legacy = CatalogService(page_mode="legacy")
    assert legacy.search("cable", limit=5, offset=500), "legacy returns the last page forever"
    assert svc.search("cable", limit=5, offset=500) == []


def test_S4_negative_offset_is_not_validated(svc):
    """rows[offset:offset+limit] with no check. The pre-task notes predicted
    offset=-1 returns the last hit; running it showed otherwise: it returns []
    when offset+limit >= 0, and rows counted from the END when offset+limit < 0."""
    every = svc.search("cable", limit=100)
    assert svc.search("cable", offset=-1) == []
    assert svc.search("cable", offset=-1, limit=1) == []
    assert svc.search("cable", offset=-12, limit=10) == every[-12:-2]


def test_S5_get_product_returns_internal_dict_by_reference(svc):
    svc.get_product("P-0001")["name"] = "CORRUPTED"
    assert svc.get_product("P-0001")["name"] == "CORRUPTED"


def test_S5_search_results_are_internal_dicts(svc):
    svc.search("hex bolt")[0]["price"] = 0
    assert svc.get_product("P-0001")["price"] == 0


def test_S5_all_products_is_only_a_shallow_copy(svc):
    svc.all_products()[0]["quantity"] = 99
    assert svc.get_product(svc.all_products()[0]["id"])["quantity"] == 99


def test_S6_exact_bonus_ignores_en_dash_codes(svc):
    """P-0024's code uses en dashes; typing it with '-' gets no substring bonus."""
    p24 = svc.get_product("P-0024")
    assert "–" in p24["code"]
    assert "mcb-63a-c" not in f'{p24["name"]} {p24["code"]}'.lower()
    assert svc.search("MCB-63A-C")[0]["id"] == "P-0023"


def test_S6_trailing_space_code_matches_only_because_substring(svc):
    assert svc.get_product("P-0011")["code"] == "CBL-PVC-25 "
    assert svc.search("CBL-PVC-25")[0]["id"] == "P-0011"


def test_S7_tokenizer_keeps_dots_so_6mm_differs_from_6_0mm(svc):
    assert svc.search("armoured cable 6mm")[0]["id"] == "P-0013"  # 4.0mm wins over 6.0mm


def test_S8_empty_query_and_zero_limit_return_empty_list(svc):
    assert svc.search("") == []
    assert svc.search("   ") == []
    assert svc.search("cable", limit=0) == []
    assert svc.search("cable", limit=-5) == []


def test_S9_ties_break_on_id_string(svc):
    """Legacy ids '0090012' sort before 'P-...' on equal scores."""
    hits = svc.search("legacy")
    assert [h["id"] for h in hits[:2]] == ["0090012", "0090013"]


def test_S10_no_length_normalisation_long_rows_win_on_common_words(svc):
    """Found during the baseline run: P-0061's 3,600-char description contains
    'can', so it ranks first for 'rust loosener can'."""
    assert svc.search("rust loosener can")[0]["id"] == "P-0061"


def test_get_product_raises_keyerror_subclass_and_does_not_trim(svc):
    with pytest.raises(ProductNotFound):
        svc.get_product(" P-0001")
    assert issubclass(ProductNotFound, KeyError)


# --------------------------------------------------------------------------- data anomalies

@pytest.fixture(scope="module")
def rows():
    return {r["id"]: r for r in CatalogService().all_products()}


def test_data_shape(rows):
    assert len(rows) == 63
    assert len({frozenset(r) for r in rows.values()}) == 1, "every row has the same keys"
    assert {r["currency"] for r in rows.values()} == {"MYR"}
    assert {r["uom"] for r in rows.values()} == {"PCS", "MTR", "BOX", "SET", "ROL", "PRS"}


def test_data_en_dash_code(rows):
    assert rows["P-0024"]["code"] == "MCB–63A–C"
    assert rows["P-0023"]["code"] == "MCB-63A-C"


def test_data_trailing_space_code(rows):
    assert rows["P-0011"]["code"].endswith(" ")


def test_data_codes_differ_only_by_case(rows):
    assert rows["P-0030"]["code"].casefold() == rows["P-0031"]["code"].casefold()
    assert rows["P-0030"]["code"] != rows["P-0031"]["code"]


def test_data_brand_name_row_and_brand_code_row(rows):
    assert rows["P-0042"]["name"] == "TORQMAX" and rows["P-0043"]["code"] == "TORQMAX"


def test_data_code_and_name_swapped(rows):
    assert rows["P-0055"]["code"] == "Multi Purpose Lubricant Spray"
    assert rows["P-0055"]["name"] == "WD-40/400ML"


def test_data_twins_differ_only_in_description(rows):
    assert rows["P-0017"]["name"] == rows["P-0018"]["name"] == "Cable Gland PG16"
    assert "Brass" in rows["P-0018"]["description"] and "Nylon" in rows["P-0017"]["description"]


def test_data_null_prices_and_stock(rows):
    assert {i for i, r in rows.items() if r["price"] is None} == {"P-0053", "0090012"}
    assert {i for i, r in rows.items() if r["stock"] is None} == {"P-0008"}


def test_data_legacy_id_format(rows):
    assert {i for i in rows if not i.startswith("P-")} == {"0090012", "0090013"}


def test_data_two_spellings_of_electrical():
    cats = CatalogService().list_categories()
    assert len(cats) == 10 and {"Electrical", "Electricals"} <= set(cats)


def test_data_one_row_exceeds_tool_limit_alone(rows):
    long_rows = {i for i, r in rows.items() if len(json.dumps(r, ensure_ascii=False)) > 2000}
    assert long_rows == {"P-0061"}


# --------------------------------------------------------------------------- baseline

def test_baseline_is_10_of_20_and_these_fail():
    rows = run_baseline(load_queries())
    assert sum(r["pass"] for r in rows) == 10
    assert [r["query"] for r in rows if not r["pass"]] == [
        "armoured cable 6mm", "TORQMAX", "wd40", "elcb", "hard hat with vents",
        "rust loosener can", "disposable hand protection", "fluorescent worker jacket",
        "spike arrestor for switchboard", "dynabolt",
    ]
