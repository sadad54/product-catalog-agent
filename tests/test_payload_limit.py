"""Every tool result fits in 2,000 characters, measured on the string the
model actually receives."""

from __future__ import annotations

import pytest

from app.services.formatting import MAX_TOOL_CHARS, PayloadTooLarge, fit_payload, size, truncate_at_sentence
from tests.fakes import run_tool


async def test_details_for_every_product_fit(catalog, tools):
    for row in catalog.all():
        payload, _ = await run_tool(tools["get_product_details"], product_id=row["id"])
        assert size(payload) <= MAX_TOOL_CHARS, row["id"]


async def test_search_on_every_name_code_and_description_fits(catalog, tools):
    for row in catalog.all():
        for q in (row["name"], row["code"], row["description"][:200]):
            payload, _ = await run_tool(tools["search_products"], query=q)
            assert size(payload) <= MAX_TOOL_CHARS, q


async def test_auto_selected_long_row_is_truncated_inside_product(tools):
    payload, _ = await run_tool(tools["search_products"], query="Gate Valve 50mm")
    assert payload["status"] == "auto_selected" and payload["product"]["id"] == "P-0061"
    assert payload["product"]["description_truncated"] and size(payload) <= MAX_TOOL_CHARS


async def test_full_catalog_shortlist_fits_and_keeps_the_true_total(catalog, tools):
    lines = [{"id": r["id"], "code": r["code"], "name": r["name"], "unit_price": r["price"],
              "currency": r["currency"], "uom": r["uom"], "quantity": 1} for r in catalog.all()]
    payload, _ = await run_tool(tools["get_shortlist"], {"shortlist": lines})
    assert size(payload) <= MAX_TOOL_CHARS
    assert payload["more_items"] > 0 and payload["line_count"] == 63
    expected = round(sum(r["price"] for r in catalog.all() if r["price"] is not None), 2)
    assert payload["total"] == expected, "total covers every line, not just the ones shown"


def test_decision_fields_are_never_dropped():
    out = fit_payload({"id": "X", "price": 1.0, "stock": 3, "uom": "PCS", "description": "Long. " * 1000})
    assert {"id", "price", "stock", "uom"} <= out.keys() and out["description_truncated"]


def test_truncation_prefers_a_sentence_end():
    text = "First sentence here. Second sentence that is quite a lot longer than the first."
    assert truncate_at_sentence(text, 30) == "First sentence here.…"
    # a sentence end in the first half is not worth losing that much text for
    assert truncate_at_sentence(text, 60).startswith("First sentence here. Second")


def test_unfittable_payload_raises_instead_of_sending():
    with pytest.raises(PayloadTooLarge):
        fit_payload({"id": "x" * 3000})
