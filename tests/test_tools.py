"""Tools called directly, the way ToolNode calls them, with fake state."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.services.catalog_client import CatalogClient
from app.state import add_shortlist_items
from app.tools import build_tools, parse_quantity, InvalidQuantity
from tests.fakes import run_tool

SEEN = {"seen_product_ids": ["P-0001", "P-0053", "P-0018", "0090012", "P-0011"]}


def said(text: str) -> dict:
    """State in which the user typed ``text``."""
    return {"messages": [HumanMessage(text)]}


# --------------------------------------------------------------------------- search_products

async def test_search_auto_selects_and_updates_state(tools):
    payload, update = await run_tool(tools["search_products"], query="CBL-PVC-25")
    assert payload["status"] == "auto_selected" and payload["product"]["id"] == "P-0011"
    assert payload["product"]["code"] == "CBL-PVC-25"          # trailing space stripped for display
    assert update["selected_product"]["id"] == "P-0011"
    assert update["seen_product_ids"] == ["P-0011"]


async def test_auto_select_marks_only_the_shown_product_as_seen(tools):
    """Regression: all five candidates used to be recorded as seen, though the
    payload shows only one, which let the add guard accept ids nobody saw."""
    _, update = await run_tool(tools["search_products"], query="18 watt led panel")
    assert update["seen_product_ids"] == ["P-0032"]


async def test_search_clarification_owns_the_question(tools):
    payload, update = await run_tool(tools["search_products"], query="hex bolt m12 50")
    assert payload["status"] == "needs_clarification"
    assert payload["question"].endswith("?")
    assert [o["n"] for o in payload["options"]] == list(range(1, len(payload["options"]) + 1))
    assert [o["id"] for o in payload["options"]][:2] == ["P-0001", "P-0002"]
    assert update["selected_product"] is None
    assert update["seen_product_ids"] == [o["id"] for o in payload["options"]]


@pytest.mark.parametrize("query, expected", [("P-0046", "P-0046"), (" p-0046 ", "P-0046"),
                                             ("0090012", "0090012")])
async def test_search_by_product_id_is_an_exact_lookup(tools, query, expected):
    """Regression: scorers only see names and codes, so "P-0046" used to
    return five unrelated products (seen in a live demo run)."""
    payload, update = await run_tool(tools["search_products"], said(f"details for {query}"), query=query)
    assert payload["status"] == "auto_selected" and payload["matched_by"] == "product_id"
    assert payload["product"]["id"] == expected
    assert update["seen_product_ids"] == [expected]


async def test_search_for_an_unknown_product_id_is_not_found(tools):
    payload, update = await run_tool(tools["search_products"], query="P-9999")
    assert payload["status"] == "error" and payload["error_type"] == "product_not_found"
    assert update == {}


async def test_search_no_results_is_friendly_and_changes_no_state(tools):
    payload, update = await run_tool(tools["search_products"], query="xylophone")
    assert payload["status"] == "no_results" and payload["suggestions"] and payload["categories"]
    assert update == {}


async def test_search_empty_query_is_an_error_result(tools):
    payload, _ = await run_tool(tools["search_products"], query="   ")
    assert payload["error_type"] == "empty_query"


async def test_search_category_filter_works_unlike_the_kit(tools):
    payload, _ = await run_tool(tools["search_products"], query="cable", category="Plumbing")
    ids = [o["id"] for o in payload.get("options", [])] or [payload.get("product", {}).get("id")]
    assert all(i.startswith("P-005") or i.startswith("P-006") for i in ids if i)


async def test_search_category_spelling_variants_merge(tools):
    payload, _ = await run_tool(tools["search_products"], query="ceiling fan", category="electrical")
    found = payload.get("product") or payload["options"][0]
    assert found["id"] == "P-0034" and found["category"] == "Electrical"  # raw row says "Electricals"


async def test_search_unknown_category(tools):
    payload, _ = await run_tool(tools["search_products"], query="cable", category="Garden")
    assert payload["error_type"] == "unknown_category" and "Plumbing" in payload["categories"]


# --------------------------------------------------------------------------- get_product_details

async def test_details_include_price_stock_description_and_select(tools):
    payload, update = await run_tool(tools["get_product_details"], said("tell me about P-0018"), product_id="P-0018")
    assert payload["price"] == 1.55 and payload["stock"] == 350 and "Brass" in payload["description"]
    assert update["selected_product"]["id"] == "P-0018" and update["seen_product_ids"] == ["P-0018"]


async def test_details_null_stock_and_null_price_are_explained(tools):
    p8, _ = await run_tool(tools["get_product_details"], SEEN | {"seen_product_ids": ["P-0008"]}, product_id="P-0008")
    assert p8["stock"] is None and p8["stock_note"] == "Stock level unknown"
    p53, _ = await run_tool(tools["get_product_details"], SEEN, product_id="P-0053")
    assert p53["price"] is None and "on request" in p53["price_note"]


async def test_details_tolerate_whitespace_and_case_and_legacy_ids(tools):
    for pid in ["  p-0001 ", "0090012"]:
        payload, _ = await run_tool(tools["get_product_details"], said(f"what is {pid.strip()}?"), product_id=pid)
        assert payload["status"] == "ok"


async def test_details_product_not_found(tools):
    payload, update = await run_tool(tools["get_product_details"], product_id="P-9999")
    assert payload["error_type"] == "product_not_found" and payload["suggestion"]
    assert update == {}


async def test_details_truncate_the_long_row(tools):
    payload, _ = await run_tool(tools["get_product_details"], said("P-0061 please"), product_id="P-0061")
    assert payload["description_truncated"] is True and payload["description_full_length"] == 3635
    assert payload["price"] == 88.0 and payload["stock"] == 95  # decision fields survive


# --------------------------------------------------------------------------- id provenance
# A direct id lookup accepts an id only if a tool showed it or the user typed it.
# Otherwise the model could launder an invented id: look it up, get it marked
# as seen, then add it.

@pytest.mark.parametrize("tool_name, arg", [("get_product_details", "product_id"), ("search_products", "query")])
async def test_direct_lookup_refuses_an_id_nobody_showed_or_typed(tools, tool_name, arg):
    state = {"messages": [HumanMessage("I need a heavy duty bolt"),
                          AIMessage("P-0002 might be it")]}           # the model's words do not count
    payload, update = await run_tool(tools[tool_name], state, **{arg: "P-0002"})
    assert payload["error_type"] == "unverified_product_id" and update == {}


async def test_details_accept_an_id_a_search_showed(tools):
    payload, update = await run_tool(tools["get_product_details"], SEEN, product_id="P-0018")
    assert payload["status"] == "ok" and update["seen_product_ids"] == ["P-0018"]


async def test_typed_id_must_match_as_a_whole_token(tools):
    payload, _ = await run_tool(tools["get_product_details"], said("order ref XP-00460"), product_id="P-0046")
    assert payload["error_type"] == "unverified_product_id"


async def test_laundering_an_invented_id_fails_end_to_end(tools):
    """The gap the write-up used to list: details lookup, then add."""
    state = said("add a heavy duty bolt")
    details, update = await run_tool(tools["get_product_details"], state, product_id="P-0002")
    assert details["error_type"] == "unverified_product_id"
    added, _ = await run_tool(tools["add_to_shortlist"], state | update, product_id="P-0002", quantity=1)
    assert added["error_type"] == "unverified_product_id"


# --------------------------------------------------------------------------- add_to_shortlist

async def test_add_returns_command_with_catalog_facts(tools):
    payload, update = await run_tool(tools["add_to_shortlist"], SEEN, product_id="P-0001", quantity=3)
    assert payload["status"] == "added"
    assert update["shortlist"] == [{"id": "P-0001", "code": "FST-HB-M12X50", "name": "Hex Bolt M12 x 50mm",
                                    "unit_price": 1.85, "currency": "MYR", "uom": "PCS", "quantity": 3}]


# True/False matter because pydantic would coerce JSON true to 1; QuantityArg
# lets bools through uncoerced so parse_quantity can reject them.
@pytest.mark.parametrize("qty", [0, -3, 2.5, "abc", "", 10_001, True, False])
async def test_add_invalid_quantity(tools, qty):
    payload, update = await run_tool(tools["add_to_shortlist"], SEEN, product_id="P-0001", quantity=qty)
    assert payload["error_type"] == "invalid_quantity" and update == {}


async def test_add_product_not_found(tools):
    payload, _ = await run_tool(tools["add_to_shortlist"], SEEN, product_id="P-9999", quantity=1)
    assert payload["error_type"] == "product_not_found"


async def test_add_rejects_a_real_id_no_tool_has_shown(tools):
    """The invented-id guard: P-0002 exists, but nothing in this conversation showed it."""
    payload, update = await run_tool(tools["add_to_shortlist"], SEEN, product_id="P-0002", quantity=1)
    assert payload["error_type"] == "unverified_product_id" and update == {}


async def test_add_null_price_item_is_allowed_and_flagged(tools):
    payload, update = await run_tool(tools["add_to_shortlist"], SEEN, product_id="P-0053", quantity=2)
    assert "excluded" in payload["added"]["price_note"] and update["shortlist"][0]["unit_price"] is None


async def test_add_does_not_mutate_the_catalog(catalog, tools):
    await run_tool(tools["add_to_shortlist"], SEEN, product_id="P-0001", quantity=3)
    assert "quantity" not in catalog.get("P-0001")


# --------------------------------------------------------------------------- batch

async def test_batch_adds_all_and_reducer_merges_duplicates(tools):
    items = [{"product_id": "P-0001", "quantity": 5}, {"product_id": "P-0018", "quantity": 3},
             {"product_id": "P-0001", "quantity": 2}]
    payload, update = await run_tool(tools["add_items_to_shortlist"], SEEN, items=items)
    assert payload["status"] == "added" and len(payload["added"]) == 3
    merged = add_shortlist_items(None, update["shortlist"])
    assert {x["id"]: x["quantity"] for x in merged} == {"P-0001": 7, "P-0018": 3}


async def test_batch_rejects_a_boolean_quantity(tools):
    payload, update = await run_tool(tools["add_items_to_shortlist"], SEEN,
                                     items=[{"product_id": "P-0001", "quantity": True}])
    assert payload["error_type"] == "batch_rejected" and update == {}
    assert payload["problems"][0]["error_type"] == "invalid_quantity"


async def test_batch_is_all_or_nothing(tools):
    items = [{"product_id": "P-0001", "quantity": 5}, {"product_id": "P-9999", "quantity": 1},
             {"product_id": "P-0018", "quantity": 0}]
    payload, update = await run_tool(tools["add_items_to_shortlist"], SEEN, items=items)
    assert payload["error_type"] == "batch_rejected" and update == {}
    assert {p["error_type"] for p in payload["problems"]} == {"product_not_found", "invalid_quantity"}


# --------------------------------------------------------------------------- get_shortlist / clear

class ExplodingCatalog(CatalogClient):
    """Fails on any read after construction: proves get_shortlist never touches it."""

    armed = False

    def __getattribute__(self, name):
        if object.__getattribute__(self, "armed") and not name.startswith("__"):
            raise AssertionError(f"get_shortlist touched the catalog ({name})")
        return object.__getattribute__(self, name)


async def test_get_shortlist_reads_state_not_catalog(engine):
    cat = ExplodingCatalog()
    tools = {t.name: t for t in build_tools(cat, engine)}
    cat.armed = True
    state = {"shortlist": [
        {"id": "P-0001", "code": "C1", "name": "Bolt", "unit_price": 1.85, "currency": "MYR", "uom": "PCS", "quantity": 3},
        {"id": "P-0053", "code": "C2", "name": "Boots", "unit_price": None, "currency": "MYR", "uom": "PRS", "quantity": 1},
        {"id": "X-1", "code": "C3", "name": "Not in catalog", "unit_price": 0.1, "currency": "MYR", "uom": "PCS", "quantity": 3},
    ]}
    payload, _ = await run_tool(tools["get_shortlist"], state)
    assert payload["total"] == 5.85                     # 1.85*3 + 0.10*3, exact (Decimal)
    assert payload["excluded_from_total"] == ["P-0053"] and payload["total_note"]
    assert [i["line_total"] for i in payload["items"]] == [5.55, None, 0.3]


async def test_get_shortlist_empty(tools):
    payload, _ = await run_tool(tools["get_shortlist"], {})
    assert payload["status"] == "empty"


async def test_clear_shortlist_sends_the_replace_signal(tools):
    _, update = await run_tool(tools["clear_shortlist"])
    assert add_shortlist_items([{"id": "A", "quantity": 1}], update["shortlist"]) == []


# --------------------------------------------------------------------------- parse_quantity

@pytest.mark.parametrize("raw, expected", [(1, 1), (2.0, 2), (" 3 ", 3), ("10000", 10_000)])
def test_parse_quantity_accepts(raw, expected):
    assert parse_quantity(raw) == expected


@pytest.mark.parametrize("raw", [0, -1, 1.5, "1.5", "five", None, [], True, False, 10_001])
def test_parse_quantity_rejects(raw):
    with pytest.raises(InvalidQuantity):
        parse_quantity(raw)
