"""The real create_agent graph (tools, reducers, middleware, checkpointer)
driven by a scripted model, across several turns of one thread."""

from __future__ import annotations

import json

import pytest

from app.agent import build_agent
from tests.fakes import ScriptedChatModel, ai_text, ai_tools, call


async def say(agent, text: str, thread: str = "t1") -> dict:
    return await agent.ainvoke({"messages": [{"role": "user", "content": text}]},
                               {"configurable": {"thread_id": thread}})


def tool_payloads(result: dict, name: str) -> list[dict]:
    return [json.loads(m.content) for m in result["messages"] if getattr(m, "name", None) == name]


@pytest.fixture
def make_agent(catalog, engine):
    def _make(script):
        model = ScriptedChatModel(script)
        return build_agent(model, catalog=catalog, engine=engine), model
    return _make


async def test_ambiguous_search_clarify_then_select(make_agent):
    agent, model = make_agent([
        ai_tools(call("search_products", "1", query="cable gland pg16")),
        # no scripted reply here: the middleware renders the clarification
        ai_tools(call("get_product_details", "2", product_id="P-0018")),
        ai_text("Cable Gland PG16 (brass), MYR 1.55 per PCS, 350 in stock."),
    ])
    r1 = await say(agent, "I need a cable gland pg16")
    assert len(model.calls) == 1, "clarification turn must not call the model a second time"
    assert r1["messages"][-1].content.startswith("I found several close matches")

    r2 = await say(agent, "the brass one")
    assert r2["selected_product"]["id"] == "P-0018"
    assert "1=P-0018" in model.calls[1]["messages"][0].content, "option map reached the model"
    assert model.remaining == 0


async def test_state_across_turns_merges_quantities(make_agent):
    agent, _ = make_agent([
        ai_tools(call("search_products", "1", query="CBL-PVC-25")),
        ai_tools(call("add_to_shortlist", "2", product_id="P-0011", quantity=10)),
        ai_text("Added 10 m."),
        ai_tools(call("add_to_shortlist", "3", product_id="P-0011", quantity=5)),
        ai_text("Added 5 more."),
        ai_tools(call("get_shortlist", "4")),
        ai_text("15 m of PVC Cable 2.5mm, MYR 26.25."),
    ])
    await say(agent, "add 10 metres of CBL-PVC-25")
    await say(agent, "5 more of that cable")
    r = await say(agent, "show my shortlist")
    assert r["shortlist"][0]["quantity"] == 15
    assert tool_payloads(r, "get_shortlist")[-1]["total"] == 26.25


async def test_parallel_adds_of_the_same_id_merge(make_agent):
    agent, _ = make_agent([
        ai_tools(call("search_products", "1", query="FST-HB-M12X50")),
        ai_tools(call("add_to_shortlist", "2", product_id="P-0001", quantity=5),
                 call("add_to_shortlist", "3", product_id="P-0001", quantity=3)),
        ai_text("Done."),
    ])
    r = await say(agent, "add 5 and then 3 more FST-HB-M12X50")
    assert [(x["id"], x["quantity"]) for x in r["shortlist"]] == [("P-0001", 8)]


async def test_error_cases_are_returned_to_the_model_not_raised(make_agent):
    agent, _ = make_agent([
        ai_tools(call("get_product_details", "1", product_id="P-9999")),
        ai_text("I couldn't find P-9999."),
        ai_tools(call("search_products", "2", query="FST-HB-M12X50")),
        ai_tools(call("add_to_shortlist", "3", product_id="P-0001", quantity=-3)),
        ai_text("Quantity must be at least 1."),
    ])
    r1 = await say(agent, "details for P-9999")
    assert tool_payloads(r1, "get_product_details")[-1]["error_type"] == "product_not_found"
    r2 = await say(agent, "add -3 of FST-HB-M12X50")
    assert tool_payloads(r2, "add_to_shortlist")[-1]["error_type"] == "invalid_quantity"
    assert not r2.get("shortlist")


async def test_invented_id_is_rejected(make_agent):
    agent, _ = make_agent([
        ai_tools(call("add_to_shortlist", "1", product_id="P-0002", quantity=1)),
        ai_text("Let me search first."),
    ])
    r = await say(agent, "add a heavy duty bolt")
    assert tool_payloads(r, "add_to_shortlist")[-1]["error_type"] == "unverified_product_id"
    assert not r.get("shortlist")


async def test_invented_id_cannot_be_laundered_through_a_details_lookup(make_agent):
    agent, _ = make_agent([
        ai_tools(call("get_product_details", "1", product_id="P-0002")),
        ai_tools(call("add_to_shortlist", "2", product_id="P-0002", quantity=1)),
        ai_text("Let me search first."),
    ])
    r = await say(agent, "add a heavy duty bolt")
    assert tool_payloads(r, "get_product_details")[-1]["error_type"] == "unverified_product_id"
    assert tool_payloads(r, "add_to_shortlist")[-1]["error_type"] == "unverified_product_id"
    assert "P-0002" not in (r.get("seen_product_ids") or []) and not r.get("shortlist")


async def test_an_id_the_user_typed_can_be_added(make_agent):
    agent, _ = make_agent([
        ai_tools(call("get_product_details", "1", product_id="P-0002")),
        ai_tools(call("add_to_shortlist", "2", product_id="P-0002", quantity=2)),
        ai_text("Added."),
    ])
    r = await say(agent, "add 2 of P-0002")
    assert tool_payloads(r, "add_to_shortlist")[-1]["status"] == "added"
    assert r["shortlist"][0]["id"] == "P-0002"


async def test_threads_are_isolated(make_agent):
    agent, _ = make_agent([
        ai_tools(call("search_products", "1", query="CBL-PVC-25")),
        ai_tools(call("add_to_shortlist", "2", product_id="P-0011", quantity=1)),
        ai_text("Added."),
        ai_tools(call("get_shortlist", "3")),
        ai_text("Empty."),
    ])
    await say(agent, "add CBL-PVC-25", thread="a")
    r = await say(agent, "show shortlist", thread="b")
    assert tool_payloads(r, "get_shortlist")[-1]["status"] == "empty"


async def test_transcript_rendering_marks_middleware_replies(make_agent):
    from app.transcript import render_turn

    agent, _ = make_agent([ai_tools(call("search_products", "1", query="cable gland pg16"))])
    r = await say(agent, "I need a cable gland pg16")
    md = render_turn(r["messages"])
    assert "**User:** I need a cable gland pg16" in md
    assert 'tool call: `search_products(query="cable gland pg16")`' in md
    assert "result: needs_clarification (1=P-0018, 2=P-0017" in md
    assert "rendered by middleware" in md
