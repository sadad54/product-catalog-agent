import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.middleware import context_block, latest_tool_results, open_clarification, render_clarification

CLARIFY = {
    "status": "needs_clarification",
    "question": "I found several close matches for 'cable gland pg16'. Which one do you mean?",
    "options": [
        {"n": 1, "id": "P-0018", "code": "CBL-GLD-PG16-BR", "name": "Cable Gland PG16", "price": 1.55,
         "currency": "MYR", "uom": "PCS", "description": "Brass cable gland."},
        {"n": 2, "id": "P-0053", "code": "SFT-BOT-S7", "name": "Safety Boots Size 7", "price": None,
         "currency": "MYR", "uom": "PRS"},
    ],
}


def tool_msg(name, payload, i="1"):
    return ToolMessage(content=json.dumps(payload), tool_call_id=i, name=name)


def test_render_uses_the_tools_question_verbatim_and_every_option():
    text = render_clarification(CLARIFY)
    assert text.startswith(CLARIFY["question"])
    assert "1. Cable Gland PG16 (CBL-GLD-PG16-BR), MYR 1.55/PCS - Brass cable gland." in text
    assert "2. Safety Boots Size 7 (SFT-BOT-S7), price on request" in text
    assert text.count("?") == 1, "no questions beyond the tool's own"


def test_open_clarification_until_a_later_tool_runs():
    msgs = [HumanMessage("x"), AIMessage(""), tool_msg("search_products", CLARIFY), AIMessage("rendered"),
            HumanMessage("the brass one")]
    assert open_clarification(msgs) == CLARIFY
    msgs += [AIMessage(""), tool_msg("get_product_details", {"status": "ok"}, "2")]
    assert open_clarification(msgs) is None


def test_latest_tool_results_only_the_trailing_block():
    msgs = [tool_msg("a", {}, "1"), AIMessage(""), tool_msg("b", {}, "2"), tool_msg("c", {}, "3")]
    assert [m.name for m in latest_tool_results(msgs)] == ["b", "c"]
    assert latest_tool_results(msgs + [AIMessage("done")]) == []


def test_context_block_reports_state_and_option_map():
    state = {"selected_product": {"id": "P-0001", "name": "Hex Bolt", "code": "FST"},
             "shortlist": [{"id": "A", "quantity": 3}, {"id": "B", "quantity": 2}],
             "messages": [tool_msg("search_products", CLARIFY)]}
    block = context_block(state)
    assert "Selected product: P-0001" in block and "2 line(s), 5 unit(s)" in block
    assert "1=P-0018" in block and "Do not ask any other question" in block


def test_context_block_on_empty_state():
    assert "Selected product: none" in context_block({"messages": []})
