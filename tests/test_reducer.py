"""The shortlist reducer contract (brief section 4) and its edge cases."""

from __future__ import annotations

import copy
import operator
from functools import reduce
from typing import Annotated, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.state import REPLACE, add_seen_ids, add_shortlist_items, replace_shortlist


def item(pid: str, qty: int, price: float | None = 1.0, name: str | None = None) -> dict:
    return {"id": pid, "code": pid, "name": name or pid, "unit_price": price,
            "currency": "MYR", "uom": "PCS", "quantity": qty}


def qtys(lines):
    return {x["id"]: x["quantity"] for x in lines}


def test_appends_new_ids_in_first_seen_order():
    out = add_shortlist_items([item("A", 1)], [item("B", 2), item("C", 3)])
    assert [x["id"] for x in out] == ["A", "B", "C"]


def test_sums_quantities_for_existing_id():
    out = add_shortlist_items([item("A", 5)], [item("A", 3)])
    assert qtys(out) == {"A": 8} and len(out) == 1


def test_same_id_twice_in_one_update_is_summed():
    assert qtys(add_shortlist_items(None, [item("A", 5), item("A", 3), item("B", 1)])) == {"A": 8, "B": 1}


def test_left_none_and_right_none():
    assert add_shortlist_items(None, None) == []
    assert qtys(add_shortlist_items([item("A", 2)], None)) == {"A": 2}


def test_single_dict_update_is_accepted():
    assert qtys(add_shortlist_items([item("A", 2)], item("A", 1))) == {"A": 3}


def test_replace_signal_resets_the_list():
    out = add_shortlist_items([item("A", 5), item("B", 1)], replace_shortlist([item("C", 2), item("C", 1)]))
    assert qtys(out) == {"C": 3}


def test_replace_with_nothing_clears():
    assert add_shortlist_items([item("A", 5)], replace_shortlist()) == []
    assert add_shortlist_items([item("A", 5)], {REPLACE: True}) == []


def test_replace_then_append():
    cleared = add_shortlist_items([item("A", 5)], replace_shortlist())
    assert qtys(add_shortlist_items(cleared, [item("A", 1)])) == {"A": 1}


def test_inputs_are_not_mutated():
    left, right = [item("A", 5)], [item("A", 3), item("B", 1)]
    before = copy.deepcopy((left, right))
    add_shortlist_items(left, right)
    assert (left, right) == before


def test_first_snapshot_wins_later_adds_only_change_quantity():
    out = add_shortlist_items([item("A", 1, price=10.0, name="Original")], [item("A", 1, price=0.01, name="Hacked")])
    assert out[0]["unit_price"] == 10.0 and out[0]["name"] == "Original" and out[0]["quantity"] == 2


def test_unknown_fields_are_not_stored():
    out = add_shortlist_items(None, [{**item("A", 1), "description": "x" * 5000}])
    assert "description" not in out[0]


@pytest.mark.parametrize("bad", [0, -1, 2.5, "3", True, None])
def test_invalid_quantities_fail_loudly(bad):
    with pytest.raises(ValueError):
        add_shortlist_items(None, [{**item("A", 1), "quantity": bad}])


def test_missing_id_fails_loudly():
    with pytest.raises(ValueError):
        add_shortlist_items(None, [{"quantity": 1}])


def test_order_of_independent_updates_does_not_change_totals():
    updates = [[item("A", 1)], [item("B", 2)], [item("A", 4)]]
    forward = reduce(add_shortlist_items, updates, None)
    backward = reduce(add_shortlist_items, reversed(updates), None)
    assert qtys(forward) == qtys(backward) == {"A": 5, "B": 2}


class _FanOutState(TypedDict):
    shortlist: Annotated[list, add_shortlist_items]
    jobs: Annotated[list, operator.add]


def test_parallel_writers_in_one_superstep_are_merged_by_langgraph():
    """Two nodes writing the same key in the same step: LangGraph folds both
    updates through the reducer, so nothing is lost (what parallel
    add_to_shortlist tool calls rely on)."""

    def fan_out(state: _FanOutState):
        return [Send("add", job) for job in state["jobs"]]

    def add(job: dict):
        return {"shortlist": [item(job["id"], job["qty"])]}

    g = StateGraph(_FanOutState)
    g.add_node("add", add)
    g.add_conditional_edges(START, fan_out, ["add"])
    g.add_edge("add", END)
    out = g.compile().invoke({"shortlist": [], "jobs": [{"id": "A", "qty": 5}, {"id": "A", "qty": 3},
                                                       {"id": "B", "qty": 2}]})
    assert qtys(out["shortlist"]) == {"A": 8, "B": 2}


def test_seen_ids_is_an_ordered_union():
    assert add_seen_ids(["A", "B"], ["B", "C", "A", "D"]) == ["A", "B", "C", "D"]
    assert add_seen_ids(None, None) == []
