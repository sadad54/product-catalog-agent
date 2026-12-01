"""Agent state and its custom reducers.

The brief's state, field for field, extended from LangChain's ``AgentState``
(which already declares ``messages`` with ``add_messages``):

    messages:          Annotated[list, add_messages]
    selected_product:  Optional[Dict[str, Any]]
    shortlist:         Annotated[Optional[List[Dict]], add_shortlist_items]

plus one key of our own:

    seen_product_ids:  Annotated[list[str], add_seen_ids]
        Every id a tool has actually shown in this conversation. It is the
        evidence ``add_to_shortlist`` checks before accepting an id
        (WRITEUP.docx, section d).

Reducers are pure functions: they never mutate their inputs, so a checkpoint
taken before an update stays exactly as it was.
"""

from __future__ import annotations

from typing import Annotated, Any, Dict, Iterable, List, Optional

from typing_extensions import NotRequired

from langchain.agents import AgentState

ShortlistItem = Dict[str, Any]

# A shortlist update is either an item, a list of items, or this envelope:
#   {REPLACE: True, "items": [...]}  -> drop everything, then add ``items``.
REPLACE = "__replace__"

# Fields copied from the first time an id is added. A later add can only
# change ``quantity``: neither the model nor a stale tool call can rewrite
# the price of a line already on the list.
_SNAPSHOT_FIELDS = ("id", "code", "name", "unit_price", "currency", "uom")


def replace_shortlist(items: Iterable[ShortlistItem] = ()) -> dict[str, Any]:
    """Build the replace signal. ``replace_shortlist()`` clears the list."""
    return {REPLACE: True, "items": list(items)}


def _check_item(item: Any) -> None:
    # Tools validate quantities before they get here; this is defence in depth,
    # so a bad update fails loudly instead of corrupting the list.
    if not isinstance(item, dict) or not item.get("id"):
        raise ValueError(f"shortlist item needs an 'id': {item!r}")
    qty = item.get("quantity")
    if isinstance(qty, bool) or not isinstance(qty, int) or qty < 1:
        raise ValueError(f"shortlist quantity must be a positive int, got {qty!r}")


def _merge(base: List[ShortlistItem], incoming: Iterable[ShortlistItem]) -> List[ShortlistItem]:
    out = [dict(x) for x in base]
    position = {x["id"]: i for i, x in enumerate(out)}
    for item in incoming:
        _check_item(item)
        if item["id"] in position:
            line = out[position[item["id"]]]
            line["quantity"] += item["quantity"]
        else:
            position[item["id"]] = len(out)
            line = {k: item.get(k) for k in _SNAPSHOT_FIELDS}
            line["quantity"] = item["quantity"]
            out.append(line)
    return out


def add_shortlist_items(
    left: Optional[List[ShortlistItem]],
    right: Optional[List[ShortlistItem] | ShortlistItem],
) -> List[ShortlistItem]:
    """Merge a shortlist update into the current shortlist.

    * new id          -> appended (first-seen order is kept)
    * id already here -> quantities are summed; stored price/name are kept
    * same id twice in one update -> summed as well
    * ``{REPLACE: True, "items": [...]}`` -> reset to exactly those items
    * ``None``        -> no change

    LangGraph folds parallel updates through this function one at a time, so
    two ``add_to_shortlist`` calls in the same step merge correctly.
    """
    current = list(left or [])
    if right is None:
        return [dict(x) for x in current]
    if isinstance(right, dict) and right.get(REPLACE):
        return _merge([], right.get("items") or [])
    if isinstance(right, dict):
        right = [right]
    return _merge(current, right)


def add_seen_ids(left: Optional[List[str]], right: Optional[Iterable[str]]) -> List[str]:
    """Ordered union: ids accumulate across turns and are never duplicated."""
    out = list(left or [])
    seen = set(out)
    for pid in right or []:
        if pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


class CatalogState(AgentState):
    selected_product: NotRequired[Optional[Dict[str, Any]]]
    shortlist: NotRequired[Annotated[Optional[List[Dict]], add_shortlist_items]]
    seen_product_ids: NotRequired[Annotated[List[str], add_seen_ids]]
