"""The 2,000-character policy: one place that enforces it for every tool.

What gets dropped, in order, and why:

1. The record's ``description`` (top level, or the auto-selected
   ``product``) is cut at a sentence boundary and flagged
   (``description_truncated`` + ``description_full_length``). Descriptions are
   long free text (P-0061's is 3,635 chars); the fields people decide on --
   id, code, name, price, uom, stock -- are short and are never touched.
2. ``description`` is removed from every element of list payloads
   (search options, shortlist lines). A list is for choosing, not reading.
3. Trailing list elements are dropped and counted in ``more_items``. Totals
   on a shortlist are computed before this step, so they stay correct.

If a payload still does not fit, that is a bug in a tool, so it raises
instead of quietly sending a broken result to the model.
"""

from __future__ import annotations

import copy
import json
from typing import Any

MAX_TOOL_CHARS = 2000
LIST_KEYS = ("options", "items")
_MIN_DESCRIPTION = 80


class PayloadTooLarge(RuntimeError):
    pass


def to_json(payload: dict[str, Any]) -> str:
    """The exact string the model receives: the same call LangGraph's ToolNode
    makes for dict results (``msg_content_output``), so the limit is measured
    on what is really sent, whichever way a tool returns."""
    return json.dumps(payload, ensure_ascii=False)


def size(payload: dict[str, Any]) -> int:
    return len(to_json(payload))


def truncate_at_sentence(text: str, max_chars: int) -> str:
    """Cut to ``max_chars`` (ellipsis included), preferring a sentence end."""
    if len(text) <= max_chars:
        return text
    cut = text[: max(max_chars - 1, 0)]
    stop = cut.rfind(". ")
    if stop >= max_chars // 2:
        cut = cut[: stop + 1]
    return cut.rstrip() + "…"


def fit_payload(payload: dict[str, Any], limit: int = MAX_TOOL_CHARS) -> dict[str, Any]:
    out = copy.deepcopy(payload)
    if size(out) <= limit:
        return out

    # 1. shorten the record's description (top level, or under "product" for
    #    an auto-selected search result) to whatever room is left
    for record in (out, out.get("product")):
        desc = record.get("description") if isinstance(record, dict) else None
        if not isinstance(desc, str):
            continue
        record["description_truncated"] = True
        record["description_full_length"] = len(desc)
        record["description"] = ""
        room = limit - size(out)
        if room < _MIN_DESCRIPTION:
            record.pop("description")
        else:
            record["description"] = truncate_at_sentence(desc, room)
        if size(out) <= limit:
            return out

    # 2. lists lose their descriptions
    for key in LIST_KEYS:
        for item in out.get(key) or []:
            if isinstance(item, dict):
                item.pop("description", None)
    if size(out) <= limit:
        return out

    # 3. lists lose trailing elements
    for key in LIST_KEYS:
        items = out.get(key)
        if not isinstance(items, list):
            continue
        while items and size(out) > limit:
            items.pop()
            out["more_items"] = out.get("more_items", 0) + 1
        if size(out) <= limit:
            return out

    raise PayloadTooLarge(f"payload is {size(out)} chars after every reduction (limit {limit})")
