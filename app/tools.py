"""Agent tools.

Rules every tool follows:

* The result is a dict, or a ``Command`` whose ToolMessage carries that dict.
  Either way it passes through ``fit_payload`` (<= 2,000 characters).
* Errors are results, not exceptions: ``{"status": "error", "error_type": ...,
  "message": ..., "suggestion": ...}``. The model relays them; the graph never
  crashes on bad input.
* Product facts (name, price, uom) come from the catalog, never from model
  arguments. The model only chooses an id and a quantity.

``build_tools`` takes the catalog and the search engine as arguments, so tests
can inject fakes (e.g. a catalog that fails if ``get_shortlist`` touches it).
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Annotated, Any, Optional, Union

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import BaseModel, Field, WrapValidator

from app.services.catalog_client import CatalogClient, ProductNotFoundError, canonical_category
from app.services.formatting import fit_payload, to_json, truncate_at_sentence
from app.services.search_engine import Candidate, HybridSearchEngine, SearchResult
from app.state import replace_shortlist

Payload = dict[str, Any]
# Pydantic would coerce JSON ``true`` to 1 before parse_quantity runs, so a
# bool skips coercion and reaches parse_quantity, which rejects it.
QuantityArg = Annotated[Union[int, float, str],
                        WrapValidator(lambda v, coerce: v if isinstance(v, bool) else coerce(v))]

MAX_QUANTITY = 10_000
MAX_BATCH = 20
_CENT = Decimal("0.01")

# Queries shaped like a current-format id ("P-0046") that match no product get
# product_not_found. Legacy ids are bare digits ("0090012"): those are looked up
# exactly too, but a miss falls through to search, since "100" may be a rating.
PRODUCT_ID_SHAPE = re.compile(r"\s*[Pp]-\d+\s*")


def _message_text(msg: Any) -> str:
    content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
    if isinstance(content, list):
        return " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content or ""


def _is_user_message(msg: Any) -> bool:
    kind = msg.get("role") or msg.get("type") if isinstance(msg, dict) else getattr(msg, "type", None)
    return kind in ("human", "user")


def typed_by_user(state: Payload, *ids: str) -> bool:
    """True if any of ``ids`` appears as a whole token in a user message.

    This is how a direct id lookup tells an id the user typed (allowed) from
    one the model made up (refused): the model can write any string into a
    tool call, but it cannot write into the user's messages.
    """
    patterns = [re.compile(rf"(?<![A-Za-z0-9-]){re.escape(i.strip())}(?![A-Za-z0-9])", re.IGNORECASE)
                for i in ids if i and i.strip()]
    return any(pat.search(_message_text(m)) for m in state.get("messages") or [] if _is_user_message(m)
               for pat in patterns)


def unverified_id_error(product_id: str) -> Payload:
    return error("unverified_product_id",
                 f"'{product_id}' was not shown by a tool or typed by the user in this conversation.",
                 "Search by the product's name or code, or ask the user which product they mean.")

CLARIFY_QUESTIONS = {
    "duplicate_code": "More than one product uses the code '{query}'. Which one do you mean?",
    "code_name_conflict": "'{query}' is the code of one product and the name of another. Which one do you mean?",
    "margin_too_small": "I found several close matches for '{query}'. Which one do you mean?",
    "below_tau": "I'm not confident which product '{query}' refers to. Is it one of these?",
}


# --------------------------------------------------------------------------- views

def _money(value: Decimal) -> float:
    return float(value.quantize(_CENT, rounding=ROUND_HALF_UP))


def price_note(row: Payload) -> str | None:
    return "Price on request (not in catalog)" if row.get("price") is None else None


def stock_note(row: Payload) -> str | None:
    if row.get("stock") is None:
        return "Stock level unknown"
    if row["stock"] <= 0:
        return "Out of stock"
    return None


def product_summary(row: Payload) -> Payload:
    """The short form used in lists and in ``selected_product``."""
    out = {
        "id": row["id"],
        "code": row["code"].strip(),
        "name": row["name"],
        "category": canonical_category(row["category"]),
        "price": row["price"],
        "currency": row["currency"],
        "uom": row["uom"],
        "stock": row["stock"],
    }
    for key, note in (("price_note", price_note(row)), ("stock_note", stock_note(row))):
        if note:
            out[key] = note
    return out


OPTION_DESCRIPTION_CHARS = 70


def option_view(n: int, row: Payload, cand: Candidate) -> Payload:
    """A clarification option. The short description is what tells twins apart
    (P-0017 and P-0018 are both named "Cable Gland PG16": nylon vs brass);
    fit_payload drops it first if the list is too long."""
    return {"n": n, **product_summary(row), "score": round(cand.score, 3),
            "description": truncate_at_sentence(row["description"], OPTION_DESCRIPTION_CHARS)}


def shortlist_item(row: Payload, quantity: int) -> Payload:
    """What the reducer stores. ``get_shortlist`` can only see these fields."""
    return {"id": row["id"], "code": row["code"].strip(), "name": row["name"],
            "unit_price": row["price"], "currency": row["currency"], "uom": row["uom"],
            "quantity": quantity}


def error(error_type: str, message: str, suggestion: str, **extra: Any) -> Payload:
    return {"status": "error", "error_type": error_type, "message": message,
            "suggestion": suggestion, **extra}


def reply(payload: Payload, tool_call_id: str, **state_update: Any) -> Command:
    """A Command carrying the (size-checked) payload plus any state updates."""
    msg = ToolMessage(content=to_json(fit_payload(payload)), tool_call_id=tool_call_id)
    return Command(update={**state_update, "messages": [msg]})


# --------------------------------------------------------------------------- validation

class InvalidQuantity(ValueError):
    pass


def parse_quantity(value: Any) -> int:
    """A positive whole number up to MAX_QUANTITY.

    Whole units only, metres included: the catalog sells cable per metre
    (``MTR``), and decimals for MTR are a judgment call documented in the
    README. ``2.0`` and ``"3"`` are accepted; ``2.5``, ``0``, ``-1``, ``True``
    and ``"abc"`` are not.
    """
    if isinstance(value, bool):
        raise InvalidQuantity(f"{value!r} is not a quantity")
    if isinstance(value, float):
        if not value.is_integer():
            raise InvalidQuantity(f"{value} is not a whole number")
        value = int(value)
    elif isinstance(value, str):
        if not re.fullmatch(r"\s*\d+\s*", value):
            raise InvalidQuantity(f"{value!r} is not a whole number")
        value = int(value)
    elif not isinstance(value, int):
        raise InvalidQuantity(f"{value!r} is not a quantity")
    if value < 1:
        raise InvalidQuantity(f"quantity must be at least 1, got {value}")
    if value > MAX_QUANTITY:
        raise InvalidQuantity(f"quantity {value} is above the limit of {MAX_QUANTITY}")
    return value


class ShortlistRequest(BaseModel):
    product_id: str = Field(description="An id returned by search_products or get_product_details.")
    quantity: QuantityArg = Field(default=1, description="A positive whole number.")


# --------------------------------------------------------------------------- tools

def build_tools(catalog: CatalogClient, engine: HybridSearchEngine) -> list[BaseTool]:

    def search_payload(res: SearchResult) -> Payload:
        if res.status == "no_results":
            return {
                "status": "no_results",
                "message": f"Nothing in the catalog matches '{res.query}' closely enough.",
                "suggestions": [
                    "Try a broader term (e.g. 'cable' instead of a full spec)",
                    "Search by product code if you have one",
                    "Narrow by one of the categories listed",
                ],
                "categories": catalog.categories(),
            }
        rows = {r["id"]: r for r in (catalog.get(c.id) for c in res.candidates)}
        if res.status == "auto_selected":
            return {"status": "auto_selected", "confidence": res.confidence,
                    "product": {**product_summary(rows[res.top.id]), "description": rows[res.top.id]["description"]}}
        return {
            "status": "needs_clarification",
            "question": CLARIFY_QUESTIONS[res.reason].format(query=res.query),
            "confidence": res.confidence,
            "options": [option_view(i, rows[c.id], c) for i, c in enumerate(res.candidates, 1)],
        }

    @tool
    async def search_products(
        query: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        state: Annotated[dict, InjectedState],
        category: Optional[str] = None,
    ) -> Command | Payload:
        """Find products by name, description or product code.

        Returns one of three statuses:
        - "auto_selected": one confident match; it is now the selected product.
        - "needs_clarification": several plausible matches. Show the user the
          "question" and the numbered "options" exactly; ask nothing else.
        - "no_results": nothing matched; relay the suggestions.

        Args:
            query: what the user is looking for, in their words, or a product code.
            category: optional category name to restrict the search.
        """
        if not query or not query.strip():
            return fit_payload(error("empty_query", "The search query is empty.",
                                     "Ask the user what product they are looking for."))
        # A product id is an exact lookup, not a fuzzy search: the scorers only
        # see names and codes, so "P-0046" would otherwise return look-alikes.
        try:
            row = catalog.get(catalog.resolve_id(query))
        except ProductNotFoundError:
            row = None
        if row is not None:
            if row["id"] not in (state.get("seen_product_ids") or []) and not typed_by_user(state, row["id"], query):
                return fit_payload(unverified_id_error(row["id"]))
            payload = {"status": "auto_selected", "confidence": 1.0, "matched_by": "product_id",
                       "product": {**product_summary(row), "description": row["description"]}}
            return reply(payload, tool_call_id, selected_product=product_summary(row),
                         seen_product_ids=[row["id"]])
        if PRODUCT_ID_SHAPE.fullmatch(query):
            return fit_payload(error("product_not_found", f"No product has the id '{query.strip()}'.",
                                     "Check the id with the user, or search by the product's name or code."))
        restrict = None
        if category:
            known = {c.casefold(): c for c in catalog.categories()}
            if canonical_category(category).casefold() not in known:
                return fit_payload(error("unknown_category", f"There is no category called '{category}'.",
                                         "Search without a category, or use one of these.",
                                         categories=sorted(known.values())))
            restrict = catalog.filter_ids_by_category(category)

        res = await engine.asearch(query, restrict_to=restrict)
        payload = search_payload(res)
        if res.status == "no_results":
            return fit_payload(payload)
        # Only ids that appear in the payload count as "seen". On auto_selected
        # the payload shows one product, so only that one may be added later.
        auto = res.status == "auto_selected"
        shown = [res.top.id] if auto else [c.id for c in res.candidates]
        selected = product_summary(catalog.get(res.top.id)) if auto else None
        return reply(payload, tool_call_id, selected_product=selected, seen_product_ids=shown)

    @tool
    def get_product_details(
        product_id: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        state: Annotated[dict, InjectedState],
    ) -> Command | Payload:
        """Full details (price, stock, description) for one product id.

        Call this after the user picks one of the options a search returned,
        or when the user typed a product id. The product becomes the selected
        product. Ids from neither source are refused.

        Args:
            product_id: the product's id, e.g. "P-0018" (not its code).
        """
        try:
            row = catalog.get(product_id)
        except ProductNotFoundError:
            return fit_payload(error("product_not_found", f"No product has the id '{product_id}'.",
                                     "Search for the product by name or code to find its id."))
        if row["id"] not in (state.get("seen_product_ids") or []) and not typed_by_user(state, row["id"], product_id):
            return fit_payload(unverified_id_error(row["id"]))
        payload = {"status": "ok", **product_summary(row), "description": row["description"]}
        return reply(payload, tool_call_id, selected_product=product_summary(row),
                     seen_product_ids=[row["id"]])

    def validate_add(product_id: Any, quantity: Any, state: Payload) -> tuple[Payload, None] | tuple[None, Payload]:
        """Returns (shortlist_item, None) or (None, error_payload)."""
        try:
            qty = parse_quantity(quantity)
        except InvalidQuantity as exc:
            return None, error("invalid_quantity", str(exc).capitalize() + ".",
                               "Ask the user for a whole number of units, 1 or more.", product_id=product_id)
        try:
            real_id = catalog.resolve_id(product_id)
        except ProductNotFoundError:
            return None, error("product_not_found", f"No product has the id '{product_id}'.",
                               "Search for the product first and use an id from the results.")
        if real_id not in (state.get("seen_product_ids") or []):
            return None, error("unverified_product_id",
                               f"'{real_id}' has not been shown by a search or details lookup in this conversation.",
                               "Search for the product first so the user can confirm it.")
        return shortlist_item(catalog.get(real_id), qty), None

    def added_line(item: Payload) -> Payload:
        line = {k: item[k] for k in ("id", "name", "quantity", "uom")}
        if item["unit_price"] is None:
            line["price_note"] = "Price on request: excluded from the shortlist total"
        return line

    @tool
    def add_to_shortlist(
        product_id: str,
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
        quantity: QuantityArg = 1,
    ) -> Command | Payload:
        """Add a quantity of one product to the shortlist.

        Only use a product_id that search_products or get_product_details
        returned in this conversation. Adding an id that is already on the
        shortlist increases its quantity. Call get_shortlist to see totals.

        Args:
            product_id: the product's id, e.g. "P-0001".
            quantity: a positive whole number of units (default 1).
        """
        item, err = validate_add(product_id, quantity, state)
        if err:
            return fit_payload(err)
        return reply({"status": "added", "added": added_line(item)}, tool_call_id, shortlist=[item])

    @tool
    def add_items_to_shortlist(
        items: list[ShortlistRequest],
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command | Payload:
        """Add several products in one step, e.g. "5 of A and 3 of B".

        All or nothing: if any item is invalid, nothing is added and every
        problem is reported, so the user never ends up with half an order.

        Args:
            items: list of {product_id, quantity}.
        """
        if not items:
            return fit_payload(error("empty_batch", "No items were given.", "Ask the user what to add."))
        if len(items) > MAX_BATCH:
            return fit_payload(error("batch_too_large", f"At most {MAX_BATCH} items per batch.",
                                     "Split the request into smaller batches."))
        good, problems = [], []
        for req in items:
            req = req if isinstance(req, ShortlistRequest) else ShortlistRequest.model_validate(req)
            item, err = validate_add(req.product_id, req.quantity, state)
            if err:
                problems.append({k: err[k] for k in ("error_type", "message")} | {"product_id": req.product_id})
            else:
                good.append(item)
        if problems:
            return fit_payload(error("batch_rejected", "Nothing was added because some items are invalid.",
                                     "Fix or drop the listed items, then try again.", problems=problems))
        return reply({"status": "added", "added": [added_line(i) for i in good]}, tool_call_id, shortlist=good)

    @tool
    def get_shortlist(state: Annotated[dict, InjectedState]) -> Payload:
        """Show the shortlist with quantities, line totals and the running total.

        Reads the conversation's shortlist only; it does not query the catalog.
        Always use this for totals rather than adding numbers up yourself.
        """
        lines = state.get("shortlist") or []
        if not lines:
            return {"status": "empty", "message": "The shortlist is empty.", "items": []}

        total = Decimal(0)
        currencies, items, excluded = set(), [], []
        for line in lines:
            out = {k: line[k] for k in ("id", "code", "name", "quantity", "uom", "unit_price")}
            currencies.add(line["currency"])
            if line["unit_price"] is None:
                out["line_total"] = None
                out["price_note"] = "Price on request"
                excluded.append(line["id"])
            else:
                line_total = Decimal(str(line["unit_price"])) * line["quantity"]
                out["line_total"] = _money(line_total)
                total += line_total
            items.append(out)

        payload: Payload = {
            "status": "ok",
            "line_count": len(items),
            "total": _money(total),
            "currency": currencies.pop() if len(currencies) == 1 else sorted(currencies),
        }
        if excluded:
            payload["excluded_from_total"] = excluded
            payload["total_note"] = "Total excludes items whose price is on request."
        payload["items"] = items
        return fit_payload(payload)

    @tool
    def clear_shortlist(tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        """Remove everything from the shortlist. Only when the user asks to clear or start over."""
        return reply({"status": "cleared", "message": "The shortlist is now empty."}, tool_call_id,
                     shortlist=replace_shortlist())

    return [search_products, get_product_details, add_to_shortlist, add_items_to_shortlist,
            get_shortlist, clear_shortlist]
