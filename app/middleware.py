"""Middleware that wraps every model call.

``CatalogContextMiddleware`` does three things:

1. **Session context in the system prompt.** Before each call it appends a
   short block: the selected product, the shortlist size, and -- when a
   clarification is open -- the option-number -> product-id map. The model can
   resolve "the second one" or "the brass one" from state instead of
   re-reading a long history.

2. **The tool owns the clarification question, enforced in code.** When the
   newest messages are a single ``needs_clarification`` search result, the
   model is not called at all: the middleware returns an AIMessage that renders
   the tool's own question and options. The brief says the agent "must not
   invent follow-up questions"; a prompt can only ask for that, this
   guarantees it. With several tool results at once (e.g. two searches in one
   turn) it falls back to the model, guided by the prompt.

3. **Observability.** Latency, requested tool calls and token usage per call,
   logged under ``catalog_agent``.

Both the sync and the async hook are implemented: the agent runs with
``ainvoke`` because ``search_products`` is async.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

logger = logging.getLogger("catalog_agent")

SEARCH_TOOL = "search_products"
# ``name`` on AIMessages the middleware wrote itself, so transcripts can show
# which replies came from code and which from the model.
RENDERED_BY = "clarification_renderer"


# --------------------------------------------------------------------------- helpers

def _payload(msg: ToolMessage) -> dict[str, Any] | None:
    try:
        data = json.loads(msg.content) if isinstance(msg.content, str) else None
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def latest_tool_results(messages: list[AnyMessage]) -> list[ToolMessage]:
    """The ToolMessages answering the most recent AI turn (empty if the last
    message is not a tool result)."""
    out: list[ToolMessage] = []
    for msg in reversed(messages):
        if not isinstance(msg, ToolMessage):
            break
        out.append(msg)
    return list(reversed(out))


def open_clarification(messages: list[AnyMessage]) -> dict[str, Any] | None:
    """The newest search clarification, if the user has not resolved it yet.

    It is resolved once any later tool call happens (normally
    get_product_details for the chosen option).
    """
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            data = _payload(msg)
            if msg.name == SEARCH_TOOL and data and data.get("status") == "needs_clarification":
                return data
            return None
    return None


def render_clarification(data: dict[str, Any]) -> str:
    lines = [data["question"], ""]
    for opt in data.get("options", []):
        price = (f'{opt["currency"]} {opt["price"]:.2f}/{opt["uom"]}' if opt.get("price") is not None
                 else "price on request")
        desc = f' - {opt["description"]}' if opt.get("description") else ""
        lines.append(f'{opt["n"]}. {opt["name"]} ({opt["code"]}), {price}{desc}')
    if data.get("more_items"):
        lines.append(f'(+{data["more_items"]} more not shown)')
    lines += ["", "Reply with the number or the code."]
    return "\n".join(lines)


def context_block(state: dict[str, Any]) -> str:
    sel = state.get("selected_product")
    shortlist = state.get("shortlist") or []
    lines = ["## Session context (from agent state; authoritative)"]
    lines.append(f'- Selected product: {sel["id"]} {sel["name"]} ({sel["code"]})' if sel else "- Selected product: none")
    lines.append(f"- Shortlist: {len(shortlist)} line(s), {sum(i['quantity'] for i in shortlist)} unit(s)"
                 " (call get_shortlist for prices and totals)")
    pending = open_clarification(state.get("messages", []))
    if pending:
        mapping = ", ".join(f'{o["n"]}={o["id"]} ({o["name"]}, {o["code"]})' for o in pending.get("options", []))
        lines.append(f"- Open clarification. Options: {mapping}. Map the user's reply to one of these ids "
                     "and call get_product_details. Do not ask any other question.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- middleware

class CatalogContextMiddleware(AgentMiddleware):
    def __init__(self, *, render_clarifications: bool = True):
        super().__init__()
        self.render_clarifications = render_clarifications

    # -- shared logic ------------------------------------------------------

    def _short_circuit(self, request: ModelRequest) -> ModelResponse | None:
        if not self.render_clarifications:
            return None
        results = latest_tool_results(request.messages)
        if len(results) != 1 or results[0].name != SEARCH_TOOL:
            return None
        data = _payload(results[0])
        if not data or data.get("status") != "needs_clarification":
            return None
        logger.info("clarification rendered from tool output (model call skipped)")
        msg = AIMessage(content=render_clarification(data), name=RENDERED_BY)
        return ModelResponse(result=[msg])

    def _prepare(self, request: ModelRequest) -> ModelRequest:
        prompt = f"{request.system_prompt or ''}\n\n{context_block(request.state)}".strip()
        return request.override(system_prompt=prompt)

    @staticmethod
    def _log(response: ModelResponse, started: float) -> None:
        ai = next((m for m in response.result if isinstance(m, AIMessage)), None)
        calls = [c["name"] for c in (ai.tool_calls if ai else [])]
        usage = (ai.usage_metadata or {}) if ai else {}
        logger.info("model call %.0f ms, tool_calls=%s, tokens in/out=%s/%s",
                    (time.perf_counter() - started) * 1000, calls or "none",
                    usage.get("input_tokens", "?"), usage.get("output_tokens", "?"))

    # -- hooks ---------------------------------------------------------------

    def wrap_model_call(self, request: ModelRequest,
                        handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        if (short := self._short_circuit(request)) is not None:
            return short
        started = time.perf_counter()
        response = handler(self._prepare(request))
        self._log(response, started)
        return response

    async def awrap_model_call(self, request: ModelRequest,
                               handler: Callable[[ModelRequest], Awaitable[ModelResponse]]) -> ModelResponse:
        if (short := self._short_circuit(request)) is not None:
            return short
        started = time.perf_counter()
        response = await handler(self._prepare(request))
        self._log(response, started)
        return response
