"""Renders one agent turn as Markdown: the user's message, every tool call with
its arguments and a one-line result, and the reply. Shared by the CLI and
the demo runner so both show exactly what the agent did."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from app.middleware import RENDERED_BY


def _args(args: dict[str, Any]) -> str:
    return ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())


def summarise_result(content: str) -> str:
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return str(content)[:160]
    status = data.get("status", "?")
    if status == "error":
        return f'error `{data["error_type"]}`: {data["message"]}'
    if status == "needs_clarification":
        opts = ", ".join(f'{o["n"]}={o["id"]}' for o in data.get("options", []))
        return f"needs_clarification ({opts})"
    if status == "auto_selected":
        p = data["product"]
        return f'auto_selected {p["id"]} {p["name"]} (confidence {data["confidence"]})'
    if status == "added":
        added = data["added"] if isinstance(data["added"], list) else [data["added"]]
        return "added " + ", ".join(f'{a["quantity"]} x {a["id"]}' for a in added)
    if "total" in data:
        lines = ", ".join(f'{i["quantity"]} x {i["id"]}' for i in data.get("items", []))
        return f'{data["line_count"]} line(s): {lines}; total {data["currency"]} {data["total"]:.2f}' + (
            f'; excluded from total: {data["excluded_from_total"]}' if data.get("excluded_from_total") else "")
    if status == "ok" and "id" in data:
        return f'{data["id"]} {data["name"]}, price {data["price"]}, stock {data["stock"]}'
    return status


def render_turn(new_messages: list[AnyMessage]) -> str:
    out: list[str] = []
    for m in new_messages:
        if isinstance(m, HumanMessage):
            out.append(f"**User:** {m.content}\n")
        elif isinstance(m, AIMessage):
            for tc in m.tool_calls:
                out.append(f"- tool call: `{tc['name']}({_args(tc['args'])})`")
            text = m.content if isinstance(m.content, str) else "".join(
                b.get("text", "") for b in m.content if isinstance(b, dict))
            if text.strip():
                tag = " *(rendered by middleware from the tool output; no model call)*" if m.name == RENDERED_BY else ""
                out.append(f"\n**Agent:**{tag}\n\n{text.strip()}\n")
        elif isinstance(m, ToolMessage):
            out.append(f"  - result: {summarise_result(m.content)}")
    return "\n".join(out)
