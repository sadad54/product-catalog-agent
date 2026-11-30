"""Test doubles: a scripted chat model that drives the real agent graph offline,
plus a helper that invokes a tool exactly the way LangGraph's ToolNode does."""

from __future__ import annotations

import inspect
import itertools
import json
from typing import Any, Iterable

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.types import Command
from pydantic import PrivateAttr


class ScriptedChatModel(BaseChatModel):
    """Replies with pre-written AIMessages, in order, and records what it was sent.

    Lets tests run the real create_agent graph (tools, reducers, middleware,
    checkpointer) deterministically and without an API key.
    """

    _script: list[AIMessage] = PrivateAttr(default_factory=list)
    _calls: list[dict[str, Any]] = PrivateAttr(default_factory=list)

    def __init__(self, script: Iterable[AIMessage], **kwargs: Any):
        super().__init__(**kwargs)
        self._script = list(script)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self._calls

    @property
    def remaining(self) -> int:
        return len(self._script)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any) -> ChatResult:
        self._calls.append({"messages": list(messages)})
        if not self._script:
            raise AssertionError("ScriptedChatModel ran out of scripted replies")
        return ChatResult(generations=[ChatGeneration(message=self._script.pop(0))])


def call(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def ai_tools(*calls: dict[str, Any]) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


def ai_text(text: str) -> AIMessage:
    return AIMessage(content=text)


_ids = itertools.count()


async def run_tool(tool, state: dict | None = None, **args: Any) -> tuple[dict, dict]:
    """Invoke a tool the way ToolNode does; return (payload, state_update).

    ``state`` is passed only to tools that declare an InjectedState parameter.
    """
    fn = getattr(tool, "coroutine", None) or tool.func
    if "state" in inspect.signature(fn).parameters:
        args["state"] = state or {}
    out = await tool.ainvoke({"type": "tool_call", "id": f"call-{next(_ids)}", "name": tool.name, "args": args})
    if isinstance(out, Command):
        update = dict(out.update)
        msg = update.pop("messages")[0]
        return json.loads(msg.content), update
    assert isinstance(out, ToolMessage), type(out)
    return json.loads(out.content), {}
