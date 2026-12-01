"""Builds the catalog research agent with ``langchain.agents.create_agent``."""

from __future__ import annotations

import os
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

from app.middleware import CatalogContextMiddleware
from app.services.catalog_client import CatalogClient
from app.services.search_engine import HybridSearchEngine, make_semantic_scorer
from app.state import CatalogState
from app.tools import build_tools

DEFAULT_MODEL = "groq:openai/gpt-oss-120b"  # the demo model; needs GROQ_API_KEY
DEFAULT_SEMANTIC = "minilm"

SYSTEM_PROMPT = """\
You are a product research assistant for an industrial and electrical supplies \
catalog. Prices are in Malaysian ringgit (MYR). You help the user find products, \
compare them, and build a shortlist.

Tool policy
- Find products with search_products. Pass the user's own words or a product code.
- Use only product ids that a tool returned in this conversation. Never guess or \
construct an id, even one that looks like the pattern of others.
- When the user picks an option from a search, call get_product_details with \
that option's id.
- To add items, use add_to_shortlist. If the user names several products in one \
message ("5 of A and 3 of B"), search for any you do not have ids for, then use \
add_items_to_shortlist with all of them.
- If the user asks to add something by name, code or product id you have not \
searched for, search first (search_products looks product ids up exactly).
- Pass quantities to the shortlist tools exactly as the user gave them, even if \
they look wrong (negative, zero, fractional). The tools validate quantities and \
return the error to relay; do not reject them yourself.
- For anything about the shortlist contents, quantities or totals, call \
get_shortlist, even if you saw it earlier in the conversation. After an add, \
confirm only what was added; never work out running quantities or totals yourself.

Clarification
- When search_products returns "needs_clarification", the tool owns the question. \
Present its question and numbered options and nothing else: no extra questions, \
no guesses, no recommendations.
- When the user answers ("2", "the brass one", a code), map it to the option's id \
and call get_product_details.

Results and errors
- "auto_selected": say what was selected (name, code, price/uom, stock) and offer \
to add it or show details.
- On "error" or "no_results", relay the message and the suggestion in plain words. \
Never invent product data, prices or stock levels.
- If price is null, say "price on request". If stock is null, say "stock unknown".

Style: brief and concrete. Show prices as "MYR 12.00 per PCS".
"""


MODEL_TIMEOUT_S = 90
MODEL_MAX_RETRIES = 2


def load_model(spec: str | None = None) -> BaseChatModel:
    """Bounded timeout and retries: when a provider is overloaded (seen with
    Gemini's free tier: 503/504s), fail in minutes with a clear error instead
    of retrying silently for ten."""
    spec = spec or os.getenv("CATALOG_AGENT_MODEL", DEFAULT_MODEL)
    return init_chat_model(spec, temperature=0, timeout=MODEL_TIMEOUT_S, max_retries=MODEL_MAX_RETRIES)


def build_engine(catalog: CatalogClient, backend: str | None = None) -> HybridSearchEngine:
    rows = catalog.all()
    backend = backend or os.getenv("SEMANTIC_BACKEND", DEFAULT_SEMANTIC)
    return HybridSearchEngine(rows, semantic=make_semantic_scorer(backend, rows))


def build_agent(
    model: BaseChatModel | str | None = None,
    *,
    catalog: CatalogClient | None = None,
    engine: HybridSearchEngine | None = None,
    checkpointer: Any | None = None,
):
    """The compiled agent graph. Pass ``model`` to override the env setting
    (tests pass a scripted fake model)."""
    catalog = catalog or CatalogClient()
    engine = engine or build_engine(catalog)
    if model is None or isinstance(model, str):
        model = load_model(model)
    return create_agent(
        model=model,
        tools=build_tools(catalog, engine),
        system_prompt=SYSTEM_PROMPT,
        state_schema=CatalogState,
        middleware=[
            CatalogContextMiddleware(),
            # Guard rail: a confused model cannot loop on tools forever.
            ModelCallLimitMiddleware(run_limit=12, exit_behavior="end"),
        ],
        checkpointer=checkpointer if checkpointer is not None else InMemorySaver(),
    )
