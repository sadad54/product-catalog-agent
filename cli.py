"""Interactive chat with the catalog agent.

    python cli.py            # tool calls shown inline
    python cli.py --quiet    # replies only
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import uuid

from dotenv import load_dotenv

from app.agent import build_agent
from app.transcript import render_turn


async def chat(quiet: bool) -> None:
    load_dotenv()
    agent = build_agent()
    config = {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"}}
    print("Catalog agent. Type 'quit' to exit.\n")
    seen = 0
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        try:
            result = await agent.ainvoke({"messages": [{"role": "user", "content": text}]}, config)
        except Exception as exc:  # provider outage, quota, network: keep the session alive
            print(f"\n[model call failed: {type(exc).__name__}: {str(exc)[:200]}]\n"
                  "Your shortlist is kept. Try again, or set another CATALOG_AGENT_MODEL.\n")
            seen = len((await agent.aget_state(config)).values.get("messages", []))
            continue
        new = result["messages"][seen + 1:]  # skip echoing the user's own message
        seen = len(result["messages"])
        print(("\n" + new[-1].content if quiet else render_turn(new)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--log", action="store_true", help="show middleware logs (latency, tokens)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.log else logging.WARNING, format="  [%(name)s] %(message)s")
    asyncio.run(chat(args.quiet))
