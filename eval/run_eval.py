"""Top-1 eval of search over eval/queries.json.

    python -m eval.run_eval              # baseline, A, B + diff; writes reports/
    python -m eval.run_eval --explore    # also the exploratory runs (MiniLM etc.)

Runs:
  baseline  CatalogService.search(q, limit=1)   -- the kit's own keyword ranker
  A         HybridSearchEngine, SearchConfig(), TF-IDF semantic scorer
  B         A + exactly ONE change: the semantic scorer becomes MiniLM
            embeddings. Weights, bonuses and thresholds are identical.

Top-1 accuracy alone hides the costly error, so each run also reports how
many queries were auto-selected and how many of those auto-selects were wrong.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from catalog import CatalogService
from app.services.catalog_client import CatalogClient
from app.services.search_engine import HybridSearchEngine, SearchResult, make_semantic_scorer

ROOT = Path(__file__).resolve().parent.parent
QUERIES = ROOT / "eval" / "queries.json"
REPORTS = ROOT / "reports"

# The single change between A and B (reasoning in WRITEUP.md, section 3).
TUNING_CHANGE = "semantic scorer: tfidf -> minilm (all formula numbers unchanged)"

Row = dict[str, Any]


def load_queries() -> list[dict[str, str]]:
    return json.loads(QUERIES.read_text(encoding="utf-8"))


def _git_hash() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


# --------------------------------------------------------------------------- runners

def run_baseline(queries: list[dict[str, str]]) -> list[Row]:
    svc = CatalogService()
    rows = []
    for q in queries:
        hits = svc.search(q["query"], limit=3)
        got = hits[0]["id"] if hits else None
        rows.append({"query": q["query"], "expected": q["expected_id"], "got": got,
                     "pass": got == q["expected_id"], "status": None,
                     "top3": [h["id"] for h in hits]})
    return rows


def run_engine(engine: HybridSearchEngine, queries: list[dict[str, str]]) -> list[Row]:
    rows = []
    for q in queries:
        res: SearchResult = engine.search(q["query"])
        got = res.top.id if res.top and res.status != "no_results" else None
        rows.append({
            "query": q["query"], "expected": q["expected_id"], "got": got,
            "pass": got == q["expected_id"], "status": res.status, "reason": res.reason,
            "confidence": res.confidence,
            "expected_in_options": any(c.id == q["expected_id"] for c in res.candidates),
            "top3": [f"{c.id}:{c.score:.3f}" for c in res.candidates[:3]],
        })
    return rows


def describe(engine: HybridSearchEngine) -> dict[str, Any]:
    return {"semantic": engine.semantic.name, **asdict(engine.config)}


def summarise(name: str, rows: list[Row], config: dict[str, Any] | None) -> dict[str, Any]:
    auto = [r for r in rows if r["status"] == "auto_selected"]
    clar = [r for r in rows if r["status"] == "needs_clarification"]
    return {
        "run": name,
        "config": config,
        "git": _git_hash(),
        "top1": sum(r["pass"] for r in rows),
        "total": len(rows),
        "failing": [r["query"] for r in rows if not r["pass"]],
        "auto_selected": len(auto),
        "auto_selected_wrong": [r["query"] for r in auto if not r["pass"]],
        "needs_clarification": len(clar),
        "clarification_contains_expected": sum(r["expected_in_options"] for r in clar),
        "no_results": [r["query"] for r in rows if r["status"] == "no_results"],
        "per_query": rows,
    }


# --------------------------------------------------------------------------- printing

def print_run(s: dict[str, Any]) -> None:
    print(f"\n=== {s['run']}: top-1 {s['top1']}/{s['total']} ===")
    for r in s["per_query"]:
        mark = "PASS" if r["pass"] else "FAIL"
        status = r["status"] or "-"
        print(f"  {mark}  {r['query']:<38} exp {r['expected']:<8} got {str(r['got']):<8} "
              f"{status:<20} {', '.join(r['top3'])}")
    if s["run"] != "baseline":
        print(f"  auto-selected {s['auto_selected']} (wrong: {s['auto_selected_wrong'] or 'none'}), "
              f"clarification {s['needs_clarification']} "
              f"(expected among options in {s['clarification_contains_expected']}), "
              f"no_results {s['no_results'] or 'none'}")
    print(f"  failing: {s['failing']}")


def diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, list[str]]:
    fa, fb = set(a["failing"]), set(b["failing"])
    order = [r["query"] for r in a["per_query"]]
    pick = lambda s: [q for q in order if q in s]  # noqa: E731
    return {"fixed": pick(fa - fb), "broken": pick(fb - fa), "still_failing": pick(fa & fb)}


def write_report(s: dict[str, Any]) -> None:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"eval_{s['run']}.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")


def render_markdown(runs: list[dict[str, Any]], d: dict[str, list[str]]) -> str:
    lines = ["# Eval summary (generated by `python -m eval.run_eval`)", "",
             "| run | top-1 | auto-selected (wrong) | clarification (expected listed) | failing queries |",
             "|---|---|---|---|---|"]
    for s in runs:
        auto = "-" if s["run"] == "baseline" else f"{s['auto_selected']} ({len(s['auto_selected_wrong'])})"
        clar = "-" if s["run"] == "baseline" else f"{s['needs_clarification']} ({s['clarification_contains_expected']})"
        lines.append(f"| {s['run']} | {s['top1']}/{s['total']} | {auto} | {clar} | {', '.join(s['failing'])} |")
    lines += ["", f"**A -> B change:** {TUNING_CHANGE}", "",
              f"- fixed by B: {d['fixed'] or 'none'}",
              f"- broken by B: {d['broken'] or 'none'}",
              f"- failing in both: {d['still_failing'] or 'none'}", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- main

def build_engine(backend: str) -> HybridSearchEngine:
    rows = CatalogClient().all()
    return HybridSearchEngine(rows, semantic=make_semantic_scorer(backend, rows))


def exploratory_runs(engine_a: HybridSearchEngine, engine_b: HybridSearchEngine,
                     queries) -> list[dict[str, Any]]:
    """Ablations tried during development. Reported as exploratory, never as 'the' result."""
    variants: dict[str, HybridSearchEngine] = {}
    for tag, eng in (("tfidf", engine_a), ("minilm", engine_b)):
        base = eng.config
        variants[f"x_{tag}_kw_only"] = eng.with_config(base.with_changes(w_kw=1.0, w_sem=0.0))
        variants[f"x_{tag}_sem_only"] = eng.with_config(base.with_changes(w_kw=0.0, w_sem=1.0))
        variants[f"x_{tag}_no_agree_bonus"] = eng.with_config(base.with_changes(bonus_agree=0.0))
        variants[f"x_{tag}_no_exact_bonus"] = eng.with_config(
            base.with_changes(bonus_exact_code=0.0, bonus_exact_name=0.0))
    variants.pop("x_minilm_kw_only")  # identical to x_tfidf_kw_only
    return [summarise(n, run_engine(e, queries), describe(e)) for n, e in variants.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--explore", action="store_true", help="also run exploratory variants")
    args = parser.parse_args()

    queries = load_queries()
    engine_a = build_engine("tfidf")
    engine_b = build_engine("minilm")
    assert engine_a.config == engine_b.config, "A and B may differ only in the semantic scorer"

    runs = [
        summarise("baseline", run_baseline(queries), None),
        summarise("A", run_engine(engine_a, queries), describe(engine_a)),
        summarise("B", run_engine(engine_b, queries), describe(engine_b)),
    ]
    for s in runs:
        print_run(s)
        write_report(s)

    d = diff(runs[1], runs[2])
    print(f"\n=== A -> B ({TUNING_CHANGE}) ===")
    for k, v in d.items():
        print(f"  {k}: {v or 'none'}")
    (REPORTS / "eval_summary.md").write_text(render_markdown(runs, d), encoding="utf-8")

    if args.explore:
        explore = exploratory_runs(engine_a, engine_b, queries)
        for s in explore:
            print_run(s)
        (REPORTS / "eval_exploratory.json").write_text(json.dumps(explore, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
