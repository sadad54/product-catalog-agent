"""Behaviour of the hybrid ranking and the auto-select decision."""

from __future__ import annotations

import asyncio
import time

import pytest

from app.services.search_engine import HybridSearchEngine, KeywordScorer, SearchConfig, TfidfScorer


def ids(result):
    return [c.id for c in result.candidates]


# --------------------------------------------------------------------------- messy data

def test_en_dash_code_matches_ascii_query(engine):
    res = engine.search("MCB-63A-C")
    # P-0023's code is literally MCB-63A-C; P-0024's is MCB–63A–C. After
    # normalisation they are the SAME code, so this must not auto-select.
    assert res.status == "needs_clarification" and res.reason == "duplicate_code"
    assert set(ids(res)[:2]) == {"P-0023", "P-0024"}


def test_trailing_space_code_is_an_exact_match(engine):
    res = engine.search("CBL-PVC-25")
    assert res.status == "auto_selected" and res.top.id == "P-0011" and res.top.exact_code


def test_case_duplicate_code_never_auto_selects(engine):
    res = engine.search("SW-2G-13A")
    assert res.status == "needs_clarification" and res.reason == "duplicate_code"
    assert set(ids(res)[:2]) == {"P-0030", "P-0031"}


def test_code_beats_name_and_conflict_asks(engine):
    res = engine.search("TORQMAX")
    assert res.top.id == "P-0043"           # exact code ranks first...
    assert "P-0042" in ids(res)             # ...the name-only row is still offered
    assert res.status == "needs_clarification" and res.reason == "code_name_conflict"


def test_code_beats_name_is_a_rule_not_a_weight(catalog):
    """Even with the code bonus at zero, the exact-code row ranks first."""
    rows = catalog.all()
    eng = HybridSearchEngine(rows, semantic=TfidfScorer(rows),
                             config=SearchConfig(bonus_exact_code=0.0, bonus_exact_name=0.5))
    assert eng.search("TORQMAX").top.id == "P-0043"


def test_swapped_code_and_name_still_found(engine):
    assert engine.search("wd40").top.id == "P-0055"
    assert engine.search("multi purpose lubricant spray").top.id == "P-0055"


def test_description_separates_twins(engine):
    """Names are identical; only the description says brass."""
    assert engine.search("brass cable gland pg16").top.id == "P-0018"
    assert engine.search("nylon cable gland pg16").top.id == "P-0017"


def test_long_description_is_not_offered_on_a_common_word(engine):
    """The kit returns P-0061 as its top hit for this (S10). TF-IDF still scores
    it highest, but at ~0.08, below FLOOR: nothing is offered rather than a gate valve."""
    res = engine.search("rust loosener can")
    assert res.status == "no_results" and res.top is None
    assert res.candidates[0].id == "P-0061" and res.candidates[0].score < engine.config.floor


# --------------------------------------------------------------------------- decision

def test_twins_with_small_margin_ask_instead_of_guessing(engine):
    res = engine.search("hex bolt m12 50")
    assert res.status == "needs_clarification" and res.reason == "margin_too_small"
    assert ids(res)[:2] == ["P-0001", "P-0002"]


def test_clarification_returns_at_most_five(engine):
    res = engine.search("cable")
    assert res.status == "needs_clarification" and 1 < len(res.candidates) <= 5


def test_confident_spec_query_auto_selects(engine):
    res = engine.search("18 watt led panel")
    assert res.status == "auto_selected" and res.top.id == "P-0032"
    assert 0 < res.confidence <= 1


@pytest.mark.parametrize("query", ["", "   ", "zzzzqqqq", "xylophone"])
def test_no_results(engine, query):
    assert engine.search(query).status == "no_results"


def test_restrict_to_filters_candidates(engine, catalog):
    plumbing = catalog.filter_ids_by_category("Plumbing")
    res = engine.search("cable", restrict_to=plumbing)
    assert all(c.id in plumbing for c in res.candidates)


def test_semantic_only_evidence_never_auto_selects(engine):
    """With w_sem=0.5 and no keyword hit, the best possible score is 0.5 + the
    agreement bonus, below TAU=0.75. Paraphrase matches always ask."""
    cfg = engine.config
    assert cfg.w_sem * 1.0 + cfg.bonus_agree < cfg.tau


def test_ties_are_deterministic(engine):
    assert ids(engine.search("cable")) == ids(engine.search("cable"))


def test_keyword_scorer_only_looks_at_names_and_codes(catalog):
    kw = KeywordScorer(catalog.all())
    assert kw.score("brass")["P-0018"].score == 0.0  # "brass" appears only in the description


# --------------------------------------------------------------------------- async

async def test_asearch_does_not_block_the_event_loop(catalog, monkeypatch):
    """Contrast with test_S2: our async search keeps the loop responsive."""
    rows = catalog.all()
    eng = HybridSearchEngine(rows, semantic=TfidfScorer(rows))
    slow = eng.semantic.score

    def slow_score(q):
        time.sleep(0.3)
        return slow(q)

    monkeypatch.setattr(eng.semantic, "score", slow_score)
    ticks, done = 0, False

    async def ticker():
        nonlocal ticks
        while not done:
            ticks += 1
            await asyncio.sleep(0.01)

    async def search():
        nonlocal done
        res = await eng.asearch("hex bolt m12")
        done = True
        return res

    _, res = await asyncio.gather(ticker(), search())
    assert ticks >= 10, f"only {ticks} ticks: the loop was blocked"
    assert res.top.id in {"P-0001", "P-0002"}


async def test_asearch_matches_sync_search(engine):
    for q in ["hex bolt m12 50", "wd40", "TORQMAX", ""]:
        a, s = await engine.asearch(q), engine.search(q)
        assert (a.status, ids(a)) == (s.status, ids(s))


# --------------------------------------------------------------------------- no evidence

class FlatScorer:
    """Every product equally (and weakly) similar, like an embedding model's
    baseline similarity to an out-of-catalog query."""
    name = "flat"
    min_evidence = 0.30

    def __init__(self, rows, value):
        self._ids, self.value = [r["id"] for r in rows], value

    def score(self, query):
        return {i: self.value for i in self._ids}


@pytest.mark.parametrize("value, status", [(0.25, "no_results"), (0.35, "needs_clarification")])
def test_semantic_only_match_needs_the_scorers_minimum_evidence(catalog, value, status):
    """Regression: with MiniLM, 'banana' (best cosine 0.20) used to become a
    clarification about circuit breakers instead of no_results."""
    rows = catalog.all()
    res = HybridSearchEngine(rows, semantic=FlatScorer(rows, value)).search("banana")
    assert res.status == status
    assert (res.reason == "no_evidence") == (status == "no_results")


def test_keyword_evidence_is_never_discarded_by_the_semantic_floor(catalog):
    rows = catalog.all()
    res = HybridSearchEngine(rows, semantic=FlatScorer(rows, 0.0)).search("CBL-PVC-25")
    assert res.status != "no_results" and res.candidates[0].id == "P-0011"


def test_each_backend_declares_its_own_evidence_floor():
    assert TfidfScorer.min_evidence < 0.30   # TF-IDF cosines run ~3-4x lower than MiniLM's
