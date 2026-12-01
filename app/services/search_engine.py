"""Hybrid product search: keyword + semantic, fused into one ranking.

    score(p) = w_kw * kw(p) + w_sem * sem(p)
             + B_code  * [query == p.code]      (after compact())
             + B_name  * [query == p.name]
             + B_agree * [p in the top-K of BOTH strategies]

kw(p)   in [0,1]  names and codes only (the brief's "keyword" strategy):
                  max(compact containment, IDF-weighted token coverage).
sem(p)  in [0,1]  cosine similarity over name+code+category+description,
                  divided by max(best cosine for this query, SEM_SCALE_FLOOR).
                  The floor stops a query that matches nothing well from being
                  stretched to look like a perfect match.

Ordering: an exact *code* match is ranked first regardless of score. A code
is the merchandising team's key; a name is display text and can be legacy
junk (P-0042 is *named* "TORQMAX"; P-0043's *code* is TORQMAX). A bigger
code bonus would not guarantee this: a strong semantic score on the name
row can outweigh any bonus gap, which is exactly what MiniLM did in an
exploratory run.

Decision (see ``decide``):
    no keyword hit and best raw cosine < scorer.min_evidence -> no_results
    best < FLOOR                              -> no_results
    best matched on a code shared by others   -> needs_clarification
    exact code on one row, exact name on another -> needs_clarification
    best >= TAU and best - second >= DELTA    -> auto_selected
    otherwise                                 -> needs_clarification (top 5)

No LLM is involved, so the eval in ``eval/run_eval.py`` runs this exact code.
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal, Protocol, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.services.normalize import canonical_units, compact, index_tokens, norm_text, tokenize

Product = dict[str, Any]
Status = Literal["auto_selected", "needs_clarification", "no_results"]


# --------------------------------------------------------------------------- config

@dataclass(frozen=True)
class SearchConfig:
    """Every number in the formula, in one place. See WRITEUP.docx, section a."""

    w_kw: float = 0.5
    w_sem: float = 0.5
    bonus_exact_code: float = 0.30   # code is the merchandising key: beats a name hit
    bonus_exact_name: float = 0.20
    bonus_agree: float = 0.10
    agree_top_k: int = 5
    sem_scale_floor: float = 0.30
    tau: float = 0.75                # minimum score to auto-select
    delta: float = 0.15              # minimum lead over the runner-up to auto-select
    floor: float = 0.20              # below this nothing counts as a match
    max_options: int = 5

    def with_changes(self, **changes: Any) -> "SearchConfig":
        return replace(self, **changes)


# --------------------------------------------------------------------------- results

@dataclass(frozen=True)
class Candidate:
    id: str
    score: float
    kw: float
    sem: float
    exact_code: bool = False
    exact_name: bool = False
    agree: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class SearchResult:
    query: str
    status: Status
    reason: str
    candidates: list[Candidate] = field(default_factory=list)

    @property
    def top(self) -> Candidate | None:
        """The chosen/leading product. None on no_results: there, ``candidates``
        holds the best below-floor rows for diagnostics only."""
        if self.status == "no_results" or not self.candidates:
            return None
        return self.candidates[0]

    @property
    def confidence(self) -> float:
        """Top score clipped to [0, 1]. Bonuses can push the raw score past 1."""
        return round(min(1.0, self.top.score), 3) if self.top else 0.0


# --------------------------------------------------------------------------- keyword

@dataclass(frozen=True)
class KeywordMatch:
    score: float
    exact_code: bool
    exact_name: bool


class KeywordScorer:
    """Substring + token matching on product **names and codes** only."""

    MIN_SUBSTRING = 3  # "wd4" is a deliberate fragment; "wd" is noise

    def __init__(self, rows: Sequence[Product]):
        self._ids = [r["id"] for r in rows]
        self._code = [compact(r["code"]) for r in rows]
        self._name = [compact(r["name"]) for r in rows]
        self._tokens = [index_tokens(f'{r["name"]} {r["code"]}') for r in rows]
        df = Counter(t for toks in self._tokens for t in toks)
        n = len(rows)
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self._idf_unknown = math.log(1 + n) + 1.0  # a token no product has is maximally informative

    @staticmethod
    def _containment(cq: str, cf: str) -> float:
        """How well the compacted query and field contain each other, in [0,1]."""
        if not cq or not cf:
            return 0.0
        if cq == cf:
            return 1.0
        if len(cq) >= KeywordScorer.MIN_SUBSTRING and cq in cf:
            return 0.5 + 0.5 * len(cq) / len(cf)
        if len(cf) >= KeywordScorer.MIN_SUBSTRING and cf in cq:
            return 0.5 + 0.5 * len(cf) / len(cq)
        return 0.0

    def _coverage(self, q_tokens: set[str], doc_tokens: set[str]) -> float:
        """Share of the query's information (IDF mass) that the document covers."""
        if not q_tokens:
            return 0.0
        weight = lambda t: self._idf.get(t, self._idf_unknown)  # noqa: E731
        total = sum(weight(t) for t in q_tokens)
        return sum(weight(t) for t in q_tokens & doc_tokens) / total

    def score(self, query: str) -> dict[str, KeywordMatch]:
        cq = compact(query)
        q_tokens = set(tokenize(query))
        out: dict[str, KeywordMatch] = {}
        for i, pid in enumerate(self._ids):
            exact_code = bool(cq) and cq == self._code[i]
            exact_name = bool(cq) and cq == self._name[i]
            contain = max(self._containment(cq, self._code[i]), self._containment(cq, self._name[i]))
            s = max(contain, self._coverage(q_tokens, self._tokens[i]))
            out[pid] = KeywordMatch(s, exact_code, exact_name)
        return out

    def ids_with_code(self, product_id: str) -> list[str]:
        """Every id whose compact code equals this product's (P-0030 / P-0031)."""
        code = self._code[self._ids.index(product_id)]
        return [pid for pid, c in zip(self._ids, self._code) if c and c == code]


# --------------------------------------------------------------------------- semantic

class SemanticScorer(Protocol):
    name: str
    # Below this raw similarity, the best product is not evidence of a match.
    # Per scorer, because scales differ: on out-of-catalog queries ("banana",
    # "laptop") TF-IDF's best cosine is 0.03-0.09, MiniLM's is 0.20-0.39.
    min_evidence: float

    def score(self, query: str) -> dict[str, float]:
        """Raw similarity per product id, in [0, 1]."""


def semantic_text(row: Product) -> str:
    """Name, code, category and description. The description is the only field
    that separates P-0017 (nylon) from P-0018 (brass), so it must count here."""
    raw = f'{row["name"]} {row["code"]} {row["category"]} {row["description"]}'
    return canonical_units(norm_text(raw))


class TfidfScorer:
    """Average of word (1-2 gram) and character (3-5 gram) TF-IDF cosines.

    Character n-grams catch fragments and spelling variants ("wd40" vs "WD-40",
    "galvanised" vs "galvanized"); word n-grams keep whole-word precision.
    ``sublinear_tf`` + L2 normalisation stop a 3,600-character description from
    dominating just by repeating words (the kit's ranker has exactly that bug).
    """

    name = "tfidf"
    min_evidence = 0.10

    def __init__(self, rows: Sequence[Product]):
        self._ids = [r["id"] for r in rows]
        docs = [semantic_text(r) for r in rows]
        self._word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                                     token_pattern=r"[a-z0-9]+")
        self._char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._word_m = self._word.fit_transform(docs)
        self._char_m = self._char.fit_transform(docs)

    def score(self, query: str) -> dict[str, float]:
        q = canonical_units(norm_text(query))
        word = (self._word_m @ self._word.transform([q]).T).toarray().ravel()
        char = (self._char_m @ self._char.transform([q]).T).toarray().ravel()
        return dict(zip(self._ids, (0.5 * word + 0.5 * char).tolist()))


class EmbeddingScorer:
    """Sentence-transformer cosine (all-MiniLM-L6-v2): the default backend.

    Matches paraphrases TF-IDF cannot ("hard hat with vents" -> Safety Helmet
    Vented). TF-IDF remains available for a torch-free install.
    """

    name = "minilm"
    min_evidence = 0.30

    def __init__(self, rows: Sequence[Product], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # heavy, imported lazily

        self._ids = [r["id"] for r in rows]
        self._model = SentenceTransformer(model_name)
        # The code is included on purpose. Without it, "TORQMAX" embeds close to
        # P-0042 (whose *name* is TORQMAX) and far from P-0043 (whose *code* is),
        # and the exploratory run auto-selected the junk legacy row.
        texts = [f'{r["name"]} ({r["code"]}). {r["category"]}. {r["description"]}' for r in rows]
        self._emb = self._model.encode(texts, normalize_embeddings=True)

    def score(self, query: str) -> dict[str, float]:
        q = self._model.encode([query], normalize_embeddings=True)[0]
        return dict(zip(self._ids, np.clip(self._emb @ q, 0.0, 1.0).tolist()))


SEMANTIC_BACKENDS = ("minilm", "tfidf")


def make_semantic_scorer(backend: str, rows: Sequence[Product]) -> SemanticScorer:
    """Explicit choice, no silent fallback: a missing dependency is an error,
    not a quietly different search quality."""
    if backend == "tfidf":
        return TfidfScorer(rows)
    if backend == "minilm":
        try:
            return EmbeddingScorer(rows)
        except ImportError as exc:
            raise RuntimeError(
                "SEMANTIC_BACKEND=minilm needs sentence-transformers (see README). "
                "Set SEMANTIC_BACKEND=tfidf for the lightweight backend."
            ) from exc
    raise ValueError(f"unknown semantic backend {backend!r}; choose one of {SEMANTIC_BACKENDS}")


# --------------------------------------------------------------------------- engine

class HybridSearchEngine:
    def __init__(self, rows: Sequence[Product], *, config: SearchConfig | None = None,
                 semantic: SemanticScorer | None = None):
        self.config = config or SearchConfig()
        self._ids = [r["id"] for r in rows]
        self.keyword = KeywordScorer(rows)
        self.semantic = semantic or TfidfScorer(rows)

    def with_config(self, config: SearchConfig) -> "HybridSearchEngine":
        """Same fitted scorers, different formula numbers (cheap; used by the eval)."""
        clone = object.__new__(HybridSearchEngine)
        clone.__dict__.update(self.__dict__, config=config)
        return clone

    # -- public API --------------------------------------------------------

    def search(self, query: str, *, restrict_to: set[str] | None = None) -> SearchResult:
        if not query or not query.strip():
            return SearchResult(query or "", "no_results", "empty_query")
        return self._fuse(query, self.keyword.score(query), self.semantic.score(query), restrict_to)

    async def asearch(self, query: str, *, restrict_to: set[str] | None = None) -> SearchResult:
        """Genuinely async: both strategies run in worker threads, concurrently,
        so the event loop is never blocked (unlike CatalogService.search_async)."""
        if not query or not query.strip():
            return SearchResult(query or "", "no_results", "empty_query")
        kw, sem = await asyncio.gather(
            asyncio.to_thread(self.keyword.score, query),
            asyncio.to_thread(self.semantic.score, query),
        )
        return self._fuse(query, kw, sem, restrict_to)

    # -- fusion --------------------------------------------------------------

    def _fuse(self, query: str, kw: dict[str, KeywordMatch], sem_raw: dict[str, float],
              restrict_to: set[str] | None) -> SearchResult:
        c = self.config
        ids = [i for i in self._ids if restrict_to is None or i in restrict_to]
        if not ids:
            return SearchResult(query, "no_results", "empty_candidate_set")

        sem_div = max(max(sem_raw[i] for i in ids), c.sem_scale_floor)
        sem = {i: sem_raw[i] / sem_div for i in ids}

        top_kw = set(sorted((i for i in ids if kw[i].score > 0), key=lambda i: -kw[i].score)[: c.agree_top_k])
        top_sem = set(sorted((i for i in ids if sem[i] > 0), key=lambda i: -sem[i])[: c.agree_top_k])

        cands = []
        for i in ids:
            m, agree = kw[i], i in top_kw and i in top_sem
            score = (c.w_kw * m.score + c.w_sem * sem[i]
                     + c.bonus_exact_code * m.exact_code
                     + c.bonus_exact_name * m.exact_name
                     + c.bonus_agree * agree)
            cands.append(Candidate(i, score, m.score, sem[i], m.exact_code, m.exact_name, agree))
        # Exact code hits first (a rule, not a weight: see module docstring),
        # then score; ties go to stronger keyword evidence, then id.
        cands.sort(key=lambda x: (not x.exact_code, -x.score, -x.kw, x.id))
        # No evidence at all: no keyword hit, and no product even a decent
        # semantic match. Without this, an embedding model (which gives most
        # text ~0.2-0.4 similarity to something) turns "banana" into a
        # clarification about circuit breakers instead of no_results.
        if not any(x.kw > 0 for x in cands) and max(sem_raw[i] for i in ids) < self.semantic.min_evidence:
            return SearchResult(query, "no_results", "no_evidence", cands[:3])
        return self.decide(query, cands)

    def decide(self, query: str, ranked: list[Candidate]) -> SearchResult:
        c = self.config
        viable = [x for x in ranked if x.score >= c.floor][: c.max_options]
        if not viable:
            return SearchResult(query, "no_results", "below_floor", ranked[:3])

        best = viable[0]
        runner_up = max((x.score for x in ranked[1:]), default=0.0)
        if best.exact_code and len(self.keyword.ids_with_code(best.id)) > 1:
            twins = set(self.keyword.ids_with_code(best.id))
            opts = [x for x in ranked if x.id in twins] + [x for x in viable if x.id not in twins]
            return SearchResult(query, "needs_clarification", "duplicate_code", opts[: c.max_options])
        if best.exact_code and any(x.exact_name for x in viable[1:]):
            return SearchResult(query, "needs_clarification", "code_name_conflict", viable)
        if best.score < c.tau:
            return SearchResult(query, "needs_clarification", "below_tau", viable)
        if best.score - runner_up < c.delta:
            return SearchResult(query, "needs_clarification", "margin_too_small", viable)
        return SearchResult(query, "auto_selected", "confident", viable)
