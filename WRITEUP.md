# Write-up

## 1. The scoring formula

```
score(p) = 0.5·kw(p) + 0.5·sem(p) + 0.30·[exact code] + 0.20·[exact name] + 0.10·[top-5 in both]
```

- **kw** (names and codes only, as the brief says) is the larger of two signals. The first is *compact containment*: the query and the field reduced to letters and digits, so `wd40` sits inside `WD-40/400ML` and `CBL-PVC-25` equals `CBL-PVC-25 `. The second is *IDF-weighted token coverage*: rare tokens like `pg16` or `m12` count more than `cable`.
- **sem** is cosine similarity over name + code + category + **description**, divided by `max(best cosine, 0.30)`. The description has to count somewhere, because it is the only thing separating P-0017 (nylon) from P-0018 (brass). The 0.30 floor stops a query that matches nothing well from being stretched to look like a perfect match.
- **Exact code ranks first, as a rule rather than a weight.** A code is the merchandising key, while a name is display text and can be legacy junk (P-0042 is *named* TORQMAX; P-0043's *code* is TORQMAX). I first had this as a bigger bonus (0.30 vs 0.20). An exploratory MiniLM run then auto-selected P-0042, because a strong semantic score outweighed a 0.10 gap. No bonus gap is safe against that, so ordering became a rule.

**Decision.** Below `FLOOR=0.20` → no_results. Auto-select needs **both** `score ≥ TAU=0.75` **and** a lead of `DELTA=0.15` over the runner-up. Otherwise → needs_clarification with the top 5. Two hard overrides always ask: a matched code shared by several rows (`SW-2G-13A`/`sw-2g-13a`, and `MCB-63A-C`/`MCB–63A–C`, which are the same code after dash normalisation), and an exact code on one row with an exact name on another.

**Why a margin as well as a threshold.** This catalog is full of twins (bolt vs HD bolt, nylon vs brass gland, MCB vs MCB curve C). Twins *both* score high, so a threshold alone would confidently pick one. "hex bolt m12 50" scores 1.10 vs 1.09 and asks.

**A property I chose on purpose:** with `w_sem=0.5`, a match with no keyword evidence peaks at 0.5 + 0.1 < TAU. **Paraphrase matches never auto-select; they always ask.** "hard hat with vents" puts the right helmet first and lets the user confirm.

**Trade-off accepted.** I set TAU/DELTA so that wrong auto-selects are rare and extra questions are common: B auto-selects 9/20, all correct, and asks on 11. A wrong item on an order costs more than one more question. The cost shows on "brass cable gland pg16". The brass gland ranks first, but "brass" lives only in the description, so keyword scores tie (0.868 each) and the semantic lead, halved by `w_sem`, leaves a 0.058 margin. The agent asks even though the user already said which one. **When auto-select still goes wrong:**
- a query that names only what twins share, when one twin happens to lead by more than 0.15;
- an exact code that points at a junk row;
- an item the catalog does not carry, whose nearest neighbour clears TAU through a spec token (e.g. "18W" on a different product type);
- semantic confusion between related categories (gloves vs goggles are both "protection").

## 2. What I verified about CatalogService, and how

I read `service.py`, then wrote one test per suspicion that asserts the **observed** behaviour (`tests/test_catalog_contract.py`). If the vendor fixes something, that test fails and I know to revisit the workaround.

| # | Finding | Proof |
|---|---|---|
| S1 | `category=` is ignored: it filters a list that is only logged, then searches everything | `search("cable", category="Plumbing")` returns cables |
| S2 | `search_async` is not async: `sleep(0)` then a blocking call on the loop | a 10 ms ticker ticks ≤3 times during a 300 ms search (ours: ≥10) |
| S3 | `legacy` paging snaps the offset to a page start and never runs out | offset 3 == offset 0; offset 500 returns rows |
| S4 | negative offsets are not validated | running it **corrected my own notes**: `offset=-1` returns `[]`, and rows come from the *end* only when offset+limit < 0 |
| S5 | internal dicts returned by reference (`all_products` is a shallow copy) | mutate a result, call again, and the change persists |
| S6 | exact-match bonus uses the raw query: en-dash codes never match `-` | `MCB-63A-C` returns P-0023, never P-0024 |
| S7 | tokenizer keeps `.`, so `6mm` ≠ `6.0mm` | "armoured cable 6mm" returns 4.0mm cable |
| S8 | empty query or `limit≤0` silently returns `[]` | asserted |
| S9 | ties broken by id string | legacy `0090012` sorts first |
| S10 | no length normalisation: long rows win on common words | "rust loosener **can**" → P-0061, a gate valve ("can be substituted") |

Data anomalies are each pinned by a test: en-dash code, trailing space, case-duplicate code, swapped code/name (P-0055), twins that differ only in the description, null prices (P-0053, 0090012) and null stock (P-0008), legacy ids, `Electrical`/`Electricals`, and P-0061 at 3,808 chars.
**Defences:** `CatalogClient` is the only module that touches the service. It returns deep copies, does its own category filtering, never uses `search_async`, and merges `Electricals` into `Electrical` for filtering only. The kit files are vendored byte-for-byte and SHA-256-checked by a test.
**Baseline re-measured: 10/20, matching the brief** (failing names in §3). A dependency finding along the way: `langgraph==1.0.3` accepts any `langgraph-prebuilt<1.1`, but 1.0.9+ cannot be imported with it, so prebuilt is pinned to 1.0.8.

## 3. Eval (`python -m eval.run_eval`, reports in `reports/`)

| run | top-1 | auto-selected (wrong) | failing queries |
|---|---|---|---|
| kit baseline | 10/20 | n/a | armoured cable 6mm, TORQMAX, wd40, elcb, hard hat with vents, rust loosener can, disposable hand protection, fluorescent worker jacket, spike arrestor for switchboard, dynabolt |
| **A** hybrid, TF-IDF semantic | **14/20** | 9 (0) | elcb, hard hat with vents, rust loosener can, disposable hand protection, fluorescent worker jacket, dynabolt |
| **B** = A with MiniLM semantic | **18/20** | 9 (0) | rust loosener can, dynabolt |

**The one change:** the semantic scorer (TF-IDF → `all-MiniLM-L6-v2`), with every weight and threshold identical. The reason, stated before running it: all four failures A shares with the baseline are paraphrases, and TF-IDF can only match words that appear in the text. **Fixed:** elcb, hard hat with vents, disposable hand protection, fluorescent worker jacket. **Broken:** none. `elcb` is fixed by the model's own knowledge that an ELCB is an earth-leakage breaker. I wrote no synonym table, and my only lexicon is generic units (watt→w, amp→a, metre→m).
**Still failing:** `dynabolt` is a brand name the model does not know. `rust loosener can` doesn't bring up "penetrating lubricant" in MiniLM's top 5.

What else the runs show (exploratory, `reports/eval_exploratory.json`):
- **The hybrid beats either half with TF-IDF.** Keyword-only scores 11 and loses the twins. Semantic-only scores 13 and makes a **wrong auto-select** (hand protection → surge protection device).
- **With MiniLM, semantic-only also scores 18/20.** On these 20 queries the keyword half adds no top-1 accuracy. What it adds is guarantees that do not depend on a model: exact codes, and the duplicate-code and code-vs-name rules.
- The bonuses change no top-1 result; they change *how many* results are confident enough to auto-select.

Caveats: 20 queries cannot separate small differences, and I designed against these same 20, so the numbers are optimistic (see §5).

## 4. What stops `add_to_shortlist` taking an invented `product_id`?

Three things, all tested:
1. The id must be in `seen_product_ids`, a reducer-merged list of ids that actually appeared in a tool result in this conversation.
2. It must exist in the catalog.
3. Name and price are looked up by the tool. The model only supplies an id and a quantity, and the reducer keeps the first stored price.

Writing the tests caught a leak in (1): an auto-select recorded all five candidates as "seen" although only one was shown.

**What still gets through:**
- **A real but wrong id from what was shown.** The model maps "the second one" to the wrong option. The middleware's option map makes this less likely but cannot rule it out.
- **Laundering through `get_product_details`.** It accepts any real id (a user may type one) and marks it seen, so a model that invents a *real* id and looks it up first passes the guard.
- **Stale ids.** Seen ids persist for the whole thread, a deliberate usability choice.

So the guard turns "invented id" into "a wrong choice among ids a tool returned". Nothing checks that the choice matches what the *user* meant. Closing that needs a confirmation step, at the cost of an extra turn.

## 5. One thing I'd improve with more time

**A held-out query set, written blind.** Every number above was tuned and measured on the same 20 queries, so I cannot tell how much of 18/20 is generalisation. I'd write ~100 queries without looking at results (or take them from search logs), freeze them, and only then set TAU/DELTA, by plotting wrong-auto-select rate against clarification rate across thresholds.

## The 2,000-character limit

One function (`fit_payload`) enforces it, measured on the exact string LangGraph sends (`json.dumps(..., ensure_ascii=False)`). The order of what goes:
1. the long description is cut at a sentence end and flagged with its original length;
2. descriptions are removed from list items;
3. trailing list items are dropped and counted (`more_items`).

id, code, name, price, uom and stock are never dropped, because they are what people decide on. Shortlist totals are computed before trimming, so they stay correct. If a payload still does not fit, the tool raises instead of sending a broken result. A test runs every tool against every product.

**Assumptions:** quantities are whole units, metres included. The tool table came from an image that does not always load, so I used the brief's text.
**AI use:** I built this with an AI coding assistant. The design decisions, the review of every result, and this write-up are mine.
