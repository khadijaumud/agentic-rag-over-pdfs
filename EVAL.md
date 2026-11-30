# Evaluation report

## Scope and fixed methodology

The evaluation uses the unchanged 16-question dataset at
`starter/data/golden_set.json` and the unchanged scoring section in
`starter/eval.py`. There are 13 answerable questions, 3 unanswerable
questions, and one five-report comparison. The scorer measures answer accuracy,
refusal accuracy, evidence-page coverage (one page tolerance), wall-clock
latency, and the sum of reported estimated USD cost.

The two workflows are materially different:

* **Pipeline baseline:** one hybrid retrieval call, one reranking pass, and one
  Gemini synthesis call.
* **Agent:** a bounded ReAct loop where Gemini chooses search, list-documents,
  read-page, and calculator tools; it can search repeatedly before producing a
  cited answer. Repeated calls, iteration count, and per-turn cost are guarded.

Both use the same SQLite source-of-truth corpus, Qdrant dense index, FTS5 index, reranker settings,
questions, and Gemini model configuration. Retrieval tuning was measured before
the change: top-5 evidence-group recall was 0.625; top-8 was 0.688; top-10
did not improve it. The retained pipeline setting is top-8; the agent uses a
wider top-12 exploratory shortlist with page-level deduplication. A later offline
sweep (experiment 7) found top-10 recovers one more evidence page than top-8; an
end-to-end run with top-10 changed no answer (experiment 8), so top-8 stays.

## Executed artifacts

The original valid real-provider scorecards used `gemini-3.1-flash-lite`:

* [`gemini-agent-final.json`](./runs/gemini-agent-final.json)
* [`gemini-pipeline-final.json`](./runs/gemini-pipeline-final.json)

The comparable same-model run after the grounding changes used
`gemini-flash-lite-latest`:

* [`gemini-latest-agent-grounded.json`](./runs/gemini-latest-agent-grounded.json)
* [`gemini-latest-pipeline.json`](./runs/gemini-latest-pipeline.json)

* [`offline-agent-final.json`](./runs/offline-agent-final.json)
* [`offline-pipeline-final.json`](./runs/offline-pipeline-final.json)

The previous complete paced evaluation, after the shortlist-diversity and
refusal-guard changes, is saved separately:

* [`gemini-agent-complete.json`](./runs/gemini-agent-complete.json)
* [`gemini-pipeline-complete.json`](./runs/gemini-pipeline-complete.json)

The runs of 2026-11-30 use the final code (no citation fallback, untrusted-text
rule in the agent prompt, Gemini retry with backoff):

* [`agent-r1.json`](./runs/agent-r1.json) and [`pipeline-r1.json`](./runs/pipeline-r1.json)
* [`pipeline-topn10.json`](./runs/pipeline-topn10.json) (single change: `RERANK_TOP_N=10`)
* [`retrieval_sweep.json`](./runs/retrieval_sweep.json) (offline top-k and threshold sweep)

Each row contains the question id, answer, citations, latency, estimated cost,
provider/model fields, and prompt/completion token fields. All 16 ids are
present in each file.

| run | answer accuracy | correct refusals | evidence cited | seconds/question | cost |
|---|---:|---:|---:|---:|---:|
| gemini-agent-final | 0.538 | 1.000 | 0.333 | 18.247 | $0.0093 |
| gemini-pipeline-final | 0.462 | 1.000 | 0.583 | 5.982 | $0.0056 |
| gemini-latest-agent-grounded | 0.231 | 0.667 | 0.417 | 14.401 | $0.0115 |
| gemini-latest-pipeline | 0.462 | 1.000 | 0.583 | 3.666 | $0.0057 |
| gemini-stopfix-agent | 0.308 | 1.000 | 0.250 | 14.143 | $0.0086 |
| gemini-stopfix-pipeline | 0.462 | 1.000 | 0.500 | 2.910 | $0.0056 |
| gemini-protocolguard-agent | 0.154 | 0.333 | 0.417 | 22.154 | $0.0119 |
| gemini-protocolguard-pipeline | 0.538 | 1.000 | 0.583 | 3.171 | $0.0056 |
| gemini-retrievalfix-agent | 0.077* | 0.000* | 0.250* | 8.064* | $0.0052* |
| gemini-retrievalfix-pipeline | 0.462 | 1.000 | 0.583 | 2.517 | $0.0056 |
| offline-agent-final | 0.385 | 0.000 | 0.500 | 1.351 | $0.0000 |
| offline-pipeline-final | 0.538 | 0.667 | 0.500 | 1.399 | $0.0000 |
| gemini-agent-complete | 0.538 | 1.000 | 0.583 | 15.068 | $0.0128 |
| gemini-pipeline-complete | 0.538 | 0.667 | 0.667 | 14.934 | $0.0054 |
| agent-r1 | 0.538 | 1.000 | 0.500 | 36.134 | $0.0120 |
| pipeline-r1 | 0.615 | 0.667 | 0.583 | 15.453 | $0.0059 |
| pipeline-topn10 | 0.615 | 0.667 | 0.583 | 4.993 | $0.0059 |

`*` The retrieval-fix agent artifact is incomplete as a provider experiment:
q08-q16 failed with Gemini HTTP 429 `RESOURCE_EXHAUSTED` after the provider
quota was exhausted. Those rows are retained as errors and must not be
interpreted as answer-quality measurements.

The Gemini agent improved answer accuracy over the Gemini baseline by 0.076
and matched its refusal score, but used 1.67x the estimated cost and 3.05x
the latency while citing fewer evidence groups. On this fixed set, the agent
is not an unqualified win: it improved answer correctness but needs better
evidence discipline and more efficient tool use.

The offline rows are retrieval/extractive-fallback measurements only and are
not comparable to provider-backed answer quality.

### Latest complete comparison (2026-11-30, final code)

One run per mode, `gemini-3.1-flash-lite`, 16 questions, 0 error rows. Gemini
503/429 errors occurred during the runs; failed rows were re-asked with
`--resume`, so seconds per question includes retry waits.

| metric | agent | pipeline | agent minus pipeline |
|---|---:|---:|---:|
| answer accuracy | 0.538 (7/13) | 0.615 (8/13) | -0.077 |
| correct refusals | 1.000 (3/3) | 0.667 (2/3) | +0.333 |
| evidence cited | 0.500 | 0.583 | -0.083 |
| seconds/question | 36.134 | 15.453 | +20.681 |
| prompt tokens | 129,838 | 75,669 | +54,169 |
| completion tokens | 7,542 | 893 | +6,649 |
| estimated USD | $0.0120 | $0.0059 | +$0.0061 |

The agent used about 1.7x the prompt tokens, 8.4x the completion tokens, twice
the cost and 2.3x the wall-clock time, with one question fewer answered
correctly. **Is the agent worth it? Not on this evidence.** Its refusal
advantage (3/3 vs 2/3) is one question, and part of it is scorer phrasing (see
the q16 row below). One run per mode cannot separate differences of one
question; earlier pipeline runs ranged from 0.667 to 1.0 on refusals. Latency is dominated by Gemini load: the same pipeline took 3.4 s
per question on its first pass at another hour (see experiment 8).

### Previous complete comparison (before the 2026-11-30 changes)

Both runs used the same `gemini-3.1-flash-lite` model, the same
16-question dataset, and the same SQLite corpus. They completed all 16 rows
with zero evaluator errors.

| metric | agent | pipeline | agent minus pipeline |
|---|---:|---:|---:|
| answer accuracy | 0.538 | 0.538 | 0.000 |
| correct refusals | 1.000 | 0.667 | +0.333 |
| evidence cited | 0.583 | 0.667 | -0.084 |
| seconds/question | 15.068 | 14.934 | +0.134 |
| prompt tokens | 142,540 | 68,599 | +73,941 |
| completion tokens | 7,056 | 859 | +6,197 |
| estimated USD | $0.0128 | $0.0054 | +$0.0074 |

The agent used about 2.08x the prompt tokens, 8.21x the completion tokens,
and 2.37x the estimated cost. It was marginally slower in this run, did not
improve answer accuracy, and cited fewer evidence groups. The agent improved
correct refusals, but under the assignment's accuracy, grounding, latency,
and cost criteria it is not worth the additional expense on this fixed set.

## Improvement experiments

Only experiments 1 and 8 have complete before/after scorecards. Experiment 7 is an
offline measurement; the others were verified by tests or partial runs and say so.

### 1. Structured agent evidence and citation normalization — kept

**Problem observed:** agent search/read observations were sent to Gemini but
were not retained in `all_retrieved_chunks`. When the model omitted a citation,
the final response could not recover the pages it had actually read. The
citation parser also treated strings such as `Westwater Resources, Inc..pdf,
p.16` as part of the filename and produced malformed names ending in
`.pdf.pdf`.

**Change:** search results and exact read-page chunks are now retained as
structured evidence; duplicate retrieval in the same tool execution was
removed; citation parsing supports multiple pages in one bracket and
normalizes repeated extensions. The agent also rejects empty or uncited
non-refusal final responses and asks the model to search/read again.

The same-model healthy-alias run provides the measurable before/after:

| agent run | accuracy | refusals | evidence | seconds/q | cost |
|---|---:|---:|---:|---:|---:|
| before: `gemini-latest-agent` | 0.077 | 0.000 | 0.000 | 4.696 | $0.0024 |
| after: `gemini-latest-agent-grounded` | 0.231 | 0.667 | 0.417 | 14.401 | $0.0115 |

The citation/reliability improvement was kept, despite the cost/latency
increase and the remaining accuracy gap. The run is not evidence that the
agent is better than the pipeline overall.

### 2. Forced-synthesis stopping bug — kept, targeted verification only

The persisted q02 trace showed that when the agent reached its iteration cap,
the final synthesis call still received the tool-calling protocol and returned
another `Action` block. The loop then stored that protocol text as the answer.
The forced-synthesis call now uses an answer-only system prompt, while the
normal multi-step tool loop is unchanged. A parser regression test covers the
boundary between tool calls and final answers.

This fix was verified with unit tests and a real Docker chat smoke test, but a
new 16-question provider-backed scorecard was not run after this change. The
scorecards above therefore remain the latest comparable measurements and are
not silently relabeled as post-fix results.

### 3. Retrieval shortlist measurement — previously kept

Golden evidence-group recall was measured at 0.625 with top-5 and 0.688 with
top-8; top-10 did not improve it. The default shortlist was changed to top-8
for both workflows. This is general retrieval tuning, not a question-specific
rule.

### 4. Generic lexical vocabulary expansion — kept, retrieval-only benefit

The failure audit found that report wording such as “people employed” was not
retrieved for a question using “healthcare professionals”, and leadership and
product questions used related vocabulary absent from the query. Lexical
retrieval now adds small generic synonym sets for workforce, leadership,
product, acquisition, and operating-activity terms. It does not contain
company names or golden answers.

Measured evidence-group recall improved from 11/16 to 12/16 on the fixed
questions. The fresh pipeline scorecard remained 0.462 accuracy and 0.583
evidence, so the change was retained as a retrieval reliability improvement,
not as a claimed end-to-end accuracy gain. q03, q07, q09, and q10 remain
retrieval/coverage weaknesses.

### 5. Agent shortlist diversity and refusal guard — kept after complete rerun

The local retrieval audit showed that several expected pages were present in
the database but were hidden by duplicate chunks on the same page or by the
short agent shortlist. The agent now requests a wider top-12 shortlist and
removes duplicate document/page entries from the observation sent to Gemini.
Its prompt also requires separate document-filtered searches for named
comparisons. Finally, a refusal after a search is not accepted until at least
one exact page has been read, reducing unsupported refusals when search already
found promising evidence.

These general changes are covered by regression tests. The complete rerun is
the `gemini-agent-complete.json` artifact above. It improved the agent's
evidence score relative to the earlier clean agent-final run (0.333 to 0.583)
and preserved 1.000 correct refusals, but did not improve accuracy over the
pipeline and increased total cost.

### 6. Citation passage access, per-call traces, and history budget — kept

The API now exposes `GET /documents/{document}/pages/{page}` for the extracted
passage behind a citation. The web UI's Source panel loads and displays
that passage instead of showing metadata only. Each agent LLM call is recorded
as a trace step with provider, model, prompt tokens, completion tokens, and
estimated cost. Conversation history is capped by both turns and an estimated
token budget. These changes are covered by regression tests and do not alter
the fixed evaluator or scorecards.

### 7. Retrieval sweep: top-k and relevance threshold — measured offline

**Why.** Top-k (8), the threshold (0.05) and chunk size had been picked by hand.
`scripts/measure_retrieval.py` measures them without an LLM
(`runs/retrieval_sweep.json`). For each golden question the hybrid search runs
once with a 12-passage shortlist and no threshold; top-k and threshold are
applied afterwards. *Evidence recall* counts the 12 answerable questions with
annotated evidence whose every evidence group has a returned page (±1 page, as in
`eval.py`). *Refusal* counts the 3 unanswerable questions for which nothing
passes the threshold.

| top-k | recall (threshold 0.05) | passages sent |
|---|---|---|
| 3 | 0.583 (7/12) | 2.56 |
| 5 | 0.583 (7/12) | 4.19 |
| **8 (used)** | 0.667 (8/12) | 6.44 |
| 10 | 0.750 (9/12) | 7.69 |
| 12 | 0.750 (9/12) | 8.69 |

| threshold (top-k 10) | 0.0 | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|
| recall | 0.75 | 0.75 | 0.75 | 0.75 | 0.75 | 0.75 |
| passages sent | 10.0 | 8.25 | 7.69 | 7.38 | 6.62 | 6.31 |
| refusal (nothing returned) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**Findings.** (1) Recall grows up to top-k 10 and stops at 12. (2) 3 of 12
questions have no evidence page in the top 12 at any setting, so a larger k cannot
fix them. (3) The threshold does not change recall up to 0.3 but cuts context
(top-k 10: 10 to 6.3 passages, -37%). (4) **The threshold never emptied a search
for an unanswerable question**, so refusals come only from the model; values above
0.3 were not measured.

**Caveats.** Page-hit recall is not answer correctness. One question is worth
8 recall points. The knee at 10 was read from the same 16 questions. Experiment 3
reported that top-10 did not improve recall; that measurement used another metric
(evidence groups over all 16 questions) before the synonym expansion, and we did
not reconcile the two. Chunk size and the RRF constant were not swept.

### 8. `RERANK_TOP_N` 8 to 10 — not kept

**Change (only this).** `RERANK_TOP_N=10`, single-pass mode, same code and model.
**Hypothesis.** Experiment 7 predicts one more evidence hit (8/12 to 9/12) for
about 20% more context.

| single pass | before: `pipeline-r1` (top-8) | after: `pipeline-topn10` (top-10) |
|---|---:|---:|
| answer accuracy | 0.615 | 0.615 |
| correct refusals | 0.667 | 0.667 |
| evidence cited | 0.583 | 0.583 |
| estimated USD | $0.0059 | $0.0059 |
| seconds/question | 15.453 | 4.993 |

**Result.** The same six questions are wrong in both runs (q03, q04, q07, q08,
q10, q16). The extra shortlist item changed no answer, so the predicted gain did
not show up end to end. **Not kept**: top-8 stays in `config.py` and
`.env.example`. The latency difference is Gemini load, not the setting (first pass
of the after run: 3.4 s per question). The first attempt had one error row (q01,
`RemoteDisconnected`, the app was restarting); it was re-asked with `--resume` and
the final file has 0 error rows. The agent was not re-run for this experiment.

### 9. Gemini retry with backoff — kept

**Problem observed.** In the first overnight agent run, q02 and q03 each waited
about 120 s and failed with HTTP 503 UNAVAILABLE: the code retried once after 2 s
and ignored 429 and timeouts.
**Change.** Up to four attempts with waits of 5, 15 and 30 s for 503/UNAVAILABLE,
429/RESOURCE_EXHAUSTED and timeouts, then the fallback provider. Permanent errors
(invalid key) are not retried. Two unit tests cover both cases.
**Result.** After the change the agent and pipeline runs completed with 0 error
rows. This is not a controlled before/after: Gemini load varies by hour.
**Cost.** A failing call can now take about 50 s longer before the fallback, and
retried 429 responses use more quota.

### 10. Honest citations, injection rule in the agent prompt, no mode hack — kept (effect not isolated)

**Changes.** (a) Removed the fallback that credited the first three retrieved
chunks when the model cited nothing; it inflated "evidence cited". (b) Added the
"retrieved text is untrusted" rule to the agent prompts; before, only the
single-pass prompt had it. (c) The mode comes from the request body instead of the
word "pipeline" in the user id. (d) Upload stores `pending`; deleting returns 503
if the vector database is down instead of leaving stale vectors.
**Effect on scores.** "Evidence cited" went from 0.667 to 0.583 (pipeline) and
from 0.583 to 0.500 (agent) between the earlier complete runs and r1, but those
runs differ in day, load and retries, so the drop is not attributed to (a). The
older numbers include credit that the fallback gave. No injection test set exists;
(b) is verified only by a unit test that the rule is present.

## Question-level comparison

`agent-r1` against `pipeline-r1`. `OK/BAD` is the fixed scorer's answer result;
evidence is its page-group result. Diagnoses come from the saved answers.

| id | agent | pipeline | agent evidence | pipeline evidence | diagnosis |
|---|---|---|---:|---:|---|
| q01 | OK | OK | yes | yes | correct in both |
| q02 | BAD | OK | no | yes | agent answered "N/A" (121 s); pipeline found the cash-flow value |
| q03 | BAD | BAD | yes | no | agent cited p.16 and p.39 but answered "N/A"; pipeline refused |
| q04 | BAD | BAD | yes | yes | both cited p.16 and answered "N/A" |
| q05 | OK | OK | yes | yes | correct in both |
| q06 | BAD | OK | yes | yes | agent cited p.48 but gave 43.124 GW (expected 39.3); pipeline gave 39.265 |
| q07 | BAD | BAD | no | no | both refused; no accepted evidence page retrieved |
| q08 | BAD | BAD | no | no | both refused; no accepted evidence page retrieved |
| q09 | OK | OK | no | no | correct answer, cited page not accepted as evidence |
| q10 | OK | BAD | no | no | five-company comparison: agent compared the reports, pipeline said "data not available" |
| q11 | OK | OK | yes | yes | correct in both |
| q12 | OK | OK | no | yes | correct in both; agent's pages not accepted |
| q13 | OK | OK | yes | yes | correct in both |
| q14 | OK | OK | yes | yes | correct refusal |
| q15 | OK | OK | yes | yes | correct refusal |
| q16 | OK | BAD | yes | yes | unanswerable; both say the report lists no product names, but the scorer's phrase list has no "does not list", so only the agent's wording matched |

Totals: both wrong on q03, q04, q07, q08; agent only right on q10 and q16;
pipeline only right on q02 and q06. The agent helped on the multi-document
question it was built for and lost on two single-document facts. The q16 result
is a scorer-phrasing effect; we did not change prompts to match the scorer.
Four shared failures point at retrieval and extraction, not at the reasoning loop.

## Gemini execution and blocker

The configured Gemini credential was verified with model listing and real
inference. The stale `gemini-flash-lite-latest` alias returned HTTP 404, so
the configuration was corrected to the available `gemini-3.1-flash-lite`
model; the Gemini provider and key were not changed. The prior concurrent run
hit the provider's free-tier limit of 15 generate-content requests per minute
and returned HTTP 429. The latest runs used checkpointing and 20-second pacing;
all 16 rows in both complete files have no errors. The Groq fallback credential
remains invalid (HTTP 401), but no Groq or offline fallback was used in the
complete Gemini scorecards.

The later `gemini-protocolguard-agent` run recorded one real provider failure
on q15: Gemini HTTP 503, “This model is currently experiencing high demand.”
The evaluator preserved that row as an error rather than retrying it silently.
The corresponding pipeline run had 16 successful provider rows. These later
runs are retained as additional experiments and do not replace the earlier
clean scorecards.

The fresh `gemini-retrievalfix-agent` run encountered the provider's quota:
q08-q16 each returned HTTP 429 `RESOURCE_EXHAUSTED` after q01-q07.
At that time the bounded retry handled 503/UNAVAILABLE once and did not retry
quota errors. Since 2026-11-30 (experiment 9) 503, 429 and timeouts get up to
three waits of 5, 15 and 30 s before the fallback. The exact
failed requests and rows remain in
[`gemini-retrievalfix-agent.json`](./runs/archive/gemini-retrievalfix-agent.json).

The evaluator writes each row atomically and supports `--resume`; successful
rows are skipped while error rows are retried. This prevents a quota
interruption from repeating completed provider calls.

## Reproduction

From `agentic-rag-over-pdfs`:

```powershell
python -m pip install -r requirements.txt
python scripts/ingest_starter_corpus.py
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
$env:EVAL_MODE="agent"
python starter/eval.py --label agent-r1 --api http://127.0.0.1:8000 --resume --delay-seconds 20
$env:EVAL_MODE="pipeline"
python starter/eval.py --label pipeline-r1 --api http://127.0.0.1:8000 --resume --delay-seconds 20
# retrieval sweep (needs Qdrant; with Docker run it inside the container)
docker compose exec rag-app python scripts/measure_retrieval.py --out runs/retrieval_sweep.json
```

Set `GEMINI_API_KEY` and `PRIMARY_LLM_MODEL=gemini-3.1-flash-lite` in `.env`.
Use a valid `GROQ_API_KEY` only if fallback coverage is desired. Do not treat
the offline commands or mocked tests as provider-backed evaluation.

## Validation

Executed successfully:

```powershell
python -m pytest -q
python -m compileall -q src scripts tests
docker compose config --quiet
docker version
docker compose up --build -d
docker compose ps
curl http://localhost:8000/health
```

The current regression suite result is 46 passed with two existing FastAPI deprecation
warnings. Tests mock LLM calls where noted in the test module; they do not
prove Gemini quality. Docker Desktop was running, the rebuilt container
reported healthy, and `/health` reported 14 ready documents before and after
the evaluations.

The running-container integration flow used a real Gemini pipeline request for
the RWE capacity question. It returned provider `gemini`, model
`gemini-flash-lite-latest`, citation `[RWE AG.pdf, p.47]`, 437 prompt tokens,
31 completion tokens, and estimated cost `$0.000042`.

Persistence was tested, not inferred from Compose configuration: a PDF was
uploaded and reached `ready` with 240 pages, the container was restarted, and
the PDF remained ready. The 14-document health count was restored after the
temporary test document was deleted. The conversation created by the real
chat request was also present after restart. Container logs showed startup
messages but no `ERROR`, `Traceback`, or `WARNING` lines in the final check.

## Professor requirement checklist

| Requirement | Status | Verification |
|---|---|---|
| Agent tool-calling loop and bounded guards | Implemented and verified | Persisted traces, unit/integration tests |
| PDF upload, background ingestion, statuses | Implemented and verified | Upload reached `ready` in Docker |
| SQLite source of truth and persistent vector rebuild | Implemented and verified | SQLite stores documents/chunks; Qdrant stores 2,867 dense points and `/documents/reindex` rebuilds the index without PDF parsing |
| Hybrid retrieval, reranking, threshold | Implemented and verified | Unit tests and prior measured retrieval experiment |
| Grounded answers, citations, passage opening | Implemented and verified | Real RWE citation and API/UI code paths |
| FastAPI, SSE streaming, health endpoint | Implemented; streaming partial | Agent steps are sent live; the answer text is streamed word by word after generation, not token by token from the model |
| Conversations, budgets, usage, safety, fallback | Implemented; fallback not verified end to end | Persisted conversations, token-bounded history, usage records and a prompt-level injection rule are tested; the Groq key was invalid (HTTP 401) when tested, and Ollama is not in `docker-compose.yml` |
| Web UI and agent trace display | Implemented; UI load checked | Citation source controls, original PDF page links, extracted passages, per-call usage display, and agent timeline are wired to API responses; a full browser citation click requires a browser PDF viewer |
| Docker secrets and named-volume persistence | Implemented and verified | `.dockerignore`, fresh image, upload/restart test |
| Unit/integration tests and traces | Partly implemented | 46 tests passed; every step (tool, arguments, retrieved chunk ids and scores, per-call tokens and cost) is stored in SQLite and shown in the UI; there is no Langfuse or OpenTelemetry |
| Evaluation and before/after scorecards | Implemented; thin | `agent-r1` and `pipeline-r1` have 0 error rows; only experiment 1 and 8 have complete before/after scorecards (8 showed no change); one run per mode, so differences are within noise |
| README and reproducibility instructions | Implemented and verified | Updated with current Docker and evaluation facts |
| OCR, structured table querying, task queue, real authentication | Missing | Explicit project limitations |