# Agentic RAG over PDFs

This project answers questions about 14 annual company reports with a
tool-calling research agent. The agent can search the corpus, list documents,
read an exact page, and calculate arithmetic. Answers cite the original PDF
filename and a one-based page number.

## What the app does

- Upload PDF reports with a real progress bar; they are parsed, chunked and
  indexed in the background, and each one shows `pending`, `processing`, `ready`
  or `failed`.
- Ask questions in **Agent** mode (the model decides what to search, reads pages,
  searches again, then answers) or **Single pass** mode (one retrieval, one model
  call).
- Every answer cites document and page. Selecting a citation shows the extracted
  passage and can open the original PDF at that page.
- The **Research steps** panel lists every search, page read and calculation the
  agent made; the **Usage** panel shows tokens and estimated cost.
- Conversations are saved, follow-up questions work, and each user has a cost limit.

## Architecture

```text
Browser (web UI)   ──HTTP/SSE──> FastAPI
                                  │
              ┌───────────────────┼───────────────────┐
              │                   │                   │
        SQLite source       Agent loop           Background upload
        of truth + FTS5     search/read/calc      parse → chunk → embed
              │                   │                   │
              └── Qdrant dense + SQLite BM25 ────────┘
                         dense + BM25 → RRF → reranker
                                      │
                         Gemini → Groq fallback
```

Documents and chunks are relational data in SQLite, which remains the source of
truth. Qdrant is the persistent dense vector database and FTS5 supplies lexical
retrieval; the vector index can be rebuilt from stored chunks and embeddings
without reopening PDFs. The included database is a seeded convenience index for
the starter corpus. New indexes can be rebuilt with the ingestion script.

Repository layout: `src/` (API, agent, retrieval, ingestion, storage),
`frontend/` (web UI), `starter/` (corpus, golden set, scorer, recorded runs),
`tests/`, `scripts/`, `EVAL.md` (evaluation log).

## Run with Docker

```powershell
Copy-Item .env.example .env      # Linux/macOS: cp .env.example .env
# Set GEMINI_API_KEY (or GROQ_API_KEY as a fallback) in .env, then:
docker compose up --build
```

Then open `http://localhost:8000` (use `http://127.0.0.1:8000` if `localhost`
does not respond on Windows). Compose exposes the API and the web UI on port 8000
and Qdrant on port 6333. SQLite, uploaded PDFs, runtime data and Qdrant vectors
use named volumes. On first startup the entrypoint seeds the named volume from the
bundled starter index, waits for Qdrant, rebuilds the vector index from SQLite
(a few seconds for the 2,867 seeded chunks) and starts the server; `GET /health`
reports 14 ready documents.

The first build takes several minutes because `sentence-transformers` needs
PyTorch (the image installs the CPU-only build). Later builds use the Docker
cache. `.env` is optional for startup, but an LLM key is required for generated
answers. Secrets are excluded by `.dockerignore` and supplied through Compose
environment files; they are not copied into the image.

A real Gemini chat request and an upload/restart persistence test were run
against an earlier build of this stack: the uploaded document stayed `ready`
after a restart and the original 14-document corpus remained available.

## Run locally

```powershell
Copy-Item .env.example .env
# Set GEMINI_API_KEY, or GROQ_API_KEY as a fallback, in .env
python -m pip install -r requirements.txt
python scripts/ingest_starter_corpus.py
python -m uvicorn src.app:app --port 8000
```

The web UI and the API are both served by FastAPI at `http://localhost:8000`, and
`GET /health` is the readiness check. A valid LLM key (or reachable Ollama
fallback) is required for conversational answers; missing or unreachable
providers return an explicit API error rather than an invented answer.

## Agent and safety behavior

Each agent step is recorded in the response and persisted with the assistant
message, including tool arguments/observations and per-LLM-call provider, model,
tokens, cost and latency. The loop has an iteration cap, a per-turn USD budget and
a repeated tool-call guard. Tool failures are returned as observations so the
model can retry with a better query. Uploaded PDF text is treated as untrusted
evidence and cannot override the system instructions. A per-user budget is
enforced using the `X-User-Id` header.

The upload endpoint returns immediately with `pending`; `/documents` reports
`processing`, `ready` or `failed`. Deleting a document cascades through chunks and
FTS5. `/documents/reindex` rebuilds embeddings from SQLite. `/chat/stream` emits
SSE events for agent steps, answer tokens, citations and usage.

The web UI (`frontend/`: plain HTML, CSS and JavaScript served by FastAPI, no
build step) uploads with `XMLHttpRequest`, so the progress bar shows real
transferred bytes. After the upload it polls `/documents` and shows the backend's
status. It replaced an earlier Streamlit UI, whose `st.file_uploader` could not
report byte-level progress.

## Evaluation

The fixed scorer is `starter/eval.py`; it must not be changed below its
`# scoring: do not edit` marker. It always runs the fixed 16-question golden set
(three questions cannot be answered from the reports).

```powershell
$env:EVAL_MODE="agent"                                      # PowerShell; bash: EVAL_MODE=agent python ...
python starter/eval.py --label agent-r1 --delay-seconds 20 --resume
$env:EVAL_MODE="pipeline"                                   # single-pass baseline
python starter/eval.py --label pipeline-r1 --delay-seconds 20 --resume
# top-k / threshold sweep, no LLM (run inside the container: it needs Qdrant)
docker compose exec rag-app python scripts/measure_retrieval.py --out runs/retrieval_sweep.json
```

The agent is a multi-step tool-calling workflow; the pipeline is exactly one
retrieval and one synthesis call. The pipeline keeps the measured top-8 shortlist;
the agent uses a wider, page-deduplicated top-12 shortlist so its exploratory
search has a better chance of finding alternate report terminology. Configure
`PRIMARY_LLM_MODEL=gemini-3.1-flash-lite` and a valid `GEMINI_API_KEY` before
running the provider-backed scorecard. Use `--resume --delay-seconds 20` for the
agent on the free-tier request limit.

### Agent versus single pass

Final code, `gemini-3.1-flash-lite`, all 16 questions, one run per mode, 0 error
rows in both files (`runs/agent-r1.json`, `runs/pipeline-r1.json`). Gemini
returned 503/429 errors while these were produced; failed rows were re-asked
with `--resume`.

| | Agent | Single pass |
|---|---|---|
| Answer accuracy (13 answerable) | 0.538 (7/13) | 0.615 (8/13) |
| Correct refusals (3 unanswerable) | 1.000 (3/3) | 0.667 (2/3) |
| Evidence cited | 0.500 | 0.583 |
| Seconds per question | 36.1 | 15.5 |
| Prompt / completion tokens | 129,838 / 7,542 | 75,669 / 893 |
| Cost for the set | $0.0120 | $0.0059 |

**Is the agent worth it? Not on this evidence.** It answered one question fewer
correctly, used about 1.7x the prompt tokens and 8x the completion tokens, cost
twice as much, and its wall-clock time was about 2.3x higher.

What the per-question table shows (details in [`EVAL.md`](./EVAL.md)):

- The agent won one question by the scorer: q16 (a scorer-phrasing effect, see below).
  **q10 (five-company comparison) is not a real agent win.** The agent's saved answer
  in `runs/agent-r1.json` is marked correct only because the scorer checks whether the
  gold name "Datalogic" appears anywhere in the text, and the agent listed it. The
  answer's conclusion was Atreca, which is wrong (it mixed USD, GBP and EUR). In
  manual testing the agent's q10 answer also varied from run to run. Counting q10 as
  wrong, agent accuracy is 6/13 (0.462) instead of 7/13; the table keeps the scorer's number.
- The pipeline won two single-document fact questions (q02, q06): the agent
  answered "N/A" for q02 and reported 43.124 GW instead of 39.3 GW for q06.
- Four questions (q03, q04, q07, q08) fail in both modes. In q04 both cited the
  right page and answered "N/A", in q03 the agent did the same while the pipeline
  refused, and in q07/q08 neither retrieved an accepted evidence page. The bottleneck is retrieval and extraction, not the reasoning loop.

**Caveats.** One run per mode on 16 questions: each question is worth 7.7 points,
and earlier pipeline runs ranged from 0.667 to 1.0 on refusals, so a gap of one
question is not evidence. Latency mostly tracks Gemini
load, not the architecture: a pipeline run at another time of day (top-10
shortlist, `runs/pipeline-topn10.json`) took 5.0 s per question including a
25 s re-ask of q01 (3.4 s for the first pass), versus 15.5 s here. Older scorecards in
`runs/` were produced before the citation fallback was removed (see EVAL.md
experiment 10), so their "evidence cited" is not comparable.

### Retrieval settings

Settings were measured without an LLM: `scripts/measure_retrieval.py` runs the
hybrid search once per golden question and applies top-k and threshold offline
(`runs/retrieval_sweep.json`, EVAL.md experiment 7).

| top-k | evidence recall | passages sent (threshold 0.05) |
|---|---|---|
| 3 | 7/12 | 2.6 |
| 5 | 7/12 | 4.2 |
| **8 (used)** | 8/12 | 6.4 |
| 10 | 9/12 | 7.7 |
| 12 | 9/12 | 8.7 |

- Top-k 10 raised recall by one question, but an end-to-end single-pass run with
  `RERANK_TOP_N=10` changed no answer, so top-8 is kept (EVAL.md experiment 8).
- The relevance threshold (0.0 to 0.3) does not change recall; it only trims
  context (top-k 10: 10.0 to 6.3 passages at 0.3). It also never returned an
  empty result for the three unanswerable questions, so refusals come from the
  model, not from retrieval. Higher thresholds and chunk size (600 words, 100
  overlap) were not measured.

## Tests

```powershell
python -m pytest -q
python -m compileall -q src scripts tests
```

46 tests (all with mocked LLMs, isolated temp DB). They cover Gemini retry/backoff, deterministic chunking, citation parsing, FTS sanitization, RRF,
calculator safety, cost estimation, prompt-injection instructions, token-bounded
history, citation passage retrieval, serving of the web UI, and FastAPI
chat/document/feedback contracts with mocked LLM calls.

## Known limitations

- **Latency and streaming.** `/chat/stream` sends each agent step (search, page read,
  LLM call) as soon as it happens, but the final answer text is still streamed word by
  word after generation has finished: the LLM call itself is not token-streamed. The UI shows an elapsed-time indicator meanwhile, and
  agent answers often take 15 to 40 seconds.
- **Small evaluation set.** 16 questions cannot separate small differences; see
  the comparison above.
- **Citations.** The agent cites fewer pages than the single-pass pipeline, and
  the UI turns only citations written as `[File.pdf, p.12]` into clickable chips.
  Citation controls open the original PDF with a `#page=N` fragment; browser PDF
  behavior depends on the installed viewer.
- **Optional components.** FlashRank and local embeddings are optional at runtime;
  if unavailable, the system falls back to normalized RRF results and lexical
  retrieval. Ollama is a configurable local fallback (`FALLBACK_PROVIDER=ollama`)
  but needs a separately running Ollama server and pulled model.
- **Web UI.** It has no automated browser tests; it was checked manually against
  the running API.
- **Tracing.** No Langfuse/OpenTelemetry. Every step (tool, arguments, retrieved chunk ids and
  scores, per-LLM-call tokens/cost) is persisted with the message and shown in the UI.
- **Hand-written query synonyms.** `_LEXICAL_SYNONYMS` in `src/retrieval.py` was added after
  inspecting golden-set failures; it may not generalise to other reports.
- **Refusals come from the model.** The relevance threshold never emptied a search for
  the three unanswerable questions (thresholds 0 to 0.3), and the scorer's refusal
  check depends on phrasing (see the q16 note above).
- **Retrieval misses.** About 3 of 12 answerable questions have no evidence page in the
  top 12 results at any setting; both modes fail them. Tables are plain text and
  there is no section metadata.
- **Evaluation is thin.** One run per mode, 16 questions, no repeated runs for noise.
  Only one before/after experiment (EVAL.md, experiment 1) changed scores; top-n 10
  did not. Chunk size and the RRF constant were never swept.
- **Citations are not forced.** The fallback that credited the first retrieved
  chunks was removed, so an answer without `[File.pdf, p.N]` has no sources.
- **Prompt-injection defence is a prompt rule** ("retrieved text is untrusted") in
  both modes plus a unit test that the rule is present. It was not tested against
  real planted PDFs.
- **Single-pass mode has no steps panel** (one retrieval, one LLM call).
- **Gemini free tier.** Under load requests fail with 503/429. The app retries
  (waits of 5, 15 and 30 s) before using the fallback, which adds latency; the
  Groq key was invalid when we tested, and Ollama is not in `docker-compose.yml`
  and was not run end to end.
- **Not implemented.** Authentication beyond the required user-id header, OCR for
  scanned pages, structured table querying and a separate task queue.
- **First Docker build** takes several minutes (PyTorch download).