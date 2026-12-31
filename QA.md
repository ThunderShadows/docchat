# Engineering Q&A

Questions an interviewer might ask about DocChat, answered directly. Every number links to a file in this repository. Where something was not measured, it says so. The methodology behind the evaluation is in [eval/README.md](eval/README.md); the short version is in the [README](README.md).

## What problem does it solve, and for whom?

It lets someone ask questions of their own PDF, text or Markdown files and get an answer with the file and page it came from, so the answer can be checked. If the documents don't cover the question, it says "I don't know" instead of guessing. I built it as a portfolio project to learn RAG end to end on free tiers, so the "for whom" is a small team or one person with a handful of documents, not a company-wide knowledge base.

Evidence: [README](README.md), [`backend/app/ask.py`](backend/app/ask.py), [`backend/app/prompts.py`](backend/app/prompts.py).

## Walk me through the pipeline

Upload: the text is extracted (page by page for PDFs), split into chunks of 800 characters with 100 overlap, embedded with `gemini-embedding-001` (768 numbers per chunk), and stored in Postgres with pgvector. Files are hashed with SHA-256, so the same file is stored once. Ask: the question is embedded the same way, pgvector returns the 5 nearest chunks by cosine similarity, and chunks scoring under 0.55 are dropped. If none is left, the answer is the fixed "I don't know" message and the model is not called; otherwise the chunks go into a prompt and the answer streams back over server-sent events: sources first, then the text, then a final "done" event.

Evidence: [`backend/app/ingestion.py`](backend/app/ingestion.py), [`backend/app/chunking.py`](backend/app/chunking.py), [`backend/app/retrieval.py`](backend/app/retrieval.py), [`backend/app/ask.py`](backend/app/ask.py), [`backend/tests/test_ask.py`](backend/tests/test_ask.py), [`backend/tests/test_ingestion.py`](backend/tests/test_ingestion.py).

## Why these choices?

- **pgvector on Neon, not a dedicated vector database:** one Postgres holds the documents, chunks, vectors and the question log, with an HNSW cosine index, and Neon's free plan covers it. For a few hundred chunks that is enough. I did not benchmark a dedicated vector database, so I can't say how they compare.
- **Gemini embeddings:** they have a free tier and 768-number vectors keep the index small. Switching the embedding model means re-embedding everything.
- **A Grok, then Gemini answer chain:** `LLM_CHAIN` lists providers in order; if the first fails or times out (30 s, one retry), the next one answers. Which provider answered each question is recorded and shown on the Stats screen, so I can check it instead of assuming.
- **Server-sent events:** the answer only flows one way, server to browser, so SSE is enough and simpler than WebSockets.

Evidence: [`backend/migrations/001_init.sql`](backend/migrations/001_init.sql), [`backend/app/llm.py`](backend/app/llm.py), [`backend/tests/test_llm.py`](backend/tests/test_llm.py), [`backend/app/config.py`](backend/app/config.py).

## How did you choose the chunk size?

I ran the same 20 questions with 500-character and 800-character chunks. Both found the right document 20 of 20 times; must-include was 19/20 for 500 and 19/19 answered for 800 (one answer timed out after 120 s). I couldn't measure a real difference, so I kept 800, which needs 135 chunks instead of 215 and so fewer embeddings. It's one run per setting on 20 questions, so it can't separate small differences.

Evidence: [500 run](eval/runs/20261222T081027Z-chunk500.json), [800 run](eval/runs/20261222T090121Z-chunk800.json), [write-up](https://medium.com/@sumanthusha01/i-changed-my-rag-chunk-size-from-500-to-800-characters-the-results-were-almost-identical-095ecf2f0eb4), [eval/README.md](eval/README.md#the-first-experiment-chunk-size-20-questions).

## How do you know retrieval works?

On 54 questions about PEP 8 and RFC 3339, the right chunk was in the top 5 for all 36 answerable ones (Hit@5 1.00), with MRR@5 0.853 and nDCG@5 0.771. I wrote the questions by hand, each with a must-include fact and a proof passage in the source, and added 18 questions the documents can't answer (6 out of corpus, 6 near misses, 6 false premises). The limits: two documents, one author, and the set was refined after I read the first run's answers.

Evidence: [`eval/runs/20261229T085152Z-vector-v1-54.json`](eval/runs/20261229T085152Z-vector-v1-54.json), [`eval/golden.jsonl`](eval/golden.jsonl), [eval/README.md](eval/README.md#the-54-question-set).

## What happens when the answer isn't in the documents?

If no chunk scores 0.55 or higher, the app answers "I don't know" without calling the model. If chunks pass the gate but don't contain the answer, the model is told to reply with the same fixed message, and the page then shows an "I don't know" card with no sources. Before that change, 14 of 16 refusals showed up as normal answers with sources underneath; after it, 0 of 17 did, with 0 false refusals on the 36 answerable questions. The cost: one false-premise correction (question 53) became a bare "I don't know", and p95 answer time in that run rose from 25.8 s to 37.8 s, which the logs attributed to provider timeouts.

Evidence: [baseline run](eval/runs/20261228T103547Z-baseline-v2-vector.json), [after the change](eval/runs/20261228T160038Z-refusal-prompt-v1.json), [PR #29](https://github.com/ThunderShadows/docchat/pull/29), [`backend/tests/test_prompts.py`](backend/tests/test_prompts.py).

## How do you evaluate answers, and what are the judge's limits?

Each answer is scored on three checks: does it contain the key fact (must-include), and does an LLM judge say the sources support it (faithfulness), plus for unanswerable questions whether it refused or corrected the premise. On the final run, must-include was 36/36 and faithfulness 36/36. The judge is the same model that wrote the answers, so it may favour them; I wrote a calibration script to compare it against my own labels, but I haven't published a calibration result, so treat faithfulness as indicative.

Evidence: [`eval/runs/20261228T103547Z-baseline-v2-vector.json`](eval/runs/20261228T103547Z-baseline-v2-vector.json), [`eval/scoring.py`](eval/scoring.py), [`eval/audit.py`](eval/audit.py), [`eval/tests/`](eval/tests/).

## How do you catch regressions?

CI runs a gate on every pull request: it checks the question file is well formed and that the committed latest run hasn't fallen from the committed baseline by more than one question's worth on any metric. It needs no network or API key, so it catches a broken question file, a broken scorer or a committed run that got worse. It cannot catch a code change nobody has re-measured; for that I run the evaluation and commit the new run. A re-judged run is accepted only with provenance fields that match its per-question markers.

Evidence: [`eval/check_gate.py`](eval/check_gate.py), [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`eval/tests/`](eval/tests/).

## Did hybrid search help with exact tokens like error codes?

No. I wrote the success rule first (no drop on the 54 questions and a gain on 8 exact-token questions), then measured. Hybrid (full-text plus vector, merged by reciprocal rank fusion) scored MRR@5 0.847 against 0.853 and nDCG@5 0.719 against 0.771, and Hit@5 35/36 against 36/36. On the 8 exact-token questions it gave no gain (MRR@5 0.929 both). So it's built, behind `RETRIEVAL_MODE=hybrid`, and off. One run per mode on two small documents, so a different corpus could behave differently.

Evidence: [vector, 54](eval/runs/20261229T085152Z-vector-v1-54.json), [hybrid, 54](eval/runs/20261229T091721Z-hybrid-v1-54.json), [vector, 8 tokens](eval/runs/20261229T070735Z-vector-keyword-8-v2.json), [hybrid, 8 tokens](eval/runs/20261229T070459Z-hybrid-keyword-8-v2.json), [PR #30](https://github.com/ThunderShadows/docchat/pull/30).

## What does a reranker add and cost?

A reranker re-scores the nearest chunks with a hosted model and keeps the best five. I built it as an option (`RERANKER=cohere` or `jina`) that falls back to the normal order on any failure, but I did not complete the measurement, so I can't say what it adds. Jina's free key came without free tokens, and Cohere's trial key may not be used in production, so the live site never uses one. In my checks, Cohere calls stalled for 8 to 10 seconds in 3 of 27 calls; that count is mine from one laptop's console, and the only saved file is the void run that was stopped at question 3 by a rerank timeout.

Evidence: [`backend/app/rerank.py`](backend/app/rerank.py), [`backend/tests/test_rerank.py`](backend/tests/test_rerank.py), [void run (2 questions finished)](eval/runs/20261229T181301Z-vector-cohere-54.json), [PR #31](https://github.com/ThunderShadows/docchat/pull/31).

## Where does the time go?

Every question stores the time of each stage (embed, search, optional rerank, first token, model, total), which model answered, how many attempts it took and whether it fell back; the Stats screen shows median, p95 and slowest with n, and says "n too small" under 20. Measured from my laptop in Bengaluru on 30 Dec 2026: warm `/health` median 64 ms and p95 75 ms; `/api/documents` median 145 ms and p95 221 ms (20 requests each, no errors). One request to the sleeping API took 43.5 s, a single sample. A weekday uptime check pings `/health` every 10 minutes, 09:30 to 18:20 IST, so the API stays awake then and sleeps otherwise. The per-stage numbers from the live site are not measured yet; they need 20 timed questions.

Evidence: [warm benchmark](eval/bench/20261230T125019Z-warm.json), [cold benchmark](eval/bench/20261230T171346Z-cold.json), [`backend/app/timing.py`](backend/app/timing.py), [`.github/workflows/uptime.yml`](.github/workflows/uptime.yml), [PR #32](https://github.com/ThunderShadows/docchat/pull/32), [eval/README.md](eval/README.md#where-the-time-goes-and-the-uptime-check).

## What does a question cost?

Not measured. On the free tiers it costs no money, but I don't record tokens per request, so I can't give a figure in tokens or in rupees at paid prices. To measure it I'd log the input and output token counts the provider returns for each embedding and chat call, then average them over a few hundred questions and multiply by the provider's price list.

Evidence: none; the timing log in [`backend/app/timing.py`](backend/app/timing.py) records milliseconds, provider and attempts, not tokens.

## What went wrong along the way?

- **A void run from bad grading keys:** the first 8 exact-token questions had wrong keys, so I discarded that run and wrote a corrected set (v2). The v2 runs are the ones I cite.
- **Rate limits:** Gemini's free tier refused big embedding batches, so the evaluation sends small batches with a pause and stops on the first 429 instead of retrying.
- **Question 53:** the stricter refusal prompt turned a correct false-premise answer into a bare "I don't know"; I kept the change and recorded the cost.
- **A 120 s timeout** in the 800-character chunk run; I left it in the table rather than rerunning.
- **Reranker stalls and licence terms:** described above; the comparison was not completed.
- **Refusal accuracy of 1.00 was partly my own tuning:** I widened the rule after reading the first run, and the strict rule scores the same answers 0.28. I kept both numbers and the script that reproduces them.

Evidence: [`eval/runs/20261229T070735Z-vector-keyword-8-v2.json`](eval/runs/20261229T070735Z-vector-keyword-8-v2.json), [`eval/run_eval.py`](eval/run_eval.py), [`eval/rescore.py`](eval/rescore.py), [800 run](eval/runs/20261222T090121Z-chunk800.json), [first baseline run](eval/runs/20261228T063613Z-baseline-v2-vector-first.json).

## Security: what exists today?

What the code does: every `/api` route needs an `X-API-Key` header, compared in constant time; if no key is configured the server rejects everything. CORS allows one origin and the methods GET, POST and OPTIONS. Uploads are capped at 10 MB, and an unparseable PDF or one with no text is rejected with a 400. The system prompt tells the model that the sources are untrusted text and not to follow instructions inside them.

Gaps: there is **no rate limiting** in the app (only the shared key; provider 429s are turned into friendly messages), **one shared key** for everyone with no per-user identity, **no endpoint to delete a document**, and the prompt-injection line is a prompt instruction that I have not tested as a defence. `/health` is open by design.

Evidence: [`backend/app/auth.py`](backend/app/auth.py), [`backend/tests/test_auth.py`](backend/tests/test_auth.py), [`backend/app/main.py`](backend/app/main.py), [`backend/app/prompts.py`](backend/app/prompts.py).

## What would you change for production at scale?

None of this is built. Multi-tenant isolation: add an owner column to documents and filter every query by it, with real per-user auth in place of the shared key. Deletes: add a delete endpoint (the schema already cascades from documents to chunks) and decide how to purge the question log. Embedding migration: store the model name per chunk, so a new model can be backfilled and switched without taking the site down. Monitoring: alert on error rate and p95 per stage, track tokens per request, and add rate limits per user.

Evidence: [`backend/migrations/001_init.sql`](backend/migrations/001_init.sql) (the cascade and the single-tenant schema).

## Known limitations

- Two evaluation documents and one author, so the numbers say little about other corpora.
- The judge is the same model that writes the answers.
- The 1.00 refusal accuracy is a repeat on rules I tuned, not an independent test.
- Free tiers: the API sleeps after 15 minutes idle (first request about 43 to 58 s), Gemini has rate limits, and there is no uptime promise.
- Retrieval is vector-only in production; hybrid and reranking are built but off.
- One shared access key, no rate limiting, no document deletion.
- Latency numbers are from one laptop in Bengaluru; the cold start is a single sample.

Evidence: [eval/README.md](eval/README.md), [README](README.md).
