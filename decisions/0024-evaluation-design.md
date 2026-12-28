# 0024. Evaluation: two public documents, LLM-judge faithfulness, alternative-aware must-include, one JSON per run

- **Status:** Accepted (2026-12-21)
- **Date:** 2026-12-18 proposed, 2026-12-21 accepted (Asia/Calcutta)
- **Notion task:** Evaluation: golden set and run_eval.py (Order 21)
- **Decided by:** Sumanth (took the recommendations for all four decisions)

## Context
Done when: `eval/golden.jsonl` has 20 questions on public documents; `eval/run_eval.py` prints hit rate @5, must-include rate and faithfulness; two runs (chunk size 500 and 800) are saved with an explanation of the difference. This is the project's "measure quality" evidence: README numbers and resume bullets must come from these saved runs (honesty rules). A run is about 40 model calls (20 answers plus 20 judge calls), so two runs are about 80 calls plus the embeddings for ingesting the documents twice. That must fit the free Gemini limit. Grok is paid and stays out of the eval.

Constraints that shape everything: free tier only; the eval is manual and never runs in CI (it uses a real key); tests never call the network; the eval must never write into the main `docchat` development database.

## Options (summary of what was weighed)
- **Documents:** (1) PEP 8 plus RFC 3339, (2) one long free textbook PDF, (3) a product manual or policy PDF.
- **Faithfulness:** (1) LLM judge, yes/no per answer, (2) claim-by-claim judge, (3) deterministic overlap proxy.
- **Must-include:** (1) plain substrings, (2) substrings with alternatives, (3) regular expressions.
- **Results:** (1) one JSON file per run plus `last_run.json`, (2) one append-only `results.jsonl`, (3) a database table.

## Decision

### a. Documents: PEP 8 (text) and RFC 3339 (PDF), about 10 questions each
- **PEP 8**, pinned to commit `5514795ade79a5bf6f3c08c562b02689d0a9feb2` of `python/peps`, path `peps/pep-0008.rst` (the last commit that touched it, dated 2025-04-04). The raw URL for that commit returns 50,796 bytes with sha256 `6028935c6cb2c674d5f4d512c7ba6ce2923713b1c47ce1a78adc690db817fc5d` (checked on 2026-12-18; the `main` branch URL gave the same hash that day, but a branch can move, so the commit URL is the one we use). Licence: the file ends "This document has been placed in the public domain." The upload accepts only `.pdf`, `.txt` and `.md`, so it is saved as `pep-0008.txt` (the content is unchanged reStructuredText).
- **RFC 3339**, from `https://www.rfc-editor.org/rfc/rfc3339.txt`: 35,064 bytes, sha256 `9ab2b8864a85dca73a88f49b0927bc7bc85f596926e4fd1890905777924e700a` (checked 2026-12-18). Licence: its "Full Copyright Statement" (Copyright The Internet Society 2002) allows copying and distribution, and derivative works, "in whole or in part, without restriction of any kind, provided that the above copyright notice and this paragraph are included". RFCs do not change once published (corrections go in separate errata). The PDF used in the eval is generated from this `.txt` (section "RFC 3339 as a PDF" below).
- **Not committed to git:** a small `eval/fetch_docs.py` (or a list file in `eval/`) downloads the files and checks the sha256 before a run; a mismatch stops the run. Anyone can reproduce it and nothing is redistributed.
- **Hit at 5 is defined once and used for both chunk sizes:** a question is a hit if, among the 5 retrieved chunks, at least one comes from `expected_doc` and (for a PDF) from `expected_page`. For the text file, which has no pages, a hit means a retrieved chunk from `expected_doc` whose text contains the question's `evidence` snippet (a short exact phrase from the source). For PDFs the `evidence` check is also logged as a second, page-independent diagnostic.
- `golden.jsonl` line shape (synthetic example): `{"id": 1, "q": "...", "expected_doc": "rfc3339.pdf", "expected_page": 3, "evidence": "exact phrase from the source", "must_include": ["z", ["uppercase", "capital"]]}`. `expected_page` is `null` for the text file.

### b. Faithfulness: LLM judge, strict yes/no
- One extra call per answered question. The prompt gives the judge exactly the context that was sent to the answering model and asks whether every claim in the answer appears in it; reply `yes` or `no`.
- Temperature 0. The reply is parsed strictly: anything that is not exactly `yes` or `no` (ignoring case, whitespace and a final full stop) is recorded as `unparsed`, not guessed, and counted separately.
- The raw judge reply is saved for every question so any verdict can be audited. After the runs, Sumanth is asked to read 5 by hand and record whether he agrees.
- **Answers of "I don't know" are excluded from the faithfulness rate and counted separately** (`idk`). Faithfulness = yes / (yes + no).
- The README calls it "judge-estimated faithfulness". The judge is a model grading a model's output, so it can be wrong, and it can be lenient toward its own model family. That is stated as a limit.
- The wireframe draws faithfulness as "x.x / 5". We follow the Done when (a share of "yes"); the display is settled in task 22 if that panel is built.

### c. Must-include: case-insensitive substrings with alternatives
- `must_include` is a list of 1 to 3 items. Each item is a string, or a list of alternatives (any one of them matches). **All items must match.**
- Answer and items are lowercased, and runs of whitespace are collapsed, before comparing.
- **An "I don't know" answer is a must-include miss** (it does not contain the facts) and is also counted in `idk`, so a refusal is never hidden inside a good rate.
- Items are chosen so that a correct answer must contain them (a number, a distinctive term), not words copied from the question.

### d. Results: one JSON per run plus `eval/last_run.json`
- Each run writes `eval/runs/<UTC time>-<label>.json` (label for example `chunk500` or `chunk800`), then copies it to `eval/last_run.json`. Task 22 (optional Stats panel) can read `last_run.json` as it is.
- Shape: `run_id`, `label`, `started_at`, `finished_at` (ISO UTC, for example `2026-12-18T10:00:00Z`); `settings` (chunk size, overlap, retrieval k, `RETRIEVAL_MIN_SCORE`, embedding model and dimensions, answering model, judge model, temperature); `dataset` (file, question count, sha256 of `golden.jsonl`, document names with their sha256); `metrics` (`hit_rate_at_5`, `must_include_rate`, `faithfulness`, with counts for `questions`, `hits`, `must_include_ok`, `faithful_yes`, `faithful_no`, `unparsed`, `idk`, `errors`); and `questions`, one object per question with the retrieved chunks (document, page, score, snippet), the context sent, the answer, the judge's raw reply, per-metric results and latency. Enough to reproduce and audit a run without calling the model again.
- Rates are fractions between 0 and 1 and always sit beside their counts. Run files hold only public documents, model output and settings, never keys. They are committed (they are the evidence behind README numbers); `docs/` and the learning notes stay out as before (the decision records were published later).
- `eval/run_eval.py` lives at the repository root, as CLAUDE.md says (the plan text puts it under `backend/`; CLAUDE.md wins).

## Safety boundaries
- **Scratch database only.** The eval uses its own database `docchat_eval` on the same server. It refuses to run if the target database name is not `docchat_eval`, and it does not take `DATABASE_URL` blindly. Each chunk-size run recreates the tables in `docchat_eval`, re-ingests both documents with that chunk size and overlap (500 with 50, then 800 with 100), and writes nothing to `docchat`.
- **No paid provider.** The answering model and the judge are pinned to the Gemini free tier. The script refuses to run if the configured provider chain could reach Grok. Anything that could cost money needs a "COST" note and Sumanth's yes first.
- **Quota guard.** The script prints the planned number of model calls before starting, stops on the first rate-limit error instead of retrying in a loop, and saves what it has, marked incomplete. A rerun is a new run file.
- **No secrets** in run files, logs or the repository; keys stay in `.env`. Tests for the scoring functions use fixed strings and a fake judge and never touch the network.
- **Check which process owns a port or database before using it** (lesson from task 19).

## RFC 3339 as a PDF (decided 2026-12-21)
No official PDF of RFC 3339 could be downloaded (`rfc-editor.org` returns 404 for `/rfc/rfc3339.pdf` and `/rfc/pdfrfc/rfc3339.txt.pdf`; `datatracker.ietf.org/doc/pdf/rfc3339` refused with 403). Sumanth chose to **generate our own PDF from the official `.txt`, one RFC page per PDF page**.
- **Source of truth:** the official `.txt`, pinned by the sha256 above. `fetch_docs` stops the run if the hash differs.
- **Tool: ReportLab** (`reportlab`, tested with 5.1.3), a pure-Python library, writing with `invariant=1` so the PDF has no timestamps or random ids. Courier 9 pt on Letter, one RFC page (the text between form feeds) per PDF page; the longest source line is 72 characters and fits.
- **Checked on 2026-12-21 in a throwaway environment (nothing in the repository changed):** building the PDF twice, two seconds apart, gave identical bytes (sha256 `c54aaadd10c8591729a5f8a4ed20c3710a5dccd6b487cc960373e26b502fc9c0`, 28,768 bytes, ReportLab 5.1.3). Read back with pypdf (the library ingestion uses), the file has 18 pages, and every RFC page's own `[Page N]` footer is on PDF page N, so page citations match the RFC's printed page numbers.
- **Reproducibility limits:** identical bytes are expected only with the same ReportLab version, so the version is pinned and **each run file records the generated PDF's sha256** next to the `.txt` hash. A different hash means "regenerated with another tool version", and is reported, not hidden.
- **Where the dependency lives:** in a separate `eval/requirements.txt`, not in `backend/requirements.txt`, so the deployed backend does not carry it.
- **Licence:** the RFC copyright statement allows copies and derivative works provided the notice stays. The generated PDF keeps the full text, including the "Full Copyright Statement", unchanged. It is a format change only, is built locally and is not committed or redistributed.
- **Other options not taken:** using the `.txt` for both documents (no PDF path exercised); another document with an official PDF; system tools such as `ps2pdf` or `wkhtmltopdf` (installed here but not portable, and not deterministic in the same way).

## Consequences
- Good: every README number traces to a saved, auditable run; hit rate is comparable across chunk sizes; no risk to the main database or to billing; tests stay offline.
- Bad / risks:
  - 20 questions on 2 documents is a small, narrow set: one question moves a rate by 5 points, so a difference between the two runs is weak evidence, not proof. The write-up must say so.
  - Both documents are technical and factual; results will not transfer to messy real documents.
  - The judge is a model; its verdicts are estimates.
  - The hit rate depends on the embedding model and its free-tier availability.
  - The RFC PDF is our rendering of the official text, not an IETF-published PDF; its pages follow the RFC's own page breaks, but its layout is ours.
  - We write the questions after reading the documents, so they can be easier than real user questions.
- Follow-ups: task 22 (optional eval panel and recent questions) reads `last_run.json`; re-measure the `RETRIEVAL_MIN_SCORE` of 0.55 with these runs (noted since ADR 0017); the write-up "What changed when I changed the chunk size" uses the two saved runs.

## Links
- Official docs: https://docs.langchain.com/oss/python/langchain/rag , https://ai.google.dev/gemini-api/docs/rate-limits
- Sources checked: https://github.com/python/peps (PEP 8), https://www.rfc-editor.org/rfc/rfc3339.txt (RFC 3339), https://docs.reportlab.com/ (ReportLab)
- Related ADRs: 0007 (chunk sizes), 0013 (retrieval function shape), 0017 (idk threshold), 0018 (queries and stats)

## Addendum 2026-12-21: how `run_eval.py` guards and plans a run (step 1)
Added within the same task; it refines the "Safety boundaries" above and changes none of the four decisions. Sumanth took the recommendations.

- **Database guard.** The eval database URL is derived from `DATABASE_URL`: host, port and credentials are kept, the database name is forced to `docchat_eval`. A pure function `eval_database_url()` makes it, and `connect_eval_db()` is the only way the eval opens a connection (it never uses the app's `get_conn` or `get_settings().database_url`). Refused: a host that is not `localhost`, `127.0.0.1` or `::1` (so a hosted database such as Neon can never be reset), and any connection where `SELECT current_database()` is not `docchat_eval`. `docchat_eval` is created if missing; each run resets its public schema and applies `001_init.sql` (tables recreated, as decided), only after the guards pass.
- **Forced settings.** Built as an explicit `Settings(...)` (keyword arguments beat `.env` and the environment); the cached `get_settings()` is never used. Embedder `gemini` (real; refused without `GEMINI_API_KEY`); embedding model and dimensions from the app defaults, recorded; chunk size and overlap only as the pairs 500/50 and 800/100 (anything else is refused); `retrieval_k` 5; `retrieval_min_score` the app's default (0.55, read from the settings class); chat model the app default, recorded. The answering model runs through the app's own path, whose Gemini call sets no temperature, so the run file records "provider default (not set)".
- **One run per invocation**, chosen with `--chunk-size` (500 or 800); the run label follows from it. Optional `--min-score` (a number above 0 and up to 1; `None` refused) for the later threshold re-measure; its value is recorded in the run file.
- **Judge.** It has its own small Gemini call inside `eval/` with temperature 0 and the same API key; the judge model is recorded separately. No backend change.
- **Grok.** "Refuses to run if the configured chain could reach Grok" is applied to the effective chain: settings force `llm_chain="gemini"` and an empty Grok key, then the built LLM must report `provider_names == ["gemini"]`, otherwise the run stops. A Grok key in `.env` is ignored and the plan says so. Tested with a hostile environment (`LLM_CHAIN=grok,gemini` and a Grok key set).
- **Plan before work.** Documents are chunked locally to get exact counts: embedding requests (`ceil(chunks / 50)` per document), 20 query embeddings, at most 20 answers and at most 20 judge calls, with a total upper bound; the plan also shows the label, database name and host, models, chunk settings, k, min score, and each document's hash and chunk count. The run starts only with `--yes` or a typed `y`; `--plan` prints the plan and exits without any API use; `--max-calls` (default 150) refuses a plan above the cap. It refuses to start if `eval/docs/` is missing or a hash differs and points to `fetch_docs.py`. The plan states that everything is on the free tier and links the Gemini rate-limit page; a run stops at the first rate-limit error and saves a partial run marked incomplete.
- **Structure.** The pure pieces (`eval_database_url`, `build_eval_settings`, `plan_run`, `format_plan`) live in `eval/safety.py`, with offline tests and mutation checks like `scoring.py`. `run_eval.py` composes them, and its core run function takes the embedder and LLM as arguments so orchestration tests use fakes and never touch the network.

## Addendum 2026-12-21: three details of `run_eval.py` (step 2)
Accepted by Sumanth after `run_eval.py` was written and tested offline. They refine section d and the judge section; nothing above is rewritten.

1. **A partial run never replaces `last_run.json`.** Section d said each run is copied to `last_run.json`. Now only a complete run is copied; a run stopped by a 429 is saved in `eval/runs/` marked `"complete": false` with a `stopped` field (stage and question id), and `last_run.json` keeps the last good run. Task 22 can therefore always read a finished run.
2. **Raw scores for filtered chunks.** Each question is retrieved once without the minimum score (top 5, raw cosine scores, each flagged `kept` when at or above the minimum) and once through the app's own `start_ask`, which applies it. The question embedding is cached, so this is still one embedding call per question. Hit@5 and must-include are scored on the kept chunks only (what the live app would use), and the run file shows the filtered chunks and their scores for the threshold re-measure.
3. **Judge model = answering model.** The judge uses the same model as the answers (`gemini-3.1-flash-lite`); the run file records it as `judge_model`. The self-grading limit (a model can be lenient toward its own output) is the one already stated in section b.

Also recorded: `eval/_backend_path.py` puts `backend/` on `sys.path` so `python eval/run_eval.py` can import `app`; the run file adds `complete`, `stopped` and `calls` (query embeddings, answers, judge calls actually made) to the shape in section d.

## Addendum 2026-12-22: pacing, time limits, retries, the clean-run rule and a post-hoc golden edit (step 3)
Written after four real attempts at the chunk-500 run. Each item below was decided by Sumanth in this session; nothing above is rewritten. The code lives in `eval/` only (no backend change).

What the attempts showed (all on the Gemini free tier, Grok ignored):
1. Unpaced: a 429 while embedding the first document (131 texts in one burst).
2. Embeddings paced: 8 questions finished, then a 429 on the judge (about 17 chat calls in under a minute).
3. Both paced: the process hung for about 90 minutes inside one Gemini call (no timeout was set; the run file was only written at the end, so nothing was saved).
4. Pacing, time limits and per-question saving in place: the run finished in 10 min 22 s, but 8 of 20 questions had errors (7 Gemini HTTP 503 after the app's own single retry, 1 timeout at 120 s). Run `20261221T124613Z-chunk500`. Its numbers are not used as results.

Decisions:
- **Pacing (agreed earlier in the session, recorded here).** Document embeddings go in batches of 20 texts with a 20 s pause (at most 60 texts a minute). Chat calls (answers and judge share one clock) start at least 6 s apart (at most 10 a minute). Both are printed in the plan. The first 429 still stops the run with no retry.
- **Time limits.** A step that exceeds its limit is recorded as an error for that question, the run goes on, and an errored question counts as a miss (Option A). Limits: 120 s per step of a question (retrieval, each answer try, each judge try; per step rather than per question because retries make a per-question budget unclear) and 900 s per document's ingest (an ingest timeout stops the run and saves a partial file). Done with `SIGALRM`, so it also interrupts a call stuck on a socket (main thread, Linux/macOS only).
- **The run file is rewritten after every question** (atomically, `complete: false` and no finish time until the end). Ctrl-C and SIGTERM save a partial file marked interrupted and exit with code 130. The log is flushed line by line.
- **Retry server errors, never 429.** An answer or judge call that fails with a server error is tried up to 2 more times, 15 s apart, and the wait is outside the time limit. If it still fails, the question is an error and a miss. The run file records `attempts` (answer, judge) for each question and the retry settings. A 429 stops the run at once, as before. Known limits: the app keeps only the message "AI service is unavailable", not the status code, so an answer that failed for another non-429 reason (for example a bad key) is retried too before it is recorded; the judge's status code is exact. `--max-calls` (150) checks only the planned calls; the plan states the worst case with retries (80 more calls and up to 20 more minutes for 20 questions).
- **`last_run.json` only takes a complete run with zero errors** (the partial-run rule from step 2 extended). A run that finished with errors is still saved in `eval/runs/` and the summary says why it was not copied. Run `20261221T124613Z-chunk500` was written before this rule, so `eval/last_run.json` currently holds that run with 8 errors; it is replaced by the first clean run.
- **Golden set, post-hoc edit (before both final runs).** After seeing the answers of run `20261221T124613Z-chunk500`, two `must_include` lists got one more accepted wording each, because correct answers were counted as misses: #19 "How does the RFC define a leap year?" accepts "four hundred" besides "400" (the answer said "divisible by four hundred"); #20 "Why does the RFC advise against including the day of the week?" accepts "unnecessary" besides "redundan" (the answer said "it is unnecessary to include it"). Only alternatives were added, no requirement was removed or loosened elsewhere. Re-scoring the 16 saved answers offline with the new file flips exactly #19 and #20 from miss to pass and changes nothing else. Honest limit: changing the matcher after seeing answers can only make the score more generous, so it is recorded here; the earlier run (old file hash) is not used as evidence, and both final runs use the same edited file.
