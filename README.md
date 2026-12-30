# DocChat

[![CI](https://github.com/ThunderShadows/docchat/actions/workflows/ci.yml/badge.svg)](https://github.com/ThunderShadows/docchat/actions/workflows/ci.yml)

Upload a PDF, a text file or a Markdown file, ask it questions, and get an answer that streams in word by word, with the file and page it came from. If your documents don't cover the question, it says so instead of making something up.

I built it to learn how RAG (retrieval-augmented generation) works end to end, and I wanted to run it on free tiers only. So it's FastAPI, Postgres with pgvector, React, and Gemini's free API. It costs nothing to host.

**Live demo:** https://docchat-514.pages.dev

**Write-up:** [I Changed My RAG Chunk Size From 500 to 800 Characters. The Results Were Almost Identical.](https://medium.com/@sumanthusha01/i-changed-my-rag-chunk-size-from-500-to-800-characters-the-results-were-almost-identical-095ecf2f0eb4)

![A question being typed, the answer streaming in with citations, and the sources panel on the right](assets/readme/demo.gif)

## Trying the demo

The API needs an access key, so that strangers can't burn through my free Gemini quota. If you'd like to try it, ask me for a demo key (open an issue on this repo or message me on GitHub). The GIF above and the screenshots below show everything, so you don't need a key just to see what it does.

Two things to know before you click:

- **The first request after a quiet spell is slow.** The API runs on Render's free tier, which falls asleep after 15 minutes. Waking it took about a minute when I measured it (58 s). The database (Neon, also free) pauses too. After that first request it's quick.
- **Gemini's free tier has limits.** Uploading several big files in a row can hit a rate limit, and you'll get a "try again in a minute" message. Occasionally an answer is slow because Gemini itself is busy.

## What it does

- Upload PDF, `.txt` and `.md` files (up to 10 MB each). Each file is hashed with SHA-256, so uploading the same file twice does nothing.
- Every answer cites its sources, like `[1] rfc3339.pdf p.7`, and shows the snippet it used.
- Answers stream over server-sent events: first the sources, then the text, then a "done" event.
- If nothing in your documents scores above a similarity threshold, you get "I don't know" rather than a guess.
- Thumbs up or down on each answer.
- A stats page with the number of questions, median response time, thumbs-up rate and average top match score.
- Everything under `/api` needs the `X-API-Key` header.

## Screens

| | |
|---|---|
| ![Landing page](assets/readme/landing.png) | ![Landing page on a phone](assets/readme/landing-mobile.png) |
| Landing page | The same page on a phone |
| ![Documents screen](assets/readme/documents.png) | ![Chat with the sources panel open](assets/readme/chat.png) |
| Upload and list documents | Chat, with the sources for the latest answer on the right |

![Stats page](assets/readme/stats.png)

The stats screenshot comes from a local run with two test questions, so don't read the numbers as performance figures. The real ones are in the evaluation section.

## How it works

```mermaid
flowchart LR
    B[Browser] --> F[React app<br/>Cloudflare Pages]
    F -->|X-API-Key| A[FastAPI<br/>Render]
    A <--> D[(Postgres + pgvector<br/>Neon)]
    A --> G[Gemini<br/>embeddings and answers]
```

**Uploading a file:** the backend pulls out the text (page by page for PDFs), cuts it into chunks of about 800 characters with 100 characters of overlap, turns each chunk into a 768-number vector with `gemini-embedding-001`, and stores the chunk and its vector in Postgres.

**Asking a question:** the question gets embedded the same way, pgvector finds the 5 closest chunks by cosine similarity, and anything scoring under 0.55 is dropped. If nothing is left, the answer is "I don't know". Otherwise the remaining chunks go into a prompt for `gemini-3.1-flash-lite`, and the answer streams back to the browser with the sources first.

The SQL is plain psycopg 3, with no ORM. The code is split by concern (`chunking.py`, `embeddings.py`, `retrieval.py`, `prompts.py`, `llm.py`) so each piece is easy to test.

## How well does it work?

I wrote 20 questions about two public documents (PEP 8 and RFC 3339) and ran the whole pipeline twice, once with 500-character chunks and once with 800. For each question the script checks three things:

- **Hit rate @5:** did the right document show up in the top 5 chunks?
- **Must-include:** does the answer contain the key fact (for example "79" for the PEP 8 line length)?
- **Faithfulness:** does an LLM judge say the answer is supported by the retrieved text?

| Chunk size | Chunks | Hit rate @5 | Must-include | Faithfulness | Notes |
|---|---|---|---|---|---|
| 500 characters | 215 | 20/20 | 19/20 | 20/20 | no errors |
| 800 characters | 135 | 20/20 | 19/19 answered | 19/19 judged | one answer timed out after 120 s, so 19 of 20 were scored |

In short, I couldn't measure a real difference between the two sizes on this set. Both found the right document every time. The 500-character run missed one wording check, and the 800-character run got every answer it produced right but lost one to a timeout, so I'd call it a tie. The 800 setting needs fewer chunks, so it costs fewer embeddings. I wrote the experiment up [here](https://medium.com/@sumanthusha01/i-changed-my-rag-chunk-size-from-500-to-800-characters-the-results-were-almost-identical-095ecf2f0eb4).

Please take that with some salt:

- It's only 20 questions over two documents, and I ran each setting once.
- The judge is the same model that wrote the answers, so it may be lenient on itself.
- After an earlier practice run I added one accepted wording each to questions 19 and 20, because correct answers were being marked as misses. Both final runs used the edited question file. Changing the matcher after seeing answers can only make scores more generous.
- The timeout in the 800 run was Gemini being slow, not a bug in retrieval. I didn't rerun it, so the table shows it as it happened.
- Both runs used Gemini's free tier on 22 Dec 2026. The saved results are in `eval/runs/`.

### The 54-question set

The 20-question set above only had answerable questions. I later wrote a bigger one with 54: 36 answerable questions plus 18 that the documents cannot answer, to check that the app says so instead of making something up. The 18 are 6 out-of-corpus questions (a topic neither document covers), 6 near misses (close to the documents but not in them) and 6 false premises (the question assumes something the documents contradict). One run on 28 Dec 2026 with Gemini's free tier, 800-character chunks, top 5 chunks:

| Metric | Result | Target | |
|---|---|---|---|
| Hit rate @5 (answerable) | 36/36 (1.00) | at least 0.90 | pass |
| MRR @5, nDCG @5 | 0.85, 0.77 | none | |
| Must-include (answerable) | 36/36 | none | |
| Faithfulness (answerable, judged) | 36/36 (1.00) | at least 0.90 | pass |
| False refusals (answerable questions refused) | 0/36 (0.00) | at most 0.10 | pass |
| Refusal accuracy (unanswerable), 0 errored questions | 18/18 (1.00): 16 refused + 2 corrected | at least 0.85 | pass |
| Fabricated answers (unanswerable) | 0/18 | none | |
| Answer time, p50 / p95 | 5.5 s / 25.8 s | none | |

| Unanswerable type | Refused | Corrected | Accuracy |
|---|---|---|---|
| Out of corpus | 6 | 0 | 6/6 |
| Near miss | 6 | 0 | 6/6 |
| False premise | 4 | 2 | 6/6 |

In this baseline run, the 16 refusals were 2 exact "I don't know" messages and 14 answers in the model's own words ("could not find ... in the provided documents"). A refusal only counts if it is the fixed message or a sentence of that form. A correction counts if the answer says the opposite of the false premise and cites the page that contradicts it.

Things to know before you trust these numbers:

- **The CI gate checks a saved file, not a live run.** CI compares the committed latest run against the committed baseline (no network, no API key). It catches a broken question file, a broken scorer, or a committed run that got worse. It cannot see a code change that nobody has re-measured, so after changing retrieval or prompts I run the evaluation and commit the new run.
- **1.00 refusal accuracy shows consistency, not an independent test.** I widened the refusal rule and added a contradiction proof to question 50 after reading the first run's answers. With the first, stricter rule the same answers score 0.28 (2 refused + 3 corrected); `python eval/rescore.py eval/runs/<run file> --rule strict` (or `widened`) reproduces both numbers offline from the saved answers. This run is a repeat on the final rules, so it agrees with my hand check, and that is all it shows. A fresh set of unanswerable questions would be the real test.
- **Corrected false premises count as correct.** Refusal accuracy is 16 refused + 2 corrected = 18 of 18. Counting refusals only, it is 16/18 (0.89).
- **Refusals used to show up as normal answers. Now they show the "I don't know" card.** In the baseline above, 14 of the 16 refusals were in the model's own words, and the app showed them like any other answer, with sources under them. The model is now asked to reply with the fixed message when the documents lack the answer, and the final stream event tells the page to show the card and drop the sources. On the same 54 questions in a second run (`eval/runs/20261228T160038Z-refusal-prompt-v1.json`), refusals shown as answers with sources went from 14 of 16 to 0 of 17, there were 0 false refusals on the 36 answerable questions, and every answerable answer was unchanged.
- **What that change cost.** One false-premise correction (question 53) became a bare "I don't know", and questions 49 and 54 lost the extra sentence they used to add. Refusal accuracy still reads 18/18 because a refusal counts as correct, so it hides the lost correction; counting refusals only it went from 16/18 to 17/18, and cited corrections went from 2 to 1. The p95 answer time also rose from 25.8 s to 37.8 s, because seven answers took over 20 s, and the console log of that run showed provider read timeouts and retries. The run files store one total time per question, so I can't split that by stage. Per-stage timing is recorded from the next deploy on (see "Where the time goes" below), so a slow answer can be traced to a stage and a provider. This was measured with Gemini only, in one run, with a prompt I wrote after seeing the baseline answers on these same questions, so it is not an independent test.
- **Checked live on 29 Dec 2026:** the card appeared for 3 out-of-corpus questions (2 of them with sources above the threshold), and the answerable question kept its sources.
- **Hybrid search is built but off.** Setting `RETRIEVAL_MODE=hybrid` adds Postgres full-text search to the vector search and merges the two with reciprocal rank fusion. On the same 54 questions it scored lower than vector search alone (MRR@5 0.847 against 0.853, nDCG@5 0.719 against 0.771) and gave no gain on 8 exact-token questions, so production stays on vector search. One retrieval-only run per mode, Gemini free tier, 29 Dec 2026; the run files are in `eval/runs/`.
- **A reranker option is built but off, and its comparison was not completed.** `RERANKER=cohere` or `jina` re-scores the nearest chunks with a hosted reranker and keeps the best five; any failure falls back to the normal order. Jina's free key came with no free tokens and Cohere's trial key may not be used in production, so the live site never uses one, and during the checks some Cohere calls stalled for several seconds, so the planned 54-question comparison was not finished.
- One judge call timed out in this run (question 19). I asked the judge again about the stored answer and sources, without touching anything else, and the saved file records which question was re-judged and when.
- The judge is the same model that wrote the answers, so it may favour them. One pass, 54 questions, two documents.

To run it yourself (it uses your Gemini quota; `--plan` shows what it would call and exits): `backend/.venv/bin/python eval/run_eval.py --chunk-size 800 --plan`.

## Where the time goes, and the uptime check

**Per-question timing.** Every question now stores how long each stage took: embedding the question, searching the documents, the optional rerank, the model's first word, the model's whole answer, and the total. It also stores which model answered (`grok` or `gemini`), how many provider attempts it took, and whether it fell back to the second provider, so a 30-second timeout followed by a retry shows up as that and not just as a big number. The Stats screen shows the median, the 95th percentile (p95) and the slowest answer for each stage, with the number of answers (n) beside them. With fewer than 20 answers it says "n too small" instead of a p95. The slowest answer is always shown, because the slow ones are the point: in my reranker checks a call that normally took half a second stalled for 8 to 10 seconds in 3 of 27 calls (my count of one laptop's calls, not a provider figure).

- **"First word" is measured at the server**, at the moment the first token comes back from the model. It leaves out the network and the browser, so what a visitor sees is later.
- The server writes one JSON log line per question with these timings, the provider and the attempts. It has no question text, no answer and no key.
- Older questions have no timings, so the first numbers rest on few answers. [Fill the median, p95 and slowest from the Stats screen once enough questions have been asked on the live site.]

**Uptime check.** A GitHub Actions workflow (`.github/workflows/uptime.yml`) calls `/health` every 10 minutes on weekdays from 04:00 to 12:50 UTC (about 09:30 to 18:20 IST) and fails on anything but HTTP 200, so GitHub's failed-run email is the alert. It needs one repository variable, `UPTIME_URL`, set to the API's address, and no secrets.

- It is not a 24-hour monitor: nights and weekends are not watched, and the API sleeps then (see the first-request note above).
- GitHub's scheduler can drift or skip a run, so an occasional cold start inside the window is possible.
- Hours: about 9 hours a day on 22 weekdays is roughly 200 of Render's 750 free hours a month, plus normal use. That is arithmetic, not a measurement, and the 750 hours are shared by all of my free Render services, so I check the Render dashboard for the others.
- GitHub pauses scheduled workflows after 60 days without repository activity; if the check goes quiet, re-enable it in the Actions tab.

**Benchmark.** `backend/.venv/bin/python eval/bench_latency.py --url <api address>` sends read-only requests (`/health`, and `/api/documents` if you give it the key in `DOCCHAT_API_KEY` or `--key-file`), 20 per endpoint after one priming request, and saves the result in `eval/bench/`. It asks no questions, so it uses no model quota. With `--mode cold` it waits 16 minutes with no traffic and then times one request to a sleeping service. **Run the cold mode in the evening or at the weekend**: inside the weekday uptime window the check keeps the service awake and the benchmark would measure a warm service, so the script refuses to run then unless you pass `--allow-warm-window`. These timings are measured from the machine that runs the script, so they include its network. **Measured on 30 Dec 2026** from my laptop in Bengaluru, so the times include my own network (`eval/bench/20261230T125019Z-warm.json` and `eval/bench/20261230T171346Z-cold.json`). Warm, 20 requests each: `/health` median 64 ms, p95 75 ms, slowest 311 ms; `/api/documents` (one database read) median 145 ms, p95 221 ms, slowest 243 ms. Cold: one request to the sleeping API took 43.5 s to answer, and the five after it took 56 to 78 ms. The cold figure is a single sample, not a typical value.

## Run it locally

You need Python 3.13, Node, Docker, and a free [Gemini API key](https://aistudio.google.com/apikey).

```bash
cp .env.example .env   # then set GEMINI_API_KEY and API_KEY (any random string you like)
docker compose up -d --wait && for f in backend/migrations/*.sql; do docker compose exec -T db psql -U docchat -d docchat -v ON_ERROR_STOP=1 < "$f"; done
python3.13 -m venv backend/.venv && backend/.venv/bin/pip install -r backend/requirements.txt
cd backend && .venv/bin/uvicorn app.main:app --reload
cd frontend && npm install && npm run dev   # in a second terminal, from the repo root
```

Open http://localhost:5173 and type your `API_KEY` on the landing page.

The database listens on port `5433` on your machine (not 5432), so it won't clash with a Postgres you already have installed.

## Tests

```bash
backend/.venv/bin/pip install -r backend/requirements-dev.txt   # once: pytest and ruff
cd backend && .venv/bin/python -m pytest      # backend tests, no network: a fake embedder and fake model stand in for Gemini
cd backend && .venv/bin/ruff check .          # lint
cd frontend && npm test && npm run build      # frontend tests and type-check build
```

The backend tests need the database from `docker compose` running. CI runs the backend and frontend checks on every push and pull request.

## Project layout

- `backend/`: the FastAPI app (`app/`), SQL migrations (`migrations/`) and tests (`tests/`)
- `frontend/`: the React + Vite + TypeScript app
- `eval/`: the 54-question golden set, the evaluation script, the CI gate and the saved runs
- `assets/readme/`: the screenshots and GIF above

## Hosting and free-tier limits

Everything runs on free plans: Cloudflare Pages for the frontend, Render for the API, Neon for the database and Gemini for the models. Nothing here needs a card.

The trade-off is that free plans sleep and have quotas. Expect a roughly one-minute wake-up after the app has been idle, rate limits on Gemini, and no uptime promise. If it's down when you visit, that's probably why.

The API is also capped by design: files are limited to 10 MB, and the shared access key means it's a demo, not a service.
