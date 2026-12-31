# DocChat

[![CI](https://github.com/ThunderShadows/docchat/actions/workflows/ci.yml/badge.svg)](https://github.com/ThunderShadows/docchat/actions/workflows/ci.yml)

Upload a PDF, text or Markdown file, ask it questions, and get an answer that streams in with the file and page it came from. If your documents don't cover the question, it says so instead of guessing. Built to learn RAG end to end on free tiers only.

[Live demo](https://docchat-514.pages.dev) · [Demo video](https://youtu.be/nswCHi90uRI) · [Write-up: chunk size 500 vs 800](https://medium.com/@sumanthusha01/i-changed-my-rag-chunk-size-from-500-to-800-characters-the-results-were-almost-identical-095ecf2f0eb4) · [Engineering Q&A](QA.md) · [Evaluation details](eval/README.md)

![A question being typed, the answer streaming in with citations, and the sources panel on the right](assets/readme/demo.gif)

**Stack:** React 19 + Vite + TypeScript (Cloudflare Pages) · FastAPI on Python 3.13 (Render) · Neon Postgres with pgvector (HNSW, cosine) · Gemini embeddings (`gemini-embedding-001`, 768 dimensions) · Grok, then Gemini, answer chain · server-sent events for streaming.

```mermaid
flowchart LR
    U[Upload] --> C[Chunk 800/100] --> E[Embed] --> P[(pgvector)]
    Q[Question] --> R[Retrieve top 5] --> G{Score >= 0.55?}
    P --> R
    G -->|no| N["I don't know"]
    G -->|yes| L[LLM] --> S[SSE stream with sources]
```

## Results

54 questions (36 answerable, 18 not) about two public documents, one run, Gemini free tier. Details and caveats: [eval/README.md](eval/README.md). The "why" behind each row is in [QA.md](QA.md).

| What | Result | Run file |
|---|---|---|
| Hit@5, MRR@5, nDCG@5 ([how retrieval is checked](QA.md#how-do-you-know-retrieval-works)) | 1.00, 0.853, 0.771 | [run](eval/runs/20261229T085152Z-vector-v1-54.json) |
| Faithfulness, judged ([judge limits](QA.md#how-do-you-evaluate-answers-and-what-are-the-judges-limits)) | 36/36 | [run](eval/runs/20261228T103547Z-baseline-v2-vector.json) |
| Refusal accuracy on unanswerable questions ([details](QA.md#what-happens-when-the-answer-isnt-in-the-documents)) | 18/18 (16 refused, 2 corrected); tuned rule, not an independent test | [run](eval/runs/20261228T103547Z-baseline-v2-vector.json) |
| False refusals on answerable questions | 0/36 | [run](eval/runs/20261228T160038Z-refusal-prompt-v1.json) |
| Warm latency from Bengaluru, `/health` ([timing](QA.md#where-does-the-time-go)) | p50 64 ms, p95 75 ms | [bench](eval/bench/20261230T125019Z-warm.json) |
| Cold start of the sleeping free-tier API | 43.5 s (one sample) | [bench](eval/bench/20261230T171346Z-cold.json) |
| Cost per question ([cost](QA.md#what-does-a-question-cost)) | not measured | none |

## Engineering decisions, each measured

- **Refusal card:** answers that said "I could not find it" used to look like normal answers with sources. After the prompt and page change, refusals shown as answers went from 14 of 16 to 0 of 17; one correction (Q53) was lost. [QA](QA.md#what-happens-when-the-answer-isnt-in-the-documents)
- **Hybrid search (vector + full-text):** built, measured, lower nDCG@5 (0.719 vs 0.771) and no gain on exact tokens, so it stays off. [QA](QA.md#did-hybrid-search-help-with-exact-tokens-like-error-codes)
- **Reranker:** built as an option; the measurement was not completed (stalls, and trial and free-key terms), so it stays off. [QA](QA.md#what-does-a-reranker-add-and-cost)
- **Chunk size 500 vs 800:** no real difference on 20 questions, so 800 (fewer chunks, fewer embeddings). [QA](QA.md#how-did-you-choose-the-chunk-size)
- **Evaluation gate in CI:** every pull request checks the question file and that the committed run hasn't regressed. [QA](QA.md#how-do-you-catch-regressions)

## Screens

| | |
|---|---|
| ![Landing page on a desktop, with the access key box and an example answer](assets/readme/landing-desktop-2026-12.png) | ![Landing page on a phone](assets/readme/landing-mobile-2026-12.png) |
| ![Chat answer with numbered citations and the sources panel listing file, page and score](assets/readme/chat-answer-2026-12.png) | ![The "I don't know" card shown when the documents do not cover the question, with no sources](assets/readme/chat-refusal-2026-12.png) |
| ![Documents screen with the upload area and the list of files](assets/readme/documents.png) | ![Stats page with four summary cards and a table of time per stage that shows n too small while there are fewer than 20 answers](assets/readme/stats-2026-12.png) |

Each answer has thumbs up and down for feedback, and the Stats page shows question counts, thumbs-up rate and the time per stage. The screenshots are from a local run with two test questions, so the Stats numbers are not performance figures.

The API needs an access key so strangers can't use up my free Gemini quota; ask me for one (open an issue or message me on GitHub). The first request after a quiet spell is slow because the free Render service sleeps (43.5 s measured once, 58 s earlier), and Gemini's free tier has rate limits. More in [QA.md](QA.md#known-limitations).

## Run it locally

You need Python 3.13, Node, Docker, and a free [Gemini API key](https://aistudio.google.com/apikey).

```bash
cp .env.example .env   # then set GEMINI_API_KEY and API_KEY (any random string you like)
docker compose up -d --wait && for f in backend/migrations/*.sql; do docker compose exec -T db psql -U docchat -d docchat -v ON_ERROR_STOP=1 < "$f"; done
python3.13 -m venv backend/.venv && backend/.venv/bin/pip install -r backend/requirements.txt
cd backend && .venv/bin/uvicorn app.main:app --reload
cd frontend && npm install && npm run dev   # in a second terminal, from the repo root
```

Open http://localhost:5173 and type your `API_KEY` on the landing page. The database listens on port `5433` on your machine (not 5432).

## Tests

```bash
backend/.venv/bin/pip install -r backend/requirements-dev.txt   # once: pytest and ruff
cd backend && .venv/bin/python -m pytest      # backend tests, no network: a fake embedder and fake model stand in for Gemini
cd backend && .venv/bin/ruff check .          # lint
cd frontend && npm test && npm run build      # frontend tests and type-check build
```

The backend tests need the database from `docker compose` running. CI runs the backend, evaluation-gate and frontend checks on every push and pull request.

## Project layout

- `backend/`: the FastAPI app (`app/`), SQL migrations (`migrations/`) and tests (`tests/`)
- `frontend/`: the React + Vite + TypeScript app
- `eval/`: the 54-question golden set, the evaluation script, the CI gate, saved runs and latency benchmarks ([eval/README.md](eval/README.md))
- `.github/workflows/`: CI and the weekday uptime check
- `assets/readme/`: the screenshots and GIF above
- [QA.md](QA.md): engineering questions and answers, with evidence links

Everything runs on free plans (Cloudflare Pages, Render, Neon, Gemini), so it sleeps when idle and has quotas; uploads are capped at 10 MB and one shared key makes it a demo, not a service.
