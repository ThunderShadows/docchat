# Evaluation

How DocChat is measured: the question sets, the metrics, the saved runs, the CI gate, and the latency checks. Written for someone who wants to run or change it. The short version, with the headline numbers, is in the [main README](../README.md); the interview-style answers are in [QA.md](../QA.md).

## What is in this folder

| File | What it does |
|---|---|
| `golden.jsonl` | The 54 questions (36 answerable, 18 not), with the grading keys. |
| `golden-keyword-v2.jsonl` | 8 exact-token questions used for the hybrid-search check (`golden-keyword-v1.jsonl` is the first version, whose grading keys were wrong; its runs are void). |
| `fetch_docs.py` | Fetches the two evaluation documents, verifies their hashes and builds the RFC 3339 PDF. |
| `run_eval.py` | Runs the evaluation once: ingests the documents, asks every question through the app's own answer path, judges each answer, scores, and saves one JSON run file in `runs/`. |
| `scoring.py` | Pure scoring functions. No network, no database, no model calls. |
| `rescore.py` | Scores a saved run again under a chosen refusal rule, offline. |
| `rejudge.py` | Re-judges only the questions whose judge step errored. |
| `audit.py` | Judge calibration: label a sample of answers by hand, then measure the judge against you. |
| `check_gate.py` | The CI gate (see below). |
| `safety.py` | Safety checks and the run plan (`--plan`). |
| `bench_latency.py` | Read-only latency benchmark of the deployed API (see the end of this file). |
| `runs/`, `bench/` | The saved run files and benchmark files that every number below comes from. |

To run it yourself (it uses your Gemini quota; `--plan` shows what it would call and exits): `backend/.venv/bin/python eval/run_eval.py --chunk-size 800 --plan`.

## The first experiment: chunk size, 20 questions

I wrote 20 questions about two public documents (PEP 8 and RFC 3339) and ran the whole pipeline twice, once with 500-character chunks and once with 800. For each question the script checks three things:

- **Hit rate @5:** did the right document show up in the top 5 chunks?
- **Must-include:** does the answer contain the key fact (for example "79" for the PEP 8 line length)?
- **Faithfulness:** does an LLM judge say the answer is supported by the retrieved text?

| Chunk size | Chunks | Hit rate @5 | Must-include | Faithfulness | Notes |
|---|---|---|---|---|---|
| 500 characters ([run](runs/20261222T081027Z-chunk500.json)) | 215 | 20/20 | 19/20 | 20/20 | no errors |
| 800 characters ([run](runs/20261222T090121Z-chunk800.json)) | 135 | 20/20 | 19/19 answered | 19/19 judged | one answer timed out after 120 s, so 19 of 20 were scored |

In short, I couldn't measure a real difference between the two sizes on this set. Both found the right document every time. The 500-character run missed one wording check, and the 800-character run got every answer it produced right but lost one to a timeout, so I'd call it a tie. The 800 setting needs fewer chunks, so it costs fewer embeddings. I wrote the experiment up [here](https://medium.com/@sumanthusha01/i-changed-my-rag-chunk-size-from-500-to-800-characters-the-results-were-almost-identical-095ecf2f0eb4).

Please take that with some salt:

- It's only 20 questions over two documents, and I ran each setting once.
- The judge is the same model that wrote the answers, so it may be lenient on itself.
- After an earlier practice run I added one accepted wording each to questions 19 and 20, because correct answers were being marked as misses. Both final runs used the edited question file. Changing the matcher after seeing answers can only make scores more generous.
- The timeout in the 800 run was Gemini being slow, not a bug in retrieval. I didn't rerun it, so the table shows it as it happened.
- Both runs used Gemini's free tier on 22 Dec 2026. The saved results are in `eval/runs/`.

## The 54-question set

The 20-question set above only had answerable questions. I later wrote a bigger one with 54: 36 answerable questions plus 18 that the documents cannot answer, to check that the app says so instead of making something up. The 18 are 6 out-of-corpus questions (a topic neither document covers), 6 near misses (close to the documents but not in them) and 6 false premises (the question assumes something the documents contradict). One run on 28 Dec 2026 with Gemini's free tier, 800-character chunks, top 5 chunks ([run file](runs/20261228T103547Z-baseline-v2-vector.json)):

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
- **Refusals used to show up as normal answers. Now they show the "I don't know" card.** In the baseline above, 14 of the 16 refusals were in the model's own words, and the app showed them like any other answer, with sources under them. The model is now asked to reply with the fixed message when the documents lack the answer, and the final stream event tells the page to show the card and drop the sources. On the same 54 questions in a second run ([`20261228T160038Z-refusal-prompt-v1.json`](runs/20261228T160038Z-refusal-prompt-v1.json)), refusals shown as answers with sources went from 14 of 16 to 0 of 17, there were 0 false refusals on the 36 answerable questions, and every answerable answer was unchanged.
- **What that change cost.** One false-premise correction (question 53) became a bare "I don't know", and questions 49 and 54 lost the extra sentence they used to add. Refusal accuracy still reads 18/18 because a refusal counts as correct, so it hides the lost correction; counting refusals only it went from 16/18 to 17/18, and cited corrections went from 2 to 1. The p95 answer time also rose from 25.8 s to 37.8 s, because seven answers took over 20 s, and the console log of that run showed provider read timeouts and retries. The run files store one total time per question, so I can't split that by stage. Per-stage timing is recorded from the next deploy on (see "Where the time goes" below), so a slow answer can be traced to a stage and a provider. This was measured with Gemini only, in one run, with a prompt I wrote after seeing the baseline answers on these same questions, so it is not an independent test.
- **Checked live on 29 Dec 2026:** the card appeared for 3 out-of-corpus questions (2 of them with sources above the threshold), and the answerable question kept its sources.
- **Hybrid search is built but off.** Setting `RETRIEVAL_MODE=hybrid` adds Postgres full-text search to the vector search and merges the two with reciprocal rank fusion. On the same 54 questions it scored lower than vector search alone (MRR@5 0.847 against 0.853, nDCG@5 0.719 against 0.771) and gave no gain on 8 exact-token questions, so production stays on vector search. One retrieval-only run per mode, Gemini free tier, 29 Dec 2026; the run files are in `eval/runs/`: [vector, 54 questions](runs/20261229T085152Z-vector-v1-54.json), [hybrid, 54 questions](runs/20261229T091721Z-hybrid-v1-54.json), [vector, 8 exact-token questions](runs/20261229T070735Z-vector-keyword-8-v2.json), [hybrid, 8 exact-token questions](runs/20261229T070459Z-hybrid-keyword-8-v2.json).
- **A reranker option is built but off, and its comparison was not completed.** `RERANKER=cohere` or `jina` re-scores the nearest chunks with a hosted reranker and keeps the best five; any failure falls back to the normal order. Jina's free key came with no free tokens and Cohere's trial key may not be used in production, so the live site never uses one, and during the checks some Cohere calls stalled for several seconds, so the planned 54-question comparison was not finished. The one full run was stopped at question 3 by a rerank timeout and is void: [`20261229T181301Z-vector-cohere-54.json`](runs/20261229T181301Z-vector-cohere-54.json) (2 questions finished).
- One judge call timed out in this run (question 19). I asked the judge again about the stored answer and sources, without touching anything else, and the saved file records which question was re-judged and when.
- The judge is the same model that wrote the answers, so it may favour them. One pass, 54 questions, two documents.

## Where the time goes, and the uptime check

**Per-question timing.** Every question now stores how long each stage took: embedding the question, searching the documents, the optional rerank, the model's first word, the model's whole answer, and the total. It also stores which model answered (`grok` or `gemini`), how many provider attempts it took, and whether it fell back to the second provider, so a 30-second timeout followed by a retry shows up as that and not just as a big number. The Stats screen shows the median, the 95th percentile (p95) and the slowest answer for each stage, with the number of answers (n) beside them. With fewer than 20 answers it says "n too small" instead of a p95. The slowest answer is always shown, because the slow ones are the point: in my reranker checks a call that normally took half a second stalled for 8 to 10 seconds in 3 of 27 calls (my count of one laptop's calls, not a provider figure; only the void run above is saved as a file).

- **"First word" is measured at the server**, at the moment the first token comes back from the model. It leaves out the network and the browser, so what a visitor sees is later.
- The server writes one JSON log line per question with these timings, the provider and the attempts. It has no question text, no answer and no key.
- Older questions have no timings, so the first numbers rest on few answers. [Fill the median, p95 and slowest from the Stats screen once enough questions have been asked on the live site.]

**Uptime check.** A GitHub Actions workflow (`.github/workflows/uptime.yml`) calls `/health` every 10 minutes on weekdays from 04:00 to 12:50 UTC (about 09:30 to 18:20 IST) and fails on anything but HTTP 200, so GitHub's failed-run email is the alert. It needs one repository variable, `UPTIME_URL`, set to the API's address, and no secrets.

- It is not a 24-hour monitor: nights and weekends are not watched, and the API sleeps then.
- GitHub's scheduler can drift or skip a run, so an occasional cold start inside the window is possible.
- Hours: about 9 hours a day on 22 weekdays is roughly 200 of Render's 750 free hours a month, plus normal use. That is arithmetic, not a measurement, and the 750 hours are shared by all of my free Render services, so I check the Render dashboard for the others.
- GitHub pauses scheduled workflows after 60 days without repository activity; if the check goes quiet, re-enable it in the Actions tab.

**Benchmark.** `backend/.venv/bin/python eval/bench_latency.py --url <api address>` sends read-only requests (`/health`, and `/api/documents` if you give it the key in `DOCCHAT_API_KEY` or `--key-file`), 20 per endpoint after one priming request, and saves the result in `eval/bench/`. It asks no questions, so it uses no model quota. With `--mode cold` it waits 16 minutes with no traffic and then times one request to a sleeping service. **Run the cold mode in the evening or at the weekend**: inside the weekday uptime window the check keeps the service awake and the benchmark would measure a warm service, so the script refuses to run then unless you pass `--allow-warm-window`. These timings are measured from the machine that runs the script, so they include its network. **Measured on 30 Dec 2026** from my laptop in Bengaluru, so the times include my own network ([warm](bench/20261230T125019Z-warm.json) and [cold](bench/20261230T171346Z-cold.json)). Warm, 20 requests each: `/health` median 64 ms, p95 75 ms, slowest 311 ms; `/api/documents` (one database read) median 145 ms, p95 221 ms, slowest 243 ms. Cold: one request to the sleeping API took 43.5 s to answer, and the five after it took 56 to 78 ms. The cold figure is a single sample, not a typical value.
