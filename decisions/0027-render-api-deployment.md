# 0027. Render API deployment: native Python, created by hand in the dashboard, connect timeout and one retry

- **Status:** Accepted
- **Date:** 2026-12-22 (Asia/Calcutta)
- **Notion task:** Deploy API on Render (free) (Order 25)
- **Decided by:** Sumanth

## Context
The API (`backend/`, FastAPI, `app.main:app`) must run on Render's free web service and talk to the Neon database from ADR 0026. Facts read on 2026-12-22 from render.com/docs (python-version, deploy-fastapi, blueprint-spec, health-checks, free):
- Free web service: 0.1 CPU, 512 MB RAM, spins down after 15 minutes without traffic and takes about a minute to start again. 750 free instance hours a month. Render may restart it at any time. The disk is ephemeral.
- Render's default Python is now 3.14.10; we test on 3.13. `PYTHON_VERSION` must be a full version such as `3.13.14` and takes priority over a `.python-version` file.
- A health check counts 2xx/3xx as healthy (5 s timeout). A new deploy that is not healthy within 15 minutes is cancelled and the old version keeps serving.
- Render may suspend a free service that makes "an uncommonly high volume" of outbound traffic; it lists an external database as an example. Our traffic is tiny.
- Not stated in the docs: whether a Blueprint (`render.yaml`) needs a payment method, and exactly how `PORT` is injected (the FastAPI guide uses `$PORT`).
- Neon wakes from scale-to-zero in a few hundred ms to a few seconds, and the first connection after a sleep can fail (ADR 0026 follow-up).

## Options considered
1. Native Python vs Dockerfile
   - A. Native Python: no extra file, builds fast, matches CI.
   - B. Dockerfile: identical image everywhere, but one more file to maintain and slower builds.
2. How to create the service
   - A. Dashboard by hand: no billing risk from an undocumented Blueprint requirement; settings are recorded in the README.
   - B. `render.yaml` Blueprint: reproducible, but the card requirement is unknown.
3. Connect timeout and retry
   - A. `connect_timeout=10` and one retry after about 2 s.
   - B. Nothing: the first request after an idle period could fail.
4. Auto-deploy: on (Render's default, deploy on every commit to `main`) or off.

## Decision
1. **A, native Python.** Build `pip install -r requirements.txt`, start `uvicorn app.main:app --host 0.0.0.0 --port $PORT`, root directory `backend`, `PYTHON_VERSION=3.13.14`.
2. **A, dashboard by hand.** Sumanth creates the service and types the secrets himself; Claude creates no Render resources. A `render.yaml` can be added later if Blueprints are confirmed to work without a card.
3. **A.** `get_conn` connects with `connect_timeout=10`, and if the first attempt fails with an operational error it waits about 2 seconds and tries once more. The retry is injectable so the tests do not sleep or use the network.
4. **Auto-deploy stays on.**

In Sumanth's words: Native Python, dashboard by hand, yes to the connect timeout with one retry after about 2 seconds, and leave auto-deploy on.

## Consequences
- Good: nothing to maintain beyond the code; a cold Neon compute no longer fails the first request; no card or Blueprint risk.
- Good: `/health` stays a static answer with no database call, so Render's checks never wake Neon or burn its compute hours.
- Bad: the service is created by clicking, so the settings live only in the dashboard and the README (reproducibility is lower than with a Blueprint).
- Bad: a request on a cold start waits up to about a minute (Render) plus a few seconds (Neon). The README must say so.
- Bad: auto-deploy redeploys on every push to `main`, including changes that do not touch `backend/`, and uses build minutes (the free amount is not published).
- Bad: a wrong password is also retried once, costing 2 seconds before the error appears.
- Secrets: `DATABASE_URL` (pooled Neon string), `GEMINI_API_KEY` and `API_KEY` exist only in Render's environment settings. The local `.env` keeps its local `DATABASE_URL`; the pooled string is never written to `.env` or the repo. `LLM_CHAIN=gemini` keeps the paid Grok provider out. `AUTH_DISABLED` is never set.
- Follow-ups: test an upload and an ask through the pooled endpoint (prepared statements); set `ALLOWED_ORIGIN` to the frontend URL in a later task; README notes on sleep and cold start.

## Links
- https://render.com/docs/free
- https://render.com/docs/deploy-fastapi
- https://render.com/docs/python-version
- https://render.com/docs/health-checks
- Related: ADR 0011 (one connection per request), ADR 0026 (Neon)

## Addendum 2026-12-22: first deploy and what it showed
Written after the service went live; the four decisions above are unchanged.

- **Result.** The service `docchat-api` (Free, Singapore) runs from `backend/` on native Python with the settings above. On its onrender.com URL: `/health` returned 200; an upload of the 28 KB RFC 3339 PDF returned 201 with 56 chunks in 5.6 s; an ask returned the sources (top score 0.77, page 7), a cited answer and a `done` event with HTTP 200 in 2.7 s. A request without the key returned 401. The retry change was merged first (squash `c81cd8d`, CI green).
- **A mistake, found by the first test.** The first upload and ask calls returned 401. The `API_KEY` on Render had been saved as the text `openssl rand -hex 24` (the command, not its output). That value is guessable, so it was replaced with a real 48-character random value before the second test. My instruction table had said "for example `openssl rand -hex 24`" and was ambiguous; later instructions say to run the command and paste its output.
- **Not yet verified.** A true cold start (Render asleep and Neon asleep together) and the connection retry on a sleeping Neon database have not been observed; the retry is covered by unit tests only. Whether `DATABASE_URL` on Render is the pooled string is taken from the dashboard steps given, not checked from outside.
