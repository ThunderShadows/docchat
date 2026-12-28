# 0025. CI with GitHub Actions: two parallel jobs, explicit migration step, eval tests later

- **Status:** Accepted
- **Date:** 2026-12-22 (Asia/Calcutta)
- **Notion task:** CI with GitHub Actions (Order 23)
- **Decided by:** Sumanth

## Context
The task asks for one workflow that starts a pgvector service, runs the migration and the backend tests, then installs and builds the frontend, and is green on `main`. The facts that shaped it:
- The backend tests build their own `docchat_test` database and apply the real migration (ADR 0012), and they force the fake embedder and fake model (ADR 0008, 0014). CI therefore needs a Postgres server and a `DATABASE_URL`, and no API key. The evaluation (task 21) stays manual because it uses the Gemini key.
- The local default database URL uses host port 5433 and password `docchat`, and the eval tests hard-code the same. Mapping the CI service to port 5433 means nothing needs overriding.
- The project uses pip and `requirements*.txt` (ADR 0002), so the task's "uv run pytest" becomes `python -m pytest`.
- Vite 8 needs Node 20.19 or newer; local Node is 20.19.6, and Node 20 is past its end of life, so CI uses 22.
- The repo is public, so Actions minutes are free.

## Options
1. **Job layout.** (A) Two parallel jobs, backend and frontend. (B) One sequential job.
2. **Migration.** (A) An explicit `psql -f 001_init.sql` step on the empty server before pytest. (B) Rely on the tests applying it.
3. **Extra checks.** (A) Also `ruff check`, `ruff format --check`, frontend `lint` and `vitest`. (B) Only what the task lists.
4. **Eval tests.** (A) A third offline job. (B) Leave them out of CI for now.

## Decision
- **Jobs: A.** Two parallel jobs (`backend`, `frontend`), each with `timeout-minutes: 10`. Failures are easier to read, the database service runs only where it is needed, and a hung step cannot run for more than 10 minutes.
- **Migration: A.** The backend job applies `backend/migrations/001_init.sql` with `psql -v ON_ERROR_STOP=1` on the fresh pgvector server, so the migration file is checked on its own before the tests apply it again to their private database.
- **Extra checks: A.** The backend job also runs `ruff check .` and `ruff format --check .`; the frontend job runs `npm run lint`, `npm test` (vitest) and `npm run build`.
- **Eval tests: B.** Left out for now; they are added after the evaluation work is merged (they need `reportlab` from `eval/requirements.txt` and the same database service).
- **Small defaults** (accepted with the plan): major-version tags (`actions/checkout@v7`, `actions/setup-python@v7`, `actions/setup-node@v7`), pip and npm caches, Python 3.13, Node 22, `permissions: contents: read`, and a concurrency group that cancels an older run of the same ref. The service image is the same as `docker-compose.yml`; its user, password and database name are the throwaway values from `.env.example`, not secrets.

## Consequences
- Good: every pull request and every push to `main` is checked by the same commands we run locally. Evidence: PR run 50985514164 and the push run on `main` (squash commit 409b30f), run 50986040073, both green (backend about 45 s, frontend about 15 s).
- Bad / risks:
  - Major tags can change under us; a full commit SHA would be stricter, and was not chosen because these are official `actions/*` actions.
  - The tests do not cover the real Gemini calls or the browser, so CI green does not prove those work.
  - CI uses Node 22 while local Node is 20.19.6; the build passed on both.
  - Nothing yet forces a green CI before merging (no branch protection); the rule is kept by hand.
- Follow-ups: add an offline `eval` job once the evaluation work is merged (install `eval/requirements.txt`, same service, run `eval/tests`); consider requiring the two checks with branch protection; a README badge; deployment checks come with the deploy tasks.

## Links
- Official docs: https://docs.github.com/en/actions , https://docs.github.com/en/actions/using-containerized-services/about-service-containers , https://docs.github.com/en/actions/writing-workflows/workflow-syntax-for-github-actions
- Related ADRs: 0002 (pip tooling), 0008 and 0014 (fake embedder and model in tests), 0012 (test database), 0024 (evaluation stays manual)
