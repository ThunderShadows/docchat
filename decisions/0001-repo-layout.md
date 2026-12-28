# 0001. Repo layout: monorepo without docs/

- **Status:** Accepted
- **Date:** 2026-12-09 (Asia/Calcutta)
- **Notion task:** Repo and local setup (Order 2)
- **Decided by:** Sumanth

## Context
The public `docchat` repo must hold a FastAPI backend, a Vite React frontend and an eval script. The local `docs/` directory (plan, wireframes, definition of done) and `decisions/` are working material for building the project, not part of the product.

## Options
1. **Monorepo** - `backend/`, `frontend/`, `eval/` in one repo. Pros: one clone, one CI file, one README, eval sits next to the API; Render and Cloudflare Pages both support a subdirectory root. Cons: two toolchains in one tree.
2. **Two repos** - Pros: clean separation. Cons: two CI setups and READMEs, split portfolio story.
3. **Monorepo with a workspace tool** - Pros: shared task running. Cons: overkill for Python + one Vite app.

## Decision
Option 1, a monorepo. `docs/` stays out of the repo: it is standalone working material and is git-ignored. `decisions/` (these ADRs) is also never committed and stays untracked.

## Consequences
- Good: simple CI and deploy roots; the public repo contains only product code and its README.
- Bad / risks: ADRs and docs are not backed up by git; keep a copy elsewhere if wanted. The README must not link to files that are not in the repo.
- Follow-ups: add `docs/` and `decisions/` to `.gitignore` in the first commit. Confirm whether the learning notes and the Claude workflow files (`CLAUDE.md`, `.claude/`) should also stay untracked.

## Links
- Official docs: https://docs.github.com/en/repositories
- Related ADRs: [0002](0002-python-tooling.md)
