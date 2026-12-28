# 0002. Python tooling: pip + requirements.txt

- **Status:** Accepted
- **Date:** 2026-12-09 (Asia/Calcutta)
- **Notion task:** Repo and local setup (Order 2)
- **Decided by:** Sumanth

## Context
The backend needs reproducible dependencies locally, in CI (GitHub Actions) and on Render's free tier. CLAUDE.md and the task title assumed `uv`.

## Options
1. **uv with pyproject.toml and lockfile** - Pros: fast, real lockfile, `uv run` manages the venv. Cons: one more tool to learn.
2. **pip + requirements.txt** - Pros: familiar, works everywhere with no extra install. Cons: no true lockfile unless versions are pinned by hand; venv managed manually.
3. **Poetry** - Pros: mature lockfile. Cons: slower, heavier.

## Decision
Option 2, pip with `requirements.txt` inside a `.venv`. This overrides the `uv` assumption in CLAUDE.md and the task title.

## Consequences
- Good: no extra tooling; Render and CI use plain `pip install -r`.
- Bad / risks: transitive versions can drift unless pinned. Commands in CLAUDE.md and in the Notion "Done when" (`uv run ...`) become `.venv/bin/python -m ...`.
- Follow-ups: pin exact versions; use `requirements-dev.txt` for pytest and ruff. Update CLAUDE.md checks and the README "run locally" to match.

## Links
- Official docs: https://pip.pypa.io/en/stable/user_guide/ , https://docs.python.org/3/library/venv.html
- Related ADRs: [0001](0001-repo-layout.md)
