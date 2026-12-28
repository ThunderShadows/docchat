# 0008. Embedder selection: `embedder` setting, gemini by default

- **Status:** Accepted
- **Date:** 2026-12-11 (Asia/Calcutta)
- **Notion task:** Embeddings wrapper with a fake embedder for tests (Order 6)
- **Decided by:** Sumanth

## Context
CLAUDE.md requires that tests never call the network and that the fake embedder is chosen by one setting. The name, allowed values and default of that setting decide whether a mistake costs free-tier quota (a test hitting Gemini) or silently serves meaningless search results (production running on fake vectors). `Settings` currently requires `GEMINI_API_KEY`, which tests do not have.

## Options
1. **`embedder` setting, default `gemini`** - tests set `EMBEDDER=fake` in `tests/conftest.py`; the key is required only when the value is `gemini`. A missing key in production fails at startup. A test mistake is guarded by a test.
2. **`embedder` setting, default `fake`** - safest for tests, but forgetting `EMBEDDER=gemini` in production gives a healthy-looking app with meaningless answers.
3. **Automatic: fake when the API key is empty** - no new setting, but implicit: on a laptop with the key set, tests would hit the network, and a mistyped key name in production would silently fall back to the fake.

## Decision
Option 1. `embedder` is a `Literal["gemini", "fake"]` in `Settings`, defaulting to `gemini`. `GEMINI_API_KEY` is required only when `embedder == "gemini"`. `tests/conftest.py` sets `EMBEDDER=fake` before settings are read, and a guard test asserts that the embedder used under pytest is the fake.

## Consequences
- Good: production misconfiguration fails loudly at startup; tests need no key; the choice is one explicit, visible setting.
- Bad / risks: if conftest ever stops setting `EMBEDDER=fake`, a test could call Gemini; the guard test exists to catch that. `Settings` gets a validator and `gemini_api_key` becomes optional with an empty default.
- Follow-ups: `.env.example` documents `EMBEDDER=gemini`. `DATABASE_URL` stays required for now and is revisited when the DB-backed tests arrive (task 7/8). Interface and rate-limit handling are decided separately (next ADR).

## Links
- Official docs: https://docs.pydantic.dev/latest/concepts/pydantic_settings/ , https://docs.pytest.org/en/stable/how-to/monkeypatch.html
- Related ADRs: [0003](0003-embedding-model.md), [0004](0004-embeddings-client-library.md)
