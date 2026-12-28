# 0009. Embedder interface and rate-limit handling: Protocol, fail fast

- **Status:** Accepted
- **Date:** 2026-12-11 (Asia/Calcutta)
- **Notion task:** Embeddings wrapper with a fake embedder for tests (Order 6)
- **Decided by:** Sumanth

## Context
Ingestion makes many embedding calls on the Gemini free tier, and a quota error must not crash an upload with a raw traceback. The installed `langchain-google-genai` batches through `embed_documents(texts, batch_size=...)` but has no retry setting, and it re-raises every API failure as `GoogleGenerativeAIError` with the original `ClientError` attached as `__cause__`. The free-tier limits for `gemini-embedding-001` have not been checked yet.

## Options
1. **Protocol + classes with our own bounded retry** - retries 429s with backoff, then raises. Recovers short per-minute limits, but adds a retry loop and can block an upload request for about a minute on a free host.
2. **Protocol + classes, fail fast with a friendly error** - no retry; detect a rate limit through `__cause__` and raise a clear error the caller can show. Nothing hangs; a large upload that crosses a limit must be retried by the user.
3. **Plain functions branching on settings** - fewest lines, but the choice is hidden inside the functions and tests cannot inject a fake without patching.

## Decision
Option 2. `app/embeddings.py` defines an `Embedder` Protocol with `embed_documents(list[str])` and `embed_query(str)`. `GeminiEmbedder` wraps LangChain, calls `embed_documents` with `batch_size=50`, asserts that every vector has 768 numbers, and detects a rate limit by inspecting `__cause__` (the `ClientError`) to raise `EmbeddingRateLimitError`. `FakeEmbedder` is hash-based and deterministic, returning 768 floats. `get_embedder(settings)` chooses one using the `embedder` setting (ADR 0008). No retry for now; add one later only if real 429s show up.

## Consequences
- Good: no hidden sleeping; clear typed error; tests inject the fake through the same interface; the retry can be added inside `GeminiEmbedder` later without changing callers.
- Bad / risks: a big PDF that crosses a per-minute limit fails and must be uploaded again. Detecting a 429 through `__cause__` depends on the library keeping that structure, so a test with a stub client should cover it. Free-tier limits are still unchecked.
- Follow-ups: check the rate-limits page for `gemini-embedding-001`. Task 7 converts `EmbeddingRateLimitError` to a friendly HTTP response and relies on the single transaction per file so nothing is saved on failure.

## Links
- Official docs: https://ai.google.dev/gemini-api/docs/rate-limits , https://docs.python.org/3/library/typing.html#typing.Protocol
- Related ADRs: [0004](0004-embeddings-client-library.md), [0008](0008-embedder-selection-setting.md)
