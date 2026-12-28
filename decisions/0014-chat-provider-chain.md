# 0014. Chat uses a provider chain: Grok first, Gemini Flash-Lite as fallback

- **Status:** Accepted
- **Date:** 2026-12-16 (Asia/Calcutta)
- **Notion task:** Prompt and LLM wrapper (Gemini; Groq or Ollama backup) (Order 10)
- **Decided by:** Sumanth

## Context
Sumanth sees frequent 429 and some 500 responses on the Gemini free tier, and has a Grok (xAI) API key. Chat answers must stream, and tests must stay offline. Embeddings are a separate concern and are not affected (ADR 0003, 0008).

## Options
1. **Gemini only, with retries** - free, but the 429s stay.
2. **Provider chain: Grok first, Gemini Flash-Lite as fallback** - fewer visible failures; Grok is paid.
3. **Gemini first, Grok as fallback** - spends paid credit only when the free tier fails; but users first wait through Gemini's failures.

## Decision
Option 2 (Sumanth's choice):
- Chat uses an ordered chain. Primary: Grok (xAI) with a non-reasoning chat model. Fallback: Gemini Flash-Lite. Any other OpenAI-compatible provider (Groq, Ollama) can be added later with the same client class.
- **Embeddings stay on Gemini `gemini-embedding-001` at 768 dimensions. Grok is used for chat only.**
- On 429, 5xx or a network error, retry once with a short exponential backoff (0.5 s), then fall through to the next provider. Other errors (for example 401) fall through without a retry.
- Fallback and retry only happen before the first token. If a stream breaks after output has started, the caller gets a friendly "interrupted" error and the next provider is not tried (it cannot continue the same answer).
- `Llm` is a `typing.Protocol` with `stream(system, user) -> Iterator[str]`. `FakeLlm` is chosen by one setting (`LLM=fake`), forced by `conftest.py`, so tests need no key and no network.
- If every provider fails, `LlmUnavailableError` carries a friendly message (rate-limited or unavailable) for the API to return.
- Model names, the chain order and the retry delay are settings, not code, so they can change without edits.

## Consequences
- Good: far fewer visible 429s; one place (`llm.py`) knows about providers; tests exercise the real HTTP and streaming parsing through a mock transport; adding Groq or Ollama is a small change.
- Bad / risks:
  - **💰 Grok API is not free.** Third-party price trackers list the flagship Grok 4.7 at about $2 per million input tokens and $6 per million output tokens; no confirmed free tier. Nothing calls Grok unless `GROK_API_KEY` is set, and Sumanth must say yes before the first real call. Check docs.x.ai for the real price and set a spend limit in the xAI console.
  - **Model names are unverified.** The default `grok-4.20-0309-non-reasoning` came from a price tracker, not from xAI docs. The Gemini default (`gemini-3.1-flash-lite`) came from Google's pricing page snapshots. Both must be confirmed on the first real call.
  - **Privacy:** question text and retrieved chunks are sent to xAI (and Google). The README must tell users not to upload private documents to the demo.
  - Latency: a failing primary adds up to about 0.5 s of backoff plus the failed attempts before the fallback answers.
  - Free tier of Gemini remains the only no-cost path; if Grok credit runs out, the chain degrades to Gemini.
- Follow-ups: verify both model names; set the xAI spend limit; the ask endpoint (task 12) maps `LlmUnavailableError` to HTTP 503 with its message; decide on caching or a per-IP limit if the public demo's Grok cost matters (tasks 24 and 25).

## Links
- Official docs: https://docs.x.ai , https://ai.google.dev/gemini-api/docs , https://ai.google.dev/gemini-api/docs/rate-limits , https://www.python-httpx.org/advanced/transports/
- Related ADRs: [0003](0003-embedding-model.md), [0008](0008-embedder-selection-setting.md), [0009](0009-embedder-interface-and-rate-limits.md)

## Note 2026-12-16 (verified while implementing task 10)
- `gemini-3.1-flash-lite` exists (found with a free models-list call, which also showed `gemini-3.5-flash-lite`). One real streaming call through the chain with only Gemini returned a reply.
- The Grok model name `grok-4.20-0309-non-reasoning` is still unverified: no Grok key has been used yet, and it came from a price tracker.
- Streaming and fallback are tested offline through `httpx.MockTransport`, a stub Gemini client and a scripted provider.
