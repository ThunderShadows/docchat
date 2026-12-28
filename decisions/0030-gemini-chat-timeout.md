# 0030. A 30-second timeout on the Gemini chat call (retried once), and catching the SDK's real network errors

- **Status:** Accepted
- **Date:** 2026-12-22 (Asia/Calcutta)
- **Notion task:** none of its own; found while testing task 26 (Deploy frontend on Cloudflare Pages)
- **Decided by:** Sumanth

## Context
During the browser test on the deployed site, one question waited 1.13 minutes before the answer began, with an already-open connection (0 ms connect in the Network tab).
- The Render log showed `LLM provider gemini failed (attempt 1): gemini: HTTP 503` at 12:26:42 UTC and the `POST /api/ask 200` at 12:26:43. So the first Gemini attempt took about 66 seconds to come back with a 503, and the automatic retry (ADR 0014) succeeded in about a second.
- The Gemini chat call has no timeout of its own, so a stuck model can hold a request for as long as the server wants. The same model gave 503 errors and one 120-second timeout in the eval runs earlier the same day.
- A probe against a local server that never answers showed that `google-genai` 3.8.0 raises its network errors (timeouts, refused connections) from the `httpx2` package. `httpx2` is pinned in `requirements.txt`, but its error classes are not subclasses of `httpx`'s. `GeminiLlm` caught only `httpx.TransportError`, so those errors would have escaped as a raw exception (an HTTP 500 from `/api/ask`) instead of the "AI service unavailable" message.
- The SDK takes its timeout in milliseconds and applies it to each wait for the server (the first byte and each gap between chunks), not to the whole answer.

## Options considered
1. Timeout and retry
   - A. 30 s timeout, a timeout stays retryable once (as today): this case would have succeeded after about 31 s; the worst case when Gemini is really down is about 61 s.
   - B. 30 s timeout, a timeout is not retried: always fails at 30 s, but this case would have failed even though the retry succeeded in a second.
   - C. Nothing: the user keeps waiting as long as Gemini takes.
2. Which errors to catch
   - A. Catch both `httpx` and `httpx2` transport errors in `GeminiLlm`.
   - B. Leave it as is: network errors from the SDK escape as raw errors.

## Decision
- 1A and 2A: a 30-second timeout on the Gemini chat call, set by the new setting `llm_timeout_seconds` (default 30, must be above 0), with the existing single retry unchanged; and `GeminiLlm` catches the `httpx2` errors as well as the `httpx` ones. Only the Gemini chat call changes. Grok and the embeddings stay as they were.

In Sumanth's words: check the log first, then add about a 30-second timeout to the Gemini chat call so a slow model fails fast with the existing "AI service unavailable" message, with tests, and change nothing else.

## Consequences
- Good: a model that holds a request open is cut off after about 30 s, and the retry that fixed the observed case runs after 31 s instead of 68 s; the user sees the existing message when Gemini stays down; real SDK network errors no longer end as a 500.
- Bad: when Gemini is down, a request can still wait about 61 s (two timed-out tries) before the message appears. A shorter timeout, or no retry on a timeout, would shorten that; the second option would have made the observed case fail.
- Bad: a legitimately slow first token over 30 s now fails the attempt. Normal answers start within a few seconds (about 1.6 to 5 s measured), so this should be rare.
- Bad: the code now imports `httpx2` directly, a package that the SDK brings in; if a future SDK version drops it, the import has to change.
- Not changed: the question-embedding call still has no timeout or retry (ADR 0009); Grok keeps its own 30 s connect and 60 s read timeouts.
- Follow-ups: tell the README reader that a first request after idle can take about a minute on the free host and that a model overload can add a delay; consider a timeout for the embedding call if it ever shows up in the logs.

## Links
- Related: ADR 0014 (LLM provider chain), ADR 0009 (embeddings), ADR 0027 (Render API)
