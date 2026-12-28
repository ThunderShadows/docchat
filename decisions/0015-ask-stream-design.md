# 0015. POST /api/ask: SSE event shape, zero hits, query row timing, connection held while streaming

- **Status:** Accepted
- **Date:** 2026-12-17 (Asia/Calcutta)
- **Notion task:** Streaming POST /api/ask (SSE: sources, token, done) (Order 11)
- **Decided by:** Sumanth

## Context
`/api/ask` joins retrieval (ADR 0013), the prompt and the chat chain (ADR 0014) and streams the answer to the browser. The frontend (tasks 16 to 18) and the eval read this contract, so its shape, its failure behaviour and what is stored in `queries` need fixing now.

## Decisions
**(a) Event shape.** Server-sent events over a `POST` (the frontend reads it with `fetch`), JSON on one line per `data:`:
- `event: sources` `data: {"sources": [{"id": 1, "filename": "...", "page": N, "text": "...", "score": 0.xx}, ...]}` (`id` is the citation number used as `[n]` in the answer)
- `event: token` `data: {"token": "..."}`
- `event: done` `data: {"query_id": 123, "latency_ms": N, "top_score": 0.xx}`
- `event: error` `data: {"message": "friendly message"}`, sent only if something fails after streaming has started. A failure before the stream begins is a normal HTTP error (429 for embedding rate limit, 503 for `LlmUnavailableError`, 422 for a bad body).

**(b) Zero hits.** If `retrieve()` returns nothing, the model is not called. The stream is one empty `sources` event, one `token` event with "I don't know — that isn't covered in your documents.", then `done`. A `queries` row is still saved (answer = that message, `top_score` NULL).

**(c) `queries` row timing.** Insert the row (answer and `latency_ms` NULL) before streaming starts. After the last token, or on an error, UPDATE it with the answer, `latency_ms` and `top_score`. If the client disconnects mid-stream, the row stays as it was written (answer and latency may be NULL).

**(d) Connection.** Fine at demo scale: the sync generator may hold its database connection for the whole stream. The `get_conn` dependency uses `scope="request"` so FastAPI closes the connection after the response has been sent, not before.

## Implementation notes
- To return a real 503 for an unavailable model, the endpoint pulls the first token before it returns the response. Headers therefore go out when the first token is ready, not earlier. A failure after that first token becomes an `error` event.
- `latency_ms` runs from the start of the request (retrieval included) to the last token.
- `top_score` is the best hit's score (rounded to 4 places in the event).

## Consequences
- Good: one clear contract for the frontend; no model cost for questions with no matching text; every question is recorded for the eval and the thumbs feedback (task 14); a real HTTP status for failures before the stream.
- Bad / risks: a streaming request pins a worker thread and a database connection for the whole answer, so concurrent asks are limited by the thread pool and Neon's connection limit (revisit with a pool at tasks 24 and 25). A client that disconnects leaves a row with NULL answer, so analytics must treat NULL `latency_ms` as "incomplete". The first byte waits for the first model token. Proxies can buffer SSE, so the response sets `Cache-Control: no-cache` and `X-Accel-Buffering: no`.
- Follow-ups: the frontend must parse `event:` lines from a `fetch` stream; the thumbs endpoint uses `query_id` from `done`; add the access-key check (`API_KEY`) to this route in the security task.

## Links
- Official docs: https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events , https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse , https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/
- Related ADRs: [0010](0010-sync-endpoints-and-driver.md), [0011](0011-connection-per-request.md), [0013](0013-retrieval-function-shape.md), [0014](0014-chat-provider-chain.md)
