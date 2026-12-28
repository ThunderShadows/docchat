# 0022. Chat screen: transcript, citation chips, plain text, honest states

- **Status:** Accepted
- **Date:** 2026-12-17 (Asia/Calcutta)
- **Notion task:** Screen: Chat with streaming answer, citations and sources (Order 19)
- **Decided by:** Sumanth (took the recommendations)

## Context
The wireframe (`docchat-03-chat`) has a conversation column (question bubbles, answer cards with `[n]` citation chips and thumbs, a dashed "no answer" card, an input and Send) and a Sources panel for the latest answer. The backend facts that shape it:
- `POST /api/ask` takes one question only: there is no memory of earlier turns.
- The stream is `sources` first, then many `token` events, then `done` (with `query_id`) or `error`.
- The "I don't know" path sends empty `sources` and streams the fixed message as a normal token; the model is not called.
- Failures before the first byte are HTTP errors (401, 429, 503); later failures arrive as an `error` event.
- Feedback is `POST /api/queries/{id}/feedback`; the last vote wins.
The wireframe also has items that are not true for this app (a "daily limit" label, a "best match score was below the threshold" line, "I could not find this in your documents").

## Options
1. History: a visual transcript, or only the latest exchange.
2. Citations: clickable chips tied to the source cards, or plain `[n]` text.
3. Answer rendering: plain text, or a Markdown renderer.
4. Thumbs: send at once with rollback, or lock after the first vote.
5. Layout on phones: where the Sources panel goes.

## Decision
- **Transcript (1a).** Past questions and answers stay on screen, but every question is asked on its own, and the screen says so in one line: "Each question is answered on its own." The transcript lives in memory only and is lost on reload.
- **Citation chips (2a).** `[n]` in the answer text becomes a chip. In the latest answer a chip is a button that highlights the matching card in Sources and scrolls it into view. A marker with no matching source (for example `[7]` when there are 3 sources) stays plain text. Chips in older answers are inert, because the panel shows only the latest answer's sources.
- **Plain text (3a).** No Markdown renderer and no new dependency. Whitespace and line breaks are kept.
- **Sources panel (4).** Sources of the latest answer, in the order the server sent them: `[n] file · p.N`, a snippet truncated to a few lines, and the score in small type.
- **"I don't know" (5).** When an answer finishes with no sources, it renders as a dashed card showing the message the server streamed (the exact "I don't know — that isn't covered in your documents."), and a second line "No sources shown". It does not claim the cause was the threshold. The Sources panel says there are none.
- **Errors and states (6).**
  - Visible, retryable messages for an `error` event, for 401/429/503 before streaming, and for a stream that ends without `done` ("The connection was interrupted").
  - A request in progress can be cancelled; the partial text is kept and marked "Stopped".
  - Send is disabled while a request runs.
  - With an empty library, a hint with a link to Documents.
- **Thumbs (7a).** A vote is sent at once and shown as chosen; if the request fails it rolls back and shows the error. A vote can be changed (the backend keeps the last one).
- **Phones (8).** The Sources panel stacks under the conversation.
- **No "daily limit" label (9).**

## Consequences
- Good: only what the server really sends is shown; the stream, citation and vote logic is plain functions and a reducer that can be unit-tested; no new dependency.
- Bad / risks:
  - A follow-up such as "and for refunds?" has no context, which is a real product limit (hinted, not hidden).
  - The model can cite a number that does exist but is the wrong source; the chips show the server's source, not proof the claim is supported.
  - Plain text loses any Markdown the model produces (lists, bold show as raw characters).
  - A cancelled request may still finish on the server (it is recorded in the stats as a normal query).
  - The transcript is lost on reload, and vote state is not restored.
  - An answer whose connection drops after some tokens has no `query_id`, so it cannot be rated.
- Follow-ups: conversation memory would need an API change (a later ADR); Markdown rendering if the answers need it; restore the last session from `sessionStorage` if wanted.

## Links
- Official docs: https://developer.mozilla.org/en-US/docs/Web/API/Streams_API/Using_readable_streams , https://developer.mozilla.org/en-US/docs/Web/API/AbortController , https://react.dev/reference/react/useReducer
- Related ADRs: 0015 (SSE shape), 0018 (feedback), 0019 (frontend scaffold)
