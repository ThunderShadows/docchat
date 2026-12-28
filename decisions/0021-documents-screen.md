# 0021. Documents screen: honest upload steps, sequential queue, checks before the request

- **Status:** Accepted
- **Date:** 2026-12-17 (Asia/Calcutta)
- **Notion task:** Screen: Documents library and upload (Order 18)
- **Decided by:** Sumanth (took the recommendations)

## Context
The wireframe (`docchat-02-documents`) has a dropzone, an upload progress card with the steps Upload, Chunk, Embed, Ready, a duplicate note, and a documents table with search. The backend does the whole ingest inside one `POST /api/documents` and answers when everything is stored (201 for new, 200 with status "already ingested" for a duplicate, 400 invalid file, 413 over 10 MB, 429 embedding quota). It reports no stages. `GET /api/documents` returns id, filename, file_type, pages, chunks and created_at; there is no status field. The wireframe also has items that are not true for this app (a "daily limit" label, a "no delete button" note).

## Options
1. **Progress:** (a) honest steps from what the client really knows; (b) fake Chunk and Embed steps on a timer; (c) a new streaming progress endpoint.
2. **Several files:** a sequential queue or all at once.
3. **Validation:** check size and type in the browser first, or leave it all to the server.
4. **Table status and header:** what to show for status, and what to put in the header.

## Decision
- **Honest steps (1a).** Per file: "Uploading…" (request sent), "Processing on the server…" (body sent, waiting for the response), then "Ready" or "Already ingested", or an error. The bar is indeterminate while waiting. No Chunk or Embed stages are shown, because the client cannot know them.
- **Sequential queue (2).** One file at a time, in the order chosen, to stay inside the free embedding quota. A failed file does not stop the rest.
- **Checks before the request (3).** Files over 10 MB are rejected immediately, and only `.pdf`, `.txt` and `.md` (case-insensitive) are accepted. Rejected files never reach the network. If the server still refuses a file, its own message is shown (for example 400, 413 or 429).
- **Table (4).**
  - Columns Name, Type, Pages, Chunks, Status, Added. Pages show "–" for non-PDF files.
  - Status is "Ready" for every listed document. The gray "Already ingested" chip appears only for a duplicate result in the current session (the list itself does not know about duplicates).
  - Name search is client-side.
  - Header: only a key indicator ("Access key ✓" when a key is stored). No "daily limit" claim.
- **Totals (5).** "Total: N files · M chunks", computed from the list. The wireframe's "No delete button in the MVP" note is not shown.

## Consequences
- Good: the screen only claims what the client knows; no new backend work; the queue limits quota use.
- Bad / risks:
  - The indeterminate bar gives no sense of how long a large PDF takes.
  - "Processing on the server…" can last up to a minute on a cold free host, and the waking banner also appears after 5 s (known overlap, since the banner counts any slow request).
  - The key indicator only shows that a key is stored, not that it is still valid.
  - "Already ingested" is lost on reload.
  - The 10 MB limit is duplicated in the browser and the server; they can drift.
- Follow-ups: refine the banner so a slow upload does not say "waking the server" if the backend is awake; no delete button until it is in the plan.

## Links
- Official docs: https://developer.mozilla.org/en-US/docs/Web/API/FormData , https://developer.mozilla.org/en-US/docs/Web/API/HTML_Drag_and_Drop_API/File_drag_and_drop , https://developer.mozilla.org/en-US/docs/Web/API/File
- Related ADRs: 0019 (frontend scaffold), 0020 (landing page)

## Implementation note (2026-12-17, same task)
The decision lists two in-flight steps, "Uploading…" then "Processing on the server…". `fetch` gives no event for "request body fully sent", so showing both would need a guess or a timer, which is what option (b) rejected. The screen therefore shows one in-flight step, "Uploading and processing…", then "Ready" / "Already ingested" / "Failed: <server text>". The honesty rule is unchanged; only the label count is. Per-byte upload progress would need XMLHttpRequest and is out of scope.
