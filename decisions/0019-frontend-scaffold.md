# 0019. Frontend scaffold: React Router, plain CSS, hand-written SSE parser, Vitest

- **Status:** Accepted
- **Date:** 2026-12-17 (Asia/Calcutta)
- **Notion task:** Frontend scaffold: React + Vite, API client, SSE reader, key storage (Order 16)
- **Decided by:** Sumanth (took the recommendations); version pins chosen by Claude because of the local Node version (see below)

## Context
The backend is done (M3). M4 builds four screens (landing, documents, chat, stats) in React 19 + Vite + TypeScript (strict). Before the screens, the app needs routing, a small API client that sends the user-typed key, a way to read the POST `/api/ask` event stream, and a banner for the sleeping free host.

## Options
1. **Router:** (a) React Router; (b) TanStack Router; (c) no router, state-based screens.
2. **Styling:** (a) plain CSS with CSS variables; (b) Tailwind.
3. **SSE reading:** (a) small hand-written parser over `fetch` + a stream reader; (b) a library such as `@microsoft/fetch-event-source`; (c) native `EventSource` (GET only, no custom headers, so it cannot call `/api/ask`).
4. **Tests:** (a) Vitest for the parser and client only; (b) Vitest plus Testing Library for components now.

## Decision
- **React Router** with routes `/`, `/documents`, `/chat`, `/stats` (plus a not-found route). Real URLs, and the landing page's "Open app" link goes to `/chat`.
- **Plain CSS with CSS variables** (colours, spacing, radius, fonts in `:root`), no Tailwind. The values are placeholders until the screens match the wireframes.
- **Hand-written SSE parser**: buffers partial chunks, splits events on blank lines, reads `event:` and `data:` lines (joins several `data:` lines with `\n`, ignores `:` comments), and decodes bytes with a streaming `TextDecoder` so a multi-byte character split across chunks survives. An event cut off at end of stream is discarded, as in the SSE spec.
- **API client** (`api.ts`): one place that reads the key from `localStorage`, adds `X-API-Key`, reads the base URL from `VITE_API_URL` (default `http://localhost:8000`), and turns error responses into one `ApiError`. A request that has not answered after 5 s switches the "waking the server" banner on; it switches off when the response arrives.
- **Vitest** for the parser, the byte-stream reader, the key header and the 5 s banner timing. No component-testing libraries yet.
- **Version pins (Node 20.19.6 on this machine):** React 19 and Vite 8 (`create-vite` default) run on Node 20.19. The newest majors of the other two do not: Vitest 5 needs Node >= 22.12 and React Router 8 needs Node >= 22.22. So the project uses **Vitest 4** (Node ^20, Vite up to 8) and **React Router 7** (Node >= 20). Nothing is installed globally and the machine's Node is unchanged.

## Consequences
- Good: no extra runtime dependencies beyond React and React Router; the parser is small, understood and tested; the API surface is one file.
- Bad / risks:
  - Node 20 reached end of life in 2026. Staying on it holds the project on older majors; upgrading to Node 22 or 24 LTS later lets Vitest and React Router move up. The CI job (task 21) and the Cloudflare Pages build must set a Node version (>= 20.19) explicitly.
  - A hand-written parser can miss spec corners. It supports `\n` and `\r\n` line endings, not a lone `\r`, and ignores `id:` and `retry:`; the backend only sends `event:` and one-line `data:`.
  - Plain CSS has no design tokens beyond what we define and no utility classes, so each screen needs its own rules.
  - The key is stored in `localStorage` in clear text, readable by any script on the page (an XSS would expose it). Acceptable for a shared demo key that can be rotated; a different design would be needed for real accounts.
- Follow-ups: the screens (tasks 17-20); the match to the wireframes; CI and the Pages build Node version; bump Vitest and React Router after a Node upgrade.

## Links
- Official docs: https://react.dev/learn , https://vite.dev/guide/ , https://reactrouter.com/ , https://vitest.dev/ , https://html.spec.whatwg.org/multipage/server-sent-events.html , https://developer.mozilla.org/en-US/docs/Web/API/ReadableStream
- Related ADRs: [0015](0015-ask-stream-design.md), [0016](0016-api-key-dependency-and-cors.md)
