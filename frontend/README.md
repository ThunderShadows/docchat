# DocChat frontend

React 19 + Vite + TypeScript (strict). This is the scaffold: routes (`/`, `/documents`, `/chat`, `/stats`), the API client, the SSE reader and the "waking the server" banner. The screens come next.

## Commands

```bash
npm install
npm run dev     # http://localhost:5173
npm run build   # type-check + production build
npm run lint
npm test        # Vitest
```

## Configuration

- `VITE_API_URL` is the backend address (default `http://localhost:8000`). Copy `.env.example` to `.env` to change it. It is read at build time, so it is public: never put a secret in it.
- The access key is typed by the user and stored in this browser's `localStorage` (`docchat.apiKey`). It is sent as `X-API-Key` on every request.

## Files

- `src/api.ts` - the only module that calls the backend (key header, errors, slow-request tracking).
- `src/sse.ts` - reads a POST response as server-sent events (`EventSource` cannot send a header).
- `src/pages/` - one file per route. `src/components/` - shared pieces.

## Node version

Needs Node 20.19 or newer. Vitest 4 and React Router 7 are used on purpose: the next major versions of both need Node 22 or newer.
