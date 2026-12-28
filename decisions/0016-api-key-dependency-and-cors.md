# 0016. API access: X-API-Key as a router dependency (fail closed) and strict CORS

- **Status:** Accepted
- **Date:** 2026-12-17 (Asia/Calcutta)
- **Notion task:** Auth: X-API-Key check and CORS (Order 12)
- **Decided by:** Sumanth

## Context
The public demo spends free-tier quota (Gemini) and paid credit (Grok), so `/api/*` must not be open to anyone with the URL. The browser frontend runs on another origin, so CORS must be set, but only for that origin.

## Options
1. **Dependency** - `require_api_key` attached once to a router that holds all `/api/*` routes. Routes outside it (`/health`) stay open. Easy to override and test.
2. **Middleware** - one check for every request, including future routes. Needs an allow-list for `/health`, `/docs` and CORS preflight `OPTIONS`; a mistake there either breaks the browser or leaves a hole.

## Decision
Option 1 (dependency, not middleware).
- `require_api_key` reads the `X-API-Key` header and is attached once to an `APIRouter(prefix="/api")` that holds the documents and ask routes. `/health` (and the FastAPI docs pages) stay outside that router.
- **Comparison:** `secrets.compare_digest` on bytes (constant time). Never `==`.
- **Fail closed:** a missing or wrong key gives 401. If `API_KEY` is empty or unset, every `/api/*` request is rejected, including a request that sends an empty header. An explicit setting `AUTH_DISABLED=true` turns the check off for local development only; it must never be set in production. The app logs a warning at startup when it is on.
- **CORS:** `allow_origins=[ALLOWED_ORIGIN]`, `allow_methods=["GET", "POST", "OPTIONS"]`, `allow_headers=["X-API-Key", "Content-Type"]`, `allow_credentials=False` (no cookies). The CORS middleware is outermost, so even a 401 carries the CORS headers and the browser can read it.
- **Tests:** the shared `client` fixture sets a known test key and sends it by default; `anon_client` sends none. The tests cover missing key, wrong key, correct key, `/health` open, empty-key fail closed, `AUTH_DISABLED`, and CORS.

## Consequences
- Good: a small, explicit gate; the 401 comes before body validation (a caller without the key cannot probe the schema); the health check works without a key; the same key check applies to every future `/api` route that is added to the router.
- Bad / risks:
  - One shared key, no per-user identity or revocation (rotate by changing the env var). The frontend asks the user to type it, so it lives in the browser; it is an access gate for a demo, not user authentication.
  - A new route added to `app` instead of the router would be open by mistake; the test for "every `/api` route needs a key" guards this.
  - No rate limiting yet; a leaked key can still burn quota. Revisit with a per-key limit if the demo is shared widely.
  - The FastAPI docs pages (`/docs`, `/openapi.json`) stay public unless disabled in production.
  - The key travels in a header, so production must use HTTPS. Do not accept it as a query parameter (URLs get logged).
  - `AUTH_DISABLED=true` in a deployed environment would silently open everything; the startup warning is the only guard.
- Follow-ups: the frontend key prompt (task 16 onward); set `API_KEY`, `ALLOWED_ORIGIN` and no `AUTH_DISABLED` in the host's environment (task 25); consider hiding `/docs` in production.

## Links
- Official docs: https://fastapi.tiangolo.com/tutorial/dependencies/ , https://fastapi.tiangolo.com/tutorial/bigger-applications/ , https://fastapi.tiangolo.com/tutorial/cors/ , https://docs.python.org/3/library/secrets.html#secrets.compare_digest
- Related ADRs: [0001](0001-repo-layout.md), [0010](0010-sync-endpoints-and-driver.md), [0015](0015-ask-stream-design.md)
