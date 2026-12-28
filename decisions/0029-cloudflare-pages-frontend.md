# 0029. Frontend on Cloudflare Pages: Git integration, one allowed origin, no PR previews

- **Status:** Accepted
- **Date:** 2026-12-22 (Asia/Calcutta)
- **Notion task:** Deploy frontend on Cloudflare Pages (Order 26)
- **Decided by:** Sumanth

## Context
The React frontend (`frontend/`, Vite, `npm run build` writes `dist/`) must be served from a free static host and talk to the API on Render (ADR 0027). Facts read on 2026-12-22 from developers.cloudflare.com/pages:
- Free limits: 500 builds a month, 1 build at a time, 20-minute build timeout, 20,000 files per site, 25 MiB per file, 100 custom domains per project.
- The React (Vite) preset uses `npm run build` and `dist`; a root directory can be set for a subdirectory. The default Node is 22 (pinned with `NODE_VERSION`). Environment variables are available at build time and change only on the next deployment.
- Pages answers unknown paths with the root `index.html` unless a top-level `404.html` exists, so the `BrowserRouter` deep links work without a `_redirects` file. `frontend/public/` holds only a favicon.
- A Git-connected project cannot switch to Direct Upload later. Cloudflare's docs now say new Git-connected web apps should use Workers Builds; Pages is still supported and is what the task names.
- Not stated in the docs I could read: whether the free plan needs a payment card (the pricing page returned 404), whether a taken project name gets a random suffix, and the GitHub app's permission scope.
- The frontend reads `VITE_API_URL` at build time (default `http://localhost:8000`); the access key is typed by the user and stays in the browser. The backend allows exactly one origin, `ALLOWED_ORIGIN`, compared without a trailing slash.

## Options considered
1. Deploy method
   - A. Pages with Git integration: Cloudflare builds from GitHub on every push to `main`; no token to store.
   - B. Pages with Direct Upload: CI builds and runs `wrangler pages deploy`; needs a Cloudflare API token as a GitHub secret and a new CI job.
   - C. Workers static assets: the newer recommended path, but the address is `*.workers.dev`, not the `*.pages.dev` named in the task.
2. `ALLOWED_ORIGIN`
   - A. One origin, no code change; set to the pages.dev address now and changed again in task 27.
   - B. A comma-separated list, so both addresses work during the switch (small code change plus tests).
3. PR preview builds
   - A. Off: production builds only.
   - B. Default: a public preview URL for every PR.

## Decision
1. **A, Pages with Git integration.** Project from the `docchat` repo (access granted to that one repo only), root directory `frontend`, preset React (Vite), build command `npm run build`, output directory `dist`, variables `VITE_API_URL` (the Render API address) and `NODE_VERSION=22`.
2. **A, one origin, no code change.** On Render, `ALLOWED_ORIGIN` is set by hand to the exact pages.dev address with no trailing slash. In task 27 it is changed to the custom domain.
3. **A, previews off.** Only the production branch builds.

In Sumanth's words: go with all three recommendations: Pages with Git integration, a single origin with no code change, and turn the PR previews off.

## Consequences
- Good: no token or extra CI job; pushes to `main` deploy on their own; no code change; fewer builds against the 500-a-month limit; no public preview URLs that cannot reach the API anyway.
- Bad: Cloudflare's GitHub app gets access to the repo, and the project cannot be switched to Direct Upload later. If Cloudflare retires Pages for Git projects, a move to Workers Builds will be needed.
- Bad: a push to `main` builds the frontend even when only the backend changed, and it uses a build from the monthly 500.
- Bad: after task 27 the pages.dev address will no longer be allowed by the API, so the public address must be the custom domain.
- Bad: changing `ALLOWED_ORIGIN` redeploys the API on Render.
- Secrets: none are added. `VITE_API_URL` is public by design. The API key is typed by the user and never enters the build or any Cloudflare setting.
- Follow-ups: set `ALLOWED_ORIGIN` after the first deploy; check CORS with curl and the full flow in the browser; README note on the sleep and cold-start limits; task 27 (custom domain and `ALLOWED_ORIGIN`).

## Links
- https://developers.cloudflare.com/pages/platform/limits/
- https://developers.cloudflare.com/pages/framework-guides/deploy-a-react-site/
- https://developers.cloudflare.com/pages/configuration/build-configuration/
- https://developers.cloudflare.com/pages/configuration/serving-pages/
- https://developers.cloudflare.com/pages/configuration/branch-build-controls/
- Related: ADR 0027 (Render API), ADR 0019 (frontend scaffold)

## Addendum 2026-12-22: first deploy and what it showed
Written after the site went live; the three decisions above are unchanged.

- **Result.** The Pages project `docchat-514` (address `docchat-514.pages.dev`) builds `frontend/` on Cloudflare with `VITE_API_URL` pointing at the Render API. `/`, `/stats`, `/chat`, `/documents` and an unknown path all return 200 (SPA fallback). The built JavaScript contains the API address and no key patterns. `ALLOWED_ORIGIN` on Render is `https://docchat-514.pages.dev`: a preflight from that origin gets 200 with the matching allow-origin header; `evil.example`, `other.pages.dev` and `http://localhost:5173` get 400 with none.
- **Full flow in the browser (Sumanth, with the real key):** key entry, upload of a 4-page PDF (8 chunks), cited streaming answers with sources and pages, a thumbs-up counted, the Stats cards (3 questions, median 3.5 s, thumbs-up 100%, average top match 0.77) and the message "That key was not accepted" for a wrong key. No console errors.
- **Delays seen, not caused by the frontend.** The first request took about 58 s (Render's free instance waking from sleep, measured in the Network tab). One ask waited 1.13 minutes before the first token with an already-open connection, so the time was spent inside the API; the cause was not confirmed (the Render log was not read). The Gemini chat call has no timeout of our own, and the same model gave 503 errors and a 120-second timeout during the eval runs today.
- **Setup detour.** The Cloudflare dashboard's "Create application" menu opens the newer Workers flow (`*.workers.dev`), which ADR 0029 rejected; the Pages project was created through the legacy Pages route instead.
- **Not confirmed.** That preview deployments are switched off (decision 3) was not reported back.
- **Open for a later decision:** an explicit timeout on the Gemini chat call; whether to hide the Render cold start (README note, or a keep-alive ping); `ALLOWED_ORIGIN` moves to the custom domain in task 27.
