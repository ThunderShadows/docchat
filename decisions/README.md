# Decisions (ADRs) - DocChat

One file per decision: `NNNN-kebab-slug.md` (0001, 0002, ...), created by `/decide` from `_template.md` after **I** choose. Accepted ADRs are never rewritten; a new ADR supersedes an old one and both link each other. Each ADR links its Notion task, and the task's "Decision links" lists the ADR.

| # | Title | Task | Status |
| --- | --- | --- | --- |
| 0001 | [Repo layout: monorepo without docs/](0001-repo-layout.md) | Repo and local setup (2) | Accepted |
| 0002 | [Python tooling: pip + requirements.txt](0002-python-tooling.md) | Repo and local setup (2) | Accepted |
| 0003 | [Embedding model: gemini-embedding-001 at 768](0003-embedding-model.md) | Config and embedding check (3) | Accepted |
| 0004 | [Embeddings client: langchain-google-genai](0004-embeddings-client-library.md) | Config and embedding check (3) | Accepted |
| 0005 | [Vector index: HNSW with cosine operators](0005-vector-index-hnsw.md) | Database schema (4) | Accepted |
| 0006 | [Migration tool: plain SQL files run with psql](0006-migration-tool-plain-sql.md) | Database schema (4) | Accepted |
| 0007 | [Chunk size and overlap: 800/100, configurable](0007-chunk-size-and-overlap.md) | Chunking (5) | Accepted |
| 0008 | [Embedder selection: `embedder` setting, gemini by default](0008-embedder-selection-setting.md) | Embeddings wrapper (6) | Accepted |
| 0009 | [Embedder interface and rate-limit handling: Protocol, fail fast](0009-embedder-interface-and-rate-limits.md) | Embeddings wrapper (6) | Accepted |
| 0010 | [Sync endpoints and sync psycopg](0010-sync-endpoints-and-driver.md) | Ingest and list (7) | Accepted |
| 0011 | [Database connections: one per request, one transaction per file](0011-connection-per-request.md) | Ingest and list (7) | Accepted |
| 0012 | [Tests use a separate throwaway docchat_test database](0012-test-database.md) | Ingestion unit tests (8) | Accepted |
| 0013 | [Retrieval: retrieve() embeds the question and returns Hit objects](0013-retrieval-function-shape.md) | Retrieval (9) | Accepted |
| 0014 | [Chat uses a provider chain: Grok first, Gemini Flash-Lite as fallback](0014-chat-provider-chain.md) | Prompt and LLM wrapper (10) | Accepted |
| 0015 | [POST /api/ask: SSE event shape, zero hits, query row timing, connection held](0015-ask-stream-design.md) | Streaming POST /api/ask (11) | Accepted |
| 0016 | [API access: X-API-Key as a router dependency (fail closed) and strict CORS](0016-api-key-dependency-and-cors.md) | Auth: X-API-Key and CORS (12) | Accepted |
| 0017 | [Idk threshold: drop weak hits, default min score 0.55](0017-idk-threshold.md) | "I don't know" threshold (13) | Accepted |
| 0018 | [Feedback and stats: last vote wins, NULL-aware aggregates](0018-feedback-and-stats.md) | Feedback and stats endpoints (14) | Accepted |
| 0019 | [Frontend scaffold: React Router, plain CSS, hand-written SSE parser, Vitest](0019-frontend-scaffold.md) | Frontend scaffold (16) | Accepted |
| 0020 | [Landing page: route layouts, key check before entering, static preview, honest copy](0020-landing-page.md) | Landing page (17) | Accepted |
| 0021 | [Documents screen: honest upload steps, sequential queue, checks before the request](0021-documents-screen.md) | Documents screen (18) | Accepted |
| 0022 | [Chat screen: transcript, citation chips, plain text, honest states](0022-chat-screen.md) | Chat screen (19) | Accepted |
| 0023 | [Stats screen: four honest cards, refresh on demand](0023-stats-screen.md) | Stats screen (20) | Accepted |
| 0024 | [Evaluation: two public documents, LLM-judge faithfulness, alternative-aware must-include, one JSON per run](0024-evaluation-design.md) | Evaluation (21) | Accepted |
| 0025 | [CI with GitHub Actions: two parallel jobs, explicit migration step, eval tests later](0025-ci-github-actions.md) | CI with GitHub Actions (23) | Accepted |
| 0026 | [Neon database: Singapore, pooled string for the app, owner role, a read-only check script](0026-neon-database.md) | Deploy database on Neon (24) | Accepted |
| 0027 | [Render API deployment: native Python, dashboard by hand, connect timeout and one retry](0027-render-api-deployment.md) | Deploy API on Render (25) | Accepted |
| 0028 | [Skip the optional eval panel and recent-questions list on Stats](0028-skip-eval-panel.md) | (Optional) Eval panel and recent questions on Stats (22) | Accepted |
| 0029 | [Frontend on Cloudflare Pages: Git integration, one allowed origin, no PR previews](0029-cloudflare-pages-frontend.md) | Deploy frontend on Cloudflare Pages (26) | Accepted |
| 0030 | [A 30-second timeout on the Gemini chat call, and catching the SDK's real network errors](0030-gemini-chat-timeout.md) | found while testing Deploy frontend on Cloudflare Pages (26) | Accepted |
| 0031 | [No paid domain: a path redirect from sumanth.is-a.dev/docchat to the Pages site](0031-no-paid-domain-is-a-dev-redirect.md) | Buy sumanthsg.dev on Cloudflare Registrar (27, skipped) | Accepted |
| 0032 | [Demo access: visitors ask for a key; README shows the app with a GIF and screenshots](0032-demo-access-ask-for-a-key.md) | README (29) | Accepted |
| 0033 | [Write-up: an honest null result on dev.to](0033-writeup-null-result-devto.md) | Write-up (30) | Accepted |
| 0034 | [The portfolio's DocChat card links straight to the live site](0034-portfolio-card-links-to-live-site.md) | Ship check (31) | Accepted |
| 0035 | [The write-up lives on Medium only](0035-writeup-on-medium-only.md) | Write-up (30) / Ship check (31) | Accepted |
