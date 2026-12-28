# 0034. The portfolio's DocChat card links straight to the live site

- **Status:** Accepted
- **Date:** 2026-12-24 (Asia/Calcutta)
- **Notion task:** Resume bullets and final ship check (Order 31)
- **Decided by:** Sumanth

## Context
ADR 0031 planned `https://sumanth.is-a.dev/docchat` as a path redirect to the Pages site, through an is-a.dev pull request (#67209, open, failing its `Tests` check, 404 live on 2026-12-24). The portfolio `https://sumanth.is-a.dev/` is a static site in the repository ThunderShadows/ThunderShadows.github.io (plain `index.html`, `style.css`, `script.js`). Its project cards had no links.

## Options considered
1. Wait for the is-a.dev path redirect (depends on volunteers and on terms that prohibit chat-style apps and login-gated sites).
2. Link the DocChat card on the portfolio directly to https://docchat-514.pages.dev/ (no third party, works today).

## Decision
Option 2. In Sumanth's words: when anyone clicks the DocChat project on the portfolio, they go to the live site.

Implemented as a patch for the portfolio repository: the card title becomes a link (opens in a new tab, `rel="noopener noreferrer"`, an accessible label) whose click area covers the whole card; only the DocChat card changes. Tested in Chromium on a local copy: clicks on the image, the description and the title, and a touch tap at phone width, all open the live site; the other four cards still have no links.

## Consequences
- Good: no dependency on is-a.dev; the portfolio shows the project today; nothing is claimed that is not live.
- The is-a.dev pull request #67209 is no longer needed. Closing it is Sumanth's action (it is his pull request).
- Visitors still need an access key to use the app (ask-for-a-key, ADR 0032).
- The portfolio card text is unchanged (still lists LangChain among the tags, which is accurate: the text splitter and the Gemini embeddings wrapper).

## Links
- Related: ADR 0031 (no paid domain), ADR 0032 (demo access)
