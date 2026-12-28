# 0035. The write-up lives on Medium only

- **Status:** Accepted
- **Date:** 2026-12-24 (Asia/Calcutta)
- **Notion task:** Write-up (Order 30) and final ship check (Order 31)
- **Decided by:** Sumanth

## Context
ADR 0033 chose an honest null-result write-up published on dev.to. After publishing it, Sumanth preferred Medium, with a longer article.

## Options considered
1. Keep dev.to only.
2. Medium as the main write-up, dev.to kept as a short version.
3. Medium only.

## Decision
Option 3. In Sumanth's words: "I prefer medium only." The README, the landing page and the link test point at the Medium story. Removing the dev.to post is Sumanth's own action, after the new links are live.

## Consequences
- Good: one canonical write-up; the numbers were re-checked against the saved run files, the README and ADRs before publishing; the article states the two post-hoc question-file edits (ADR 0024) and the README now says so too.
- Bad: Medium blocks automated readers (HTTP 403, Cloudflare), so the story cannot be checked by script; the link was checked by hand by Sumanth. The share URL carried a `?sharedUserId=` parameter, which was dropped.
- Medium's AI-content rules ask for disclosure of AI assistance near the top of the story.

## Links
- Supersedes the dev.to choice in ADR 0033.
- Related: ADR 0024, ADR 0034
