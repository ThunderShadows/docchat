# 0032. Demo access: visitors ask for a key; the README shows the app with a GIF and screenshots

- **Status:** Accepted
- **Date:** 2026-12-23 (Asia/Calcutta)
- **Notion task:** README with screenshots, GIF, diagram and eval table (Order 29)
- **Decided by:** Sumanth

## Context
Every `/api` call needs the `X-API-Key` header (ADR 0016), so a visitor to https://docchat-514.pages.dev cannot use the app without a key. The key protects the free Gemini quota. The README has to say how someone can try the demo.

## Options considered
1. Ask me for a key: the README says so, with a way to contact me; the GIF and screenshots show everything.
2. Put a demo key in the README: easy to try, but anyone can use up the quota and the key would need rotating.
3. Build a read-only demo mode: new backend work beyond the MVP.

## Decision
Option 1. No key appears in the README, the repo, the screenshots or anywhere public.

In Sumanth's words: go with option A, "ask me for a demo key", and do not put any key in the README.

## Consequences
- Good: nobody can spend the Gemini quota without me knowing; nothing to rotate; no new code.
- Bad: a visitor cannot try the app on their own; the GIF and screenshots stand in for it.
- The README's contact line is the repository's issues and the GitHub profile, not an email address.
- The screenshots and GIF were taken from a local copy of the app with only PEP 8 and RFC 3339 loaded, so no private document appears. The Stats screenshot shows two local test questions and the README says so.

## Links
- Related: ADR 0016 (API key), ADR 0019 (frontend key storage), ADR 0028 (no eval panel), ADR 0031 (no paid domain)
