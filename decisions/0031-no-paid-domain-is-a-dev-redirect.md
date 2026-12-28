# 0031. No paid domain: a path redirect from sumanth.is-a.dev/docchat to the Pages site

- **Status:** Accepted
- **Date:** 2026-12-23 (Asia/Calcutta)
- **Notion task:** Buy sumanthsg.dev on Cloudflare Registrar (Order 27)
- **Decided by:** Sumanth

## Context
Task 27 was the only paid item in the plan: register `sumanthsg.dev` on Cloudflare Registrar (about $8.20 for the first year and $12.20 to renew) and then use `docchat.sumanthsg.dev` (task 28). The project rule is to stay on the free tier.
- The app already runs on free hosts: the frontend on Cloudflare Pages (`https://docchat-514.pages.dev`, ADR 0029) and the API on Render (ADR 0027). `ALLOWED_ORIGIN` on Render is the pages.dev address.
- `sumanth.is-a.dev` is already registered by Sumanth (a merged registration PR, 2026-11-22) and serves his portfolio through a CNAME to GitHub Pages.
- Read on 2026-12-23 from docs.is-a.dev: the service is free and states no payment or card requirement; a domain file can carry `redirect_config` with `custom_paths` (for example `"/docchat": "<url>"`); the Cloudflare Pages guide uses a CNAME to `*.pages.dev`. Not stated in the docs: the HTTP status of the redirect, whether the address bar changes or the address is proxied, whether `redirect_paths` is needed, review times, and whether HTTPS covers the redirect.
- is-a.dev's terms (the repository copy) also say: root subdomains are for developer portfolios and non-commercial software projects; they prohibit "conversational AI websites or apps similar to Claude, Gemini, ChatGPT" and root-subdomain sites behind a login page; and the service may terminate a subdomain at any time and gives no uptime or permanence guarantee.
- The redirect pull request (#67209 in is-a-dev/register) adds `"redirect_config": {"custom_paths": {"/docchat": "https://docchat-514.pages.dev"}}` to `domains/sumanth.json`. On 2026-12-23 it was open and not merged; three of its four checks passed and the `Tests` check had failed (the reason was not readable without logging in).

## Options considered
1. Buy `sumanthsg.dev` and serve `docchat.sumanthsg.dev` (paid, original plan).
2. Free: a path redirect on the existing `sumanth.is-a.dev` domain to the pages.dev site.
3. Free, noted from the docs and not chosen: a dedicated is-a.dev subdomain with a CNAME to the Pages project (the address would stay on the is-a.dev name, but Pages needs the custom domain added through Cloudflare's API because of the Public Suffix List).

## Decision
Option 2. Do not buy a domain. Task 27 is skipped. The pages.dev address stays the real address of the app, and `https://sumanth.is-a.dev/docchat` is a pointer to it once the pull request is merged.

In Sumanth's words: stay on the free tier, do not buy sumanthsg.dev, and use the is-a.dev method, a path redirect from `https://sumanth.is-a.dev/docchat` to `https://docchat-514.pages.dev`.

## Consequences
- Good: no cost and no card; no change to Render or Pages; `ALLOWED_ORIGIN` stays the pages.dev address because the browser ends up on that origin; the existing portfolio domain gets a project link.
- Bad: it is not a custom domain. The app is not served from the is-a.dev name; the visitor lands on pages.dev (not yet verified whether the address bar changes). The README must give the pages.dev address as the real one and must not call the redirect live until it has been merged and tested.
- Bad: the redirect depends on volunteers merging the pull request (no review time is stated) and on is-a.dev's terms, which may not accept a chat-style app or a site behind an access key, and which allow termination at any time. If the pull request is refused or the redirect is removed, the plan falls back to the pages.dev address alone.
- Bad: the pull request's `Tests` check had failed when last read; if the cause is the missing `redirect_paths` or the file layout, it has to be fixed by Sumanth, not by Claude, because is-a.dev asks for pull requests written by hand.
- Task 28 (custom domain with HTTPS on `docchat.sumanthsg.dev`) no longer applies as written and needs its own decision. `CLAUDE.md` still names `docchat.sumanthsg.dev` as the live target and is Sumanth's file to update.
- Follow-ups: once the pull request is merged, test the redirect with curl (status code, location, HTTPS, deep link) and record it; README live link and free-tier note use the pages.dev address and the redirect only if it works.

## Links
- https://docs.is-a.dev/domain-structure/
- https://docs.is-a.dev/guides/cloudflare-pages/
- https://github.com/is-a-dev/register/blob/main/TERMS_OF_SERVICE.md
- https://github.com/is-a-dev/register/pull/67209
- Related: ADR 0029 (Cloudflare Pages), ADR 0027 (Render API)

## Addendum 2026-12-23: task 28 is skipped too
Written after Sumanth's decision; the decision above is unchanged.

- Task 28 ("Custom domain: docchat.sumanthsg.dev with HTTPS") exists only to put the app on a domain that is not going to be bought, so it no longer applies as written. Sumanth skipped it with option A: it is not rewritten and not left open.
- The pages.dev address stays the live address; `ALLOWED_ORIGIN` on Render stays the pages.dev address.
- Checking the is-a.dev redirect once its pull request is merged (status code, address bar, HTTPS, deep link) moves into the README work (task 29) and the final ship check; the README uses the redirect only if it works.

## Addendum 2026-12-23: ship-check deviation
Written after Sumanth's decision at the final ship check; the decision above is unchanged.

- `docs/definition-of-done.md` (section 4) and the M6 exit check still name `https://docchat.sumanthsg.dev`. Sumanth decided to leave them as written and treat the missing subdomain as a documented deviation. `docs/` is not edited.
- The live URL is `https://docchat-514.pages.dev`. Checked on 2026-12-23: HTTP 200, certificate issued by Let's Encrypt, verified, valid until 2027-03-22.
- `https://sumanth.is-a.dev/docchat` returned 404 on 2026-12-23 because pull request #67209 was still open (its `Tests` check had failed). It stays optional and must not be claimed as live until it is merged and tested.
- `CLAUDE.md` and the Notion project page still mention `docchat.sumanthsg.dev`; those are Sumanth's to edit.

## Addendum 2026-12-24: the portfolio links directly
Written after Sumanth's decision; the decision above is unchanged. The optional `sumanth.is-a.dev/docchat` redirect is replaced by a direct link on the portfolio's DocChat card (ADR 0034). Pull request #67209 is no longer needed.
