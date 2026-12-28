# 0020. Landing page: route layouts, key check before entering, static preview, honest copy

- **Status:** Accepted
- **Date:** 2026-12-17 (Asia/Calcutta)
- **Notion task:** Screen: Landing page (desktop + mobile) (Order 17)
- **Decided by:** Sumanth (took the recommendations, and set the copy)

## Context
The landing page (wireframes `docchat-01-landing` and `docchat-01b-landing-mobile`) is the front door of the demo: an access-key box, an example answer, three feature cards and a footer. It has a marketing header (How it works, Demo, GitHub, Write-up, Open app, a hamburger on phones) that differs from the in-app nav (Home, Documents, Chat, Stats). Some wireframe text describes things the app does not do or say, and the project rule is that nothing unmeasured or not live is claimed.

## Options
1. **Header:** (a) route-level layouts (landing gets its own header, other screens keep the app nav); (b) one header everywhere.
2. **"Try the demo":** (a) save the key and go to `/chat`; (b) check the key with one request first, show an inline error on 401, and only then save it and go to `/chat`.
3. **Preview card:** (a) static markup with a blinking cursor; (b) a typewriter animation; (c) a real call to the backend.
4. **Copy:** keep the wireframe wording, or change what is not true.

## Decision
- **Route layouts (1a).** React Router layout routes: `LandingLayout` (marketing header) for `/`, and `AppLayout` (app nav, page container) for `/documents`, `/chat`, `/stats` and the not-found route. The waking banner shows in both. On phones the marketing nav collapses into a hamburger menu.
- **Check the key first (2b).** "Try the demo" sends `GET /api/stats` with the typed key (not yet saved). 401 shows "That key was not accepted" inline. Other failures (unreachable, 429, 5xx) show their message and nothing is saved. On success the key is saved in `localStorage` and the app goes to `/chat`. The key input is a password field. A saved key shows a "Clear key" action. With a key already saved, an empty box and "Try the demo" go straight to `/chat`.
- **Static preview (3a).** Plain markup of an example question and answer with citation chips, source chips and a blinking cursor (no blinking for people who prefer reduced motion). It is labelled as an example. No API call.
- **Honest copy (4):**
  - No claim of a "daily request limit" (there is none). The note under the key box reads: "Free demo · shared access key · key stored only in your browser".
  - The stack chips show the real stack: Gemini embeddings, Grok chat with Gemini fallback, FastAPI, Postgres + pgvector, React. LangChain is not listed.
  - The "no answer" card quotes the app's real message: "I don't know — that isn't covered in your documents."
  - Write-up and Contact show as "coming soon" and are not links. No email address appears anywhere. GitHub links to the public repository (https://github.com/ThunderShadows/docchat, confirmed public).
- **Styling:** the accent changes from blue to near-black to match the grayscale wireframes.

## Consequences
- Good: a wrong key is found at the door instead of on the first question; the page makes no claim the code does not back; the pieces (header, key box, preview card) are small components.
- Bad / risks:
  - The key check spends one request, and on a sleeping host it is the request that wakes it, so it can take up to a minute (the banner covers this).
  - The page describes features of screens built in later tasks (upload, streamed answers, citations). Accurate for the finished app, not for a deploy made earlier.
  - The check shows the server accepts the key, not that `/api/ask` works (all `/api` routes share one key).
  - The preview is an example, not evidence: it must stay labelled and never be presented as measured output.
  - The footer text and stack chips can drift from the real stack (for example if the chat provider order changes); check them in `/ship-check`.
- Follow-ups: real Write-up and Contact links when they exist (nothing with a private email); the app screens (tasks 18-20).

## Links
- Official docs: https://reactrouter.com/start/declarative/routing#layout-routes , https://developer.mozilla.org/en-US/docs/Web/CSS/@media/prefers-reduced-motion , https://www.w3.org/WAI/ARIA/apg/patterns/disclosure/
- Related ADRs: 0016 (API key and CORS), 0019 (frontend scaffold)
