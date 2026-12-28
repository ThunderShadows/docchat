# 0003. Embedding model: gemini-embedding-001 at 768 dimensions

- **Status:** Accepted
- **Date:** 2026-12-09 (Asia/Calcutta)
- **Notion task:** Config, free Gemini key and a 768-number embedding check (Order 3)
- **Decided by:** Sumanth

## Context
DocChat stores 768-dimension vectors in pgvector (`vector(768)`) and searches by cosine distance. Gemini embedding models return 3072 numbers by default and can be asked for a smaller size with `output_dimensionality`; 768 is one of Google's recommended sizes. Free-tier availability and limits for each model were not confirmed from the docs and must be checked against the key in AI Studio.

## Options
1. **gemini-embedding-001** - the established model. Truncation to 768 works. Vectors below 3072 are not normalized automatically, but cosine distance ignores vector length. Older model.
2. **gemini-embedding-2 (preview)** - newer, normalizes truncated vectors automatically. Its name is `-preview`, so it may change or be retired, which would force re-embedding every chunk. Text-only through the LangChain interface.

## Decision
Option 1, `gemini-embedding-001`, with `output_dimensionality=768`. Chosen for stability: a retired or changed model would mean re-embedding all stored chunks.

## Consequences
- Good: stable model; 768 matches the schema; cosine search is unaffected by missing normalization.
- Bad / risks: free-tier limits unverified; if anything switches to dot product or inner product, vectors must be normalized by hand. The 768 length must be asserted, because the dimension is passed as a setting and a silent fallback to 3072 would break inserts.
- Follow-ups: the task 3 script must assert `len(vector) == 768`. Record the model name in settings so it is one change if it moves. Check free-tier limits in AI Studio.

## Links
- Official docs: https://ai.google.dev/gemini-api/docs/embeddings , https://ai.google.dev/gemini-api/docs/models/gemini-embedding-001
- Related ADRs: [0004](0004-embeddings-client-library.md)
