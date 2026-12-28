# 0007. Chunk size and overlap: 800/100, configurable in Settings

- **Status:** Accepted
- **Date:** 2026-12-10 (Asia/Calcutta)
- **Notion task:** Chunking (pypdf + RecursiveCharacterTextSplitter 800/100) (Order 5)
- **Decided by:** Sumanth

## Context
Chunks are what get embedded, retrieved and cited, so their size trades match precision against context. The definition of done requires an eval comparing two chunk sizes (500 and 800), so the chosen value is a starting default and the code must be able to switch.

## Options
1. **800 / 100** - about a paragraph or two per chunk, about 12% overlap. Balanced; the plan's default and one of the two eval runs.
2. **500 / 50** - shorter chunks, 10% overlap. Most precise matches and short citation snippets, but answers spanning paragraphs can be split, and there are more chunks (more embedding calls on the free quota).
3. **1200 / 200** - about half a page per chunk. More context per chunk, but diluted matches and larger prompts; not part of the planned eval.

## Decision
Option 1, 800 characters with 100 overlap. Reasons: it is the plan's default, it is one of the two sizes the eval must compare, and 500/50 is the other run, which will be tested later. `chunk_size` and `chunk_overlap` live in `Settings` instead of being hard-coded, so the eval can switch to 500/50 without editing code.

## Consequences
- Good: matches the plan; the eval can compare sizes by changing settings only; tests use the configured size, not a literal 800.
- Bad / risks: not tuned to real documents; changing the size means re-ingesting documents, since stored chunks and embeddings depend on it.
- Follow-ups: add `chunk_size: int = 800` and `chunk_overlap: int = 100` to `app/config.py`. The chunking function reads them and the unit test asserts no chunk is longer than `chunk_size`. When running the eval at 500/50, use a clean database (or re-ingest) so chunks of both sizes are not mixed.

## Links
- Official docs: https://docs.langchain.com/oss/python/langchain/rag , https://reference.langchain.com/python/langchain-text-splitters
- Related ADRs: [0004](0004-embeddings-client-library.md), [0005](0005-vector-index-hnsw.md)
