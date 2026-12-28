# 0004. Embeddings client: langchain-google-genai

- **Status:** Accepted
- **Date:** 2026-12-09 (Asia/Calcutta)
- **Notion task:** Config, free Gemini key and a 768-number embedding check (Order 3)
- **Decided by:** Sumanth

## Context
The backend needs `embed_documents` (batches) and `embed_query` for the embeddings wrapper (task 6), plus a Gemini chat wrapper later. CLAUDE.md says to use only the parts of LangChain that are needed.

## Options
1. **langchain-google-genai (`GoogleGenerativeAIEmbeddings`)** - provides `embed_documents` and `embed_query`, takes `output_dimensionality` as a setting, and fits the LangChain text splitter and the later LLM wrapper. More dependencies.
2. **google-genai SDK directly** - fewer dependencies and full control of requests, but batching and query/document handling would be written by hand.

## Decision
Option 1, `langchain-google-genai`, used only for the Gemini embeddings (and later chat) wrapper.

## Consequences
- Good: matches the names used in task 6; less code to write for batching.
- Bad / risks: heavier install; unconfirmed whether the library passes the dimension through Google's non-deprecated field, so the length check is essential.
- Follow-ups: add the package to `requirements.txt` and re-freeze. Keep the library behind `embeddings.py` so it can be swapped for the SDK or a fake embedder in tests.

## Links
- Official docs: https://docs.langchain.com/oss/python/integrations/embeddings/google_generative_ai , https://reference.langchain.com/python/integrations/langchain_google_genai/GoogleGenerativeAIEmbeddings
- Related ADRs: [0003](0003-embedding-model.md), [0002](0002-python-tooling.md)
