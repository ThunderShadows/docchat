"""One-off check: embed "hello" with Gemini and confirm the vector has 768 numbers.

Run from backend/:  .venv/bin/python -m scripts.check_embedding
"""

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import get_settings


def main() -> None:
    settings = get_settings()
    embedder = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.gemini_api_key,
        output_dimensionality=settings.embedding_dim,
    )
    vector = embedder.embed_query("hello")
    print(f"model={settings.embedding_model} length={len(vector)}")
    print("first 3 values:", [round(x, 4) for x in vector[:3]])
    assert len(vector) == settings.embedding_dim, (
        f"expected {settings.embedding_dim} numbers, got {len(vector)}"
    )
    print("OK")


if __name__ == "__main__":
    main()
