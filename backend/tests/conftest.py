import os

# Tests never call the network (ADR 0008). These run before any test module
# reads settings, and environment variables override the repo-root .env file.
os.environ["EMBEDDER"] = "fake"
os.environ.setdefault(
    "DATABASE_URL", "postgresql://docchat:docchat@localhost:5433/docchat"
)
