from fastapi import FastAPI

app = FastAPI(title="DocChat API")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
