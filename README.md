# DocChat

Chat with your own PDF, `.txt` and `.md` documents: upload files, ask questions, get streamed answers with citations. Built with FastAPI, Postgres + pgvector and React.

> Work in progress. Only the project skeleton and the `/health` endpoint exist so far.

## Run locally

Needs Python 3.13 and Docker.

```bash
cp .env.example .env
docker compose up -d
python3.13 -m venv backend/.venv && backend/.venv/bin/pip install -r backend/requirements.txt
cd backend && .venv/bin/uvicorn app.main:app --reload
curl -i localhost:8000/health
```

The database listens on host port `5433` (Docker maps it to 5432 inside the container), so it does not clash with a Postgres installed on your machine.

## Layout

- `backend/` - FastAPI app (`app/`), SQL migrations (`migrations/`), tests (`tests/`)
- `frontend/` - React + Vite (not started)
- `eval/` - evaluation script (not started)
