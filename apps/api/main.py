from fastapi import FastAPI

from dataworker.config import get_settings

app = FastAPI(title="DataWorker")


@app.get("/health")
def health() -> dict[str, object]:
    settings = get_settings()
    return {"status": "ok", "demo_mode": settings.demo_mode}
