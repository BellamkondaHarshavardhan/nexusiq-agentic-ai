"""REST API for the NexusIQ multi-agent copilot."""
from __future__ import annotations

import logging
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .graph import NexusIQ

log = logging.getLogger("nexusiq.api")

app = FastAPI(title="NexusIQ API", version="1.0.0")


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, min_length=1, max_length=128)


@lru_cache(maxsize=1)
def _copilot() -> NexusIQ:
    return NexusIQ()


@app.get("/healthz")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/ask")
def ask(request: AskRequest) -> dict:
    copilot = _copilot()
    thread_id = request.thread_id or copilot.new_thread()
    result = copilot.ask(request.question, thread_id=thread_id, role="employee")
    if result.get("error"):
        log.error("NexusIQ graph failed: %s", result["error"])
        raise HTTPException(status_code=502, detail="NexusIQ could not process the request.")
    return {**result, "thread_id": thread_id}
