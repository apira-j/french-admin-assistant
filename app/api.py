"""Step 4: the web page and the web API.

Run:  uvicorn app.api:app     then open http://localhost:8000
"""

import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.assistant import create_assistant
from app.llm import SetupError, start_usage

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("assistant")


@asynccontextmanager
async def lifespan(app):
    # Load the pages when the server starts, so the first visitor does not wait.
    if os.getenv("PRELOAD") == "1":
        get_assistant()
    yield


app = FastAPI(title="French Admin Assistant", lifespan=lifespan)
PAGE = Path(__file__).parent / "static" / "index.html"


class Limiter:
    """Protects your computer or API budget: a maximum number of questions per minute and per day."""

    def __init__(self, per_minute, per_day):
        self.per_minute, self.per_day = per_minute, per_day
        self.times, self.lock = deque(), Lock()

    def allow(self):
        now = time.monotonic()
        with self.lock:
            while self.times and now - self.times[0] > 86_400:
                self.times.popleft()
            last_minute = sum(now - t < 60 for t in self.times)
            if len(self.times) >= self.per_day or last_minute >= self.per_minute:
                return False
            self.times.append(now)
            return True


limiter = Limiter(int(os.getenv("MAX_PER_MINUTE", "10")), int(os.getenv("MAX_PER_DAY", "200")))


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@lru_cache
def get_assistant():
    return create_assistant()


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(PAGE)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question, assistant=Depends(get_assistant)):
    if not limiter.allow():
        raise HTTPException(429, "Too many questions right now. Please try again later.")
    used, start = start_usage(), time.perf_counter()
    try:
        reply = assistant.answer(body.question)
    except SetupError as error:
        log.error("%s", error)
        raise HTTPException(503, str(error)) from error
    except Exception as error:
        log.exception("Question failed")
        raise HTTPException(502, "The assistant is not available. Please try again.") from error
    reply["seconds"] = round(time.perf_counter() - start, 2)
    # The question itself is not logged, because it can contain personal details.
    log.info("seconds=%s refused=%s usage=%s", reply["seconds"], reply["refused"], used)
    return reply
