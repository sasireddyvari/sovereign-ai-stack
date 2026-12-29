import asyncio
import hmac
import os
from collections import Counter
from dataclasses import dataclass
from time import monotonic, time
from uuid import uuid4
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from typing import Literal


@dataclass(frozen=True)
class Backend:
    url: str
    model: str
    key: str = ""

    def __post_init__(self):
        url = urlsplit(self.url)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment or url.path.rstrip("/") != "/v1":
            raise ValueError("Backend must be an operator-approved /v1 endpoint")
        if not self.model:
            raise ValueError("Backend model is required")


@dataclass(frozen=True)
class Settings:
    key: str
    small: Backend
    large: Backend
    requests_per_minute: int = 60
    concurrency: int = 4
    max_chars: int = 16000
    max_tokens: int = 512
    route_chars: int = 2000
    timeout: float = 60.0

    def __post_init__(self):
        if len(self.key) < 32 or min(self.requests_per_minute, self.concurrency, self.max_chars, self.max_tokens, self.route_chars, self.timeout) <= 0:
            raise ValueError("Use a strong gateway key and positive limits")

    @classmethod
    def from_env(cls):
        return cls(os.environ["GATEWAY_KEY"],
                   Backend(os.environ["SMALL_URL"], os.environ["SMALL_MODEL"], os.getenv("SMALL_KEY", "")),
                   Backend(os.environ["LARGE_URL"], os.environ["LARGE_MODEL"], os.getenv("LARGE_KEY", "")),
                   int(os.getenv("REQUESTS_PER_MINUTE", "60")), int(os.getenv("CONCURRENCY", "4")),
                   int(os.getenv("MAX_CHARS", "16000")), int(os.getenv("MAX_TOKENS", "512")),
                   int(os.getenv("ROUTE_CHARS", "2000")), float(os.getenv("TIMEOUT", "60")))


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    role: Literal["system", "user", "assistant"]
    content: str


class Chat(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model: Literal["auto", "small", "large"] = "auto"
    messages: list[Message] = Field(min_length=1, max_length=64)
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float = Field(default=0.0, ge=0, le=2)
    stream: Literal[False] = False


def create_app(settings: Settings | None = None, *, transport=None):
    cfg = settings or Settings.from_env()
    app = FastAPI(title="Sovereign AI Stack", docs_url=None, redoc_url=None, openapi_url=None)
    slots = asyncio.Semaphore(cfg.concurrency)
    counts = Counter()
    elapsed = Counter()
    window_start = monotonic()
    accepted = 0

    def authenticate(request: Request):
        supplied = request.headers.get("authorization", "")
        if not hmac.compare_digest(supplied.encode(), ("Bearer " + cfg.key).encode()):
            raise HTTPException(401, "Unauthorized")

    def admit():
        nonlocal window_start, accepted
        now = monotonic()
        if now - window_start >= 60:
            window_start, accepted = now, 0
        if accepted >= cfg.requests_per_minute:
            raise HTTPException(429, "Rate limit reached")
        accepted += 1

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics(request: Request):
        authenticate(request)
        lines = ["# TYPE sovereign_requests_total counter", "# TYPE sovereign_request_duration_seconds_sum counter"]
        for (route, status), count in sorted(counts.items()):
            labels = f'route="{route}",status="{status}"'
            lines += [f"sovereign_requests_total{{{labels}}} {count}",
                      f"sovereign_request_duration_seconds_sum{{{labels}}} {elapsed[route, status]:.6f}"]
        return "\n".join(lines) + "\n"

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        authenticate(request)
        admit()
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > cfg.max_chars * 6 + 4096:
                raise HTTPException(413, "Request too large")
        try:
            query = Chat.model_validate_json(body)
        except ValidationError:
            raise HTTPException(422, "Invalid or unsupported chat request") from None
        chars = sum(len(m.content) for m in query.messages)
        tokens = query.max_tokens or cfg.max_tokens
        if chars > cfg.max_chars or tokens > cfg.max_tokens:
            raise HTTPException(413, "Request exceeds configured budget")
        if query.messages[-1].role != "user":
            raise HTTPException(422, "Last message must be from user")
        route = query.model
        direct = route == "auto" and len(query.messages) == 1 and query.messages[0].content == "/ping"
        if direct:
            route = "deterministic"
        elif route == "auto":
            route = "small" if chars <= cfg.route_chars else "large"
        started = monotonic()
        status = "ok"
        try:
            if direct:
                return {"id": "chatcmpl-" + uuid4().hex, "object": "chat.completion", "created": int(time()),
                        "model": route, "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            if slots.locked():
                raise HTTPException(429, "Concurrency limit reached")
            backend = cfg.small if route == "small" else cfg.large
            payload = query.model_dump(exclude_none=True)
            payload.update(model=backend.model, max_tokens=tokens)
            headers = {"Authorization": "Bearer " + backend.key} if backend.key else {}
            async with slots:
                async with httpx.AsyncClient(timeout=cfg.timeout, trust_env=False, follow_redirects=False, transport=transport) as client:
                    response = await asyncio.wait_for(client.post(backend.url.rstrip("/") + "/chat/completions", json=payload, headers=headers), cfg.timeout)
                response.raise_for_status()
                result = response.json()
                if not isinstance(result, dict) or not isinstance(result.get("choices"), list) or not result["choices"]:
                    raise ValueError("Invalid backend response")
                return result
        except HTTPException:
            status = "rejected"
            raise
        except (TimeoutError, httpx.TimeoutException):
            status = "timeout"
            raise HTTPException(504, "Inference timeout") from None
        except (httpx.HTTPError, ValueError):
            status = "error"
            raise HTTPException(502, "Inference backend unavailable") from None
        finally:
            counts[route, status] += 1
            elapsed[route, status] += monotonic() - started

    return app
