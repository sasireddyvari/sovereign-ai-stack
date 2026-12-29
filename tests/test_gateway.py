import json
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from sovereign_ai import Backend, Settings, create_app

KEY = "a" * 32
HEADERS = {"Authorization": "Bearer " + KEY}
CFG = Settings(KEY, Backend("http://small:8000/v1", "small-model"),
               Backend("http://large:8000/v1", "large-model"), route_chars=10)


def client(handler=None, **settings):
    calls = []

    def backend(request):
        calls.append(request)
        if handler:
            return handler(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})

    return TestClient(create_app(replace(CFG, **settings), transport=httpx.MockTransport(backend))), calls


def send(c, text="hello", **extra):
    return c.post("/v1/chat/completions", headers=HEADERS, json={
        "messages": [{"role": "user", "content": text}], **extra})


def test_authentication():
    c, calls = client()
    assert c.post("/v1/chat/completions", json={}).status_code == 401
    assert c.get("/metrics").status_code == 401
    assert not calls


def test_deterministic():
    c, calls = client()
    result = send(c, "/ping").json()
    assert result["choices"][0]["message"]["content"] == "pong"
    assert result["usage"]["total_tokens"] == 0
    assert not calls


def test_auto_routing():
    c, calls = client()
    assert send(c).status_code == 200
    assert send(c, "longer than ten").status_code == 200
    assert [r.url.host for r in calls] == ["small", "large"]
    assert json.loads(calls[0].content)["model"] == "small-model"
    assert "authorization" not in calls[0].headers


def test_explicit_route_and_backend_key():
    c, calls = client(large=Backend("http://large:8000/v1", "large-model", "backend-secret"))
    assert send(c, model="large").status_code == 200
    assert calls[0].headers["authorization"] == "Bearer backend-secret"


@pytest.mark.parametrize("extra", [{"model": "external"}, {"stream": True}, {"tools": []}, {"base_url": "https://external.example/v1"}])
def test_unsupported_fields(extra):
    c, calls = client()
    assert send(c, **extra).status_code == 422
    assert not calls


def test_budgets():
    c, calls = client(max_chars=8, max_tokens=20)
    assert send(c, "123456789").status_code == 413
    assert send(c, max_tokens=21).status_code == 413
    assert not calls


def test_rate_limit():
    c, calls = client(requests_per_minute=1)
    assert send(c).status_code == 200
    assert send(c).status_code == 429
    assert len(calls) == 1


def test_backend_failure_and_no_redirect():
    c, calls = client(lambda _: httpx.Response(302, headers={"Location": "https://external.example"}))
    assert send(c).status_code == 502
    assert len(calls) == 1


def test_timeout():
    def fail(request):
        raise httpx.ReadTimeout("secret", request=request)
    c, _ = client(fail)
    r = send(c)
    assert r.status_code == 504 and "secret" not in r.text


def test_metrics_no_prompt():
    c, _ = client()
    send(c, "private customer data")
    r = c.get("/metrics", headers=HEADERS)
    assert r.status_code == 200
    assert 'sovereign_requests_total{route="large",status="ok"} 1' in r.text
    assert "private customer data" not in r.text


def test_invalid_backend():
    with pytest.raises(ValueError):
        Backend("https://user:password@server/v1", "model")
