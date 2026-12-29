from statistics import mean, quantiles
from time import perf_counter

import httpx
from fastapi.testclient import TestClient

from sovereign_ai import Backend, Settings, create_app


def main():
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})

    key = "benchmark-key-" + "x" * 32
    cfg = Settings(key, Backend("http://small/v1", "small"), Backend("http://large/v1", "large"), requests_per_minute=200)
    with TestClient(create_app(cfg, transport=httpx.MockTransport(respond))) as client:
        samples = []
        for prompt in ["/ping"] * 20 + ["Explain this record"] * 80:
            start = perf_counter()
            response = client.post("/v1/chat/completions", headers={"Authorization": "Bearer " + key},
                                   json={"messages": [{"role": "user", "content": prompt}]})
            response.raise_for_status()
            samples.append((perf_counter() - start) * 1000)
    assert calls == 80
    print(f"Requests: {len(samples)}; backend calls: {calls}; deterministic: {len(samples) - calls}")
    print(f"Mean: {mean(samples):.2f} ms; p95: {quantiles(samples, n=100)[94]:.2f} ms")
    print("In-process gateway benchmark with mocked inference; not GPU throughput or live model latency.")


if __name__ == "__main__":
    main()
