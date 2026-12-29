# Sovereign AI Stack

A private-inference gateway for OpenAI-compatible model servers, with deterministic request handling, configurable model routing, admission controls and operational metrics. Deploy the gateway alongside operator-approved vLLM or Ollama backends without requiring a hosted LLM API.

## Architecture

```mermaid
flowchart TD
    A[Enterprise application] --> B[FastAPI gateway]
    B --> C[Authentication and request limits]
    C --> D{Routing policy}
    D -->|Known command| E[Deterministic response]
    D -->|Small route| F[Local Ollama endpoint]
    D -->|Large route| G[Private vLLM endpoint]
    F --> H[Chat completion response]
    G --> H
    E --> H
    B --> I[Operational metrics]
```

## Implemented capabilities

- Designed a deterministic-first, LLM-on-demand gateway for approved inference endpoints.
- Implemented explicit model aliases and input-length-based automatic routing, with a deterministic `/ping` shortcut.
- Integrated OpenAI-compatible chat requests for local vLLM and Ollama servers.
- Established bearer authentication, request size and output-token limits, rate limiting, concurrency admission and inference timeouts.
- Disabled environment proxies and redirect following; upstream destinations and credentials are configured by the operator, not the caller.
- Developed request counters, latency metrics, automated tests, a gateway benchmark and CI validation.
- Added a non-root Docker image and configurable GPU-serving instructions.

## Advantages and trade-offs

| Design | Advantage |
| --- | --- |
| Operator-configured endpoints | Keeps backend selection under deployment control |
| Deterministic shortcut | Avoids inference for known commands |
| Separate model routes | Allows smaller and larger models to be operated independently |
| Admission controls | Bounds request volume, concurrent inference and requested output length |
| Aggregate metrics | Exposes route and outcome counts without recording prompt contents |

An LLM is a reasoning component, not a replacement for every task. Extend deterministic handling for known business rules outside the model. The current automatic route is a character-count heuristic, not a semantic complexity classifier or quality guarantee.

## Installation and usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
# Configure backend URLs, model names and keys in .env before starting.
set -a; source .env; set +a
export GATEWAY_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
uvicorn sovereign_ai:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

Use the same gateway key from a client shell. A single user message with `/ping` on the `auto` route returns `pong` without contacting a model.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"/ping"}]}'
```

Use `small` or `large` for explicit routing. `auto` selects small for inputs within `ROUTE_CHARS` and large otherwise. The supported subset is non-streaming text chat with `messages`, `model`, `max_tokens` and `temperature`. Tools, multimodal content and streaming are outside this interface.

## Private model serving

Install Ollama or vLLM independently using their official instructions. Select model weights permitted by your deployment and license requirements. Example local Ollama commands:

```bash
ollama pull qwen2.5:3b
ollama serve
```

Configure `SMALL_URL=http://127.0.0.1:11434/v1` and `SMALL_MODEL=qwen2.5:3b`.

Example vLLM command on a compatible GPU host (use a matching model name in `LARGE_MODEL`):

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8001 \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --max-model-len 4096
```

Set `LARGE_URL=http://127.0.0.1:8001/v1`. Adjust tensor parallelism, context length, model precision and memory utilization to the actual GPU capacity and workload. If the backend requires authentication, configure its separate key. GPU allocation and backend installation are operator responsibilities.

- [vLLM serving documentation](https://docs.vllm.ai/en/latest/serving/)
- [Ollama API documentation](https://docs.ollama.com/api/openai-chat-completions)

## Docker deployment

```bash
docker build -t sovereign-ai-stack:0.1.0 .
docker run --rm --env-file .env -p 127.0.0.1:8000:8000 sovereign-ai-stack:0.1.0
```

Set a strong gateway key in `.env` first. Configure backend URLs reachable from the container on an approved private network; `127.0.0.1` inside a container is not the host. Restrict network egress and enforce TLS or private transport as appropriate. Keep the inference services inaccessible to untrusted clients.

## API and observability

- `GET /health` — gateway liveness, not backend readiness.
- `POST /v1/chat/completions` — authenticated chat endpoint.
- `GET /metrics` — authenticated Prometheus-format route counters and elapsed-time sums for routed requests.

## Repository structure

- `sovereign_ai/gateway.py` — settings, routing, admission control, backend transport and metrics.
- `tests/` — gateway contract and policy tests.
- `examples/benchmark.py` — in-process gateway benchmark.
- `Dockerfile` — non-root gateway container.
- `.github/workflows/ci.yml` — automated testing on Python 3.11–3.13.

## Testing and benchmarks

```bash
python -m pytest -q
python -m examples.benchmark
```

The benchmark sends 100 requests through the gateway with mocked inference, including 20 deterministic commands. It reports upstream call count, mean and p95 gateway latency. It does not measure GPU throughput or real model latency.

## Technical constraints

Use a single gateway worker for the in-memory rate limit, concurrency controls and metrics. They are process-wide, not tenant-specific or distributed. Backend URLs are trusted operator configuration, not an enforced network allowlist; infrastructure egress controls are required for data sovereignty. Use separate tenant identity and authorization controls, TLS, secrets management and distributed admission for multi-tenant deployment. Input size is bounded by characters and bytes rather than model-specific tokenization. Inference timeouts do not guarantee backend cancellation. Integration tests use mocked HTTP backends; live GPU inference and container execution require the target environment.
