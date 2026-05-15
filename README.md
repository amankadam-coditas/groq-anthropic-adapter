# groq-anthropic-adapter

A drop-in Anthropic Messages API adapter backed by Groq — use Claude SDK clients against Groq-hosted models with full support for streaming, tool use, prompt caching, and PDF documents.

---

## Why this exists

You have code written against the Anthropic SDK (or any client that speaks the Anthropic Messages API) but you want to run it against Groq's fast, free-tier inference — without rewriting anything. Just point your client at this adapter instead.

```
Your app (Anthropic SDK)  →  groq-anthropic-adapter  →  Groq API
```

---

## Features

| Feature | Status |
|---|---|
| Text messages, multi-turn conversations | ✅ |
| System prompts | ✅ |
| Streaming (SSE) — full Anthropic event sequence | ✅ |
| Tool use — schemas, results, multi-turn, multiple tools | ✅ |
| Fine-grained tool choice (`auto` / `any` / specific tool) | ✅ |
| Prompt caching (`cache_control` blocks, TTL, HIT/MISS headers) | ✅ |
| Image support (base64 + URL) | ✅ |
| PDF document blocks (text extraction via pypdf) | ✅ |
| `temperature`, `top_p`, `stop_sequences` forwarding | ✅ |
| Model name mapping (Anthropic → Groq) | ✅ |
| Pass Groq key via `x-api-key` header | ✅ |

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/your-username/groq-anthropic-adapter.git
cd groq-anthropic-adapter

# requires uv — https://docs.astral.sh/uv/getting-started/installation/
uv sync
```

### 2. Configure

```bash
cp .env.example .env
# edit .env and set your GROQ_API_KEY
```

### 3. Run

```bash
uv run uvicorn adaptor.main:app --reload --port 8082
```

Server is live at `http://localhost:8082`. Check `GET /health` to confirm.

---

## Usage

### With the Anthropic Python SDK

```python
import anthropic

client = anthropic.Anthropic(
    api_key="your-groq-api-key",   # passed as x-api-key to the adapter
    base_url="http://localhost:8082",
)

msg = client.messages.create(
    model="claude-sonnet-4-6",     # mapped to llama-3.3-70b-versatile
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello!"}],
)
print(msg.content[0].text)
```

### With plain cURL

```bash
curl http://localhost:8082/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: your-groq-api-key" \
  -d '{
    "model": "claude-sonnet-4-6",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Streaming

```bash
curl http://localhost:8082/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: your-groq-api-key" \
  -d '{
    "model": "claude-sonnet-4-6",
    "max_tokens": 512,
    "stream": true,
    "messages": [{"role": "user", "content": "Count to 5"}]
  }'
```

### Tool use

```bash
curl http://localhost:8082/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: your-groq-api-key" \
  -d '{
    "model": "claude-sonnet-4-6",
    "max_tokens": 1024,
    "tools": [{
      "name": "get_weather",
      "description": "Get current weather for a city",
      "input_schema": {
        "type": "object",
        "properties": {
          "city": {"type": "string"}
        },
        "required": ["city"]
      }
    }],
    "tool_choice": {"type": "auto"},
    "messages": [{"role": "user", "content": "What is the weather in Mumbai?"}]
  }'
```

### Prompt caching

Add `"cache_control": {"type": "ephemeral"}` to any content block. Identical requests within the TTL window (default 5 min) are served from memory — no Groq call made.

```json
{
  "model": "claude-sonnet-4-6",
  "max_tokens": 512,
  "system": [
    {
      "type": "text",
      "text": "You are an expert assistant. [... large static context ...]",
      "cache_control": {"type": "ephemeral"}
    }
  ],
  "messages": [{"role": "user", "content": "Summarise the above."}]
}
```

Response headers show `X-Cache: HIT` or `X-Cache: MISS`.

### PDF documents

```json
{
  "model": "claude-sonnet-4-6",
  "max_tokens": 1024,
  "messages": [{
    "role": "user",
    "content": [
      {
        "type": "document",
        "source": {
          "type": "base64",
          "media_type": "application/pdf",
          "data": "<base64-encoded PDF>"
        },
        "title": "Q3 Report"
      },
      {"type": "text", "text": "What are the key takeaways?"}
    ]
  }]
}
```

---

## Model mapping

| Anthropic model | Groq model |
|---|---|
| `claude-sonnet-4-6` | `llama-3.3-70b-versatile` |
| `claude-haiku-4-5` | `llama-3.1-8b-instant` |
| `claude-opus-4-7` | `llama-3.3-70b-versatile` |
| Any unknown model | `GROQ_DEFAULT_MODEL` env var |

---

## Configuration

| Env var | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — | Your Groq API key (fallback if not passed in header) |
| `GROQ_DEFAULT_MODEL` | `llama-3.3-70b-versatile` | Groq model used for unmapped Anthropic model names |
| `CACHE_TTL_SECONDS` | `300` | Prompt cache TTL in seconds |
| `HOST` | `0.0.0.0` | Bind host |
| `PORT` | `8082` | Bind port |

---

## Project structure

```
src/adaptor/
├── main.py         # FastAPI app — endpoints, cache wiring
├── models.py       # Pydantic models mirroring Anthropic Messages API
├── converter.py    # Bidirectional Anthropic ↔ Groq translation
├── groq_client.py  # Async httpx wrapper for Groq Chat Completions
├── cache.py        # In-memory TTL cache (prompt caching)
└── pdf.py          # PDF text extraction via pypdf
```

---

## Contributing

Contributions are welcome — bug fixes, new model mappings, better streaming, whatever you think is missing.

### How to contribute

1. **Fork** the repository
2. **Create a branch** for your change
   ```bash
   git checkout -b feat/your-feature-name
   ```
3. **Make your changes** and test them
   ```bash
   uv run uvicorn adaptor.main:app --reload --port 8082
   ```
4. **Open a Pull Request** — describe what you changed and why

### Good first issues to work on

- [ ] Extended thinking support (map to Groq's `deepseek-r1` model, parse `<think>` blocks)
- [ ] PDF page-to-image conversion for scanned PDFs (using `pymupdf`)
- [ ] Add more Groq model mappings as new models are released
- [ ] Rate limiting / request queuing
- [ ] Persistent cache backend (Redis)
- [ ] Docker + docker-compose setup
- [ ] Tests for converter edge cases

### Guidelines

- Keep PRs focused — one feature or fix per PR
- No new dependencies without a good reason
- Match the existing code style (no comments unless the WHY is non-obvious)

### Reporting issues

Open a GitHub issue with:
- The request payload you sent
- The response or error you got
- The Groq model being used

---

## License

MIT — do whatever you want with it.
