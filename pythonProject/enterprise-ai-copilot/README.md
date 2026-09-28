# Enterprise AI Copilot

RAG assistant with hybrid retrieval, tool execution and per-user memory. Answers
questions from ingested documents using vector + keyword search, cites what it
used, and declines to answer when nothing relevant is indexed.

## Architecture

```
Client
  │
  ├─ POST /token     → issue a demo JWT (HS256)
  │
  ├─ POST /chat      → JWT auth → rate limit → injection scan → RBAC
  │                       │
  │                       ├─ tool intent?  → send_email (Resend) | write_db_record (Postgres/JSON)
  │                       └─ otherwise RAG → hybrid retrieve → Groq LLM → answer + citations
  │                                              └─ async LLM-as-judge evaluation
  │
  ├─ POST /ingest    → parse (txt/md/pdf) → chunk → embed → pgvector
  ├─ GET  /health    → liveness, touches no dependencies
  ├─ GET  /status    → readiness, corpus size, latency/cost stats, breaker state
  ├─ GET  /eval      → groundedness / relevance / hallucination summary
  └─ GET  /telemetry → recent request ledger rows
```

## Retrieval

Two legs run concurrently and are merged with Reciprocal Rank Fusion, which
combines them by rank position so no score calibration is needed between them:

| Leg | Mechanism | Index |
|---|---|---|
| Vector | cosine distance over 768-dim embeddings | HNSW (`vector_cosine_ops`) |
| Keyword | `ts_rank` over `to_tsvector('english', chunk_text)` | GIN |

The vector leg applies a **cosine-distance ceiling**. Without one, a
nearest-neighbour search always returns its top-k however unrelated they are, and
the assistant can never say "I don't know" — it just writes a confident answer
over irrelevant context. The ceiling defaults to `0.3` for a semantic provider
and `0.75` for the local lexical fallback, and is overridable with
`RETRIEVAL_MAX_DISTANCE`.

Document access is filtered with `permissions && ARRAY[...]` against the caller's
principals (their user ID, their role, and the shared `default` bucket).

## Stack

| Layer | Technology |
|---|---|
| LLM | Groq `llama-3.3-70b-versatile`, with retry + circuit breaker |
| Embeddings | Any OpenAI-compatible 768-dim `/embeddings` endpoint; deterministic local lexical fallback |
| Vector DB | PostgreSQL + pgvector (hybrid: cosine + full-text + RRF) |
| Memory | PostgreSQL `user_memory_kv`, last 10 interactions per user |
| Auth | HS256 JWT (no dependencies), RBAC per endpoint |
| Email | Resend API |
| Security | Prompt injection detection (7 patterns), Redis sliding-window rate limit (fail-closed) |
| Evaluation | LLM-as-judge on `llama-3.1-8b-instant`: groundedness, relevance, hallucination |
| Observability | PostgreSQL `request_logs` — one row per request with latency, tokens, cost |

## Quick Start

```bash
# From the pythonProject directory: start dependencies and apply the schema
docker compose up -d postgres redis

# Build and run
cd enterprise-ai-copilot
npm install && npm run build
GROQ_API_KEY=gsk_... JWT_SECRET=$(openssl rand -hex 32) \
  DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform \
  REDIS_URL=redis://localhost:6380 \
  npm start
```

Or the whole service in Docker (build context is `pythonProject/`, because the
service compiles against the sibling `shared/` library):

```bash
docker compose up enterprise-ai-copilot
```

## API

All endpoints except `/token` and `/health` require `Authorization: Bearer <jwt>`.

```bash
# 1. Get a token
TOKEN=$(curl -s -X POST http://localhost:4002/token \
  -H "Content-Type: application/json" \
  -d '{"userId":"demo-user","role":"admin"}' | jq -r .token)

# 2. Ingest a document
curl -X POST http://localhost:4002/ingest \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"text":"Submit expense reports by the 5th.","fileName":"policy.txt","chunkStrategy":"paragraph"}'

# 3. Ask
curl -X POST http://localhost:4002/chat \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"message":"What is the expense report deadline?"}'
```

`chunkStrategy` is one of `fixed` (default), `sentence` or `paragraph`.
`permissions` may be supplied on ingest to share a document with other
principals; the uploader always retains access.

### Responses

```json
{ "answer": "...", "citations": [{ "documentName": "policy.txt", "chunkId": "...", "chunkIndex": 0 }] }
```

Errors are always JSON with a stable machine-readable code:

```json
{ "error": "Missing, invalid or expired bearer token", "code": "unauthorized" }
```

| Status | Code | Meaning |
|---|---|---|
| 400 | `invalid_json`, `invalid_field`, `unsafe_input`, `content_blocked` | Malformed or rejected request |
| 401 | `unauthorized` | Missing, invalid or expired token |
| 403 | `forbidden` | Role lacks permission for the action |
| 413 | `payload_too_large` | Body over `MAX_BODY_BYTES` (default 2 MiB) |
| 415 / 422 | `unsupported_media_type`, `empty_document` | Cannot ingest |
| 429 | `rate_limited`, `llm_rate_limited` | Back off |
| 503 | `retrieval_unavailable`, `llm_unavailable`, `llm_circuit_open`, `rate_limiter_unavailable` | Dependency degraded |

## Roles

| Role | Permissions |
|---|---|
| `admin` | chat, ingest, delete, send_email, write_db_record |
| `user` | chat, ingest, send_email, write_db_record |
| `readonly` | chat only |

Tool permissions are derived from the role by `shared/security.ts`, so RBAC has a
single source of truth rather than being asserted independently per token.

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Groq API key; the service exits without it |
| `DATABASE_URL` | Yes | PostgreSQL connection string |
| `JWT_SECRET` | Recommended | HS256 signing key. If unset, an ephemeral key is generated: tokens stay fully verified but do not survive a restart |
| `REDIS_URL` | No | Rate limiter backend (default `redis://localhost:6379`) |
| `RATE_LIMIT_FAIL_OPEN` | No | `true` to allow traffic when Redis is unreachable. Defaults to failing closed |
| `EMBEDDINGS_BASE_URL` | No | OpenAI-compatible endpoint for 768-dim embeddings. Falls back to the local lexical embedder |
| `EMBEDDINGS_MODEL` | No | Default `nomic-embed-text-v1.5` |
| `EMBEDDINGS_API_KEY` | No | Bearer token for the embeddings endpoint |
| `RETRIEVAL_MAX_DISTANCE` | No | Override the cosine-distance relevance ceiling |
| `RESEND_API_KEY` | No | Enables the `send_email` tool |
| `EMAIL_FROM` | No | Verified sender address |
| `COPILOT_RECORD_FILE` | No | JSON fallback path for `write_db_record` when no database is reachable |
| `DISABLE_TOKEN_ENDPOINT` | No | `true` to remove the demo token issuer |
| `MAX_BODY_BYTES` | No | Request body ceiling (default 2 MiB) |
| `PORT` | No | Default 4002 |

## Development

```bash
npm test              # 33 unit tests, no external dependencies
npm run typecheck     # type-checks src/ and the test suites
npm run lint          # eslint, type-aware rules
npm run format:check  # prettier
npm run build

# 10 integration tests against real Postgres + pgvector.
# Skips with instructions if DATABASE_URL is unset.
docker compose up -d postgres   # from pythonProject/
DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform npm run test:integration
```

The unit suite is deliberately dependency-free so it runs on a clean checkout.
The integration suite exists to catch the one class of bug unit tests cannot:
SQL that does not match the shipped schema. It runs against
`infra/postgres/init.sql` rather than tables defined inline in a test, so drift
between code and schema fails the build. Both run in CI.

The `/token` endpoint mints a signed token for any requested identity. It exists
so the walkthrough above works out of the box; a real deployment issues tokens
from its identity provider and sets `DISABLE_TOKEN_ENDPOINT=true`.
