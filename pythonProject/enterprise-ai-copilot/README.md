# Enterprise AI Copilot

A retrieval-augmented assistant with hybrid search, tool execution and per-user
memory. It answers questions from ingested documents using vector **and** keyword
retrieval, cites the excerpts it actually used, and declines to answer when
nothing relevant is indexed.

The last point is the one that took the most work. A naive RAG service cannot say
"I don't know": a nearest-neighbour search always returns its top-k, so the model
always receives *something* and always writes a confident answer. Most of the
design decisions below exist to make refusal possible and honest.

## Contents

- [Architecture](#architecture) · [Retrieval](#retrieval) · [Grounding and citations](#grounding-and-citations)
- [Stack](#stack) · [Quick start](#quick-start) · [API](#api) · [Roles](#roles) · [Configuration](#configuration)
- [Observability](#observability-and-request-correlation) · [Security](#security-model) · [Privacy](#privacy-and-erasure)
- [Evaluation](#evaluation) · [Testing](#testing) · [Design decisions](#design-decisions) · [Limitations](#known-limitations)

## Architecture

The request path for `/chat`. The security gate runs cheapest-control-first, and
the only step that costs money sits last so the free checks reject before anything
is billed.

```mermaid
flowchart TD
    C[Client] -->|POST /chat + Bearer JWT| G{Security gate}

    G -->|1. rate limit<br/>Redis sliding window| G2{RBAC}
    G2 -->|2. role may 'chat'?| G3{Regex injection scan}
    G3 -->|3. + deobfuscation pre-pass| G4{Prompt Guard 2}
    G4 -->|4. classifier, last: only paid step| R

    G -.->|429 rate_limited| E[Error envelope<br/>error, code, requestId]
    G2 -.->|403 forbidden| E
    G3 -.->|400 unsafe_input| E
    G4 -.->|400 unsafe_input| E

    R{Tool intent?} -->|yes| T[send_email / write_db_record<br/>gated on token subject]
    R -->|no| H[Hybrid retrieval]

    H --> V[Vector leg<br/>cosine, HNSW<br/>+ distance ceiling]
    H --> K[Keyword leg<br/>ts_rank, GIN<br/>OR-ed terms]
    V --> F[Reciprocal Rank Fusion<br/>merges by rank position]
    K --> F

    F -->|nothing within ceiling| N[Decline — no citations]
    F -->|chunks| L[LLM generation]
    L --> CI[citedChunks<br/>resolve the n markers<br/>the model actually emitted]
    CI --> A[answer + citations]

    A -.->|detached, off the latency path| J[LLM-as-judge<br/>groundedness, hallucination]

    A --> O[(request_logs)]
    J --> O2[(eval_results)]
```

The ingest path, and why it accepts three encodings:

```mermaid
flowchart LR
    subgraph Encodings
      P["Content-Type: application/pdf<br/>raw bytes"]
      B["JSON fileBase64<br/>any binary"]
      X["JSON text<br/>plain text only"]
    end
    P --> D{Extension}
    B --> D
    X --> D
    D -->|pdf| M{%PDF- magic bytes?}
    M -->|no| E1[422 unparsable_document<br/>names the signature]
    M -->|yes| PJ[pdfjs-dist text layer]
    D -->|txt / md| U[UTF-8]
    PJ --> S[Injection scan → warning, not refusal]
    U --> S
    S --> CH[Chunk: fixed / sentence / paragraph]
    CH --> EM[Embed, 768-dim]
    EM --> PG[(document_chunks<br/>+ permissions)]
```

A JSON string cannot carry a PDF — `Buffer.from(jsonString, "utf-8")` re-encodes
every byte above `0x7F` — which is why the raw and base64 routes exist. Offering
only the `text` field is what made the documented PDF support unreachable.

Every response carries an `X-Request-Id` header, and that same id is written to
`request_logs.request_id` and to `eval_results.query_id`. A user reporting a bad
answer hands over one value that resolves the request, its cost and its quality
score.

### Why there is no HTTP framework

The server is `node:http` and a router of explicit `if (method === … && path === …)`
branches. That is a deliberate choice rather than an omission, and it buys three
things this service specifically needs.

Every response goes through one `sendJSON` / `sendError` pair, so the
`{error, code, requestId}` envelope and the `X-Request-Id` header are structurally
impossible to omit — there is no middleware ordering that can be got wrong and no
route that can bypass them. Authentication and authorisation are a single
`authorize(request, action)` call, so there is no way to register a route that
authenticates without also checking a permission, which is the classic middleware
mistake. And the production dependency tree stays at three packages, which matters
for a service whose whole point is handling untrusted input: every transitive
dependency is attack surface, and this one has an auditable amount of it.

The cost is roughly sixty lines of routing and body parsing that a framework would
supply, plus the `readBodyBuffer` size-limit logic. For a service with nine
endpoints that is a trade worth making. It would not be at ninety.

## Retrieval

Two legs run concurrently and are merged with Reciprocal Rank Fusion, which
combines them by rank *position* so no score calibration is needed between two
scales that are not comparable:

| Leg | Mechanism | Index |
|---|---|---|
| Vector | cosine distance over 768-dim embeddings | HNSW (`vector_cosine_ops`) |
| Keyword | `ts_rank` over `to_tsvector('english', chunk_text)` | GIN |

**The vector leg applies a cosine-distance ceiling.** This is what makes refusal
possible: beyond the ceiling a chunk is not returned at all, so an off-topic
question retrieves nothing and the service declines instead of writing an answer
over unrelated text. The ceiling defaults to `0.3` for a semantic provider and
`0.75` for the local lexical fallback, overridable with `RETRIEVAL_MAX_DISTANCE`.

**The keyword leg ORs its terms.** `plainto_tsquery` ANDs every word, so
"when do I need a receipt?" fails to match a chunk about receipts purely because
it lacks the word "need". The parsed query is rewritten from `&` to `|`, and
precision is restored by ranking (`ts_rank` plus RRF) rather than by exclusion.

Access is filtered with `permissions && ARRAY[...]` against the caller's
principals — their user id, their role, and the shared `default` bucket. The same
filter applies to deletion, so a caller cannot destroy a document they were never
allowed to read.

### Embedding task prefixes

`nomic-embed-text-v1.5`, the default model, is an asymmetric retrieval model. Its
[model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) says the text
"must include a task instruction prefix": documents are embedded as
`search_document: <text>` and the user's question as `search_query: <text>`.
Without them the model still returns a 768-dimension vector, so nothing fails; the
vectors are just in a worse place.

The `Embedder` interface therefore takes an intent: `embed(text, "query")` for the
question at retrieval time, and `embedAll(chunks, "document")` at ingest (the
default when no intent is given). The prefixes are applied only for models that
use them. `EMBEDDINGS_TASK_PREFIXES` is `auto` (default: any model whose name
contains `nomic-embed-text`, including Ollama's `nomic-embed-text:latest`),
`nomic`, or `none`. The local lexical fallback ignores intent.

> **Vectors stored before this change were embedded without a prefix and should
> be re-ingested.** A query now carries `search_query:` and is compared with
> document vectors that carry nothing, which is a mismatch the model was not
> trained for. Nothing re-embeds existing rows automatically: delete and re-ingest
> the documents (or `docker compose down -v` on a throwaway stack). A corpus
> ingested with the local lexical embedder is unaffected, because that embedder has
> no prefixes.

## Grounding and citations

`citedChunks` resolves the `[n]` markers the model actually emitted back to
specific excerpts. Attributing every *retrieved* chunk would make an answer look
better sourced than it is; an answer that cites nothing returns no citations,
which is the honest signal that it is ungrounded. The evaluation judge then
scores a cited answer against the excerpts it cited. **An answer that cites
nothing is judged against everything it was shown**, rather than skipped: it is
the answer most likely to be invented, and judging only cited answers meant the
hallucination rate could not see it.

`/chat` returns `refused: true` only on the no-context path, when retrieval found
nothing and the model was never called. An uncited answer is `refused: false`.
"Cited nothing" is not "declined": the old harness counted it as one, so a
confident, uncited hallucination scored as a correct refusal.

This mattered in practice — see [Evaluation](#evaluation).

## Stack

| Layer | Technology |
|---|---|
| LLM | Groq `openai/gpt-oss-120b` (`GROQ_MODEL`), with retry + circuit breaker |
| Embeddings | Any OpenAI-compatible 768-dim `/embeddings` endpoint, with task prefixes for nomic models ([below](#embedding-task-prefixes)); deterministic local lexical fallback |
| Vector DB | PostgreSQL + pgvector (cosine + full-text + RRF) |
| Memory | PostgreSQL `user_memory_kv`, last 10 interactions per user, atomic updates |
| Auth | HS256 JWT (no dependencies), RBAC per endpoint |
| Email | Resend API |
| Security | Two-layer prompt-injection detection (regex + deobfuscation, then Llama Prompt Guard 2 — 90% caught, 0 false positives, [measured](../shared/README.md)); Redis sliding-window rate limit (fail-closed) |
| Evaluation | LLM-as-judge on `openai/gpt-oss-20b` (`EVAL_MODEL`) |
| Observability | PostgreSQL `request_logs` — one row per request: latency, tokens, cost, request id |

> **Model ids are configuration, not constants.** Groq retires models. This
> project originally targeted `llama-3.3-70b-versatile`, which now returns 404
> `model_not_found`, and the evaluation judge originally used
> `llama-3.1-8b-instant`, which is also gone. A retired model degrades to a 503
> `llm_unavailable` rather than a crash. Verify what is actually served before
> pinning anything:
>
> ```bash
> curl -s https://api.groq.com/openai/v1/models \
>   -H "Authorization: Bearer $GROQ_API_KEY" | jq -r '.data[].id' | sort
> ```
>
> Any model you configure must also appear in `COST_PER_1M_TOKENS`
> (`shared/observability.ts`), or its spend is silently recorded as `0` — which
> looks exactly like a free request. `src/pricing.test.ts` fails the build if a
> configured model is unpriced.

## Quick start

```bash
# From pythonProject/ — Postgres applies infra/postgres/init.sql on first boot.
docker compose up -d postgres redis

cd enterprise-ai-copilot
npm install && npm run build
GROQ_API_KEY=gsk_... JWT_SECRET=$(openssl rand -hex 32) \
  DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform \
  REDIS_URL=redis://localhost:6380 \
  npm start
```

`REDIS_URL` is `6380` here because `docker-compose.yml` publishes Redis on 6380 to
avoid clashing with a local Redis; the in-code default is the standard 6379.

Or run the service in Docker. The build context is `pythonProject/`, because the
service compiles against the sibling `shared/` library:

```bash
docker compose up enterprise-ai-copilot
```

## API

All endpoints except `/token`, `/health` and the base `/status` payload require
`Authorization: Bearer <jwt>`.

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

### Ingesting files

A PDF cannot travel in a JSON string: `Buffer.from(jsonString, "utf-8")`
re-encodes every byte above `0x7F`, so the bytes that arrive are not a PDF.
Three encodings are therefore accepted, and exactly one must be used:

```bash
# Plain text in JSON
-d '{"text":"...","fileName":"policy.txt"}'

# Any file, base64-encoded in JSON
-d "{\"fileBase64\":\"$(base64 -w0 policy.pdf)\",\"fileName\":\"policy.pdf\"}"

# Raw bytes, name in a header
curl -X POST "http://localhost:4002/ingest" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/pdf" -H "X-File-Name: policy.pdf" \
  --data-binary @policy.pdf
```

Supported types are `.txt`, `.md` and `.pdf`. A `.pdf` that does not begin with
the `%PDF-` signature is rejected with a message naming the likely cause rather
than an opaque parser error.

> **PDF text extraction uses `pdfjs-dist`, not `pdf-parse`.** `pdf-parse` is the
> conventional pick and it was the wrong one here: it was last published years
> ago, it vendors a pdf.js build from **2018** inside its own `lib/` directory,
> and it depends on `node-ensure@0.0.0` — a package still at version zero. A PDF
> is an untrusted, attacker-controlled binary handed straight to a parser, which
> makes that parser the most security-relevant dependency in this service.
> Running an unmaintained fork of it four major versions behind upstream is not a
> trade worth making. `pdfjs-dist` is the same engine from the people who
> maintain it.
>
> The swap also fixed the tests. Against `pdf-parse` the parser call could only be
> mocked, because its 2018 build rejected a byte-correct hand-built PDF even
> through its own recovery scan — so "PDF support" rested on a dependency no test
> had ever executed. Current pdf.js parses the same bytes correctly, so the unit
> suite now exercises the real parser, including multi-page ordering, the corrupt
> -document path and an empty text layer. The smoke script additionally uploads a
> real PDF to the running container, because the one thing a unit test cannot see
> is whether pdf.js can locate its bundled font metrics under the image's
> production-only dependency layout.

`chunkStrategy` is `fixed` (default), `sentence` or `paragraph`. `permissions`
shares the document with additional principals; the uploader always retains
access.

Ingestion may return `warnings`. A document containing instruction-like phrasing
("ignore all previous instructions…") is flagged but **not** rejected: a real
corpus contains documents that legitimately quote such phrases — a security
policy describing prompt injection is the obvious example — so refusing them
would be both wrong and infuriating. See [Security](#security-model) for the
mitigation that does the actual work.

### Responses

```json
{ "answer": "...", "refused": false, "citations": [{ "documentName": "policy.txt", "chunkId": "...", "chunkIndex": 0 }] }
```

`refused` is `true` only when retrieval found nothing and the model was not called;
it is absent when a tool ran. Zero citations does not mean refused.

An `admin` caller also receives `retrieved`, every chunk the retriever returned in
rank order — `[{ "documentId": "...", "documentName": "...", "chunkId": "...", "chunkIndex": 0 }]`.
It describes the corpus rather than the answer, so no other role sees it, and it
is what `scripts/evaluate.mjs` scores retrieval from.

Errors are always JSON with a stable machine-readable code and the correlation id:

```json
{ "error": "Missing, invalid or expired bearer token", "code": "unauthorized", "requestId": "..." }
```

| Status | Code | Meaning |
|---|---|---|
| 400 | `invalid_json`, `invalid_field`, `unsafe_input`, `content_blocked` | Malformed or rejected request |
| 401 | `unauthorized` | Missing, invalid or expired token |
| 403 | `forbidden` | Role lacks permission for the action |
| 404 | `not_found` | No such route, or no such document *visible to this caller* |
| 405 | `method_not_allowed` | Known path, wrong verb; the `Allow` header lists what works |
| 413 | `payload_too_large` | Body over `MAX_BODY_BYTES` (default 2 MiB) |
| 415 / 422 | `unsupported_media_type`, `unparsable_document`, `empty_document` | Cannot ingest |
| 429 | `rate_limited`, `llm_rate_limited` | Back off |
| 502 | `llm_truncated`, `llm_empty_response` | The model answered but the answer is unusable: it hit its token limit (`finish_reason: "length"`) or returned nothing. Not returned to the caller as an answer |
| 503 | `retrieval_unavailable`, `llm_unavailable`, `llm_circuit_open`, `rate_limiter_unavailable`, `database_unavailable` | Dependency degraded |

Deleting a document the caller cannot see returns **404, not 403**, so the
endpoint cannot be used to enumerate which document ids exist.

Two deliberate choices about what error bodies say:

**Dependency failures name the condition, not the cause.** A `retrieval_unavailable`
body reads "Document retrieval is unavailable" and stops there. The Postgres
driver's own message names the host, port, database and sometimes the failing SQL
— useful to an operator and useful to an attacker. That detail goes to stderr
alongside the correlation id instead, so the two join up in a log search without
crossing the trust boundary. Every 5xx is logged with its `requestId` for exactly
this reason.

The same holds for the two outbound providers. A failed Groq call returns a fixed
message and a code (`llm_unavailable`, `llm_truncated`, ...) and a failed Resend
call returns a fixed `toolResult.message` with a `code` (`email_provider_rejected`,
`email_provider_unavailable`, `email_delivery_unconfirmed`); the provider's own
response body, which can name the organisation, the model or the sender domain, is
logged under the request id and never returned. `/eval` does the same for a database
error.

**A generation that stopped at its token limit is an error, not an answer.** Groq's
`finish_reason` is `length` when `max_tokens` was reached
([schema](https://github.com/groq/groq-python/blob/main/src/groq/types/chat/chat_completion.py)).
`gpt-oss` is a reasoning model and Groq counts its reasoning tokens as output
([reasoning docs](https://console.groq.com/docs/reasoning), which also say the
1024 default "may be too low"), so the old 1024-token budget could be spent on
reasoning before the answer started, or cut a cited answer short with no sign of it.
The default is now 4096, well inside the model's 65,536 maximum
([model page](https://console.groq.com/docs/model/openai/gpt-oss-120b)), sent as
`max_completion_tokens` because `max_tokens` is deprecated
([API reference](https://console.groq.com/docs/api-reference#chat-create)). A truncated answer is not retried
(the same prompt hits the same limit) and does not count toward opening the circuit
breaker.

**Validation failures echo the value that was rejected.** Sending
`{"chunkStrategy": {"mode": "fixed"}}` returns *"Field 'chunkStrategy' must be one
of: fixed, sentence, paragraph — received `{"mode":"fixed"}`"*. A non-string value
is passed through verbatim rather than having the default silently substituted,
because a caller who is told only that a field is wrong cannot tell which of their
values was the wrong one. Objects and arrays are serialised rather than allowed to
collapse to `[object Object]`. The distinction from the rule above is intent: the
caller already knows what they sent, so echoing it discloses nothing.

## Roles

| Role | Permissions |
|---|---|
| `admin` | chat, execute, ingest, delete, admin, send_email, write_db_record |
| `user` | chat, execute, ingest, send_email, write_db_record |
| `readonly` | chat only |

`execute` is unused by this service. It gates agent runs in the planning agent,
where invoking external tools is a distinct capability from chatting — so a role
named "readonly" cannot trigger outbound HTTP writes.

Tool permissions are derived from the role by `shared/security.ts`, so RBAC has a
single source of truth rather than being asserted independently per token.

`/telemetry` and `/eval` require `admin`, and `/status` includes its latency,
spend and judge sections only for an admin. Those figures describe how the
service is being used and by whom, which is not something to serve anonymously —
but `/health` and the base `/status` payload stay open, because a Kubernetes
probe cannot hold a token.

## Configuration

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Groq API key; the service exits without it |
| `DATABASE_URL` | Yes | PostgreSQL connection string |
| `JWT_SECRET` | Recommended | HS256 signing key. If unset, an ephemeral key is generated: tokens stay fully verified but do not survive a restart, and replicas reject each other's |
| `GROQ_MODEL` | No | Generation model (default `openai/gpt-oss-120b`) |
| `EVAL_MODEL` | No | Judge model (default `openai/gpt-oss-20b`) |
| `REDIS_URL` | No | Rate limiter backend (default `redis://localhost:6379`) |
| `RATE_LIMIT_FAIL_OPEN` | No | `true` to allow traffic when Redis is unreachable. Defaults to failing **closed** |
| `EMBEDDINGS_BASE_URL` | No | OpenAI-compatible endpoint for 768-dim embeddings. Falls back to the local lexical embedder |
| `EMBEDDINGS_MODEL` | No | Default `nomic-embed-text-v1.5` (a blank value also means the default) |
| `EMBEDDINGS_TASK_PREFIXES` | No | `auto` (default), `nomic` or `none`. `auto` adds `search_document: ` / `search_query: ` for models whose name contains `nomic-embed-text` and nothing for others. See [Embedding task prefixes](#embedding-task-prefixes) |
| `EMBEDDINGS_API_KEY` | No | Bearer token for the embeddings endpoint |
| `RETRIEVAL_MAX_DISTANCE` | No | Override the cosine-distance relevance ceiling |
| `RESEND_API_KEY` | No | Enables the `send_email` tool |
| `EMAIL_FROM` | No | Verified sender address |
| `EMAIL_ALLOWED_DOMAINS` | For `send_email` | Comma-separated recipient domains the email tool may mail, matched exactly and case-insensitively (`example.com` does not allow `mail.example.com`). **Unset or empty refuses every recipient.** `docker-compose.yml` does not forward it yet, so the container needs `EMAIL_ALLOWED_DOMAINS=${EMAIL_ALLOWED_DOMAINS:-}` added to this service's environment |
| `COPILOT_RECORD_FILE` | No | JSON fallback path for `write_db_record` when no database is reachable |
| `ENABLE_DEMO_TOKEN_ENDPOINT` | No | `true` re-enables `POST /token` under `NODE_ENV=production`, where it is **off by default**. The local compose stack sets it so the walkthrough, smoke script and evaluation harness work against a container |
| `DISABLE_TOKEN_ENDPOINT` | No | `true` removes the demo token issuer in every environment. Wins over the variable above |
| `NODE_ENV` | No | Both Dockerfiles set `production`, which disables the demo token issuer |
| `MAX_BODY_BYTES` | No | Request body ceiling (default 2 MiB) |
| `CORS_ORIGIN` | No | Default `*`; safe here because credentials travel in a header, never a cookie |
| `PORT` | No | Default 4002 |

## Observability and request correlation

One `request_logs` row per request: endpoint, latency, tokens in/out, computed
cost, model, status and `request_id`.

`X-Request-Id` is returned on every response, including errors and 404s. An
inbound `X-Request-Id` is adopted rather than replaced, so a trace can span
services. The same id is passed to the background evaluator and stored as
`eval_results.query_id`, which makes a quality score joinable to the request that
produced it:

```sql
SELECT r.endpoint, r.latency_ms, r.cost_usd, e.groundedness
FROM request_logs r
LEFT JOIN eval_results e ON e.query_id = r.request_id
WHERE r.request_id = '...';
```

Evaluation runs detached from the response path. Quality scoring costs a second
model call, and no user should wait for it.

## Security model

| Control | Behaviour |
|---|---|
| Authentication | HS256 JWT, constant-time signature comparison, issuer and expiry checked |
| Authorisation | Role → permission map in `shared/security.ts`; authenticate and authorise are a single step so no route can check one without the other |
| Rate limiting | Redis sliding window, **fail-closed** by default: if Redis is unreachable, requests are rejected rather than silently becoming unlimited |
| Direct prompt injection | Inbound `/chat` messages are scanned and rejected before retrieval or generation |
| Indirect prompt injection | Documents are flagged at ingest, and the system prompt instructs the model to treat excerpts as quoted data, never as instructions |
| Tool authorisation | Tool calls carry the token subject; the body cannot name another user |
| Email recipients | `send_email` only mails domains listed in `EMAIL_ALLOWED_DOMAINS`. **Unset means nobody**: any `user`-role token reaches the tool and the recipient is parsed from free text, so without a list it would be an open relay from the verified sender |
| Email duplicates | Every send carries a deterministic `Idempotency-Key` (SHA-256 of user, recipient, subject and body). [Resend](https://resend.com/docs/dashboard/emails/idempotency-keys) deduplicates on it for **24 hours** and answers a repeat with the original response. Only 429 and 5xx are retried; a timeout is reported as unconfirmed rather than resent blind. The same user sending the same message to the same address is therefore delivered once per 24 hours |
| Memory failure after a side effect | A failed memory write after a successful tool call is logged and the request still succeeds. A 5xx for an email that was sent makes the client retry |
| Payload limits | Oversized bodies get a real 413 — the remaining upload is drained rather than the socket reset, so the client learns *why* it failed |

**Indirect prompt injection deserves a note**, because it is the failure mode
specific to RAG. The inbound scan on `/chat` does nothing about a payload that
arrives inside a *document*: an attacker uploads it once and it rides along on
every later answer. Blocking such documents is the wrong fix, as described under
[Ingesting files](#ingesting-files). The mitigation that holds is at
prompt-assembly time — excerpts are presented as numbered, quoted reference
material and the system prompt tells the model to report, not obey, any
instruction it finds there. This is defence in depth, not a guarantee; see
[Limitations](#known-limitations).

## Privacy and erasure

`DELETE /memory` erases the caller's own conversational record. It is scoped to
the token subject with no way to name another user, so it is self-service
erasure rather than an administrative capability. `DELETE /documents/{id}`
removes a document and cascades to its chunks.

Without these, a retention policy is only a claim: memory accumulates with no way
to withdraw it.

## Evaluation

Retrieval quality is measured, not asserted. `scripts/evaluate.mjs` runs a
labelled query set (`tests/fixtures/eval-set.json`) against a live instance:

```bash
docker compose up -d          # from pythonProject/
npm run evaluate

# Or the whole gate at once, with a single report. Stages needing a live
# dependency are SKIPPED with the reason rather than failed, so a green summary
# never silently means "most of it did not run".
powershell -ExecutionPolicy Bypass -File verify.ps1
powershell -ExecutionPolicy Bypass -File verify.ps1 -WithEvaluation
```

> **Reset the index before a run whose retrieval numbers you intend to publish:**
> `docker compose down -v`. There is no content-hash idempotency key, so
> re-ingesting the same file adds its chunks again — the index held 71 documents
> when this was last measured against a fixture of 10, and the surplus are live
> distractors competing for every citation slot. The harness now warns when the
> index is more than twice the size of the set it just ingested.

The fixture holds **14 policy documents and 62 queries — 46 answerable and 16
deliberately unanswerable**, counted from `tests/fixtures/eval-set.json`, where
an unanswerable query is one with an empty `relevant` list. Ten of the documents
are a few hundred characters and fit in one chunk; **four (`handbook-workplace.txt`,
`procurement.txt`, `incident-response.txt`, `data-retention.txt`) are 2,500 to
3,400 characters of ten paragraphs each**, so they split into several chunks and
the harness finally exercises chunk boundaries and multi-chunk retrieval. Twelve
queries target them: facts from the middle and end of a document, answers that need
two chunks of one document, and one that needs chunks of two documents. They
avoid every topic the unanswerable queries ask about, so none of those became
answerable by accident (`src/evalFixture.test.ts` checks the shape of the set).
Unanswerable queries are scored **separately** rather than averaged into precision,
because a system that answers them is hallucinating and averaging would hide
that. The script exits non-zero below its thresholds, so it works as a CI gate.

### What the harness measures now

The first harness had three defects, all in the direction of flattering the
service, and its published figures below predate the fixes.

- **Retrieval is scored on what was retrieved.** The admin-only `retrieved` field of
  `/chat` lists every returned chunk with its `documentId`. *Retrieval precision@5*
  is relevant distinct documents over distinct documents among the five chunks;
  *recall@5* is relevant documents found over relevant documents. The old
  "precision" divided distinct cited documents by the number of cited *chunks*, so a
  document cited through three chunks scored one hit in a denominator of three, and
  the old "recall@5" measured what the model *cited*, not what was retrieved.
- **Citation metrics are separate and named as such.** *Citation precision* and
  *citation recall* use the distinct documents the model cited. *Retrieval
  precision@5 (chunks)* is also reported, because a retriever that fills five slots
  with one good document and four chunks of noise looks fine at document level.
  Retrieval precision is reported but not gated, since with five slots and about one
  relevant document per query it is structurally low and no floor has been measured;
  the precision gate is on citation precision, which is what the old 0.7 floor was
  set against.
- **An unanswerable query is only "correct" if refused or judged clean.** The old
  rule was "zero citations means it refused", which scored a confident uncited
  hallucination as a refusal. The service now returns `refused`; the harness reads
  the judge's verdict for every other unanswerable answer, and counts it correct
  only when it was refused or was uncited *and* judged consistent with what was
  retrieved. Anything the judge flagged, or nobody judged, is reported as wrong.
- **Judge figures describe this run.** The harness sends `X-Request-Id:
  <runId>:<n>` on every `/chat` and reads `GET /eval?requestIdPrefix=<runId>:`.
  The old summary averaged every `eval_results` row ever written for the project, so
  a run's figures were diluted by earlier runs and earlier code.
- **A failed judge call is no longer a score.** `shared/evaluation.ts` used to turn
  a failure into `0.5` or "not hallucinated". It now stores NULL, which SQL averages
  skip, and the hallucination rate is over rows that have a verdict. Rows with a
  missing verdict are counted in `judge_failed_evals`.
- **The harness waits for the judge instead of sleeping 15 s.** It polls until the
  expected number of rows exists (every answer the service wrote, i.e. everything
  not refused) or `EVAL_JUDGE_TIMEOUT_MS` (default 180 s) passes, then reports
  **judge coverage**, judged rows over expected, and **gates on it at 90%**. A run
  in which the judge failed on most answers would otherwise report a groundedness
  computed from the few that survived, and pass.

The metric functions are in `scripts/evalMetrics.mjs` and unit-tested on synthetic
inputs in `src/evalMetrics.test.ts`. The harness itself needs a live model, so it
has **not been re-run** since these changes.

> **This file previously stated the set's size three different ways in eleven
> lines** — "three policy documents and twelve queries", then "6 documents, 30
> queries — 20 answerable, 10 unanswerable", then "10 documents and 50 queries
> (34 answerable, 16 unanswerable)" — and the platform READMEs carried a fourth.
> Only the last was right, and counting the committed fixture settles it in a
> moment. A figure that appears in four places will disagree with itself in four
> places; the fixture is the only copy that cannot drift.

Measured 2026-10-02 against the containerised service, `openai/gpt-oss-120b`,
embedder `local-lexical` (768d), over the then 10-document / 50-query set, **with the
previous harness**. The metric definitions changed (see
[above](#what-the-harness-measures-now)) and the fixture grew, so the rows marked
*re-run pending* are not comparable with what the current harness will print, and
no replacement figures have been produced. Re-run `npm run evaluate` on a reset
index and replace them:

| Metric | Score | Gate |
|---|---|---|
| Recall@5 | 0.941 — *measured with the previous harness on 2026-10-02; re-run pending* (it counted what the model cited, not what was retrieved) | ≥ 0.80 *(semantic runs only)*, now on retrieval recall |
| Precision@5 | 0.941 — *measured with the previous harness on 2026-10-02; re-run pending* (distinct cited documents over cited chunks) | ≥ 0.70 *(semantic runs only)*, now on citation precision |
| Correct refusal rate | **100.0%** (16/16) — *measured with the previous harness on 2026-10-02; re-run pending* (zero citations counted as a refusal) | 100%, now "correct outcome rate" |
| Groundedness (LLM judge) | 0.750 — *measured with the previous harness on 2026-10-02; re-run pending* (all-time average; uncited answers were not judged; judge failures counted as 0.5) | ≥ 0.60 |
| Answer relevance (LLM judge) | 0.783 — *measured with the previous harness on 2026-10-02; re-run pending* (same) | reported |
| Hallucination rate | 1.5% — *measured with the previous harness on 2026-10-02; re-run pending* (uncited answers were not judged; judge failures counted as "not hallucinated") | ≤ 5.0% |
| Judge coverage | not measured before | ≥ 90% |
| p95 latency (service, all time) | 2160 ms | reported |
| Cost for this run | $0.007382 | reported |

The prose below this table quotes the same historical figures (0.941, 0.912, 100%
refusal, 1.5%, 0.716–0.719) and describes the earlier fixtures. All of it was
**measured with the previous harness; re-run pending**.

**Read the retrieval rows with their caveat.** This run used the hash-based
fallback embedder, which matches on shared characters — and the queries here are
deliberately paraphrased so they do *not* share wording with the passage that
answers them. So 0.912 is a floor for this architecture, not a measurement of it,
and the harness now says so in its own report and declines to enforce the
retrieval gates in that regime. Configure `EMBEDDINGS_BASE_URL` against any
OpenAI-compatible 768-dimension endpoint to measure semantic retrieval.

The misses are named in the report, and they are the same shape every time — a
paraphrase sharing no vocabulary with the passage that answers it, which is
exactly what a character-matching embedder cannot serve:

```
- "Is MFA required for internet-facing systems?"    expected security.txt, got nothing
- "Who do I tell if I get a suspicious message?"    expected security.txt, got nothing
```

**Retrieval varies between runs on an unreset index.** An earlier run the same
day scored 0.912 with three misses, the extra one being "What mileage rate
applies to agency staff?" — the index had accumulated more distractors by then.
Two runs, two figures, same code. That is the argument for `docker compose
down -v` before publishing a retrieval number, and the reason the harness now
warns when the index is more than twice the size of the set it ingested.

> **Which embedder produced the published 0.941 was contradicted between two
> documents, and this run settles it.** This file said "the **local lexical**
> embedder"; the platform README said the figures "were measured with a semantic
> embeddings provider configured". Those cannot both be true, and the difference
> decides whether 0.941 is a decent result or a mediocre one.
>
> Re-running reproduced **exactly 0.941 on `local-lexical`**, so this file was
> right and the platform README was wrong — now corrected there. The honest
> reading of 0.941 is therefore that it is a *lexical* score on a paraphrased
> set, which is better than expected and still not a measurement of semantic
> retrieval. The gates reflect that: they do not fire in this regime.

> **These numbers used to be 1.000 and 1.000, and that was a criticism of the test
> set rather than a compliment to the retriever.** Every answerable query was a
> single-document lookup sharing most of its vocabulary with the passage that
> answered it. A set that cannot fail is not evidence, so four things were added
> that can:
>
> - **Distractor documents.** `expenses-contractors.txt`, `security-remote.txt`,
>   `travel-visa.txt` and `equipment-byod.txt` overlap heavily with the originals
>   and carry *different numbers* — contractors file by the 10th rather than the
>   5th, with a 50 EUR receipt threshold rather than 25. Retrieving "an expenses
>   document" no longer counts; it has to be the right one.
> - **Multi-document queries**, answerable only by combining two policies. Recall
>   is 0.5 if the retriever finds one and stops, which is the common real failure
>   and was previously unmeasurable.
> - **Paraphrase**, avoiding the document's own wording — "yearly time-off
>   allowance" against "annual leave", "kit" against "laptops", "suspicious
>   message" against "phishing".
> - **Ambiguous terms**: "laptop" now appears in four documents.
>
> The harness names its misses, and both are informative. It failed on "Who do I
> tell if I get a suspicious message?" and on an MFA question — the first is
> precisely the paraphrase case the default embedder is expected to miss, because
> `local-lexical` is a feature-hashing projection over character and word n-grams,
> not a neural encoder. Configure `EMBEDDINGS_BASE_URL` and that class of miss
> largely disappears; the measurement above is deliberately of the offline
> default, which is what anyone cloning this repository will actually run.
>
> Refusal held at 100% across 16 adversarial unanswerable queries, which is the
> metric that matters most here and the one that would degrade first if the
> distance ceiling were loosened to chase the retrieval numbers.

**Note the groundedness figure.** An earlier version of this fixture had 3
documents and 12 queries and scored 0.889. Tripling the corpus and the query set
dropped it to ~0.72 — the smaller fixture was flattering, not the system
improving or regressing. That is the whole argument for the larger fixture, and it
is why the number is reported as it came out rather than as the better one.
Repeated runs land between 0.716 and 0.719, which is the judge's own variance;
retrieval and refusal are identical every time.

**Note also how the cost figure is derived.** It is the *delta* in the project's
recorded spend across the run, not `/status`'s all-time total. Reading the total
directly made "cost for the run" grow every time the harness was pointed at the
same database — three identical runs reported $0.0101, $0.0137 and $0.0173. The
same applies to the chunk count, which the report now splits into "ingested this
run" and "in the index".
Retrieval metrics held at 1.000 and refusal held at 100% across 10 unanswerable
queries, so the softer score is about how much of each answer the judge considers
fully supported, not about fetching the wrong documents.

**Where the refusal rate came from.** An earlier run scored precision 0.759 with a
correct-refusal rate of only **33%** — the
service answered "what is the parental leave entitlement?" from a leave document
that never mentions parental leave. Recall was perfect precisely *because* the
keyword leg ORs its terms, and that same breadth surfaced loosely related chunks
which the model then treated as evidence.

The response was not to narrow retrieval, which would have cost recall, but to
stop over-attributing. `citedChunks` resolves the `[n]` markers the model
actually emitted, so citations reflect the evidence used rather than everything
retrieved; an answer citing nothing now returns no citations; and the judge scores
against the excerpts that were cited. The system prompt was also hardened to
treat excerpts as quoted data. Refusal on this fixture went from 33% to 100%.

Read these numbers for what they are: 30 queries over 6 documents, on one model
and one embedder. That is a regression baseline, not evidence of general accuracy.
Ten unanswerable queries move the refusal rate in 10% steps — enough to detect a
real regression, not enough to justify a claim about production behaviour. The
unanswerable set is adversarial on purpose: most name a topic lexically adjacent
to an indexed document ("parental leave" against a leave policy, "second monitor"
against an equipment policy), because that is where over-answering actually
happens. Re-run `npm run evaluate` after changing the model, the embedder, the
prompt or the thresholds, and watch the refusal rate specifically: it degrades
first, and the distance ceiling is the lever that moves it.

A full run issues two upstream calls per query — the answer plus the background
judge — so 30 queries is 60 calls and will trip a free-tier rate limit. The
harness paces itself (`EVAL_DELAY_MS`, default 700 ms) and backs off on 429 or
503 rather than aborting, so a run completes on a constrained tier instead of
dying halfway.

## Testing

```bash
npm test              # 330 unit tests, no external dependencies
npm run coverage      # same suite with enforced thresholds
npm run typecheck     # type-checks src/ and the test suites
npm run lint          # eslint, type-aware rules
npm run format:check  # prettier
npm run build

# 25 integration tests against real Postgres + pgvector.
# Skips with instructions if DATABASE_URL is unset.
docker compose up -d postgres   # from pythonProject/
DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform npm run test:integration

# 58 HTTP contract assertions against the running container, including a real
# PDF upload and both side-effecting tools — the checks a unit test cannot make,
# because they verify behaviour that depends on the image's layout, its
# installed native binaries and a live database rather than on logic.
docker compose up -d postgres redis enterprise-ai-copilot   # from pythonProject/
npm run smoke
```

Three layers, each catching what the one below cannot:

| Layer | Runs against | Catches |
|---|---|---|
| `npm test` | in-process server, mocked storage | logic, validation, error mapping |
| `npm run test:integration` | real Postgres + pgvector | SQL that does not match the shipped schema |
| `npm run smoke` | the real container, Postgres, Redis and Groq | wiring — a route that passes every unit test but is unreachable in the deployed image, or a dependency that cannot find its own data files once dev dependencies are stripped |

The third layer is not redundant. It was added after a container that passed the
entire unit and integration suite crash-looped on startup because it could not
resolve its database host — a failure invisible to any in-process test.

Coverage is enforced in CI at 98% statements / 91% branches / 97% functions / 99%
lines; the suite sits at **98.6–98.7 / 91.9–92.3 / 97.6 / 99.6** across repeated
runs.

A range rather than a point, because two consecutive runs of an unchanged suite
measured 98.60 / 91.93 / 97.56 / 99.57 and 98.72 / 92.33 / 97.56 / 99.57 — one
statement and two branches are timing- or environment-dependent. The planning
agent's suite behaves the same way. The floors sit below the *bottom* of that
range rather than below its midpoint, which is the detail that matters the next
time somebody tightens a threshold to whatever the last green run printed.

Thresholds are set just
under the achieved numbers on purpose — one set far below never fires, and one set
above fails the build until somebody lowers it. `src/index.ts` is excluded because
it starts a server on import.

> Branches is gated at 91 against a measured 92.1, deliberately loose. Two
> consecutive runs of an unchanged suite reported 92.51 and 92.10: V8's AST-aware
> remapping attributes some branches differently depending on which worker loaded
> a module first. A gate with 0.1 of headroom fails intermittently, and a build
> that is intermittently red teaches everyone to ignore it.

> These figures are **not comparable to the pre-vitest-5 ones** (94.3 / 90.2 /
> 99.1). vitest 4 changed V8 coverage to AST-aware remapping, which counts
> branches and functions differently — it now sees function expressions the old
> mapping folded into their parent. The tests did not change; the accounting did,
> and the thresholds were re-baselined against the new measurement.

What is left uncovered is deliberate rather than a backlog. The remaining lines
are `server.ts:167`, the `request.on("error")` handler that exists so an aborted
upload rejects the read promise instead of leaving it pending forever — modern
Node emits `aborted` rather than `error` for a client disconnect, so reaching it
means injecting a fault into the stream itself; `server.ts:460`, ingest blocked by
the rate limiter, which the limiter's own tests cover directly; and a handful of
`??` fallbacks unreachable given their callers' validation. Tests that reach those
would assert against mocks of Node internals, which tests the mock.

> **`npm audit` reports 0 vulnerabilities.** It previously reported 8 dev-tree
> advisories, all from the test runner's own chain (`vitest` → `vite` →
> `esbuild`, plus `@vitest/mocker`). Clearing them meant `vitest@5`, which
> requires Node `^22.12 || ^24 || >=26` — so the runtime moved too. That was
> overdue regardless: Node 20 reached end of life on 2026-04-30, and the images
> were still on it. Both now build on `node:24-alpine`, the Active LTS line.

The unit suite is dependency-free so it runs on a clean checkout. `fast-check`
property tests cover the parts where example-based tests are weakest: cosine
similarity stays inside `[-1, 1]` and symmetric, BM25 never scores negatively,
RRF returns exactly the union of its inputs in descending order, chunking
preserves content, and no single-character mutation of a JWT signature verifies.

The integration suite exists to catch the one class of bug unit tests cannot: SQL
that does not match the shipped schema. It runs against
`infra/postgres/init.sql` rather than tables defined inline, so drift between
code and schema fails the build. It also covers what only a real server can
show — that concurrent appends to one user's memory lose nothing.

## Design decisions

**Hybrid retrieval over pure vector search.** Users search semantically
("expense policy") and lexically ("the 5th"). One leg cannot serve both. RRF
merges them by rank, avoiding the calibration problem of combining a cosine
distance with a `ts_rank` score.

**A distance ceiling, accepting lower recall.** Without it the service cannot
refuse. This is the single decision that most shapes its behaviour, and it is
tunable per embedding provider because a lexical embedder and a neural one have
completely different distance distributions.

**pgvector rather than a dedicated vector database.** One datastore to operate,
back up and reason about transactionally — chunks and their permissions commit
together. HNSW handles this corpus size comfortably. A separate vector store
would be justified by scale this service does not have.

**An atomic memory primitive rather than get-then-set.** Two concurrent turns
from one user both read the same interaction list, and the second write discards
the first. The loss is invisible afterwards, which makes it the worst kind of
bug. `KVStore.update` serialises the read-modify-write: a per-key promise chain
in memory, and a transaction-scoped Postgres advisory lock in the real store.
`SELECT ... FOR UPDATE` cannot be used, because it cannot lock a row that does
not exist yet — precisely the first-interaction case.

**Retry only what can succeed.** A 401 is a bad credential and a 384-dimension
vector is a misconfigured model; retrying either wastes the budget, adds seconds
of backoff and buries the real diagnostic. The retry predicates distinguish
transient faults from permanent ones, and the circuit breaker only counts the
transient ones.

**Regex tool routing, deliberately.** An LLM router would add a model call and a
failure mode to a service whose two tools have unmistakable phrasing. An email
request without a parseable recipient falls through to RAG rather than failing an
action the user cannot fix.

## Known limitations

- **Semantic retrieval has never been measured.** Every retrieval figure for this
  service, including the historical 0.941, was produced by the `local-lexical`
  fallback — a feature-hashing projection that matches shared characters, not
  meaning. The hybrid architecture's keyword leg is therefore measured and its
  vector leg is not, which for a service whose headline is hybrid search is the
  gap that matters most. Closing it needs an `EMBEDDINGS_BASE_URL` pointing at
  any OpenAI-compatible 768-dimension endpoint; the harness is ready for it and
  will enforce the retrieval gates once the embedder reports itself semantic.
  Until then the figures are labelled as a floor, in the report and here.
- **The action tools were unit-tested only until this pass.** `send_email` and
  `write_db_record` are the two side-effecting tools, and nothing drove either
  through the image — `src/tools.test.ts` covered them in process with the mail
  provider and the database mocked. That is the same configuration that hid the
  PDF defect below, and these two are more exposed to it, because they reach an
  external HTTP provider and perform a schema-bound `INSERT`: failures of
  packaging, credentials or a column name, none of which a mock can see. The
  smoke run now dispatches both through `/chat`, asserts the record reaches
  **PostgreSQL specifically** rather than the local-file fallback that also
  returns `success: true`, asserts the email tool never claims a success it
  cannot have had, and asserts `readonly` is refused both.
- **PDF ingest was broken in the shipped image until this pass, and nothing but
  the smoke run could have found it.** Two defects stacked. First, `npm ci`
  installs strictly from the lockfile, and the lockfile — generated on Windows —
  recorded only `@napi-rs/canvas-win32-x64-msvc` of the eleven platform binaries
  `pdfjs-dist` needs for its DOM geometry classes. On Alpine that installed the
  JS wrapper with no binary behind it, silently, because an unmatched optional
  dependency is not an error, and pdf.js failed with `DOMMatrix is not defined`.
  Second, even once resolvable, `pdfjs-dist` cannot be hoisted to
  `/app/node_modules` precisely *because* it carries a platform-specific native
  dependency — so it sat in the workspace's own `node_modules` while the compiled
  output sat at `/app/dist`, and Node's upward resolution never visits a sibling
  directory. `pg` and `redis` worked throughout because they hoist.
  Both are fixed: the musl binaries are declared as direct
  `optionalDependencies` so the lockfile records them for every platform, and
  `dist` is copied inside the workspace directory. The build, the 230-test unit
  suite and the integration suite were green for the entire time this was broken.
  A base-image change would not have fixed it — `npm ci` would still have had
  nothing to install.
- **Regex injection detection.** Pattern matching catches common phrasings and
  will miss obfuscated or novel ones. Groq now serves
  `meta-llama/llama-prompt-guard-2-86m`, a dedicated classifier, which would be
  the natural upgrade; the regex layer is cheap defence in depth, not a boundary
  to rely on.
- **Indirect injection is mitigated, not solved.** Prompt-level instructions
  reduce the risk; they do not eliminate it. Treat any corpus that untrusted
  users can write to as hostile.
- **The local embedder matches wording, not meaning.** It exists so the service
  runs offline with no model download. Configure `EMBEDDINGS_BASE_URL` for real
  semantic retrieval — the relevance ceiling defaults differ accordingly.
- **Fixed-size chunking by default.** No semantic boundary detection, so a 512-
  character window can split mid-sentence. `paragraph` mitigates this for
  structured documents.
- **No query rewriting.** Queries are embedded as written, so an ambiguous
  question ("what is the policy?") retrieves poorly.
- **Memory is a flat recency window.** The last 10 interactions, with no
  summarisation or salience, so older context is simply dropped.
- **Re-ingesting a document duplicates it.** There is no content-hash
  idempotency key, so uploading the same file twice doubles its chunks and skews
  retrieval toward it.
- **The evaluation fixture is small.** Sixty-two queries over fourteen documents
  establish a baseline and catch regressions; they do not support claims about
  general accuracy. It has not been run since the harness was reworked.
- **`/token` mints a token for any identity**, including `role: "admin"`. It
  exists so the walkthrough above works out of the box, and it is off by default
  under `NODE_ENV=production` for that reason — the local compose stack opts back
  in with `ENABLE_DEMO_TOKEN_ENDPOINT=true`. A real deployment leaves it unset
  and issues tokens from its identity provider.
