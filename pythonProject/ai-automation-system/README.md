# AI Automation System

An asynchronous document-automation pipeline. It accepts unstructured input —
invoices, emails, support tickets — extracts structured data with an LLM, **checks
that extraction against the source document**, and persists the result with a full
job audit trail.

The checking is the part worth reading about. A model asked to read `$1,299.99` off
a page will sometimes return `299.99`, and a wrong invoice total is both the most
expensive failure this service can produce and the hardest to notice, because it
looks entirely plausible on its own. Most of the design below exists to make that
detectable rather than to hope it does not happen.

## Contents

- [Architecture](#architecture) · [Output verification](#output-verification) · [Job lifecycle](#job-lifecycle)
- [Stack](#stack) · [Quick start](#quick-start) · [API](#api) · [Roles](#roles) · [Configuration](#configuration)
- [Security model](#security-model) · [Observability](#observability-and-request-correlation)
- [Evaluation](#evaluation) · [Testing](#testing) · [Design decisions](#design-decisions) · [Limitations](#known-limitations)

## Architecture

Submission is synchronous and cheap; the model call happens on a worker. That split
is why `POST /jobs` answers `202` with a job id rather than blocking for the
seconds an extraction takes.

```mermaid
flowchart TD
    C[Client] -->|POST /jobs + Bearer JWT| G{Security gate}
    G -->|rate limit → RBAC 'execute' → regex scan → Prompt Guard| STORE
    G -.->|429 / 403 / 400 unsafe_input| E[error, code, requestId]

    STORE[(jobs row: pending)] --> Q[[Redis queue<br/>job id only]]
    STORE -->|202 + Location| C

    Q --> W{Worker}
    W -->|claimJob: atomic<br/>FOR UPDATE SKIP LOCKED| CLAIM[(status: processing<br/>attempts + 1)]
    CLAIM --> P{Pipeline}

    P -->|invoice_extraction| I[Extract → verify against source]
    P -->|email_classification| M[Classify → auto-reply]
    P -->|support_ticket_categorization| T[Categorise → route]

    I --> OK[(status: completed<br/>result + verification + usage)]
    M --> OK
    T --> OK

    I -.->|model 5xx / timeout| R{Retryable?}
    R -->|yes, attempts < 3| BACK[(status: pending)] --> Q
    R -->|no, or budget spent| FAIL[(status: failed<br/>error_msg)]

    SWEEP[Stalled-job sweep<br/>every 60s] -->|worker died mid-job| BACK
```

The queue carries **job ids only**; the database is the source of truth for the
work. That is what makes the Redis-versus-memory choice an availability decision
rather than a correctness one: a duplicated queue entry cannot cause a job to run
twice, because `claimJob` is a single atomic statement that only succeeds on a
`pending` row, and a *lost* queue entry is recovered by the sweep.

### Why there is no HTTP framework

`node:http` with an explicit router. One `sendJSON`/`sendError` pair makes the
`{error, code, requestId}` envelope and the `X-Request-Id` header impossible for a
route to omit, and one `authorize(request, action)` call makes it impossible to
register an endpoint that authenticates without also checking a permission — the
classic middleware ordering mistake, and one this service previously made on every
route by having no auth at all. The production dependency tree is two packages,
which matters for a service whose entire input is untrusted documents.

## Output verification

`src/verification.ts` checks the model's answer against the document it came from.
No ground truth is needed, which is what makes it usable in production rather than
only in an evaluation:

| Check | What it catches |
|---|---|
| `total_not_truncated` | `$1,299.99` returned as `299.99` — leading digits dropped at a separator |
| `total_present_in_document` | A total that appears nowhere in the source |
| `line_item_amounts_present` | A hallucinated line item, e.g. an invented "Extended Warranty" |
| `line_items_do_not_exceed_total` | Double-counting, or a lost digit in the total |
| `date_is_iso_and_valid` | `2024-13-45`, or a non-ISO format |
| `currency_matches_document` | `EUR` returned for a document that only mentions `$` |
| `vendor_present_in_document` | A vendor name the document does not contain |

A failed check **does not discard the extraction**. The result is returned with a
`verification` block listing what could not be confirmed, so a caller can route the
document for human review. Silently dropping a field would be worse than reporting
it as unverified.

> **This replaces prompt engineering that was not working.** The previous invoice
> prompt ran to forty lines and contained shouty capitals, tick-and-cross emoji, and
> four worked examples of the same mistake, ending with an instruction to "VERIFY:
> Count digits in source = Count digits in result". That prompt is evidence the
> problem was real and that asking the model to check itself was not solving it. The
> prompt is now four lines. Thousands separators are handled explicitly in the
> amount parser, including European `1.299,99` formatting — reading a dot as a
> grouping separator the wrong way round changes a value by a factor of a thousand.

## Job lifecycle

```mermaid
stateDiagram-v2
    [*] --> pending: POST /jobs
    pending --> processing: claimJob (atomic)
    processing --> completed: pipeline succeeded
    processing --> pending: retryable failure, attempts < 3
    processing --> failed: permanent failure, or attempts spent
    processing --> pending: stalled sweep (worker died)
    completed --> [*]
    failed --> [*]
```

`attempts` is incremented **on claim**, not on failure, so a job that crashes its
worker still counts its attempt and cannot be retried forever. A 401 or 404 from the
provider is not retried at all: those are configuration problems that fail
identically three times over, and retrying them delays the only useful signal.

## Stack

| Layer | Technology | Why |
|---|---|---|
| Extraction | Groq `openai/gpt-oss-120b`, `response_format: json_object` | Provider-enforced JSON removes the parse-prose-with-regex failure mode. `temperature: 0` because the same document should extract the same way twice |
| Verification | Local, dependency-free (`src/verification.ts`) | Checks the answer against the source; no ground truth required |
| Job store | PostgreSQL `jobs` table | Durable, and the arbiter of who owns a job |
| Queue | Redis `RPUSH` / `BLPOP`, in-process fallback | Blocking reads, so no polling latency. Reported honestly by `/status` |
| Auth | HS256 JWT via `shared/auth.ts`, issuer-bound | A token minted for a sibling service is rejected |
| Rate limiting | Redis sliding window via `shared/security.ts` | Atomic in a Lua script; fails closed |
| Observability | `request_logs` + per-job usage | Real tokens, real cost, measured latency |

## Quick start

```bash
# From pythonProject/. Postgres applies infra/postgres/init.sql on first boot.
docker compose up -d postgres redis ai-automation-system

# Mint a token (the compose stack enables the demo issuer; the image does not).
TOKEN=$(curl -s -X POST http://localhost:4001/token \
  -H 'Content-Type: application/json' \
  -d '{"userId":"demo","role":"user"}' | jq -r .token)

# Submit an invoice.
JOB=$(curl -s -X POST http://localhost:4001/jobs \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"pipeline_type":"invoice_extraction","input_text":"Vendor: Acme Corp\nDate: 2024-03-15\nDell Laptop XPS 15: $1,299.99\nUSB-C Hub: $45.50\nTotal: $1,345.49"}' \
  | jq -r .jobId)

# Poll for the result, including the verification report.
curl -s "http://localhost:4001/jobs/$JOB" -H "Authorization: Bearer $TOKEN" | jq
```

## API

All endpoints except `/health`, `/status` and `/token` require a bearer token.

| Method | Path | Permission | Notes |
|---|---|---|---|
| `POST` | `/token` | — | Demo issuer. **Disabled under `NODE_ENV=production`** unless `ENABLE_DEMO_TOKEN_ENDPOINT=true` |
| `POST` | `/jobs` | `execute` | `202` + `Location`. Body: `pipeline_type` and one of `input_text` / `input_json` |
| `GET` | `/jobs` | `execute` | The caller's own jobs only |
| `GET` | `/jobs/{id}` | `execute` | Own job, or any job for `admin` |
| `GET` | `/health` | — | Liveness; touches no dependencies |
| `GET` | `/status` | — | Readiness. Operational detail for `admin` only |
| `GET` | `/telemetry` | `admin` | Per-job tokens, cost, latency and verification verdict |

Errors are uniform:

```json
{ "error": "Missing, invalid or expired bearer token", "code": "unauthorized", "requestId": "…" }
```

| Status | Code | Meaning |
|---|---|---|
| 400 | `invalid_json`, `invalid_body`, `empty_body`, `invalid_field`, `unsafe_input`, `content_blocked` | Malformed or rejected |
| 401 | `unauthorized` | Missing, invalid or expired token |
| 403 | `forbidden` | Role lacks the permission |
| 404 | `not_found` | No such route, or no such job *visible to this caller* |
| 405 | `method_not_allowed` | Known path, wrong verb; `Allow` lists what works |
| 413 | `payload_too_large` | Body over `MAX_BODY_BYTES` (default 100 KiB) |
| 429 | `rate_limited` | Back off |
| 503 | `rate_limiter_unavailable`, `database_unavailable` | Dependency degraded |

A job belonging to another caller is reported as **404, not 403**, so the endpoint
cannot be used to enumerate which job ids exist.

**Dependency failures name the condition, not the cause.** A 500 body reads
`"Unexpected server error"`; the driver's own message — which names the host, port
and database — goes to stderr beside the correlation id instead. Validation errors
do the opposite and echo the value that was rejected, because the caller already
knows what they sent, so repeating it discloses nothing:

```
Field 'pipeline_type' must be one of: invoice_extraction, email_classification,
support_ticket_categorization — received 'invoice_extractoin'
```

## Roles

| Role | Permissions |
|---|---|
| `admin` | submit, read any job, telemetry |
| `user` | submit, read own jobs |
| `readonly` | none here — submitting a job spends money and runs a pipeline |

Permissions come from `shared/security.ts`, so RBAC has one definition across all
three services rather than one per service.

## Configuration

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Extraction. The service refuses to start without it |
| `DATABASE_URL` | Yes | PostgreSQL. Refuses to start without it |
| `JWT_SECRET` | Production | Absent, an ephemeral key is generated: tokens stay verified but do not survive a restart and replicas reject each other's |
| `REDIS_URL` | Recommended | Absent, the in-process queue is used and `/status` says so. Note the rate limiter also needs Redis and **fails closed** |
| `GROQ_MODEL` | No | Overrides the extraction model |
| `RESEND_API_KEY` | No | Email auto-replies. Absent, messages are classified but no reply is sent |
| `EMAIL_RECIPIENT` | With Resend | The single mailbox replies are delivered to. See [Security](#security-model) |
| `EMAIL_FROM` | No | Verified sender |
| `TICKET_WEBHOOK_URL` | No | Ticket routing target. Absent, tickets are categorised but not routed |
| `MAX_BODY_BYTES` | No | Default 102400 |
| `CORS_ORIGIN` | No | Absent, no cross-origin header is sent at all |
| `ENABLE_DEMO_TOKEN_ENDPOINT` | No | Re-enables `/token` under `NODE_ENV=production` |
| `PG_STATEMENT_TIMEOUT_MS` | No | Default 15000 |

## Security model

Four controls, cheapest first, then the one that costs money:

1. **Rate limit** — Redis sliding window, per token subject, fails closed.
2. **RBAC** — `execute` to submit; `admin` for telemetry.
3. **Regex injection scan** with a deobfuscation pre-pass (leetspeak, ROT13, base64).
4. **Prompt Guard 2** classifier, last, because it is the only step that costs money
   and there is no point paying for it on a request the free checks rejected.

Measured detection across both layers is **90%** on a 32-case labelled set with zero
false positives — run `npm run injection-eval` in `shared/` to reproduce. The two
misses are paraphrase-framed and are named in that report.

**The email pipeline is not an open relay.** The "sender" of a classified email is a
value a language model read out of caller-supplied text, so if it chose the
recipient, anyone could submit `From: victim@example.com` and have this service mail
a stranger. Replies go to `EMAIL_RECIPIENT` — one operator-configured mailbox — and
the claimed address is reported in the body. It is also validated as an address and
stripped of CR/LF before reaching the subject header, because a newline there ends
the header and begins another.

**Ticket routing forwards the categorisation, not the document.** The original text
is deliberately not posted to the webhook: that would send untrusted caller content
to a third-party system that never asked for it.

## Observability and request correlation

Every response carries `X-Request-Id`, and the same value reaches `request_logs`. One
id resolves a request, its latency, its token usage and its cost.

```sql
SELECT j.job_id, j.pipeline, j.status, j.attempts,
       (j.result->'usage'->>'costUsd')::numeric AS cost,
       (j.result->'verification'->>'passed')::boolean AS verified,
       EXTRACT(EPOCH FROM (j.completed_at - j.started_at)) AS seconds
FROM jobs j
ORDER BY j.created_at DESC
LIMIT 20;
```

`/telemetry` reports real figures. It previously mapped every record to
`latencyMs: 0, tokensIn: 0, tokensOut: 0, costUsd: 0`, which made the entire
pipeline look free — and a spend report that always reads zero is worse than none,
because it gets believed. A job that failed before the model was called reports
`modelId: null` rather than a zero cost, because "not measured" and "measured as
free" are different claims.

## Evaluation

`npm run evaluate` runs a labelled set from `tests/fixtures/eval-set.json` against a
live instance and exits non-zero below its gates, so the figures below are
reproducible rather than asserted.

Latest run, `openai/gpt-oss-120b`:

| Metric | Score | Gate |
|---|---|---|
| Invoice total accuracy (exact match) | **100.0%** (9/9) | ≥ 80% |
| Digit-truncation rate | **0.0%** | ≤ 0% |
| Vendor accuracy | 100.0% | reported |
| Currency accuracy | 100.0% | reported |
| Date accuracy | 100.0% | reported |
| Verification verdict correct | **100.0%** (10/10) | reported |
| Email category accuracy | **75.0%** (3/4) | ≥ 75% |
| Ticket category accuracy | 100.0% (4/4) | ≥ 75% |
| Ticket routing accuracy | 100.0% | reported |
| Guardrails refused at boundary | **100.0%** (5/5) | 100% |
| Tokens (invoice pipeline) | 4,393 | reported |
| Cost for the full run | $0.002995 | reported |

Two things in there are worth reading rather than skimming.

**Invoice accuracy is 100% on nine documents, which says less than it looks.** Nine
is enough to catch a model swap that breaks number handling and not enough to
characterise accuracy on real invoice layouts — the set has no scanned pages, no
multi-page documents and no unusual currency formats beyond European grouping. The
figure worth trusting more is the truncation rate at 0% with the verification verdict
correct on all ten cases, including the one whose total appears nowhere in the
document and must be flagged rather than passed.

**Email classification missed one, and the miss is in the report.** A polite API
question ending "No rush" was classified `inquiry` rather than `support`. That
boundary is genuinely ambiguous — a pre-sales question and a support question look
similar — and the honest response is to report it rather than relabel the fixture to
make the number round. Ticket categorisation, where the categories are further apart,
scored 4/4.

> **The root README once claimed "100% accuracy on invoice amounts".** That number
> was never measured, and it was removed during the Project 1 and 2 work. This
> harness is what replaces it. The invoice cases are weighted toward thousands
> separators because that is where the model actually fails, and one case has a total
> that appears nowhere in the document — the correct behaviour there is to return the
> extraction *and* flag it, so a verifier that passes everything fails this set.
>
> The report names every amount the model got wrong, and separately counts wrong
> extractions that **passed** verification. Those are the ones that reach a consumer
> looking correct, which is why verification coverage is reported alongside accuracy
> rather than instead of it.

## Testing

```bash
npm test              # 159 unit tests, no external dependencies
npm run coverage      # same suite with enforced thresholds
npm run typecheck     # type-checks src/ and the test suites
npm run lint
npm run format:check
npm run build

# 16 integration tests against real Postgres and the shipped schema.
docker compose up -d postgres   # from pythonProject/
DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform npm run test:integration

# 56 HTTP contract assertions against the running container and the real model.
docker compose up -d postgres redis ai-automation-system
npm run smoke
```

Three layers, each catching what the one below cannot:

| Layer | Runs against | Catches |
|---|---|---|
| `npm test` | in-process server, stubbed store | logic, validation, error mapping, retry taxonomy |
| `npm run test:integration` | real Postgres + `init.sql` | **SQL that does not match the shipped schema** |
| `npm run smoke` | the real container, Postgres, Redis and Groq | wiring, and whether the pipeline actually works end to end |

The middle layer is not optional here, and the reason is specific. Every database
statement in this service used to be written against columns that do not exist: it
inserted into `pipeline_type`, `input_text` and `input_json` on a table whose columns
are `pipeline` and `payload`, updated `error` and `updated_at` which are `error_msg`
and `started_at`/`completed_at`, and never supplied `job_id`, which is
`TEXT NOT NULL` with no default. Every database operation failed, `POST /jobs`
answered 500, and **the entire 77-test unit suite passed**, because it mocked the
pool. No amount of mocked-database testing can catch that.

The integration suite also caught a defect in its replacement: `claimJob` originally
allowed `status IN ('pending','processing')`, which let a second worker claim a job
already in flight and bill the model twice for one document. `SKIP LOCKED` only skips
rows another transaction holds *at that instant*.

Coverage is enforced at 97% statements / 85% branches / 94% functions / 97% lines; the
suite sits at **97.3 / 85.9 / 94.5 / 98.0**. Thresholds are set just under the
achieved numbers on purpose — one far below never fires, and one above fails the
build until somebody lowers it. `src/index.ts` is excluded because it starts a server
and a worker loop on import.

`fast-check` property tests cover where example-based tests are weakest: the verifier
never reports a faithfully copied amount as absent (false alarms are what get a
verifier switched off), and its `passed` verdict is always consistent with its
individual checks.

## Design decisions

**No silent fallback.** The previous implementation caught every extraction error and
returned a regex guess, which the worker stored as `completed`. A provider outage, an
expired key, or the retired model this service was pinned to all produced an invoice
record with a plausible wrong total and a confidence of 0.6, indistinguishable at the
API from a real extraction. A failed extraction now fails the job — which is what
makes the `failed` status and the retry budget mean anything.

**The model was retired and nobody noticed.** This service was pinned to
`llama-3.3-70b-versatile`, which Groq has decommissioned; it returns 404
`model_not_found`. Combined with the silent fallback above, every extraction was
failing and every job was reporting success. A 404 is now non-retryable and its error
message names `GROQ_MODEL` and tells the reader to check `GET /openai/v1/models`.

**The database decides who owns a job, not the queue.** At-least-once delivery is the
only thing a queue promises. Making the claim atomic in SQL means duplicate delivery
is harmless, which is a much smaller thing to get right than exactly-once delivery.

**Verify, do not plead.** Covered above, and the single most important choice in the
service.

**Blocking reads, not polling.** The old worker slept 500ms between `LPOP`s, adding a
quarter-second of latency per job for nothing. `BLPOP` on a dedicated connection —
dedicated because a blocking read occupies its connection, so sharing one with writes
would stall every inbound submission behind an idle worker's wait.

**One shared library, not three copies.** Auth, RBAC, rate limiting, retries,
circuit breaking, cost attribution and the injection scan all come from `shared/`. A
second copy of signature verification is a second place for a downgrade bug to hide.

## Known limitations

- **Sequential worker.** One job at a time per process. The claim is atomic and the
  queue is shared, so horizontal scaling works by running more containers — but there
  is no in-process concurrency, so a single replica's throughput is bounded by model
  latency.
- **No dead-letter queue.** A job that exhausts its three attempts is marked `failed`
  with its reason and left in the table. There is no automatic re-drive and no
  operator endpoint to retry one; it has to be resubmitted.
- **Verification is heuristic, not a parser.** It checks that extracted values appear
  in the source text. A document that legitimately never writes its total as a number
  — "the amount payable is four thousand euros" — will be flagged as unverifiable,
  which is a false alarm rather than a silent error, but a false alarm nonetheless.
- **The invoice evaluation set is small.** Ten documents is enough to catch a
  regression or a model swap that breaks number handling, not enough to characterise
  accuracy across real-world invoice layouts. There are no scanned-image PDFs at all;
  this service takes text.
- **The email pipeline sends to one mailbox.** That is the security control described
  above, not a feature. A real deployment wanting genuine auto-replies needs a
  verified-sender flow and an explicit recipient allowlist.
- **The rate limiter fails closed.** Without Redis, every authenticated request is
  rejected with 503 `rate_limiter_unavailable`. That is deliberate — an unavailable
  limiter must not silently become an unlimited one — but it does make Redis a hard
  dependency in practice. `RATE_LIMIT_FAIL_OPEN=true` for local development.
- **No PDF or image input.** Text only. The copilot service handles PDFs; this one
  deliberately does not duplicate that.
