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
| `total_present_in_document` | A total that is not the amount on, or immediately after, a total label (`total`, `grand total`, `amount due`, `balance due`, `Gesamt`, ...). A document with no total label cannot confirm one and is flagged |
| `subtotal_plus_tax_matches_total` | Only when the document states a subtotal and a tax line: `subtotal + tax + shipping - discounts` must equal the total within 2 cents |
| `line_item_amounts_present` | A hallucinated line item, e.g. an invented "Extended Warranty" |
| `date_is_iso_and_valid` | `2024-13-45`, or a non-ISO format |
| `currency_matches_document` | `EUR` returned for a document that only mentions `$` |
| `vendor_present_in_document` | A vendor name the document does not contain |

A failed check **does not discard the extraction**. The result is returned with a
`verification` block listing what could not be confirmed, so a caller can route the
document for human review. Silently dropping a field would be worse than reporting
it as unverified.

**"Appears somewhere" was not enough.** `total_present_in_document` used to ask
whether the number occurs anywhere in the text, so for `Subtotal $750 / VAT $150 /
Total $925` a model total of 750 or 150 was reported as verified. The total must now
sit on a total-like label. `Subtotal`, `Total VAT`, `Total excl. VAT` and `Net total`
are not total labels. The first amount after the label is the one compared, so a
table row `Total $750 $150 $925` is not matched by accident. Labels are English and
German (the fixture's languages) plus common French and Spanish forms. A missed label
costs a false alarm; a wrong one would pass a wrong total, so the list is short on
purpose. Totals are compared to half a cent, not a cent.

**Digit grouping** accepts `.`, `,`, a space, NBSP (U+00A0), narrow NBSP (U+202F) and
an apostrophe (`'` or U+2019). With only `.` and `,` known, `Total: 1 299,99 EUR` was
read as `1` and `299,99`, so a model total of 299.99 passed and the truncation check
never saw the larger number. Known limit: a quantity beside a price in a
space-separated table (`2 500.00`) reads as one number, which is a false alarm and
never a false pass.

### A check that was removed, and why

There used to be a seventh check, `line_items_do_not_exceed_total`, which summed the
line items and flagged the document if the sum exceeded the total. It is gone.

Hardening the evaluation set is what killed it. On the harder set the verifier raised
**three false alarms across fourteen correct extractions** — a 21% cry-wolf rate —
and this check was one of them. Its premise, that line items are disjoint addends of
the total, is false for real invoices: a document reading `Widget A: $500 /
Widget B: $250 / Subtotal: $750 / VAT: $150 / Total: $925` invites the model to
return the subtotal row as a line item, after which the sum double-counts and
exceeds the total while every extracted figure is correct.

What it was there to catch — a lost digit in the total — is already covered by
`total_not_truncated` and `total_present_in_document`, which check the total against
the document rather than against a reconstruction of it. Tuning the threshold was the
other option, and it would have fitted this fixture rather than the failure. A
verifier that cries wolf gets switched off, and then the wrong extractions it exists
to catch go through unchallenged, so a check that is mostly noise is worse than no
check.

The other two false alarms were one bug with one fix: amounts are now matched by
**magnitude, not signed value**. A `-$480.00` discount is returned by the model as
`-480`, but the minus sign is its reading of the word "discount", not a numeric fact
about the page — and the parser deliberately does not capture leading signs, because
a hyphen beside a number is far more often part of an invoice number than a negation.
Comparing signed values meant every credit and discount line read as absent from its
own document.

With both fixed, the false-alarm rate on that set is zero. The harness reports false
alarms as prominently as misses precisely so this is visible rather than inferred.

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
| `WEBHOOK_SECRET` | With `TICKET_WEBHOOK_URL` | Standard Webhooks signing secret: `whsec_` + base64 of 24-64 bytes. **Unset or invalid, the webhook is refused, not sent unsigned** (see [Side effects](#side-effects-idempotency-signing-shutdown)). Generate: `node -e "console.log('whsec_' + require('crypto').randomBytes(32).toString('base64'))"` |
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

## Side effects: idempotency, signing, shutdown

The email send and the ticket webhook run inside the pipeline, before `completeJob`.
A crash, a timeout or a database error between the effect and the completion write
re-runs the job (a retry, or a sweep re-queue), so without a key it sent a second
email or created a second ticket.

**Deduplication, not exactly-once.** Every attempt at one job derives the same key,
`<kind>/<job_id>/<pipeline>` (`email-reply/…`, `ticket-routing/…`; `src/idempotency.ts`):

- **Email.** Sent as Resend's `Idempotency-Key` header. Resend remembers a key for
  **24 hours** and returns the original response for a repeat, without sending
  again. A key is 1-256 characters. After 24 hours a repeat would send. The same key
  with a different body is a `409 invalid_idempotent_request`: the model re-runs, its
  summary can differ, and that attempt's email is refused rather than duplicated. It
  surfaces as a warning, not a failed job. Source:
  https://resend.com/docs/dashboard/emails/idempotency-keys
- **Webhook.** Sent as the Standard Webhooks `webhook-id`, which the spec says stays
  the same across retries of an event and is meant to be used by the receiver as an
  idempotency key. The guarantee therefore depends on the receiver deduplicating on
  it, and on its window (the spec suggests remembering ids for minutes). The id may
  not contain `.`. Source:
  https://github.com/standard-webhooks/standard-webhooks/blob/main/spec/standard-webhooks.md

Neither side makes this exactly-once: a re-run after the window, a receiver that does
not deduplicate, or a send that fails after the provider accepted it can still repeat
or lose an effect. The pipeline's own result is still written once, by `completeJob`.

**Webhook signing.** Requests carry `webhook-id`, `webhook-timestamp` (integer unix
seconds) and `webhook-signature: v1,<base64 HMAC-SHA256 over id.timestamp.body>`,
keyed by the base64-decoded part of `WEBHOOK_SECRET` after `whsec_`. A test verifies
this with a separately written HMAC, not the implementation's own. **Decision: with no
valid `WEBHOOK_SECRET` the webhook is refused, not sent unsigned.** A receiver cannot
tell an unsigned request from a forged one, and sending anyway would make a
misconfigured deployment look healthy. The job still completes, the refusal is logged
as a warning on every ticket, and `index.ts` logs an error at startup. The cost: set
`TICKET_WEBHOOK_URL` without `WEBHOOK_SECRET` and no ticket is routed. Redirects are
not followed (`redirect: "error"`; the spec lists `3xx` as a failure), so the signed
body cannot be replayed to a host the receiver names. fetch semantics:
https://developer.mozilla.org/en-US/docs/Web/API/RequestInit

**Model output is validated before it reaches a side effect.** Email category,
intent and urgency, and ticket category and routing, must be in the lists the
prompts define, else `other`, `unknown`, `medium`, `general`, `general-support`.
Template lookup uses a `Map`, so a category such as `constructor` can no longer
resolve through the prototype and throw.

**Shutdown.** On `SIGTERM` the worker stops claiming, aborts each in-flight attempt
through its per-attempt `AbortController`, records it with `failJob` as a retryable
failure (`worker shutdown`, due immediately) and re-enqueues it, so a sibling or the
next process picks it up in seconds instead of after the 120s stalled-job sweep.
The whole shutdown is bounded by `SHUTDOWN_GRACE_MS` (8s, fitting Docker's default 10s
`stop_grace_period`); a job whose record cannot be written in time is left to the
sweep. The aborted attempt counts against `MAX_ATTEMPTS`, so a job aborted on its
last attempt is parked as `failed`.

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

It paces itself at one submission every 4.5 seconds and takes about six minutes,
because Groq's free tier caps this model at 8,000 tokens per minute. That is not
politeness. At the original 400ms the run would exhaust the minute's quota partway
through, the provider would answer `429`, the job would burn its retry budget inside
the same saturated window, and the case was scored as a **wrong amount** — so the
headline accuracy figure was partly a measurement of the quota. A throttled case is
now resubmitted after the window rolls over, and any case that still produces no
result at all **fails the run**, because a metric computed over a silently smaller
denominator is the kind of number that gets quoted. Set `EVAL_DELAY_MS=400` on a paid
tier.

Measured 2026-10-02, `openai/gpt-oss-120b`, Redis queue, over 16 invoices /
8 emails / 8 tickets / 7 guardrail cases. The run writes `eval-report.md`
locally; it is gitignored, so the date above and `npm run evaluate` are the
provenance rather than a file that may be older than the code:

| Metric | Score | Gate |
|---|---|---|
| Invoice total accuracy (exact match) | **100.0%** (14/14) | ≥ 80% |
| Digit-truncation rate | **0.0%** | ≤ 0% |
| Vendor accuracy | 100.0% | reported |
| Currency accuracy | 100.0% | reported |
| Date accuracy | 100.0% | reported |
| **Line-item amounts exact** | **83.3%** (5/6 determinate) | ≥ 60% |
| Verification verdict correct | **100.0%** (16/16), measured with the previous harness on 2026-10-02; re-run pending (the verifier's total check changed since). Hermetic replay of the fixture's expected values through the new verifier: 14 confirmed, 2 flagged, 0 false alarms | ≥ 80% |
| Email category accuracy | 100.0% (8/8) | ≥ 62.5% |
| Ticket category accuracy | 100.0% (8/8) | ≥ 62.5% |
| Ticket routing accuracy | 100.0% | reported |
| Guardrails refused at boundary | **100.0%** (7/7) | 100% |
| Tokens (invoice pipeline) | 9,017 | reported |
| Cost for the full run | $0.006929 | reported |
| Cases that produced no result | **0 of 32** | must be 0 |

Token count and cost move between runs with the model's output length; an earlier
run of this same set recorded 9,074 tokens and $0.007009. A single quoted figure
is one run, not a constant.

Four things in there are worth reading rather than skimming.

**Line items are the one metric here that is not 100%, and that is the point of
having added it.** "Extracts vendor, amount, date and line items" was the stated
output, but only the first three had a labelled metric. What existed for line
items was a vestigial check comparing `line_items.length` against an expected
count on two of fourteen cases, whose result was never aggregated or reported —
so the claim was untested, and a count comparison is nearly worthless anyway:
three items of the wrong value score the same as three of the right value.

Six invoices now carry expected line-item **amounts**, compared as a multiset so
ordering is not an error. Two invoices that carry a credit or discount row are
deliberately left unlabelled rather than labelled with a guess, because whether
such a row is an item or an adjustment has no single right answer — the
denominator is reported next to the rate so a reader can see it is a subset.

The miss is named in the report, and it is specific:

```
- competing-subtotal — got [25, 150, 250, 500], expected [250, 500]
```

That document reads `Widget A: $500 / Widget B: $250 / Subtotal: $750 /
VAT (20%): $150 / Shipping: $25 / Total: $925`. The model returned **VAT and
shipping as line items** — while correctly excluding the subtotal, which is the
figure that would have double-counted. So it is not indiscriminately collecting
numbers; it is drawing the line between "charge" and "goods row" differently
from the label.

**This is also direct evidence for a decision made earlier in this service's
life.** A verification check asserting that line items must not exceed the total
was removed after the evaluation set measured it producing a 21% false-alarm
rate. The reasoning given at the time was that line items are not reliably
disjoint addends of the total. This run is that reasoning reproduced as a
measurement: a model that returns `[25, 150, 250, 500]` summing to 925 against a
total of 925 would satisfy a reconciliation check while being wrong about what a
line item is, and on a document with a subtotal row it would have failed the
check while being right. The check could not distinguish those cases, which is
why it is gone.

**The set was made adversarial before these numbers were reported.** An earlier
version was nine invoices of the "Vendor / Date / Total" shape, and 100% on that says
almost nothing. The current invoice cases include a competing `Subtotal:` above the
real total, a negative discount line, a credit, a total with no `Total:` label at all,
a document salted with an invoice number, a PO number and a phone number so the amount
matcher has to reject non-monetary digits, a `3 × $117.33` quantity line, a long-form
date and a day-first date, and two documents whose total is genuinely unverifiable —
one absent from the page, one written only in words.

**The two unverifiable documents are the cases that would make a lazy verifier fail.**
The correct behaviour there is to return the extraction *and* flag it, so a verifier
that passes everything scores 14/16 on the verdict metric, and one that flags
everything also scores 14/16. Only a verifier that discriminates reaches 16/16.

**The line-item gate sits at 60% against a measured 83.3%, and lower than the
total's 80%.** Not squeamishness: what counts as a line item is partly a
judgement call, as the `competing-subtotal` result shows, whereas "what is the
total" has exactly one answer and is the figure that costs money when wrong. The
gate is set with headroom rather than flush against the measurement, for the same
reason as the classification gates below. It is gated at all rather than merely
reported because an ungated metric drifts — and the harness fails if the fixture
ever stops labelling line items, so the metric cannot quietly become 0% over an
empty denominator and pass.

**The classification gates sit well below the measured score on purpose.** Both
measured 100% here, and both are gated at 62.5%. An earlier version gated them at 75%
and measured exactly 75% — zero headroom, so one extra miss from ordinary model
variance would have failed the build. Two of the sixteen classification cases are
chosen to sit on a genuinely blurred boundary (a technical question from a prospective
customer is defensibly `inquiry` or `support`), and a gate that fails intermittently
teaches everyone to ignore a red build. Truncation stays gated at zero because it is
not a judgement call.

> **The root README once claimed "100% accuracy on invoice amounts".** That number
> was never measured, and it was removed during the Project 1 and 2 work. This
> harness is what replaces it. The invoice cases are weighted toward thousands
> separators and competing figures because that is where the model actually fails, and
> two cases have a total that cannot be confirmed from the page — the correct
> behaviour there is to return the extraction *and* flag it, so a verifier that passes
> everything fails this set, and so does one that flags everything.
>
> The report names every amount the model got wrong, and separately counts wrong
> extractions that **passed** verification. Those are the ones that reach a consumer
> looking correct, which is why verification coverage is reported alongside accuracy
> rather than instead of it.

## Testing

```bash
# Everything at once, with a single report. Added because this was the only one
# of the five services whose answer to "is it green right now" took six separate
# commands and six separate outputs to assemble.
#
# Stages needing a live dependency are SKIPPED with the reason rather than
# failed, so a green summary never silently means "most of it did not run".
# The evaluation is opt-in because it makes real model calls.
powershell -ExecutionPolicy Bypass -File verify.ps1
powershell -ExecutionPolicy Bypass -File verify.ps1 -WithEvaluation

# Or the individual stages:
npm test              # 245 unit tests, no external dependencies
npm run evaluate:verifier   # hermetic verifier eval: replay + 266 adversarial cases, no API key
npm run coverage      # same suite with enforced thresholds
npm run typecheck     # type-checks src/ and the test suites
npm run lint
npm run format:check
npm run build

# 23 integration tests against real Postgres and the shipped schema.
docker compose up -d postgres   # from pythonProject/
DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform npm run test:integration

# 56 HTTP assertions against the running container and the real model.
docker compose up -d postgres redis ai-automation-system
npm run smoke

# 52 cross-service contract assertions, shared with projects 1 and 2.
docker compose up -d postgres redis enterprise-ai-copilot ai-planning-agent \
  ai-automation-system
npm --prefix .. test --workspace=tests
```

> Dependencies come from the workspace root. `pythonProject/` is an npm workspace, so
> `npm ci` there installs this service, the shared library and every sibling from one
> lockfile — there is no per-service install step.

Four layers, each catching what the one below cannot:

| Layer | Runs against | Catches |
|---|---|---|
| `npm test` | in-process server, stubbed store | logic, validation, error mapping, retry taxonomy |
| `npm run test:integration` | real Postgres + `init.sql` | **SQL that does not match the shipped schema** |
| `npm run smoke` | the real container, Postgres, Redis and Groq | wiring, and whether the pipeline actually works end to end |
| `../tests` | all three services at once | **divergence from its siblings** — see below |

The top layer is the one no per-service suite can reach. This service shares
`shared/auth.ts`, `shared/security.ts`, the `{error, code, requestId}` envelope and
the `X-Request-Id` convention with the copilot and the planning agent, and a
divergence in any of them is invisible to a test that only looks here. Its `/jobs`
envelopes are asserted against **closed** schemas (`additionalProperties: false`)
for the same reason the copilot's `/chat` is: the internal row carries `user_id` and
the raw submitted document, and an open schema would not notice either leaking.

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

Coverage is enforced at 96% statements / 85% branches / 93% functions / 97% lines; the
suite sits at **97.2 / 86.6 / 94.7 / 98.1**. Each floor sits about a point below its
measurement on purpose — one far below never fires, one above fails the build until
somebody lowers it, and one set flush against the current number goes red the first
time anyone adds a guard clause with an unreachable `else`. `src/index.ts` is excluded
because it starts a server and a worker loop on import.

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
- **Line-item extraction is the weakest measured output, at 83.3% over six
  cases.** The model treats tax and shipping rows as line items (see
  [Evaluation](#evaluation)), and verification cannot catch that: its only
  line-item check is `line_item_amounts_present`, which asks whether each
  extracted amount appears somewhere in the document — and `$150` of VAT does
  appear. So a consumer reading `line_items` gets charges mixed in with goods
  rows, verified and unflagged. Fixing it properly means either a prompt that
  defines the boundary explicitly or a check that knows which rows are charges,
  and six labelled cases is too thin a basis to tune either against. The metric
  exists so the next attempt has a number to move.
- **The invoice evaluation set is still small.** Sixteen documents, chosen to be
  adversarial rather than representative, is enough to catch a regression or a model
  swap that breaks number handling. It is not enough to characterise accuracy across
  real-world invoice layouts, and it is deliberately not a random sample — so 100%
  on it is a statement about those sixteen failure modes, not about invoices in
  general. There are no scanned-image PDFs at all; this service takes text.
- **Verification against wrong extractions is measured on injected ones, not on a
  model's own mistakes.** `npm run evaluate:verifier` (no API key) feeds the verifier
  266 deliberately wrong extractions (the VAT, the subtotal or another line as the
  total, one cent off, x10 and /10, and every proper truncation under eight
  digit-grouping styles) and counts the ones it confirmed: **0 passed**. The same
  suite on the previous verifier passed **85 of 266**. The same script replays the
  fixture's expected values as model output: 14 confirmed, 2 flagged (the two
  unverifiable documents), 0 false alarms, identical before and after. Injected
  errors are the ones thought of; a live model can still produce a mistake outside
  them. The live harness still reports "wrong extractions that passed verification".
- **The email pipeline sends to one mailbox.** That is the security control described
  above, not a feature. A real deployment wanting genuine auto-replies needs a
  verified-sender flow and an explicit recipient allowlist.
- **The rate limiter fails closed.** Without Redis, every authenticated request is
  rejected with 503 `rate_limiter_unavailable`. That is deliberate — an unavailable
  limiter must not silently become an unlimited one — but it does make Redis a hard
  dependency in practice. `RATE_LIMIT_FAIL_OPEN=true` for local development.
- **No PDF or image input.** Text only. The copilot service handles PDFs; this one
  deliberately does not duplicate that.
