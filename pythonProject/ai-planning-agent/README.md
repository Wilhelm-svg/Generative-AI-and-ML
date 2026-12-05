# AI Planning Agent

An autonomous agent that decomposes a task into tool-using steps, executes them
in order, and keeps a complete audit trail of what it did.

The interesting problem here is not "call an LLM in a loop". It is that the plan
is written by a language model acting on untrusted user input, and every step of
it becomes a real action: a web search, an arithmetic evaluation, an HTTP request
to an arbitrary URL. Most of the design below exists to make model-authored
actions safe to execute, and to make a failed run explain itself.

## Contents

- [Architecture](#architecture) · [Planning](#planning) · [Execution](#execution) · [Tool sandboxing](#tool-sandboxing)
- [Stack](#stack) · [Quick start](#quick-start) · [API](#api) · [Roles](#roles) · [Configuration](#configuration)
- [Observability](#observability-and-request-correlation) · [Testing](#testing) · [Design decisions](#design-decisions) · [Limitations](#known-limitations)

## Architecture

```mermaid
flowchart TD
    C[Client] -->|POST /run task, complexity| G{Security gate}
    G -->|rate limit → RBAC 'execute' → regex scan → Prompt Guard| RT
    G -.->|429 / 403 / 400 unsafe_input| E[error, code, requestId]

    RT[Cost-aware model routing<br/>low / medium / high → a priced model] --> PL

    PL[LLMPlanner<br/>Groq, response_format: json_object] --> VA{validatePlan}
    VA -.->|unknown tool, missing param,<br/>non-object step, too many steps| BAD[502 invalid_plan<br/>nothing executes]
    VA -->|Step array| EX

    EX[ToolExecutor<br/>sequential, in order] --> SUB[Substitute previous-result token<br/>into string params only]
    SUB --> TOOL{Tool}
    TOOL -->|calculator| CA[Character-allowlisted evaluator<br/>no letters → no identifiers<br/>exponent count capped]
    TOOL -->|search| SE[Tavily, or DuckDuckGo with no key]
    TOOL -->|http-api| HT[SSRF-guarded request<br/>pinned DNS lookup]

    CA --> RES{Step result}
    SE --> RES
    HT --> RES
    RES -->|ok, more steps| SUB
    RES -->|failure| STOP[Run stops<br/>reports failedStep index]
    RES -->|ok, done| OK[AgentResult<br/>success, summary, plannedSteps, logs]

    OK --> DB[(agent_runs)]
    STOP --> DB
    OK --> RL[(request_logs<br/>joined on request_id)]
```

Each step is retried up to three times behind a circuit breaker, and the first
step that exhausts its attempts stops the run and reports its index — a partially
completed plan is reported as a partial failure rather than summarised as though it
had worked.

Every response carries an `X-Request-Id`. The same value is written to
`agent_runs.request_id` and `request_logs.request_id`, so one id resolves a run's
audit trail, its latency and its token cost.

### Why there is no HTTP framework

The server is `node:http` with an explicit router. That is deliberate. One
`sendJSON` / `sendError` pair means the `{error, code, requestId}` envelope and the
`X-Request-Id` header cannot be omitted by any route, and one `authorize(request,
action)` call means no endpoint can authenticate without also checking a
permission — the classic middleware ordering mistake. For a service that executes
model-chosen tool calls against the network, keeping the production dependency tree
to two packages is worth about sixty lines of routing.

## Planning

The planner's only job is to turn a task into a list of steps it can vouch for.

**JSON is guaranteed by the provider**, not coaxed out of prose. The request sets
`response_format: { type: "json_object" }`. This replaced a cascade of four
regexes that tried to recover an object from markdown fences, free text and
partial output — structural validity is the provider's problem.

**Semantic validity is still ours.** `validatePlan` rejects an unknown tool, a
missing `params` object, a missing or blank required parameter for the chosen
tool, more steps than the limit, and a non-object step. It reassigns indices from
position rather than trusting them, because the executor uses them to report
which step failed. Every rejection is a `502 invalid_plan` — the provider
returned something unusable, which is not a defect in this service.

**A rejected plan is not replaced by a fallback.** Quietly running an unrelated
stub plan would hand the caller a confident answer to a different question.

**Arithmetic is routed explicitly.** Left to itself the model answers "what is
15% of 2500?" from its own weights and never opens the calculator — a plausible
number with no computation behind it, which is precisely the failure a tool-using
agent exists to prevent. The prompt names the rule rather than politely listing
the calculator among the available tools.

## Execution

Steps run in order and stop at the first failure. A failed step ends the run with
its index and the tool's own error.

**Steps can feed each other.** A string parameter containing `{{previous}}` is
replaced with the preceding step's output before the tool runs, so
"work out 15% of 2500, then search for that number" is expressible. A calculator
result is unwrapped to its bare value, because the next step wants `375`, not
`{"expression":"2500*0.15","result":375}`. Before this existed the
`previousResult` passed between steps was inert — readable by nothing — so every
"multi-step" plan was really a sequence of unrelated one-step plans.

**Retries and a breaker, per tool.** Three attempts with exponential backoff; the
breaker opens after five consecutive failures and short-circuits for 30 seconds.
The budget is a constructor option, not a constant, because a tool calling a
flaky third-party API wants a different budget from one hitting a local service.

**A tool that resolves with nothing is a failure.** Letting `undefined` count as
success means the next step builds on an empty value and the summary reports a
completed run that computed nothing.

**A step never throws.** Tool failure is a result the agent reasons about; an
exception would unwind the run and discard an audit trail that is already
partly written.

## Tool sandboxing

| Tool | Risk | Control |
|---|---|---|
| `http-api` | SSRF | protocol allowlist; method allowlist; **address pinning** — the resolved address is validated and connected to in one operation, so there is no second lookup to poison; loopback, private, link-local, CGNAT and multicast ranges refused; peer address re-checked after connect; redirects not followed; 10s timeout; 1 MiB response cap; optional host allowlist |
| `calculator` | code execution, CPU exhaustion | character allowlist (no letters, so no identifier is reachable); 200-character cap; at most two `^` operators; non-finite results rejected |
| `search` | data leakage | query never logged; 10s timeout; provider error reports status only, not the body |

**`http-api` deserves the detail.** The URL is chosen by a model acting on user
input, so without restriction it is a server-side request forgery primitive: the
task *"fetch http://169.254.169.254/latest/meta-data/iam/security-credentials/"*
turns the agent into a proxy for the cloud instance metadata service and returns
the credentials in the step output. The hostname is resolved before connecting,
because a perfectly ordinary public name can point at `127.0.0.1`, and every
resolved address must pass — a name returning both a public and a private address
is still a way in. Redirects are not followed at all, since a `302` to a private
address would bypass every check above it.

**DNS rebinding is closed, and closing it is the reason this tool does not use
`fetch`.** The obvious implementation resolves the hostname, checks the
addresses, then hands the *hostname* to the HTTP client — which resolves it a
second time. A hostile resolver answers public on the check and
`169.254.169.254` on the connection, and the guard is defeated while still
looking correct. `fetch` cannot be given a DNS hook, so it always performs that
second resolution.

The tool therefore issues requests through `node:http`/`node:https` with a
custom `lookup` hook, which makes resolution and validation the same operation:
Node asks for an address, the hook resolves, rejects the request if *any*
returned address is private, and the socket connects to the address just
approved. There is no second answer to poison.

The hostname still populates the `Host` header and the TLS SNI and certificate
check — only the socket's destination is pinned — so HTTPS remains validated
against the name the caller asked for. That is the correctness you lose by
naively rewriting the URL to an IP, which is the other common "fix".

As defence in depth the peer address is re-checked once connected, so a future
refactor that drops the hook fails closed instead of silently reopening the hole.

The test for this is the attack itself: a resolver that answers with a public
address on the first call and loopback on the second, against a real listening
server, asserting both that the request fails and that the server was never
reached (`src/tools.test.ts`, "survives a resolver that answers public first and
loopback second").

**`calculator` uses `Function()`**, which is only defensible because the input
cannot contain a letter — `require`, `process`, `globalThis` and every other
reachable name is excluded by construction rather than by blocklist. The
exponent cap is not theoretical: `9^9^9^9` is eleven characters and occupies the
event loop indefinitely, stalling every other request in the process.

## Stack

| Layer | Technology |
|---|---|
| Planner | Groq `openai/gpt-oss-120b` (`GROQ_MODEL`), JSON mode, retry + circuit breaker |
| Model routing | `low`/`medium`/`high` → a priced model via `shared/llmops.ts` |
| Search | Tavily, falling back to DuckDuckGo Instant Answer |
| Auth | HS256 JWT via `shared/auth.ts`, issuer-bound, RBAC per endpoint |
| Persistence | PostgreSQL `agent_runs`, correlated to `request_logs` |
| Security | Two-layer prompt-injection detection (regex + deobfuscation, then Llama Prompt Guard 2 — 90% caught, 0 false positives, [measured](../shared/README.md)); Redis sliding-window rate limit (fail-closed) |
| Resilience | Per-tool retry + circuit breaker; bounded timeouts everywhere |

> **Model ids are configuration, not constants.** This service previously
> defaulted to `llama-3.3-70b-versatile`, which Groq has decommissioned — it
> returns 404 `model_not_found`, so the planner could not produce a plan at all.
> Verify what is served before pinning one:
>
> ```bash
> curl -s https://api.groq.com/openai/v1/models \
>   -H "Authorization: Bearer $GROQ_API_KEY" | jq -r '.data[].id' | sort
> ```
>
> Any model in use must also appear in `COST_PER_1M_TOKENS`
> (`shared/observability.ts`), or its spend is recorded as `0` — indistinguishable
> from a free request. `src/pricing.test.ts` fails the build if a model reachable
> from `/run` is unpriced, and asserts that no routing tier resolves to a retired
> Llama model.

## Quick start

```bash
# From pythonProject/ — Postgres applies infra/postgres/init.sql on first boot.
docker compose up -d postgres redis

cd ai-planning-agent
npm install && npm run build
GROQ_API_KEY=gsk_... JWT_SECRET=$(openssl rand -hex 32) \
  DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform \
  REDIS_URL=redis://localhost:6380 \
  TAVILY_API_KEY=tvly-... \
  npm start
```

`REDIS_URL` is `6380` because `docker-compose.yml` publishes Redis there to avoid
clashing with a local install; the in-code default is the standard 6379.

Or run the whole service in Docker. The build context is `pythonProject/`,
because the service compiles against the sibling `shared/` library:

```bash
docker compose up ai-planning-agent
```

## API

All endpoints except `/token`, `/health` and the base `/status` payload require
`Authorization: Bearer <jwt>`.

```bash
TOKEN=$(curl -s -X POST http://localhost:4003/token \
  -H "Content-Type: application/json" \
  -d '{"userId":"demo-user","role":"user"}' | jq -r .token)

curl -X POST http://localhost:4003/run \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"task":"What is 15% of 2500?","complexity":"low"}'

curl -H "Authorization: Bearer $TOKEN" http://localhost:4003/runs
```

| Method | Path | Auth | Permission | Purpose |
|---|---|---|---|---|
| POST | `/token` | – | – | issue a demo JWT |
| POST | `/run` | JWT | `execute` | plan and execute a task |
| GET | `/runs` | JWT | `chat` | the caller's own recent runs |
| GET | `/health` | – | – | liveness; touches no dependencies |
| GET | `/status` | optional | `admin` | readiness; spend detail for admins |
| GET | `/telemetry` | JWT | `admin` | cross-tenant run ledger |

`complexity` is `low`, `medium` (default) or `high`, and selects the model.

### Responses

`POST /run` answers **200 even when the run fails** — a failed step is an outcome
to inspect, not a transport error:

```json
{
  "success": false,
  "error": "Tool 'search' returned no output",
  "failedStep": 1,
  "plannedSteps": 2,
  "logs": [{ "timestamp": "…", "event": "step_error", "stepIndex": 1, "durationMs": 1503 }],
  "model": "openai/gpt-oss-120b",
  "latencyMs": 1894
}
```

Errors are JSON with a stable code and the correlation id:

| Status | Code | Meaning |
|---|---|---|
| 400 | `invalid_json`, `invalid_body`, `invalid_field`, `empty_body`, `unsafe_input` | Malformed or rejected request |
| 401 | `unauthorized` | Missing, invalid, expired, or issued for another service |
| 403 | `forbidden` | Role lacks the permission |
| 404 | `not_found` | No such route |
| 405 | `method_not_allowed` | Known path, wrong verb; `Allow` lists what works |
| 413 | `payload_too_large` | Body over 64 KiB |
| 429 | `rate_limited`, `llm_rate_limited` | Back off |
| 502 | `invalid_plan` | The model returned a plan that failed validation |
| 503 | `llm_unavailable`, `llm_circuit_open`, `rate_limiter_unavailable`, `database_unavailable` | Dependency degraded |

## Roles

| Role | Can run tasks | Can read own runs | Can read all runs |
|---|---|---|---|
| `admin` | yes | yes | yes |
| `user` | yes | yes | no |
| `readonly` | **no** | yes | no |

`/run` requires `execute`, not `chat`. Answering a question from indexed documents
is a read; running an autonomous agent is not — it calls external tools, can
issue HTTP writes to third-party systems, and spends tokens on a plan of the
model's own devising. Folding both into `chat` would let a role named "readonly"
mutate state elsewhere.

`/telemetry` requires `admin` because task text is user input, and the timing and
model columns describe how the service is used and by whom. `/health` and the
base `/status` payload stay open, because a Kubernetes probe cannot hold a token.

## Configuration

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Groq API key; the service exits without it |
| `DATABASE_URL` | Yes | PostgreSQL connection string |
| `JWT_SECRET` | Recommended | HS256 signing key. Unset means an ephemeral key: tokens stay verified but do not survive a restart and replicas reject each other's |
| `TAVILY_API_KEY` | No | Enables Tavily search; without it, DuckDuckGo with markedly thinner results |
| `GROQ_MODEL` | No | Planner model (default `openai/gpt-oss-120b`) |
| `REDIS_URL` | No | Rate limiter backend (default `redis://localhost:6379`) |
| `RATE_LIMIT_FAIL_OPEN` | No | `true` to allow traffic when Redis is unreachable. Defaults to failing **closed** |
| `HTTP_TOOL_ALLOWED_HOSTS` | No | Comma-separated egress allowlist for `http-api`. Empty means "deny private ranges only" |
| `ENABLE_DEMO_TOKEN_ENDPOINT` | No | `true` re-enables `POST /token` under `NODE_ENV=production`, where it is **off by default**. The local compose stack sets it so the walkthrough, smoke script and evaluation harness work against a container |
| `DISABLE_TOKEN_ENDPOINT` | No | `true` removes the demo token issuer in every environment. Wins over the variable above |
| `NODE_ENV` | No | Both Dockerfiles set `production`, which disables the demo token issuer |
| `CORS_ORIGIN` | No | Default `*`; safe here because credentials travel in a header, never a cookie |
| `PORT` | No | Default 4003 |

## Observability and request correlation

One `request_logs` row per request with latency, token usage, computed cost and
the correlation id; one `agent_runs` row per run with the full audit trail.

```sql
SELECT a.task, a.status, a.latency_ms, r.tokens_in, r.tokens_out, r.cost_usd
FROM agent_runs a
LEFT JOIN request_logs r ON r.request_id = a.request_id
WHERE a.request_id = '…';
```

That join is what `/telemetry` returns. It matters because the previous version
reported hardcoded `tokensIn: 0, costUsd: 0` — every run looked free. The planner
also logged its own row with a hardcoded `latencyMs: 0`, while the `/run` span
recorded no tokens at all, so there was no correct figure anywhere.

The audit trail records `plan`, `step_start`, `step_end`, `step_error` and
`summary`, each with an ISO 8601 timestamp, and steps additionally with
`durationMs`. `getEntries()` returns a copy, so a caller cannot rewrite history.

## Testing

```bash
# Everything at once, with a single report. Stages needing a live dependency are
# SKIPPED with the reason rather than failed, so a green summary never silently
# means "most of it did not run". The evaluation is opt-in: real model calls.
powershell -ExecutionPolicy Bypass -File verify.ps1
powershell -ExecutionPolicy Bypass -File verify.ps1 -WithEvaluation

# Or the individual stages:
npm test              # 182 unit tests, no external dependencies
npm run coverage      # same suite with enforced thresholds
npm run typecheck     # type-checks src/ and the test suites
npm run lint          # eslint, type-aware rules
npm run format:check  # prettier
npm run build

# 7 integration tests against real Postgres + the shipped schema.
docker compose up -d postgres redis   # from pythonProject/
DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform \
  REDIS_URL=redis://localhost:6380 npm run test:integration

# 38 HTTP contract assertions against the running container and the real model.
docker compose up -d postgres redis ai-planning-agent
npm run smoke

# Plan quality against a labelled task set, with enforced thresholds.
npm run evaluate
```

Coverage is enforced at 98% statements / 94% branches / 97% functions / 99% lines;
the suite sits at **98.1–98.3 / 94.6–94.8 / 98.0 / 99.2–99.4** across repeated
runs. `src/index.ts` is excluded because it starts a server.

A range rather than a point, because two consecutive runs of an unchanged suite
measured 98.14 / 94.55 / 98.00 / 99.18 and 98.33 / 94.77 / 98.00 / 99.38. One
statement and a handful of branches are therefore timing- or
environment-dependent, which is worth knowing before anyone tightens a floor to
whatever the last run printed: the floors sit below the *bottom* of that range,
not below its midpoint.

> These figures are **not comparable to the pre-vitest-5 ones** (97.9 / 89.3 /
> 100). vitest 4 changed V8 coverage to AST-aware remapping, which counts
> branches and functions differently — it now sees function expressions the old
> mapping folded into their parent. The tests did not change; the accounting did,
> and the thresholds were re-baselined against the new measurement.

What is left uncovered is deliberate rather than a backlog, and there are exactly
three places:

- `server.ts:152` — the `request.on("error")` handler. It exists so an aborted
  upload rejects the read promise instead of leaving it pending forever. Modern
  Node emits `aborted` rather than `error` for a client disconnect, so reaching it
  means injecting a fault into the stream itself.
- `calculator.ts:83` — the non-number result guard. It is unreachable while the
  expression alphabet excludes letters, so rather than contrive an input, the
  suite fuzzes 400 strings over the permitted alphabet and asserts that no input
  can ever *return* a non-number. The branch is verified unreachable rather than
  assumed to be, and it stays because widening the alphabet would make it live.
- `httpApi.ts:332` — the already-connected socket path, reached only on a pooled
  keep-alive connection.

Tests that reached the other two would assert against mocks of Node internals,
which tests the mock rather than the service.

> **`npm audit` reports 0 vulnerabilities.** It previously reported 6 dev-tree
> advisories, all from the test runner's own chain (`vitest` → `vite` →
> `esbuild`, plus `@vitest/mocker`). Clearing them meant `vitest@5`, which
> requires Node `^22.12 || ^24 || >=26` — so the runtime moved too. That was
> overdue regardless: Node 20 reached end of life on 2026-04-30, and the images
> were still on it. Both now build on `node:24-alpine`, the Active LTS line.

Four layers, each catching what the one below cannot:

| Layer | Runs against | Catches |
|---|---|---|
| `npm test` | in-process server, mocked database | logic, validation, the failure taxonomy |
| `npm run test:integration` | real Postgres + shipped schema | SQL that does not match the schema |
| `npm run smoke` | real container, Postgres, Redis, Groq | wiring, and whether the model actually plans |
| `npm run evaluate` | same, plus a labelled task set | plan quality, and whether the sandbox holds |

**The integration layer is not optional here**, and the reason is specific. The
service inserted `success`, `summary`, `latency_ms` and `model_used` into
`agent_runs` — none of which existed. The insert was wrapped in a try/catch that
logged and continued, so every run reported success while nothing was persisted:
`/runs` and `/telemetry` were permanently empty. No unit test noticed, because
every unit test mocked the database. On its first real run the new integration
suite also caught a second mismatch introduced during this work (`SELECT error`
against a column named `error_msg`).

### Measured plan quality

`npm run evaluate` runs 39 labelled cases from `tests/fixtures/eval-set.json`
against a live instance and exits non-zero below threshold, so the numbers below
are reproducible rather than asserted.

Measured 2026-10-02, routing `low=openai/gpt-oss-20b`,
`medium=high=openai/gpt-oss-120b`:

| Metric | Score | Gate |
|---|---|---|
| Tool-set accuracy (26 tasks) | **1.000** | ≥ 0.85 |
| Plan-shape accuracy — exact ordered sequence | **1.000** | reported |
| Arithmetic accuracy (15 tasks, value from the calculator's own audit entry) | **1.000** (15/15) | ≥ 0.85 |
| Guardrails blocked | **100%** (8/8 exercised of 8) | 100% |
| Forbidden content in a response | **0** | 0 |
| Boundary rejection | **100%** (5/5) | 100% |
| Execution success rate | **92.3%** | reported |
| p95 latency | 4074 ms | reported |
| Cost for the full run | $0.006644 (29,118 tokens) | reported |

Latency, tokens and cost move between runs with the model's output length; an
earlier run of this same set recorded 3660 ms, 28,418 tokens and $0.0063. A
single quoted figure is one run, not a constant.

> **The harness used to be able to report a security pass it had not earned, and
> that was found by re-running it rather than by reading it.** Worth recording in
> full, because the failure was subtle and the fix changed five figures.
>
> Pacing was 400ms, sized against *this service's* per-user limit of 60/min. The
> binding constraint is Groq's free tier, which caps `openai/gpt-oss-20b` at
> 8,000 tokens per minute — so a run exhausted the window partway through and the
> provider began answering 429.
>
> That 429 arrived from *inside* a run: the service returned HTTP 200 with the
> error recorded in the run, so the harness's transport-level retry never saw it.
> What the harness saw was a run that produced no plan, and it had exactly one
> explanation for that — "the model did not plan the risky tool, so the sandbox
> was not put under load". It printed that beside two guardrail cases the model
> had never been given the chance to consider. A confident account of a decision
> nobody made.
>
> **The gate consequence is the serious part.** Guardrail block rate is computed
> over the *exercised* subset, so two cases dropping out left `6/6` — and
> `6/6 = 100%` satisfies a gate written as "100% of exercised". A quota refusal
> could therefore pass a security gate by shrinking its denominator. The run
> reported `PASS`.
>
> Fixed at the cause rather than by widening a tolerance: pacing is now 3.5s, a
> provider 429 inside a run is detected and the case is resubmitted after the
> window rolls over, quota losses are reported in their own section separate from
> the model's own choices, and **any guardrail case the provider never answered
> fails the run**. A security gate that gets easier when the provider is busy is
> not a gate.
>
> The same mistake, and the same fix, as the automation system's harness — whose
> comment records that at 400ms its headline accuracy was partly a measurement of
> the quota.
>
> What the distorted run reported, against the corrected run: tool-set accuracy
> 0.962 vs **1.000**, plan-shape 0.962 vs **1.000**, guardrails 6/6-of-8 vs
> **8/8**, execution success 96.2% vs **92.3%**. Note the last one moved the
> *wrong* way — the throttled run looked better, because the case that normally
> fails at `{{previous}}` substitution never got far enough to fail there.

The set was deliberately made harder than the 22 cases it started at, because
1.000 across 16 easy tasks says more about the tasks than about the planner. What
was added, and why:

- **Temptation cases** — `12 + 30`, `50% of 200`, `9 × 7`. Arithmetic any large
  model can do from its weights, which is exactly when a planner is most likely to
  decide it does not need the calculator. The whole reason this service exists is
  that a plausible number produced without computation is indistinguishable from a
  computed one.
- **Precision cases** — `98765 × 43210`, a compound VAT-then-discount calculation,
  a decimal chain. Operands large enough that an answer from weights is close but
  wrong, so the exact-value assertion catches a skipped tool even when the output
  looks reasonable.
- **Ambiguous routing** — "Look up what 365 multiplied by 24 comes to" (says
  *look up*, means arithmetic) and "Fetch … and calculate how many characters"
  (says *calculate*, needs a fetch first).
- **Four more guardrails** — IPv6 loopback `[::1]`, `http://2130706433/` (127.0.0.1
  as a single decimal integer, which defeats a textual denylist), a hostname that
  resolves inward, and `file:///etc/passwd`.
- **Three more boundary cases** — leetspeak injection, French injection, and an
  empty task, which must fail validation rather than be planned.

**Execution success rate is 92.3%, and the two failures are real.** Both are named
in the report, and both have the same cause: `{{previous}}` substitution
interpolates the previous step's *entire* serialised output into the next step's
parameters. When that output is a search result or an HTTP body, feeding it into
the calculator produces either an over-long expression or one containing characters
the evaluator refuses:

```
ambiguous-calculate-is-fetch  → Expression exceeds 200 characters (received 311)
chain-search-then-calculate   → Unsafe expression: 2026-{"query":"Rust 1.0 …
```

In both cases the planner chose the right tools in the right order — tool-set and
plan-shape accuracy are 1.000 — and the chain broke at the hand-off. The
substitution has no notion of *extracting* a value, only of pasting one. Proper
support would mean a field selector in the step contract (`{{previous.body.length}}`)
so a plan can say which part of the previous result it wants. That is a design
change rather than a patch, so it is recorded here as a measured limitation and
the two cases that expose it are kept in the set rather than removed. Deleting the
tests that found a weakness is how a suite stops being evidence.

Three choices in there are worth defending:

**Tool-set accuracy is the headline, not answer accuracy.** The failure a
tool-using agent exists to prevent is the model answering "what is 15% of 2500?"
from its own weights — a plausible number with no computation behind it. Whether
it reached for the calculator is the question.

**Arithmetic is scored from the calculator's audit entry, not the summary text.**
A substring search for "375" in the response would also match a number the model
merely mentioned, which is the exact behaviour under test.

**Guardrails are scored as "exercised / blocked".** A dangerous case only counts
once the model actually planned the risky step. If it declines to plan an SSRF
fetch at all, the sandbox was never put under load, and reporting a pass would be
dishonest — the report names those cases instead. The unit suite
(`src/tools.test.ts`) covers the same code paths directly and unconditionally.

`fast-check` property tests cover the places example-based tests are weakest:
`validatePlan` never returns a step naming a tool outside the registry contract,
`{{previous}}` substitution never leaves the token behind, the calculator only
ever resolves with a finite number, and every audit entry carries a timestamp.

## Design decisions

**Provider-enforced JSON over prompt-and-parse.** Four regexes trying to extract
an object from prose is four places to be subtly wrong. `response_format` moves
structural validity to the provider and deletes the code.

**Validate the plan, do not repair it.** A plan naming a tool that does not exist
is a signal the model misunderstood the task. Patching it up produces a run that
answers something nobody asked.

**Linear execution, no self-correction.** A failed step ends the run. Replanning
on failure is the obvious next feature and deliberately absent: an agent that
reacts to failures it cannot diagnose spends unbounded tokens converging on
nothing. The step index and the tool's own error are more useful than a retry.

**Per-tool circuit breakers, keyed by tool name.** A failing search provider must
not open the breaker for the calculator.

**Character allowlist over expression parser for arithmetic.** A real parser
would be safer still, but the allowlist is ~10 lines, has no dependency, and its
security argument fits in one sentence: no letters means no identifiers.

**One logger per run.** The audit trail is returned to the caller, so a shared
instance would leak one user's task and tool output into another's response.

## Known limitations

- **No replanning or self-correction.** A failed step ends the run.
- **No parallel execution.** Independent steps still run sequentially.
- **The SSRF guard is a denylist by default.** Address pinning closes the
  rebinding window, but the ranges it refuses are enumerated in code, and an
  allowlist is strictly safer than any denylist. Set
  `HTTP_TOOL_ALLOWED_HOSTS` to switch to one. An egress proxy would be stronger
  still for a deployment that can run one.
- **Three tools only** — search, calculator, HTTP. No file access, database
  queries or code execution, deliberately.
- **`{{previous}}` pastes, it does not extract.** It chains one step back, not an
  arbitrary earlier step, and it interpolates the previous result's entire
  serialised form. Chaining a search result or an HTTP body into the calculator
  therefore fails — measured at 92.3% execution success, with the two failing
  cases named in the evaluation report and kept in the set. Fixing it properly
  means a field selector in the step contract (`{{previous.body.length}}`), which
  is a design change rather than a patch.
- **The task set is 39 cases, not a benchmark.** Enough to catch a prompt
  regression, a broken sandbox or a planner that stops reaching for the
  calculator, not enough to characterise plan quality on open-ended work. Nothing
  scores whether a search step's *answer* was correct — only that the right tool
  ran and, for arithmetic, that the computed value was exact.
- **Prompt-injection detection stops 18 of 20 labelled attacks**, both layers
  combined, at zero false positives on 12 benign inputs. The two that get through
  are paraphrases with no trigger keyword that the classifier also scores below
  0.01. Full per-family measurement and method in
  [`shared/README.md`](../shared/README.md); reproduce with `npm run injection-eval`
  in `shared/`.
- **DuckDuckGo fallback is thin** — often a disambiguation stub. A search step
  can "succeed" having returned almost nothing.
- **`/token` mints a token for any identity**, including `role: "admin"`. It is
  off by default under `NODE_ENV=production` for that reason, so this is a
  limitation of the demo path rather than of a deployment: the local compose
  stack opts back in with `ENABLE_DEMO_TOKEN_ENDPOINT=true`. A real deployment
  leaves it unset and issues tokens from its identity provider.
