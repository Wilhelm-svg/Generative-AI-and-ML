# Cross-service contract tests

Asserts that the **Enterprise AI Copilot** (project 1), the **AI Planning Agent**
(project 2) and the **AI Automation System** (project 3) agree with each other.

Each service already has a unit suite, an integration suite against the shipped
schema, a smoke script against its own container, and an evaluation harness. This
directory exists for the one class of defect none of those can catch: the three
services share `shared/auth.ts`, `shared/security.ts`, one error envelope and one
correlation-id convention, and a divergence in any of them is invisible to a test
that only ever looks at one service.

The third service is the argument for the directory existing. Its `/status`
reported a hardcoded model id and `queue: "Redis"` whichever queue was in use, its
`/telemetry` reported every cost as zero, and `GET /jobs` handed every tenant's
invoices and email bodies to any authenticated caller. All three passed that
service's own suite.

So the assertions here are deliberately the ones that span all three:

| Invariant | Why it belongs here |
|---|---|
| One token envelope | All three mint tokens; a field rename in one is a client break |
| One error envelope `{error, code, requestId}` | A client that handles one service's errors must handle the others' |
| One 404 / 405 convention | A known path with the wrong verb is a different mistake from an unknown path, and all three are expected to say so the same way |
| `X-Request-Id` emitted, and an inbound one adopted | This is what makes a trace span services at all |
| Tokens are issuer-bound | All three sign with the same `JWT_SECRET`, so only the `iss` claim stops cross-service replay. Asserted in every direction, not assumed |
| The shared RBAC table is applied consistently | `/telemetry` is admin-only on all three; `readonly` can neither ingest, nor run a task, nor submit a job |
| `/status` hides spend from anonymous callers | The `observability` block is absent without an admin token on all three |
| Prompt injection is refused identically | Same shared detector, same `unsafe_input` code, same 400 |
| `/chat` never returns `contexts` | Retrieved source text is internal to the evaluation pass. The schema is closed (`additionalProperties: false`) so a leak fails the build |
| A job envelope never returns `user_id` or the submitted document | Same closed-schema reasoning, applied to project 3's `POST /jobs` and `GET /jobs/{id}` |
| A job belonging to another tenant reads as 404, not 403 | Otherwise the endpoint enumerates which job ids exist |

## Running

These run against live services and **fail loudly if they are not up** rather
than skipping. A suite that skips silently reports green and proves nothing.

```bash
# From pythonProject/
docker compose up -d postgres redis enterprise-ai-copilot ai-planning-agent \
  ai-automation-system

# pythonProject/ is an npm workspace root, so one install covers everything.
npm ci
npm test --workspace=tests
```

Override the targets with `COPILOT_URL`, `AGENT_URL` and `AUTOMATION_URL` if you
are not on the compose defaults (`:4002`, `:4003` and `:4001`).

A few of the tests make real model calls — including one that submits an invoice
and waits for project 3's worker to finish it — so a run costs a fraction of a cent
and takes a little under a minute.

## Scope

**Projects 4 and 5 are deliberately not covered.** They have not been brought to
this standard, and asserting things nobody has verified is precisely what produced
the files this directory replaced. Adding a service is a row in the `SERVICES`
tuple at the top of `contracts.test.ts` plus whatever that turns red — which is the
point of holding them to one table rather than three copies of similar assertions.

## What was here before

This directory previously held `comprehensive-requirements-test.spec.ts`,
`contract-validation.test.ts` and `test_comprehensive_requirements.py`. Between
them they contained **62 assertions that could not fail**:

- 47 were literally `expect(true).toBe(true)`, under test names like
  `'RRF reranking'` and `'Circuit breaker: configurable threshold'`, with a
  comment explaining the behaviour had been "verified in code review";
- 14 constructed a JSON Schema, constructed a hand-written object that satisfied
  it, and asserted that the object validated — never contacting a service;
- one asserted the `.length` of an array literal declared two lines above it.

Both "comprehensive" suites ended with a passing test named
`'100% of Updated_Project_Requirements.txt is implemented'` whose body was
`expect(true).toBe(true)`.

The assertions that *did* reach the network had drifted into asserting the
opposite of the shipped behaviour. They required `/eval`, `/telemetry`, `/runs`
and `/run` to answer unauthenticated — all four are authenticated now, three of
them admin-only — and expected `/telemetry` to return a JSON array when it has
always returned an object.

The schema file documented an API that does not exist: `POST /plan` (the route is
`/run`), an error envelope of `{error, message}` (the real one is
`{error, code, requestId}`), a `/chat` response carrying a `sources` array that
the service deliberately withholds, and a service map with the planning and
automation ports transposed.

And the TypeScript "comprehensive" suite could not execute at all — it imported
`node-fetch`, which was never one of its dependencies.

None of it was wired into CI, so none of it was ever run. It is recorded here
because deleting tests needs a better reason than "they were failing", and
because a green suite that asserts tautologies is more dangerous than no suite:
it is the thing you point at when asked whether the system works.
