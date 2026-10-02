# Platform directory

This directory is the npm workspace root and the Docker Compose root for all five
services. The canonical overview of the platform — architecture, design
decisions, every measured figure and the reasoning behind each — is the
repository's top-level [`../README.md`](../README.md).

**This file deliberately contains no metrics.** It used to be an 854-line
near-duplicate of that document, and keeping two copies of the same numbers is
not a tidiness problem, it is a correctness one. Every factual error found during
the recent per-service review had the same shape — a figure corrected in one copy
and left stale in the other:

| Figure | One copy said | The other said | Actually |
|---|---|---|---|
| Copilot evaluation corpus | 6 documents / 30 queries | 10 / 50 | 10 documents, 50 queries, 16 unanswerable |
| Copilot embedder | semantic provider configured | local lexical | local lexical |
| Multimodal smoke run | 64 assertions, $0.000666 | — | 65 assertions, $0.000938 |
| Churn model | 94.2% accuracy, 0.96 AUC | ~80% | AUC 0.8493, measured |

Each of those took two edits to fix and was wrong in at least one place for
months. So the rule now is: **a number lives in exactly one file — the one whose
harness produces it.** This page only points at them.

## Why the directory is called `pythonProject`

An accident of the editor that created it, kept rather than renamed. The platform
is mostly TypeScript; the name reflects nothing about the contents. It is left
alone because renaming it rewrites every Dockerfile path, the CI
`working-directory`, the Compose project name — which in turn renames every image
and network — and 79 references across 35 files, for no functional gain. Worth
knowing so it reads as a decision rather than an oversight.

## The five services

Each is independently deployable, has its own README with its own measured
figures, and answers "is it green?" in one command.

| # | Service | Port | What it does |
|---|---|---|---|
| 1 | [`enterprise-ai-copilot`](enterprise-ai-copilot/README.md) | 4002 | Hybrid-retrieval RAG over documents, with citations, memory and action tools |
| 2 | [`ai-planning-agent`](ai-planning-agent/README.md) | 4003 | Decomposes a task into tool-using steps and executes them in a sandbox |
| 3 | [`ai-automation-system`](ai-automation-system/README.md) | 4001 | Asynchronous document extraction with output verification and a durable queue |
| 4 | [`multimodal-intelligence-app`](multimodal-intelligence-app/README.md) | 8000 | Video → audio → Whisper → summary → grounded Q&A. The only multimodal service |
| 5 | [`ai-decision-system`](ai-decision-system/README.md) | 4000 | Churn prediction with exact per-feature attribution, served as a dot product |

## Supporting directories

| Directory | Purpose |
|---|---|
| [`shared/`](shared/README.md) | Auth, security, observability, LLM ops and evaluation, used by all four Node services |
| [`tests/`](tests/README.md) | Cross-service contract suite — the only tests that assert the five agree with *each other* |
| `infra/postgres/` | `init.sql`, the single schema definition. CI applies it twice to prove idempotency |
| `demo-frontend/` | Static page exercising every endpoint |

## Running it

```bash
# Everything. Needs GROQ_API_KEY in .env (copy .env.example).
docker compose up -d

# One service and its dependencies.
docker compose up -d postgres redis enterprise-ai-copilot
```

Dependencies come from this directory: it is an npm workspace, so a single
`npm ci` here installs every service, the shared library and the contract-test
package from one lockfile. There is no per-service install step.

## Verifying it

Each Node service has a `verify.ps1` that runs lint, format, type check, build,
coverage, integration and smoke in one pass and writes a single report. Stages
needing a live dependency are skipped *with the reason*, so a green summary never
quietly means "most of it did not run".

```bash
powershell -ExecutionPolicy Bypass -File ai-decision-system/verify.ps1
powershell -ExecutionPolicy Bypass -File ai-automation-system/verify.ps1 -WithEvaluation
```

The Python service's equivalent is containerised, so it needs no local toolchain:

```bash
cd multimodal-intelligence-app
docker run --rm -v "$PWD:/src" -w /src python:3.11-slim sh gate.sh
```

Evaluation harnesses are opt-in because they make real model calls and cost real
money. Every one of them exits non-zero below its gates, so they are checks
rather than reports that can drift — with one deliberate exception: the decision
system's harness needs no key and no network, so it runs on **every push** rather
than on demand.

## Where the numbers are

| Looking for | Read |
|---|---|
| Architecture, design decisions, cross-service reasoning | [`../README.md`](../README.md) |
| A service's own metrics, gates and limitations | that service's README |
| Prompt-injection detection measurements | [`shared/README.md`](shared/README.md) |
| What the contract suite asserts and why | [`tests/README.md`](tests/README.md) |
