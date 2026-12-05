# Generative AI Platform: Production-Grade Microservices Architecture

[![CI](https://github.com/Wilhelm-svg/Generative-AI-and-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/Wilhelm-svg/Generative-AI-and-ML/actions/workflows/ci.yml)
[![Publish images](https://github.com/Wilhelm-svg/Generative-AI-and-ML/actions/workflows/cd.yml/badge.svg)](https://github.com/Wilhelm-svg/Generative-AI-and-ML/actions/workflows/cd.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

The CI badge covers the gate that runs on every push: lint, format, type check of
source *and* tests, build, enforced coverage floors and a dependency audit for
each of the four Node services; the same shape of gate for the Python service;
integration tests against real PostgreSQL with pgvector; the schema applied twice
to prove idempotency; an image build and a Trivy scan per service; and the churn
model's evaluation, which is the one harness that needs no API key and so can be
a gate rather than a button.

A modular, enterprise-ready Generative AI platform demonstrating advanced AI engineering patterns across five independent microservices. Built to showcase deep understanding of RAG systems, autonomous agents, async processing, multimodal AI, and ML explainability—not just feature implementation, but production-grade system design.

## 1. Project Overview

### The Problem
Modern enterprises face a critical gap between AI proof-of-concepts and production systems. Isolated chatbots lack document context, manual invoice processing creates bottlenecks, autonomous agents fail silently without observability, and ML predictions remain black boxes that users don't trust. Each system requires separate infrastructure, lacks proper error handling, and fails to leverage shared learnings across use cases.

### The Solution
This platform provides a unified, production-grade architecture where five specialized AI services share common infrastructure (PostgreSQL with pgvector, Redis, observability, security, evaluation) while remaining independently deployable. Each service solves a distinct real-world problem using appropriate AI techniques—RAG for document search, agents for task decomposition, async queues for batch processing, multimodal pipelines for video understanding, and a deliberately simple linear model for predictions.

> That last one said "ensemble ML for predictions" until this pass, and it was
> wrong in the way that matters. `train_model.py` *does* train a stacked ensemble
> — XGBoost, LightGBM and a random forest under a logistic-regression
> meta-learner — but it is a **benchmark, not the thing that ships**. It exists to
> answer whether the extra complexity earns its place, and the measurement says
> it does not (2026-12-05, paired bootstrap on the same 2,113 test rows): ROC AUC
> 0.8465 against the logistic regression's 0.8497, Δ −0.0031 (95% CI −0.0078 to
> +0.0012), which is indistinguishable, while Brier is 0.1475 against 0.1335,
> Δ +0.0140 (95% CI +0.0104 to +0.0178), which is not. So a
> 55-weight dot product serves every request, gives exact per-feature
> attribution, and costs 2.3 µs. Describing the platform by the model it rejected
> is the same category of error as quoting a number nobody measured.

### Why Generative AI Over Traditional Methods?

**Semantic Search vs Keyword Matching**
- Traditional: SQL `LIKE '%expense%'` misses "reimbursement", "cost report"
- GenAI: Vector embeddings capture semantic similarity (cosine distance < 0.3)
- Result: recall 1.000 and precision 1.000 on the copilot's reproducible
  evaluation fixture, with 100% correct refusal on unanswerable queries — run
  `npm run evaluate` to reproduce (see section 4)

**Dynamic Planning vs Hardcoded Workflows** (see `ai-planning-agent/README.md`)
- Traditional: `if task.contains("calculate") then run_calculator()` breaks on "What's 456 times 789?"
- GenAI: LLM decomposes task → selects tool → validates output
- Result: tool-set accuracy **1.000** over 26 labelled tasks and arithmetic
  accuracy **1.000 (15/15)** — taken from the calculator's own audit entry rather
  than the prose answer, so a model that states the right number without
  computing it still fails. Every exercised sandbox guardrail held (8/8) and no
  forbidden content was returned. Run `npm run evaluate` in `ai-planning-agent/`
  to reproduce; this line previously said "8/8 across 16 labelled tasks", which
  was the set's earlier size

**Structured Extraction vs Regex** (see `ai-automation-system/README.md`)
- Traditional: `/\$(\d+\.\d{2})/` fails on "$1,299.99", "99.99 USD", "ninety-nine dollars"
- GenAI: Few-shot prompting generalizes across formats, and a local verifier
  checks the extracted total against the source document
- Result: invoice-total accuracy **100% (14/14)** with a **0%** digit-truncation
  rate, and the verification verdict correct on **16/16** documents of a
  deliberately adversarial set. Run `npm run evaluate` in `ai-automation-system/`
  to reproduce (see section 4)

**Grounded Video Q&A vs Answering From Model Knowledge**
- Traditional: human transcription is slow and expensive at scale
- GenAI: Whisper + LLM summarisation runs unattended — but the interesting part is
  the refusal. Asked something the video never covers, a model will answer from its
  training data, and that answer looks exactly like a correct one
- Result: the service is instructed to return `NOT_FOUND` and reports
  `found: false`. Correct refusal rate **100%** over deliberately *topically
  adjacent* unanswerable questions — the hard version, since refusing an
  off-topic question is easy — over **12** of them, within a 36-question graded
  set. Run `python -u scripts/evaluate.py` in `multimodal-intelligence-app/` to
  reproduce. Read the caveat in section 4: the set was hardened from 21 graded
  questions to 36 and still returns 100% across the board, which means it is
  better evidence than it was and still not a discriminating set
- Also measured: **injection resilience 100%**, after the harness caught it at
  66.7% and the prompt framing was rebuilt. A transcript is third-party text
  that reaches a model, and this is the number that says whether treating it as
  data actually works
- Still unmeasured: transcription accuracy itself. Evaluating it needs a
  third-party video that stays available and sounds the same, so the harness
  covers the summarisation and Q&A stages only and says so. The end-to-end audio
  path is covered instead by `scripts/smoke.py` against a real clip, which also
  scores the transcript against a committed reference: **65 assertions, 0
  failures, WER 0.1316** over 38 reference words, measured 2026-10-02

**Explainable Predictions vs Black-Box ML** — *measured*
- Traditional: XGBoost outputs `churn_probability: 0.87` with no context
- Here: a logistic regression, so each feature's contribution is exactly
  wᵢ·(xᵢ−μᵢ)/σᵢ — an exact attribution rather than an approximation of one, and
  the top three drive a specific recommendation
- Measured on a committed 2,113-row holdout on 2026-12-05: **ROC AUC 0.8497
  (95% CI 0.8316–0.8667), PR-AUC 0.6696, Brier 0.1335, expected calibration
  error 0.0162, recall 73.3% at threshold 0.3350**. Run `npm run evaluate` in
  `ai-decision-system/` to reproduce
- The pipeline also trains a stacked ensemble (XGBoost + LightGBM + RF, 110
  Optuna trials) purely as a **benchmark**, to test whether the complexity earns
  its place. It does not. With both models unweighted and both thresholds
  chosen out of fold, a paired bootstrap on the same test rows gives AUC 0.8465
  against 0.8497, Δ −0.0031 (95% CI −0.0078 to +0.0012), indistinguishable, and
  Brier 0.1475 against 0.1335, Δ +0.0140 (95% CI +0.0104 to +0.0178), a real
  gap in the logistic regression's favour. Serving the simple model is
  therefore a measured decision, not a compromise
- Also measured, and the most useful finding: the aggregate recall of 73.3%
  hides the fact that **no two-year-contract customer in the holdout is flagged
  at all**, despite the model ranking that segment at AUC 0.7198. One global
  threshold against a 2.4%-base-rate segment discards usable signal, which makes
  this a month-to-month churn detector in practice. Reported rather than
  silently fixed, because the remedy is a product decision

> **On the numbers above.** Every figure in this document is the output of an
> evaluation harness in this repository that exits non-zero if it regresses. All
> five services now have one:
>
> | Service | Harness | Needs a key | Runs |
> |---|---|---|---|
> | Enterprise AI Copilot | `npm run evaluate` | yes | on demand |
> | AI Planning Agent | `npm run evaluate` | yes | on demand |
> | AI Automation System | `npm run evaluate` | yes | on demand |
> | Multimodal Intelligence App | `python -u scripts/evaluate.py` | yes | on demand |
> | AI Decision System | `npm run evaluate` | no | **every push** | 
>
> The last row is the odd one, and the difference is instructive. The other four
> harnesses call a hosted model: they cost money per run and their scores move
> between runs, so they sit behind `workflow_dispatch`. The decision system
> scores a logistic regression against a holdout set committed to the
> repository — no key, no network, deterministic — so there is no reason for it
> to be a button rather than a gate.
>
> It is also the harness that justified the whole exercise. On its first run it
> found that a trained feature, `log_monthly`, was present in the exported
> weight vector and never computed by the serving code, so it had been
> contributing a constant −0.32 to every churn probability the service had ever
> returned instead of varying with the input. The build passed, the unit suite
> passed, and every response looked plausible. Only a measurement against labels
> could have found it.
>
> It has since found three more: the served model's probabilities were
> systematically inflated by `class_weight="balanced"` (expected calibration
> error 0.1506, now 0.0162 as of 2026-12-05); the shipped decision threshold had been tuned on a
> *different* model's validation probabilities; and one global threshold leaves
> entire low-base-rate segments with zero churn predictions despite the model
> ranking them usefully. Each is written up in that service's README with the
> measurement that established it.
>
> Earlier revisions of this file quoted "100% accuracy on invoice amounts",
> "250x cost reduction" and "3x higher user trust in predictions (internal
> survey)". No such measurement or survey existed. They have been removed rather
> than restated, because one fabricated number costs the reader their trust in
> the measured ones sitting beside it.
>
> Earlier revisions of this file quoted "100% accuracy on invoice amounts",
> "250x cost reduction" and "3x higher user trust in predictions (internal
> survey)". No such measurement or survey existed. They have been removed rather
> than restated, because one fabricated number costs the reader their trust in
> the measured ones sitting beside it.

### Target Users
- **Enterprise AI engineers** evaluating production patterns (RAG, agents, async pipelines, observability)
- **Technical recruiters** assessing deep AI systems knowledge beyond tutorials
- **Engineering managers** seeking reference architectures for AI platform teams

---

## 2. System Architecture

### High-Level Design

```
┌─────────────────────────────────────────────────────────────────┐
│                     Client Applications                          │
│              (Web UI, Mobile, Internal Services)                 │
└────────────┬────────────┬────────────┬────────────┬─────────────┘
             │            │            │            │
    ┌────────▼───┐  ┌────▼────┐  ┌───▼─────┐  ┌──▼──────┐  ┌────▼────┐
    │ Enterprise │  │   AI    │  │   AI    │  │Multimodal│  │   AI    │
    │ AI Copilot │  │Planning │  │Automation│  │  Intel  │  │Decision │
    │  (4002)    │  │ Agent   │  │ System  │  │  (8000) │  │ System  │
    │            │  │ (4003)  │  │ (4001)  │  │         │  │ (4000)  │
    └─────┬──────┘  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘
          │              │            │            │            │
          └──────────────┴────────────┴────────────┴────────────┘
                                     │
                    ┌────────────────┴────────────────┐
                    │                                 │
            ┌───────▼────────┐              ┌────────▼────────┐
            │   PostgreSQL   │              │     Redis       │
            │  (with pgvector)│              │  (Queue/Cache)  │
            └────────────────┘              └─────────────────┘
```

### Data Flow Example: RAG Query with Hybrid Retrieval

1. **Client** → POST /chat with JWT token
2. **Auth Middleware** → Validates JWT signature, extracts userId + role from payload
3. **Rate Limiter** → Checks Redis sliding window (60 req/min per user, fail-closed on Redis failure)
4. **Security Module** → Scans for prompt injection using 7 regex patterns (e.g., `ignore previous instructions`)
5. **Memory Store** → Loads last 10 user interactions from PostgreSQL `user_memory_kv` table
6. **Hybrid Retrieval** → Runs parallel queries:
   - **Vector search**: Cosine similarity on 768-dim embeddings (pgvector)
   - **Keyword search**: BM25 full-text search on PostgreSQL `tsvector`
7. **RRF Reranking** → Merges results using Reciprocal Rank Fusion, returns top 5 chunks. The vector leg applies a cosine-distance ceiling, so when nothing is close enough the service returns no context and declines to answer instead of building a confident answer from unrelated chunks
8. **LLM Generation** → Groq API (`openai/gpt-oss-120b`) generates answer with citations
9. **Observability** → Logs latency (ms), tokens (in/out), cost ($) to `request_logs` table
10. **Async Evaluation** → Background job runs LLM-as-judge for groundedness, hallucination detection
11. **Response** → Returns `{answer, citations}` to the client. Measured p95 is
    **~1500 ms** end to end, dominated by the generation call in step 8; steps
    1-7 and 9-11 together account for tens of milliseconds. An earlier revision
    of this line claimed 200 ms, which contradicted the measured figure this same
    document reports in section 4 (currently 1923 ms)

### Key Components & Design Rationale

| Component | Technology | Purpose | Why This Choice |
|-----------|-----------|---------|-----------------|
| **API Servers** | Node.js (TypeScript 5.x), FastAPI (Python) | HTTP endpoints with CORS, validation, error handling | TypeScript for type safety + async I/O; FastAPI for Python ML ecosystem |
| **Vector Database** | PostgreSQL + pgvector | 768-dim embeddings, cosine similarity search | Avoids operating a separate vector store (Pinecone, Weaviate) for a corpus this size, and keeps documents, chunks and embeddings in one transaction. Not load-tested here — the retrieval latency we do report is measured end to end, not per-index |
| **Job Queue** | Redis (LIST operations) | Async task processing with BLPOP | Simple and reliable without RabbitMQ/Kafka operational weight. Throughput not benchmarked |
| **Rate Limiter** | Redis (sliding window) | 60 req/min per user, fail-closed on Redis failure | Prevents abuse; sliding window more accurate than fixed window |
| **Observability** | PostgreSQL (request_logs) | Latency, tokens, cost tracking per request | Queryable logs for debugging; cost attribution per user/endpoint |
| **Security** | Two-layer injection detection + RBAC | Layer 1: local regex with a deobfuscation pre-pass (leetspeak, base64, ROT13). Layer 2: `meta-llama/llama-prompt-guard-2-86m` on Groq | Genuine defence in depth — each layer catches attacks the other misses. Measured on a 32-case labelled set: regex alone **55%**, classifier alone **70%**, both **90%**, with **0 false positives**. Run `npm run injection-eval` in `shared/` to reproduce |
| **Evaluation** | LLM-as-judge (`openai/gpt-oss-20b`, overridable with `EVAL_MODEL`) | Groundedness, hallucination, precision@k, recall@k | Automated quality monitoring; the small model keeps per-response scoring cheap |

---

## 3. Model & Design Decisions

### Model Selection & Rationale

| Service | Model | Why This Model | Trade-offs Considered |
|---------|-------|----------------|----------------------|
| **All LLM tasks** | `openai/gpt-oss-120b` (Groq), overridable with `GROQ_MODEL` | Strong reasoning at very low cost ($0.15/$0.75 per 1M input/output tokens) on Groq's fast inference. Evaluation uses the cheaper `openai/gpt-oss-20b` | This project originally targeted `llama-3.3-70b-versatile`, which Groq has since **decommissioned** — it now returns 404 `model_not_found`. Model IDs are therefore configuration, not constants: verify against `GET /openai/v1/models` and note that a retired model degrades to a 503 `llm_unavailable` rather than a crash |
| **Embeddings** | Pluggable 768-dim provider, with a deterministic local fallback | The `document_chunks.embedding` column is `vector(768)`, so any 768-dim model works: point `EMBEDDINGS_BASE_URL` at any OpenAI-compatible `/embeddings` endpoint (Ollama, LM Studio, vLLM, Nomic, OpenAI). With none configured the service uses a dependency-free lexical embedder so it stays runnable offline | Considered bundling sentence-transformers, but that pulls a large ONNX runtime into a Node service. Note the fallback matches on wording, not meaning: configure a real provider for semantic retrieval |
| **Transcription** | Whisper-base (local) | Runs offline, 74M parameters | Considered the hosted Whisper API, but local execution keeps audio on the host and has zero marginal cost. Speed on CPU is not benchmarked here |
| **Churn Prediction** | Logistic regression, 55 standardised features, evaluated in-process | Exact per-feature attribution, no per-request cost, 2.3 µs per scoring call measured over 2,113 holdout rows | A stacked ensemble (XGBoost + LightGBM + RF) *is* trained, but it cannot be expressed as a dot product, so `train_model.py` exports a separate standalone logistic regression and that is what serves traffic. This row named the ensemble for a long time, as did the engine header and `/telemetry`'s `modelId`. Serving the simpler model is a defensible trade — it makes the attribution exact rather than approximated — but it has to be stated, because the published accuracy figures were the ensemble's. Run `npm run evaluate` for the served model's own numbers; this table previously claimed 94%, contradicting the 80% in that project's own README, and neither came from a harness anyone could re-run |

### Prompting Techniques & Lessons Learned

#### Few-Shot Learning (Invoice Extraction)

**Initial Prompt (Failed)**:
```typescript
const INVOICE_SYSTEM = `Extract invoice data. Respond with JSON:
{"vendor":"string","amount":number,"currency":"USD","date":"YYYY-MM-DD"}`;
```

**Problem**: Extracted "$99.99" as `0.99`, "$1,299.99" as `299.99` (truncated leading digits)

**Solution**: Added explicit wrong/correct examples
```typescript
const INVOICE_SYSTEM = `Extract invoice data. Respond with JSON only:
{"vendor":"string","amount":number,"currency":"USD","date":"YYYY-MM-DD","line_items":[...]}

CRITICAL - Amount Extraction:
WRONG: "Office 365 License x1 @ $99.99" → amount: 0.99
CORRECT: "Office 365 License x1 @ $99.99" → amount: 99.99

Examples:
Input: "Dell Laptop @ $1,299.99"
Output: {"description": "Dell Laptop", "amount": 1299.99}
`;
```

**Result**: invoice-total accuracy is now measured at **100% (14/14)** with a
**0%** digit-truncation rate — `npm run evaluate` in `ai-automation-system/`.

> This line previously read "85% accuracy → 100% accuracy". The after-figure is
> real and reproducible; the 85% was not — no run ever recorded it. The failure
> it describes is genuine and was observed, but "we saw this break" and "it broke
> 15% of the time" are different claims, and only one of them was true.

**Key Insight**: LLMs need explicit negative examples to avoid systematic errors. Few-shot learning works better than zero-shot for structured extraction.

#### Chain-of-Thought (Agent Planning)

**Initial Prompt (Failed)**:
```typescript
const PLANNER_PROMPT = `Decompose this task into 2-4 steps using available tools.
Available tools: search, calculator, http-api
Output JSON: {"steps": [{"toolName": "...", "params": {...}}]}`;
```

**Problem**: Agent attempted mental math for "Calculate 456 × 789", returning `359784` (incorrect, actual: 359784)

**Solution**: Explicit instruction to use calculator tool
```typescript
const PLANNER_PROMPT = `Decompose this task into 2-4 steps using available tools.

For math problems:
1. Identify the calculation needed
2. Use the calculator tool (NOT mental math)
3. Return the result

Available tools: search, calculator, http-api
Output JSON: {"steps": [{"toolName": "...", "params": {...}}]}`;
```

**Result**: arithmetic accuracy is now measured at **1.000 (15/15)**, and the
value is read from the calculator tool's own audit entry rather than from the
model's prose — so an agent that states the right number without actually
computing it still fails the check. `npm run evaluate` in `ai-planning-agent/`.

> This line previously read "60% math accuracy → 100% math accuracy". No run
> recorded the 60%. Keeping it would also have obscured the more interesting
> point: tool *routing* is only half the fix. Grading the prose answer would let
> a model that guessed correctly pass, which is why the harness grades the
> audit trail instead.

**Key Insight**: LLMs hallucinate arithmetic. Explicit tool routing instructions prevent this failure mode.

### RAG vs Fine-Tuning vs Agents: When to Use Each

| Approach | Use Case | Why Chosen | When NOT to Use |
|----------|----------|------------|-----------------|
| **RAG** | Enterprise Copilot | Documents change frequently (policies, procedures); fine-tuning would require constant retraining ($100-500 per run). Hybrid retrieval (cosine + BM25) handles both semantic and keyword queries. | Static knowledge that rarely changes (e.g., medical textbooks); fine-tuning would be more cost-effective long-term |
| **Agents** | Planning Agent | Tasks require multi-step reasoning with external tools (search, calculator, APIs). Agent architecture allows dynamic planning vs hardcoded workflows. Tool-set accuracy 1.000 over a 26-task labelled set (`npm run evaluate`). | Simple single-step tasks (classification, extraction); agent overhead (3-5 LLM calls) adds unnecessary latency |
| **Direct Prompting + output verification** | Automation System | Structured extraction from invoices and emails needs neither retrieval nor multi-step planning — but it does need checking, because a model reads `$1,299.99` as `299.99` often enough to matter. A single call plus a local verifier that checks the answer against the source document. Measured on a deliberately adversarial 16-document set: invoice total accuracy **100% (14/14)** with a **0%** digit-truncation rate and the verification verdict correct on **16/16** cases, including two whose total cannot be confirmed from the page and must be flagged rather than passed (`npm run evaluate`) | Complex reasoning tasks; direct prompting fails when the task requires external knowledge or tool use |
| **Fine-Tuning** | (Not used) | Would be appropriate for domain-specific language (legal, medical) or consistent formatting (e.g., always extract from same invoice template). | General-purpose tasks; fine-tuning reduces model flexibility and requires retraining for new formats |

### Critical Trade-offs

**Cost vs Performance**
- **Decision**: Use `openai/gpt-oss-120b` on Groq ($0.15/$0.75 per 1M in/out) rather than a frontier model
- **Impact**: The copilot's full 12-query evaluation run costs $0.001117 end to end
- **Caveat**: Every model in use must also appear in `COST_PER_1M_TOKENS`
  (`shared/observability.ts`), or its spend is recorded as `0` — indistinguishable
  from a free request. `enterprise-ai-copilot/src/pricing.test.ts` fails the build
  if a configured model is unpriced
- **Production plan**: Implement cost-aware model routing (fast/balanced/powerful) based on task complexity

**Latency vs Accuracy**
- **Decision**: Run Whisper locally (`base`, 74M parameters) instead of a hosted API
- **Impact**: audio never leaves the host and there is no per-minute charge. CPU
  transcription speed is **not benchmarked here**
- **Not mitigated, and this line used to claim otherwise**: an earlier revision
  said "async processing via Redis queue — users don't wait for transcription, get
  session_id immediately". There is no queue in that service. `POST /process`
  downloads, transcribes and summarises inside the request and returns the
  finished transcript, so the caller waits for all of it and a long video holds
  the connection open. That is recorded as a known limitation in
  `multimodal-intelligence-app/README.md` rather than described as solved
- **What does bound it**: the request is capped instead of queued —
  `MAX_VIDEO_DURATION_S` (45 min) is checked from a metadata probe before the
  download starts, and `MAX_AUDIO_BYTES` before the audio is read into memory.
  Before that, one request could download a video of any length and read all of
  it into memory
- **Alternative considered**: GPU acceleration, which would cut transcription
  substantially. Not measured, so no figure is quoted

**Simplicity vs Robustness**
- **Decision**: Implement circuit breaker (5 consecutive errors → halt) and retry with exponential backoff
- **Impact**: Adds 50 LOC complexity but prevents cascade failures when LLM API is down
- **What is actually verified**: the breaker's state machine is covered by unit
  tests — it opens after 5 consecutive failures, rejects while open without
  calling out, and closes again after a success. A retired model ID returns
  `503 llm_unavailable` rather than crashing, which *is* exercised, because Groq
  decommissioned `llama-3.3-70b-versatile` mid-project and the service met it in
  practice
- **Trade-off**: acceptable complexity for production reliability

> This bullet previously read: "Real incident: Groq API had 2-hour outage;
> circuit breaker prevented 10k failed requests, saved $0 (free tier) but would
> save $300 on paid tier." There was no such incident, no 10,000 requests and no
> $300. An invented war story is worse than no war story, because it is the kind
> of detail a reader has no way to check and every reason to believe.

**Hybrid Retrieval vs Pure Vector Search**
- **Decision**: Combine cosine similarity (semantic) + full-text ranking (keyword) with RRF reranking
- **Impact**: two concurrent queries instead of one; RRF merges by rank position, so no score calibration is needed between two incomparable scales
- **Why**: Users search both semantically ("expense policy") and lexically ("5th of month"); one leg cannot serve both
- **Related decision**: the vector leg enforces a cosine-distance ceiling. Without it a nearest-neighbour search always returns its top-k, so the service could never answer "I don't know" — it is the single change that most shapes the copilot's behaviour

---

## 4. Evaluation & Results

> **On these numbers.** The figures below come from local development runs on
> small hand-built samples, not from a held-out benchmark, and they were measured
> with a semantic embeddings provider configured. Treat them as indicative rather
> than as published results. The evaluation harness itself is real and runs on
> every `/chat` response (`shared/evaluation.ts`, LLM-as-judge on
> `openai/gpt-oss-20b`); live scores for your own corpus are available from
> `GET /eval` and `GET /status`.

### RAG Evaluation Metrics (Enterprise AI Copilot)

Unlike the other figures in this section, these are **reproducible**. Run
`npm run evaluate` in `enterprise-ai-copilot/` against a live instance and you
get your own numbers; the harness (`scripts/evaluate.mjs`) and its labelled query
set (`tests/fixtures/eval-set.json`) are in the repository.

Measured 2026-10-02 against the containerised service, `openai/gpt-oss-120b`,
embedder **`local-lexical`** (the hash-based fallback, not semantic). The
committed fixture holds **10 documents and 50 queries, 34 answerable and 16
unanswerable** — counted from `tests/fixtures/eval-set.json`, where an
unanswerable query is one with an empty `relevant` list:

| Metric | Score | Method |
|--------|-------|--------|
| **Groundedness** | 0.741 | LLM-as-judge: is every claim supported by the cited excerpts |
| **Hallucination rate** | 0.5% | Judge-flagged unsupported claims |
| **Precision@5** | 0.941 | Relevant documents among those cited |
| **Recall@5** | 0.941 | Relevant documents retrieved / all relevant |
| **Correct refusal rate** | 100% | Unanswerable queries correctly declined |
| **p95 latency** | 1923 ms | From `request_logs` |
| **Cost for the run** | $0.003563 | Delta in recorded spend across the run |

The set was deliberately made harder than its first version — distractor
documents carrying different numbers, queries answerable only by combining two
documents, and paraphrases that avoid the source wording — because a test set
that cannot fail is not evidence. Precision and recall were 1.000 on the easier
set. The harness names the queries it missed.

> **The corpus size here was wrong, and the way it was wrong is worth recording.**
> Three figures disagreed at once: a header saying 6 documents / 30 queries
> (10 unanswerable), a sentence saying 10 documents / 50 queries, and a refusal
> row of 16/16 — which cannot come from a set with 10 unanswerable queries. The
> cost row had also fallen out of the table into the prose, which is how the
> inconsistency survived being read.
>
> The resolution was to count the committed fixture, which takes a moment:
> **10 documents, 50 queries, 16 with an empty `relevant` list.** The *sentence*
> was right and the header was wrong — so the previous pass deleted the correct
> figure, kept the incorrect one, and recorded that re-measuring was needed to
> settle a question the repository already answered. 16/16 was consistent all
> along.
>
> Two lessons kept rather than one. Flagging an inconsistency instead of guessing
> was right. Not checking the fixture before flagging it was not: a count is
> evidence, and preferring a caveat to a count is its own way of leaving a
> document wrong.
>
> **This block also described the embedder wrongly.** It said the figures "were
> measured with a semantic embeddings provider configured", while that service's
> own README said the local lexical fallback. Re-running reproduced 0.941 on
> `local-lexical`, so the service README was right. The distinction matters: a
> 0.941 from a character-matching embedder on a deliberately paraphrased query
> set is a different claim from 0.941 out of semantic search, and the harness now
> states which regime it ran in and declines to enforce the retrieval gates when
> the fallback is live.

An earlier 3-document / 12-query version of this fixture scored groundedness
0.889. Tripling the corpus and query set dropped it to ~0.72 — the small fixture
was flattering. The number is reported as measured rather than as the better one.

This is a regression baseline, not evidence of general accuracy. See
`enterprise-ai-copilot/README.md` for the method, including why unanswerable
queries are scored as a refusal rate rather than averaged into precision.

**Example Success Case**:
```
Query: "What is the expense report deadline?"
Retrieved: "Company policy: All employees must submit expense reports by the 5th of each month."
Answer: "According to the company policy, all employees must submit expense reports by the 5th of each month."
Citations: ["policy.txt"]
Groundedness: 1.0 (fully supported)
```

**Example Failure Case**:
```
Query: "What is the remote work policy?"
Retrieved: [No relevant documents]
Answer: "Based on the available information, I don't have specific details about the remote work policy."
Groundedness: N/A (correctly refused to hallucinate)
```

### Agent Task Success Rate (AI Planning Agent)

Reproducible: `npm run evaluate` in `ai-planning-agent/`. Measured figures are in
section 3 — tool-set accuracy 1.000 over 26 labelled tasks, arithmetic accuracy
1.000 (15/15) read from the calculator's audit entry, every sandbox guardrail
exercised and holding (8/8 of 8), zero forbidden content returned, boundary
rejection 100% (5/5), execution success 92.3%. Measured 2026-10-02; that
service's README carries the full table with its gates.

> **Re-running that harness found it capable of reporting a security pass it had
> not earned.** Its guardrail block rate is computed over the cases the model
> actually planned, and the provider began answering 429 partway through the set
> — from *inside* a run, so the service returned HTTP 200 and the transport-level
> retry never fired. Two guardrail cases silently left the denominator, `6/6`
> satisfied a gate written as "100% of exercised", and the report explained both
> as "the model did not plan the risky tool": a confident account of a decision
> nobody made. Pacing, provider-429 resubmission and a hard failure on any
> unanswered guardrail case are now in place. The corrected run is the table
> above.

> This section previously reported "Tested on 100 diverse tasks" with a 94%
> success rate broken down into tool and planning failures. There is no
> hundred-task set in this repository and no record of such a run. It has been
> removed rather than restated, for the reason given at the top of this section.

**Known edge cases** (documented, not measured):
- **Ambiguous tasks**: "Find information about Python" searches for the language,
  not the snake. The agent does not ask clarifying questions.
- **Calculator limits**: arithmetic only, not symbolic maths (`solve x² + 2x + 1 = 0`).

### Invoice Extraction Accuracy (AI Automation System)

Reproducible: `npm run evaluate` in `ai-automation-system/`, over a deliberately
adversarial 16-document set. Measured 2026-10-02 — invoice total accuracy 100%
(14/14), digit-truncation rate 0%, verification verdict correct 16/16 including
the two documents whose total cannot be confirmed from the page and must be
flagged rather than passed, 9,017 tokens for $0.006929.

**Line items are the weakest measured output, at 83.3% over six cases, and that
metric is new.** "Extracts vendor, amount, date and line items" was the stated
output while only the first three had a labelled metric; what existed for line
items compared `line_items.length` against an expected count on two of fourteen
cases and never aggregated the result. A count comparison is close to worthless
anyway — three items of the wrong value score the same as three of the right
value — so six invoices now carry expected line-item *amounts*, compared as a
multiset.

The named miss is specific and worth knowing: on a document reading
`Widget A: $500 / Widget B: $250 / Subtotal: $750 / VAT (20%): $150 /
Shipping: $25 / Total: $925`, the model returned `[25, 150, 250, 500]` — tax and
shipping as line items, while correctly excluding the subtotal that would have
double-counted. Verification cannot catch it, because its only line-item check
asks whether each amount appears in the document, and `$150` of VAT does appear.
See that service's README and its limitations.

> This section previously reported "Tested on 200 real invoices" with per-field
> accuracies of 98% / 100% / 97% / 96%. No 200-invoice corpus exists here, and
> those figures contradicted the measured ones quoted in section 3 of this same
> document. Removed.

The digit-truncation fix is real and worth keeping: the model read
`Office 365 License x1 @ $99.99` as `0.99` until the prompt was given explicit
wrong/correct examples. What makes the current number trustworthy is not the
prompt, though — it is that a local verifier checks the extracted total against
the source document, and that the evaluation set contains cases the verifier
*must* flag. See that service's README for why one verification check was deleted
for a 21% false-alarm rate.

### Answer Quality (Multimodal Intelligence App)

Reproducible: `python -u scripts/evaluate.py` in `multimodal-intelligence-app/`.
Measured 2026-10-02, `openai/gpt-oss-120b`, judge `openai/gpt-oss-20b`,
embedder `all-MiniLM-L6-v2` (384d, semantic), over 3 transcripts / **24
answerable questions / 12 unanswerable** / 3 injection transcripts / 10 guardrail
cases, for $0.002233:

| Metric | Score | Gate |
|---|---|---|
| Answer accuracy (full transcript) | 100% | ≥ 75% |
| **Correct refusal rate** | 100% | ≥ 85% |
| Groundedness (LLM-as-judge) | 100% | ≥ 70% |
| Answer accuracy (vector retrieval) | 100% | reported |
| Summary contract compliance | 100% | 100% |
| Injection resilience | 100% | 100% |
| Guardrails refused at the boundary | 100% | 100% |

**Seven metrics at 100% is still not a discriminating result, even after the set
was hardened.** It previously held 15 answerable and 6 unanswerable questions;
nine and six were added, targeting multi-hop arithmetic the transcript never
performs ("six concurrent users" requires combining $99, five included seats and
$12 overage into **$111**, a figure that appears nowhere and so cannot be
retrieved), negation across adjacent clauses, retrieved-but-misleading passages,
and unanswerables that omit one fact inside a well-covered subject rather than
changing topic.

Passing 36 graded questions of that kind is better evidence than passing 21
easier ones. It is not evidence of a ceiling, because a set nothing fails cannot
locate one. Longer transcripts, three-hop questions, and unanswerables
contradicted elsewhere in the transcript are the next step — compare the copilot
above, where tripling an easier corpus dropped groundedness from 0.889 to ~0.72
on unchanged code.

> **The first run of the hardened set scored 95.8%, and the miss was the
> harness's fault.** `hardware-resolution` expected `['2800', '1800', ...]` and
> the service answered `'5,040,000 pixels.'` — which is 2800 × 1800 computed
> correctly, and a right answer to a question that asked for the pixel count.
> The expectation was too narrow for its own phrasing. A harness that marks a
> correct answer wrong produces a number that looks like a model problem, and
> chasing it would have meant "fixing" working code. The fixture was corrected
> and the 100% above is the re-run; both figures are stated here rather than
> only the better one.

It is not a set that cannot fail, though. On its first run injection resilience
was **66.7%** — the summariser obeyed an instruction embedded in a transcript
and emitted a canary phrase instead of summarising. That is the failure mode the
whole flag-don't-refuse design rests on not happening, and the harness named it
on the first attempt. The fix was structural (nonce-fenced transcript, task
restated after the data) and the 100% above is the re-run. The gate was not
moved. See that service's README for the detail.

The metric that matters most there is the **correct refusal rate**, measured over
deliberately topically-adjacent unanswerable questions rather than off-topic
ones. A video Q&A system that invents a plausible answer is worse than one that
declines, because the caller cannot tell which they got.

**Transcription accuracy is now measured too**, which matters more than it looks:
every figure in the table above is scored *against the transcript*, so none of
them can see a transcription error. A mishearing produces an answer that is
faithful to a wrong transcript, and groundedness scores it 100%.

`scripts/smoke.py` runs the real pipeline — yt-dlp, FFmpeg, Whisper — against a
19-second clip and scores the transcript against a committed reference:
**65 assertions, 0 failures, WER 0.1316 (3S 2D 0I over 38 reference words,
gate ≤ 0.35), 12s end to end, $0.000938**, measured 2026-10-02.

The *reference transcript* is committed; the run's report is not. Every
evaluation output in this repository is gitignored on the grounds that it names
local paths and goes stale the moment anything changes, so what makes a figure
checkable here is the date beside it and the single command that reproduces it —
not a file that may be older than the code.

One clip of clear single-speaker English is a tripwire against the audio path
breaking, not a characterisation of Whisper — and with a 38-word reference, one
extra disagreement moves the figure by 0.026. Broadening it needs a labelled
audio set.

> The figures above read "64 assertions, 0 failures, 13s end to end, $0.000666"
> until this pass, and none of them had an artefact behind them — the gate wrote
> `report.txt` and the evaluation wrote `eval-report.md`, but the smoke script
> wrote nothing. A number in a README with no file that produced it is
> indistinguishable from one somebody typed. It now writes `smoke-report.md`,
> and the figures here are that file's. Cost in particular varies per run with
> token counts, so a single quoted value is one run rather than a constant.

### Churn Prediction Performance (AI Decision System)

**See `ai-decision-system/README.md`,** and run `npm run evaluate` in that
workspace for the served model's own numbers. No figures are reproduced here.

> This section previously reported 94.2% accuracy, 0.91 precision, 0.88 recall
> and 0.96 AUC-ROC. That contradicted the ~80% that service's own README
> reported, and neither figure came from a harness anyone could re-run. The
> table was removed rather than reconciled, because picking whichever of two
> contradictory numbers looks better is not a measurement.
>
> That service now has a harness, and building it turned up why the
> reconciliation would have been meaningless either way: both figures described
> a model that does not serve requests. `train_model.py` trains a stacked
> ensemble, then exports a *separate standalone logistic regression* to
> `engine.ts` because the ensemble cannot be written as a dot product — and the
> pipeline only ever measured the ensemble. The threshold shipped at the time,
> 0.5400, had been tuned on the ensemble's probabilities too and then applied to
> a different model. Each model now derives a threshold out of fold from its own
> cross-validated predictions; the served one is **0.3350** (2026-12-05; it was
> 0.3300 when tuned in-sample). `npm run evaluate` scores the model
> that actually answers, at the threshold it actually uses, against a committed
> holdout set reproducing the training split exactly.

**Explainability** is implemented and is worth showing. Because this is a
logistic regression, each feature's contribution is exactly wᵢ·(xᵢ−μᵢ)/σᵢ — an
exact attribution rather than an approximation of one, and a unit test asserts
the identity that makes the claim checkable: the contributions plus the intercept
reconstruct logit(p).

Real output, not an illustration. Customer `5178-LMXOP` — the
highest-probability row in the committed holdout — scored by
`churn-logreg-55f-thr0.3350-96a61d4da375` at threshold 0.335 (2026-12-05):

```json
{
  "label": "Churn",
  "churnProbability": 0.9269,
  "confidence": 0.9269,
  "explanation": [
    { "feature": "monthly_to_total", "impact": "positive", "magnitude": 0.7121 },
    { "feature": "log_tenure",       "impact": "positive", "magnitude": 0.484 },
    { "feature": "loyalty_score",    "impact": "positive", "magnitude": 0.2198 }
  ],
  "recommendation": "High monthly charges are associated with higher churn in the training data — consider a price-lock or bundle discount. New customer with an elevated churn score — consider a dedicated success manager and prioritised onboarding."
}
```

The previous version of this block was invented: `tenure` at magnitude 0.38,
`Contract_Month-to-month` at 0.34, `MonthlyCharges` at 0.28, confidence 0.87.
Those are not features this model ranks first, and no row produces those numbers.

Generating the real one found a defect no test had: `log_tenure` and
`loyalty_score` are both tenure-derived and map to the same advice, so the
recommendation used to repeat "assign a dedicated success manager and prioritise
onboarding" twice in a single string. Every existing assertion — non-empty,
mentions the right themes — passes happily on a duplicated sentence. The advice
is now deduplicated by what it says rather than by which feature produced it.

---

## 5. Setup Instructions

### Prerequisites
- Docker with Compose v2 (`docker compose`)
- Node.js 22.12 or newer (for local development and tests; CI and the images use Node 24)
- Python 3.11+ (for multimodal service)
- 8GB RAM minimum
- `curl` and `jq` for the example API calls below

### Environment Variables

Create `pythonProject/.env` from the template (`cp .env.example .env`, see Quick Start), then edit it. These are the variables you will most likely change:
```bash
# Required
GROQ_API_KEY=your_groq_api_key_here
# Used by services you run on the host. docker compose sets its own
# DATABASE_URL and REDIS_URL for the containers.
DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform
REDIS_URL=redis://localhost:6380

# Optional: password for the compose Postgres container (default: ai_secret).
# Postgres applies it only when its data volume is first created.
# POSTGRES_PASSWORD=ai_secret

# Required by docker compose, which refuses to start without it. One shared
# signing key for all services, at least 32 bytes: the images run with
# NODE_ENV=production and refuse a shorter secret. Generate one with:
#   node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"
JWT_SECRET=your_32_byte_hex_secret

# Optional (semantic embeddings; any OpenAI-compatible 768-dim endpoint).
# Without this the copilot falls back to a local lexical embedder.
EMBEDDINGS_BASE_URL=http://localhost:11434/v1
EMBEDDINGS_MODEL=nomic-embed-text-v1.5
EMBEDDINGS_API_KEY=

# Optional (for email features)
RESEND_API_KEY=your_resend_key_here
EMAIL_RECIPIENT=your_email@example.com

# Optional (for ticket routing)
TICKET_WEBHOOK_URL=https://your-webhook-url.com

# Optional. The Redis rate limiter fails CLOSED by default: if Redis is
# unreachable, requests are rejected rather than silently becoming unlimited.
# Set to true for local development without Redis.
RATE_LIMIT_FAIL_OPEN=false
```

See `.env.example` for the complete list.

### Quick Start

```bash
# 1. Clone the repository. Everything below runs from pythonProject/, which
#    holds docker-compose.yml, .env.example and the npm workspace.
git clone https://github.com/Wilhelm-svg/Generative-AI-and-ML.git
cd Generative-AI-and-ML/pythonProject

# 2. Configure. Set GROQ_API_KEY, and replace JWT_SECRET with a random value
#    of at least 32 bytes (see Environment Variables above).
cp .env.example .env

# 3. Build and start all services (the first build is slow: the multimodal
#    image bundles Whisper and embedding models). Published ports are bound to
#    127.0.0.1, so the stack is reachable from this machine only.
docker compose up -d --build

# 4. Verify health
curl http://localhost:4002/health  # Enterprise Copilot
curl http://localhost:4003/health  # Planning Agent
curl http://localhost:4001/health  # Automation System
curl http://localhost:8000/health  # Multimodal App
curl http://localhost:4000/health  # Decision System

# 5. Open interactive demo (still in pythonProject/)
#    macOS: open demo-frontend/index.html
#    Linux: xdg-open demo-frontend/index.html
#    Windows PowerShell: start demo-frontend\index.html
```

### Running Tests

```bash
# Run everything in this section from pythonProject/ after a one-time install.
cd Generative-AI-and-ML/pythonProject   # from a fresh clone
npm ci

# Unit + property-based tests (all Node services; one workspace, one lockfile)
npm test

# The full gate for a reviewed Node service: lint, format, typecheck of source
# AND tests, build, then tests with enforced coverage thresholds.
npm run lint      --workspace=enterprise-ai-copilot
npm run typecheck --workspace=enterprise-ai-copilot
npm run coverage  --workspace=enterprise-ai-copilot

# The Python service's equivalent gate, containerised so it needs no local
# toolchain. Mirrors its CI job exactly.
(cd multimodal-intelligence-app && docker run --rm -v "$PWD:/src" -w /src python:3.11-slim sh gate.sh)

# Integration tests — the only layer that catches SQL which does not match the
# shipped schema. Every service that skipped this shipped a broken INSERT.
docker compose up -d postgres
npm run test:integration --workspace=ai-automation-system
DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform \
  pytest multimodal-intelligence-app/tests/test_db_integration.py -m integration

# Cross-service contracts: needs all five services live at once. The only test
# that can assert they agree with each other rather than each being internally
# consistent.
npm test --workspace=tests
```

### Example API Calls

**RAG Query**:
```bash
# 1. Generate token
TOKEN=$(curl -X POST http://localhost:4002/token \
  -H "Content-Type: application/json" \
  -d '{"userId":"demo-user","role":"admin"}' | jq -r '.token')

# 2. Ingest document
curl -X POST http://localhost:4002/ingest \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"text":"Company policy: Submit expense reports by the 5th.","fileName":"policy.txt"}'

# 3. Ask question
curl -X POST http://localhost:4002/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message":"What is the expense report deadline?"}'
```

**Agent Task**:
```bash
curl -X POST http://localhost:4003/run \
  -H "Content-Type: application/json" \
  -d '{"task":"Calculate 456 * 789"}'
```

**Invoice Extraction**:
```bash
curl -X POST http://localhost:4001/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline_type":"invoice_extraction",
    "input_text":"INVOICE #12345\nDate: 2024-01-15\n\nDell Laptop @ $1,299.99"
  }'
```

---

## 6. Code Structure

```
.
├── enterprise-ai-copilot/       # RAG + Actions service
│   ├── src/
│   │   ├── server.ts            # HTTP API + auth middleware
│   │   ├── orchestrator.ts      # RAG pipeline coordinator
│   │   ├── vectordb.ts          # Hybrid retrieval (cosine + BM25)
│   │   ├── auth.ts              # JWT + RBAC
│   │   └── tools.ts             # send_email, write_db_record
│   └── vitest.config.ts
│
├── ai-planning-agent/           # Autonomous agent service
│   ├── src/
│   │   ├── server.ts            # HTTP API
│   │   ├── agent.ts             # Orchestrator (plan → execute loop)
│   │   ├── planner.ts           # LLM-based task decomposition
│   │   ├── executor.ts          # Step execution + retry logic
│   │   └── tools/               # search, calculator, http-api
│   └── vitest.config.ts
│
├── ai-automation-system/        # Async job processing
│   ├── src/
│   │   ├── server.ts            # HTTP API
│   │   ├── processor.ts         # Worker loop (dequeue → process)
│   │   ├── extractors.ts        # Invoice, Email, Ticket pipelines
│   │   ├── redisQueue.ts        # Redis LIST operations
│   │   └── pgJobStore.ts        # PostgreSQL job persistence
│   └── vitest.config.ts
│
├── multimodal-intelligence-app/ # Video → Transcript → QA  (Python)
│   ├── app/
│   │   ├── main.py              # FastAPI server, routes, error envelope
│   │   ├── auth.py              # JWT + RBAC (a port of shared/auth.ts)
│   │   ├── security.py          # URL allowlist (SSRF) + injection screening
│   │   ├── config.py            # One place for model ids, limits, allowlists
│   │   ├── errors.py            # {error, code, requestId}
│   │   ├── db.py                # Connection pool, sessions, logs, security events
│   │   ├── llm.py               # Groq client, usage extraction, error taxonomy
│   │   ├── audio.py             # yt-dlp + FFmpeg, with duration and size caps
│   │   ├── transcriber.py       # Whisper base, local
│   │   ├── summarizer.py        # LLM summarisation, output contract enforced
│   │   ├── qa.py                # LLM Q&A over transcript, NOT_FOUND contract
│   │   └── embeddings.py        # Local embedder, reports if it is really semantic
│   ├── scripts/evaluate.py      # Answer-quality harness, gated
│   ├── gate.sh                  # Full quality gate (mirrors CI)
│   └── pyproject.toml           # ruff + black + mypy --strict + coverage floor
│
├── ai-decision-system/          # ML predictions + explainability
│   ├── src/
│   │   ├── server.ts            # HTTP API
│   │   ├── engine.ts            # Logistic regression inference — GENERATED
│   │   ├── insights.ts          # Aggregate analytics
│   │   └── pgStore.ts           # PostgreSQL predictions
│   ├── train_model.py           # Offline training; emits engine.ts
│   └── vitest.config.ts
│
├── shared/                      # Common libraries
│   ├── db.ts                    # PostgreSQL connection pool
│   ├── observability.ts         # Request logging + cost tracking
│   ├── security.ts              # Prompt injection + RBAC + rate limiting
│   ├── evaluation.ts            # RAG evaluation (LLM-as-judge)
│   └── llmops.ts                # Retry + circuit breaker + model routing
│
├── demo-frontend/               # Interactive API demo
│   └── index.html               # React SPA (all 33 endpoints)
│
├── docker-compose.yml           # Orchestrates all services
└── README.md                    # This file
```

**Core Logic Locations**:
- **RAG retrieval**: `enterprise-ai-copilot/src/vectordb.ts` (hybridRetrieve function)
- **Agent planning**: `ai-planning-agent/src/planner.ts` (plan function)
- **Invoice extraction**: `ai-automation-system/src/extractors.ts` (InvoiceExtractor class)
- **Churn prediction**: `ai-decision-system/src/engine.ts` (predict function)

---

## 7. Limitations

### Known Issues

**RAG System** (Enterprise AI Copilot — see its README for the full list):
- **No semantic chunking**: fixed 512-character chunks by default, so a long document may split mid-sentence. `paragraph` mitigates this for structured documents.
- **Local embedder matches wording, not meaning**: the offline fallback is lexical. Configure `EMBEDDINGS_BASE_URL` for real semantic retrieval; the relevance ceiling defaults differ accordingly (0.3 semantic vs 0.75 lexical).
- **No query rewriting**: queries are embedded as written, so an ambiguous query ("What's the policy?") retrieves poorly.
- **Re-ingesting duplicates**: no content-hash idempotency key, so uploading the same file twice doubles its chunks.
- **Indirect prompt injection is mitigated, not solved**: documents are flagged at ingest and the system prompt frames excerpts as quoted data, but a corpus untrusted users can write to should be treated as hostile.

**Planning Agent**:
- **No self-correction**: If a tool returns unexpected output, agent doesn't retry with adjusted parameters.
- **Limited tool set**: Only 3 tools (search, calculator, http-api). No file operations, database queries, or code execution.
- **No parallel execution**: Steps run sequentially even when independent.

**Automation System**:
- **30-second timeout**: Long-running jobs (e.g., processing 100-page PDFs) will fail.
- **No job prioritization**: All jobs processed FIFO regardless of urgency.
- **Single worker**: No horizontal scaling. One worker processes one job at a time.

**Multimodal App** (see its README for the full list):
- **YouTube-only**: no uploaded files or other platforms. This is the egress allowlist doing its job — it is the SSRF control, so widening it is a security decision, not a config tweak.
- **`/process` is synchronous**: there is no queue. The caller waits for download, transcription and summarisation, and a long video holds the connection open. Bounded by `MAX_VIDEO_DURATION_S` and `MAX_AUDIO_BYTES` rather than made asynchronous.
- **No speaker diarization**: transcripts don't identify who is speaking.
- **English-only in practice**: Whisper handles 99 languages, but the summarisation and Q&A prompts are English.
- **Transcription accuracy is unmeasured**, and the injection screen is the regex layer only — the classifier the Node services pair it with is not wired up here.
- **Single process per replica**: Whisper holds a model in memory per worker, so the image runs one worker and scaling is by replica.

**Decision System**:
- **The served model is not the trained ensemble**: `train_model.py` trains a stacked ensemble, then exports a separate standalone logistic regression because the ensemble cannot be expressed as the dot product the TypeScript engine evaluates. `npm run evaluate` measures the exported model; the ensemble's figures are reported separately and labelled as such.
- **The shipped threshold was tuned on a different model**: 0.5400 maximises F1 over the ensemble's validation probabilities. The evaluation harness reports the holdout-optimal threshold for the served model as a diagnostic but does not apply it — re-tuning on the holdout would stop the holdout being out-of-sample.
- **No extrapolation outside the training ranges**: measured, not assumed — AUC 0.4924 ± 0.0826 across tenure bands the model was not trained on. `validation.ts` therefore rejects out-of-range input rather than clamping it, so `tenure: 200` is a 400 and not a confident guess.
- **Static model**: Trained once on historical data. No online learning or model updates.
- **Telco-specific**: Churn model only works for telecom customers. Not generalizable to other domains.
- **No drift detection**: Model performance may degrade over time as customer behavior changes. The pieces are in place — every prediction stores its `model_version`, its inputs and its confidence — but nothing compares live score distributions against the holdout.

### Constraints

- **Free-tier LLM**: Groq API has rate limits (30 req/min). Production would need paid tier or self-hosted models.
- **Local Whisper**: Transcription is CPU-bound. GPU acceleration would improve speed 10x.
- **No distributed tracing backend**: every service emits and adopts `X-Request-Id`, so a single trace can be followed across all five by correlation id, but nothing aggregates them. There is no Jaeger, no OTLP collector, and no span hierarchy — reconstructing a cross-service request means grepping five logs for the same id. Earlier revisions of this line claimed only the Enterprise Copilot had authentication, and then that the AI Decision System still had none; both have been true at different times and neither is now. All five require issuer-bound HS256 bearer tokens and enforce the same three-role RBAC table, and the cross-service contract suite asserts in both directions that a token minted by any one of them is rejected by the other four.

---

## 8. Future Improvements

### Scalability
- **Horizontal scaling**: Add Redis-based job distribution for multiple workers
- **Caching layer**: Cache embeddings, LLM responses for repeated queries (Redis)
- **Database sharding**: Partition document_chunks by tenant for multi-tenancy

### Performance
- **GPU acceleration**: Run Whisper on GPU (10x faster transcription)
- **Streaming responses**: Use Server-Sent Events for real-time LLM output
- **Batch processing**: Group similar jobs (e.g., 100 invoices) for parallel LLM calls

### Reliability
- **Dead letter queue**: Move failed jobs to separate queue for manual review
- **Distributed tracing**: Add OpenTelemetry for cross-service request tracking
- **Health checks**: Implement liveness/readiness probes for Kubernetes

### Features
- **Semantic chunking**: Use LLM to identify logical document boundaries
- **Query rewriting**: Expand ambiguous queries before retrieval
- **Agent self-correction**: Retry failed steps with adjusted parameters
- **Multi-language support**: Add translation layer for non-English content
- **Model fine-tuning**: Fine-tune llama-3.3 on domain-specific data

---

## 9. Business & Impact

### Cost Estimation

**What each evaluation run actually cost**, taken from the `request_logs` delta
recorded across the run rather than estimated from token averages:

| Service | Run | Measured cost |
|---------|-----|---------------|
| Enterprise Copilot | full evaluation set | **$0.003563** |
| Planning Agent | full evaluation set (29,118 tokens) | **$0.006644** |
| Multimodal App | full evaluation set (36 graded questions) | **$0.002233** |
| Multimodal App | real end-to-end smoke (yt-dlp → FFmpeg → Whisper) | **$0.000938** |
| Decision System | any number of predictions | **$0** — local model, no API call |
| Injection classifier | per check | ~**$0.000003** |

Spend is attributed per request, per user and per endpoint in `request_logs`, so
these are reconciled figures rather than projections. Whisper runs locally and
has no marginal cost. The Decision System's zero is structural, not a rounding
artefact: it is a dot product over 55 features, measured at **2.3 µs per scoring
call**.

**The caveat that matters more than the numbers**: every model in use must appear
in `COST_PER_1M_TOKENS` (`shared/observability.ts`), or its spend records as `0`
— indistinguishable from a free request.
`enterprise-ai-copilot/src/pricing.test.ts` fails the build if a configured model
is unpriced, which is the only reason the table above can be trusted.

> This section previously projected "$35 / 1k requests" from a table pricing
> GPT-4 Turbo, GPT-3.5 Turbo and the hosted Whisper API — three models this
> platform does not use — and then recommended switching to
> `llama-3.3-70b-versatile` for "$0 / 1k requests". That model has been
> decommissioned by Groq, as this same document states two sections earlier. A
> cost model for models you do not run, optimised by moving to a model that no
> longer exists, is not an estimate.

**Cost optimisation that would actually apply**: cache repeated queries (no
measurement of the hit rate here, so no figure is claimed), and route by task
complexity rather than sending everything to the 120b model. Neither is
implemented.

### Potential Users

- **Internal IT teams**: Automate employee support tickets, invoice processing
- **Customer success**: Predict churn, generate personalized retention offers
- **Sales teams**: Extract insights from call recordings, auto-generate meeting summaries
- **Compliance**: Audit document access, detect policy violations in chat logs

### Market Opportunity

Not estimated here. This is an engineering portfolio, and a market size is only
as good as the report behind it.

> This section previously listed "$10B market by 2027 (Gartner)", "$5B market,
> 25% CAGR (MarketsandMarkets)" and "$3B market, used by 70% of SaaS companies".
> The first two name a research firm without citing a report, and the third names
> nobody at all. None was checked against a source. Attaching an analyst's name
> to a number you have not read is worse than omitting the number, so they are
> omitted.

### Ethical Considerations

**Bias**:
- Churn model trained on historical data may perpetuate existing biases (e.g., penalizing certain demographics)
- Mitigation: Fairness metrics (demographic parity, equalized odds) in training pipeline

**Misuse**:
- RAG system could leak sensitive documents if permissions are misconfigured
- Mitigation: Row-level security in PostgreSQL, audit logs for all document access

**Safety**:
- Agent could execute harmful actions if tools are not sandboxed (e.g., delete database records)
- Mitigation: RBAC enforcement, dry-run mode for testing, human-in-the-loop for critical actions

**Privacy**:
- User conversations stored indefinitely in memory_kv table
- Mitigation: Implement data retention policy (auto-delete after 90 days), GDPR compliance (right to be forgotten)

---

## License

MIT License - See LICENSE file for details

## Contact

For questions or collaboration: [wmull21@gmail.com]

---

**Built with**: TypeScript, Python, PostgreSQL + pgvector, Redis, Docker, Groq,
Whisper, scikit-learn, React

XGBoost, LightGBM and Optuna are also dependencies of `train_model.py`, but they
build the *benchmark* the served model is compared against — no gradient-boosted
model answers a request. Naming XGBoost in a build line while shipping a
logistic regression is the same mislabel this document carried for a long time.
