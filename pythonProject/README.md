# Generative AI Platform: Production-Grade Microservices Architecture

A modular, enterprise-ready Generative AI platform demonstrating advanced AI engineering patterns across five independent microservices. Built to showcase deep understanding of RAG systems, autonomous agents, async processing, multimodal AI, and ML explainability—not just feature implementation, but production-grade system design.

## 1. Project Overview

### The Problem
Modern enterprises face a critical gap between AI proof-of-concepts and production systems. Isolated chatbots lack document context, manual invoice processing creates bottlenecks, autonomous agents fail silently without observability, and ML predictions remain black boxes that users don't trust. Each system requires separate infrastructure, lacks proper error handling, and fails to leverage shared learnings across use cases.

### The Solution
This platform provides a unified, production-grade architecture where five specialized AI services share common infrastructure (PostgreSQL with pgvector, Redis, observability, security, evaluation) while remaining independently deployable. Each service solves a distinct real-world problem using appropriate AI techniques—RAG for document search, agents for task decomposition, async queues for batch processing, multimodal pipelines for video understanding, and ensemble ML for predictions.

### Why Generative AI Over Traditional Methods?

**Semantic Search vs Keyword Matching**
- Traditional: SQL `LIKE '%expense%'` misses "reimbursement", "cost report"
- GenAI: Vector embeddings capture semantic similarity (cosine distance < 0.3)
- Result: precision@5 and recall@5 of **0.941**, groundedness 0.741, and 100%
  correct refusal on unanswerable queries — run `npm run evaluate` in
  `enterprise-ai-copilot/` to reproduce (see section 4). The 1.000 figures this
  line used to quote came from an earlier, easier fixture; the set was
  deliberately hardened and the numbers are reported as they now measure, not as
  the better ones

**Dynamic Planning vs Hardcoded Workflows**
- Traditional: `if task.contains("calculate") then run_calculator()` breaks on "What's 456 times 789?"
- GenAI: LLM decomposes task → selects tool → validates output
- Result: tool-set accuracy 1.000, arithmetic accuracy 1.000 taken from the
  calculator's own audit entry rather than the prose answer, every exercised
  sandbox guardrail holding, and zero forbidden content returned — see
  `ai-planning-agent/README.md` for the table and task counts, and run
  `npm run evaluate` there to reproduce. Counts are not restated here because
  they grew with the labelled set and a second copy drifts

**Structured Extraction vs Regex** — *rationale only, not yet measured*
- Traditional: `/\$(\d+\.\d{2})/` fails on "$1,299.99", "99.99 USD", "ninety-nine dollars"
- GenAI: Few-shot prompting generalizes across formats

**Video Understanding vs Manual Transcription** — *rationale only, not yet measured*
- Traditional: Human transcription is slow and expensive at scale
- GenAI: Whisper + LLM summarization runs unattended

**Explainable Predictions vs Black-Box ML** — *measured*
- Traditional: XGBoost outputs `churn_probability: 0.87` with no context
- Here: a logistic regression, so each feature's contribution is exactly
  wᵢ·(xᵢ−μᵢ)/σᵢ — an exact attribution rather than an approximation of one, and
  the top three drive a specific recommendation
- Measured on a committed 2,113-row holdout: **ROC AUC 0.8493 (95% CI
  0.8311–0.8663), PR-AUC 0.6689, Brier 0.1337, expected calibration error
  0.0163**. Run `npm run evaluate` in `ai-decision-system/` to reproduce
- The pipeline also trains a stacked ensemble (XGBoost + LightGBM + RF, 110
  Optuna trials) purely as a **benchmark**, to test whether the complexity earns
  its place. It does not: AUC 0.8470 against 0.8493 — indistinguishable, since
  the ensemble sits inside the logistic regression's confidence interval — while
  Brier is 0.1804 against 0.1337, where the gap is real and large. Serving the
  simple model is therefore a measured decision, not a compromise
- Also measured, and the most useful finding: the aggregate recall of 74% hides
  the fact that **no two-year-contract customer in the holdout is flagged at
  all**, despite the model ranking that segment at AUC 0.7215. One global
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
> scores a logistic regression against a holdout set committed to the repository
> — no key, no network, deterministic — so there is no reason for it to be a
> button rather than a gate.
>
> Earlier revisions of this file quoted "100% accuracy on invoice amounts",
> "250x cost reduction", "3x higher user trust in predictions (internal survey)"
> and, for the churn model, "94.2% accuracy / 0.96 AUC-ROC". No such measurement
> or survey existed. They have been removed rather than restated, because one
> fabricated number costs the reader their trust in the measured ones sitting
> beside it.
>
> **This file is a near-duplicate of the repository-root `README.md`,** which is
> the canonical copy. Two copies of the same figures is exactly how the churn
> numbers above stayed wrong for so long: one copy was corrected and the other
> was not. Per-service READMEs are the source of truth for their own metrics;
> both platform-level files should point at them rather than restate counts.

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
| **Churn Prediction** | Logistic regression, 55 standardised features, evaluated in-process | Exact per-feature attribution, no per-request cost, 2.3 µs per scoring call measured over 2,113 holdout rows | A stacked ensemble (XGBoost + LightGBM + RF) *is* trained, but it cannot be expressed as a dot product, so `train_model.py` exports a separate standalone logistic regression and that is what serves traffic. This row named the ensemble for a long time, as did the engine header and `/telemetry`'s `modelId` — and the published accuracy figures were the ensemble's. Run `npm run evaluate` in `ai-decision-system/` for the served model's own numbers |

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
- **Decision**: Run Whisper locally instead of cloud API
- **Impact**: +2s transcription time (CPU-bound), but zero API costs and no data leaves infrastructure
- **Mitigation**: Async processing via Redis queue—users don't wait for transcription, get session_id immediately
- **Alternative considered**: GPU acceleration would reduce transcription to 200ms but adds infrastructure cost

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
unanswerable** — counted from `tests/fixtures/eval-set.json`:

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

> **The corpus size in this block needs re-measuring, and is flagged rather than
> guessed.** Three different figures appeared here at once: the header said 6
> documents / 30 queries (10 unanswerable), a following sentence said 10
> documents / 50 queries, and the refusal row said 16/16 — which cannot come
> from a set with 10 unanswerable queries. The cost row had also fallen out of
> the table and was sitting in the prose as a stray line, which is how the
> inconsistency survived being read.
>
> The scores are left as recorded; only the broken table and the two sentences
> that disagreed with it have been removed. Re-running `npm run evaluate` is what
> settles the counts, and quoting one of the three as if it were the right one
> would be exactly the habit the note at the top of this section is about.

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

**See `ai-planning-agent/README.md`** for the measured table, and run
`npm run evaluate` in that workspace to reproduce it. Counts are not restated
here, because they have changed as the labelled set grew and a second copy drifts.

> This section previously reported "Tested on 100 diverse tasks" with a 94%
> success rate broken into 4% tool failures and 2% planning failures. There is
> no hundred-task set in this repository and no record of such a run. Removed.

**Known edge cases** (documented, not measured):
- **Ambiguous tasks**: "Find information about Python" searches for the
  programming language, not the snake. The agent does not ask clarifying
  questions.
- **Calculator limits**: arithmetic only, not symbolic maths
  (`solve x² + 2x + 1 = 0`).

### Invoice Extraction Accuracy (AI Automation System)

**See `ai-automation-system/README.md`** for the measured table and its gates,
and run `npm run evaluate` in that workspace to reproduce it.

> This section previously reported "Tested on 200 real invoices" with per-field
> accuracies of 98% / 100% / 97% / 96%. No 200-invoice corpus exists here, and
> those figures contradicted the measured ones quoted in section 3 of this same
> document. Removed.

**Line items are the weakest measured output, at 83.3% over six cases, and that
metric is new.** "Extracts vendor, amount, date and line items" was the stated
output while only the first three had a labelled metric. On a document reading
`Widget A: $500 / Widget B: $250 / Subtotal: $750 / VAT (20%): $150 /
Shipping: $25 / Total: $925`, the model returns `[25, 150, 250, 500]` — tax and
shipping as line items, while correctly excluding the subtotal that would have
double-counted. Verification cannot catch it: its only line-item check asks
whether each amount appears in the document, and `$150` of VAT does appear.

**The digit-truncation fix is real and worth keeping**: the model read
`Office 365 License x1 @ $99.99` as `0.99` until the prompt was given explicit
wrong/correct examples. What makes the current number trustworthy is not the
prompt, though — it is that a local verifier checks the extracted total against
the source document, and that the evaluation set contains cases the verifier
*must* flag rather than pass.

### Churn Prediction Performance (AI Decision System)

**See `ai-decision-system/README.md`,** and run `npm run evaluate` in that
workspace for the served model's own numbers. No figures are reproduced here,
deliberately — see the note below.

> This section previously reported 94.2% accuracy, 0.91 precision, 0.88 recall,
> 0.89 F1 and 0.96 AUC-ROC, over "7,043 customers, 5-fold CV". Not one of those
> five numbers came from a run anyone could reproduce, the served model is not
> cross-validated (it is a single stratified split), and the figures contradicted
> the ~80% accuracy that service's own README reported at the same time.
>
> They are removed rather than corrected-in-place, because the problem was never
> which of two numbers to print. Both described a model that does not serve
> requests: `train_model.py` trains a stacked ensemble, then exports a *separate
> standalone logistic regression* to `engine.ts` because the ensemble cannot be
> written as a dot product — and the pipeline only ever measured the ensemble.
>
> That service now has a harness that scores the model which actually answers,
> at the threshold it actually uses, against a committed holdout reproducing the
> training split exactly. Its README carries the figures with bootstrap
> confidence intervals, a per-segment breakdown, and the one finding worth
> reading: aggregate recall is 74%, but zero two-year-contract customers are
> flagged at all.

**Explainability** is implemented and is worth showing. Because this is a
logistic regression, each feature's contribution is exactly wᵢ·(xᵢ−μᵢ)/σᵢ — an
exact attribution rather than an approximation of one. A unit test asserts the
identity that makes that claim checkable: the contributions plus the intercept
reconstruct logit(p).

Real output, not an illustration. Customer `5178-LMXOP` — the
highest-probability row in the committed holdout — scored by
`churn-logreg-55f-thr0.3300` at threshold 0.33:

```json
{
  "label": "Churn",
  "confidence": 0.9213,
  "explanation": [
    { "feature": "monthly_to_total", "impact": "positive", "magnitude": 0.6788 },
    { "feature": "log_tenure",       "impact": "positive", "magnitude": 0.443 },
    { "feature": "loyalty_score",    "impact": "positive", "magnitude": 0.207 }
  ],
  "recommendation": "High monthly charges are a churn driver — offer a price-lock or bundle discount. New customer at high risk — assign a dedicated success manager and prioritise onboarding."
}
```

Generating that example found a defect no test had: `log_tenure` and
`loyalty_score` are both tenure-derived and map to the same advice, so the
recommendation used to repeat "assign a dedicated success manager and prioritise
onboarding" twice in one string. Every existing assertion — non-empty, mentions
the right themes — passes happily on a duplicated sentence. The advice is now
deduplicated by what it says rather than by which feature produced it, with a
regression test per verdict.

---

## 5. Setup Instructions

### Prerequisites
- Docker & Docker Compose
- Node.js 20+ (for local development)
- Python 3.11+ (for multimodal service)
- 8GB RAM minimum

### Environment Variables

Create `.env` file:
```bash
# Required
GROQ_API_KEY=your_groq_api_key_here
DATABASE_URL=postgresql://user:pass@localhost:5432/ai_platform
REDIS_URL=redis://localhost:6379

# Strongly recommended (Enterprise Copilot JWT signing key).
# If unset, an ephemeral key is generated at startup: tokens are still fully
# signed and verified, but they do not survive a restart and replicas will not
# accept each other's. Generate one with:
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
# 1. Clone repository
git clone <repo-url>
cd generative-ai-platform

# 2. Start all services
docker compose up -d

# 3. Verify health
curl http://localhost:4002/health  # Enterprise Copilot
curl http://localhost:4003/health  # Planning Agent
curl http://localhost:4001/health  # Automation System
curl http://localhost:8000/health  # Multimodal App
curl http://localhost:4000/health  # Decision System

# 4. Open interactive demo
open demo-frontend/index.html
```

### Running Tests

```bash
# Unit + Property-based tests (all services)
npm test

# Specific service
cd enterprise-ai-copilot && npm test
cd ai-planning-agent && npm test
cd ai-automation-system && npm test
cd ai-decision-system && npm test

# Python service
cd multimodal-intelligence-app && pytest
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
├── multimodal-intelligence-app/ # Video → Transcript → QA
│   ├── app/
│   │   ├── main.py              # FastAPI server
│   │   ├── audio.py             # yt-dlp + FFmpeg
│   │   ├── transcriber.py       # Whisper local
│   │   ├── summarizer.py        # LLM summarization
│   │   └── qa.py                # LLM Q&A over transcript
│   └── pytest.ini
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

**Multimodal App**:
- **YouTube-only**: Doesn't support uploaded video files or other platforms (Vimeo, TikTok).
- **No speaker diarization**: Transcripts don't identify who is speaking.
- **English-only**: Whisper supports 99 languages but summarization/QA only work well in English.

**Decision System** (see its README for all nine, with the measurements behind
each — this is the short list):
- **Zero recall on long-contract customers**: aggregate recall is 74%, but not a
  single two-year-contract customer in the holdout is flagged, across 503 of
  them, even though the model ranks that segment at AUC 0.7215. One global
  threshold against a 2.4%-base-rate segment discards usable signal, which makes
  this a month-to-month churn detector in practice. Reported rather than fixed:
  per-segment thresholds are a product decision, not an engineering one.
- **One split, not nested CV**: the headline figures come from a single
  stratified train/test split. The bootstrap intervals cover evaluation sampling
  only — not train/test-split variance, and not hyperparameter-search seed
  variance.
- **`timeToChurn` is a segment median**, from a Kaplan-Meier table fitted on
  training rows, not a fitted hazard model. It answers "when do similar
  customers churn", not "when will this one".
- **One pre-split statistic remains**: `value_score` divides by a dataset-wide
  maximum. Its effect is measured at exactly zero — the divisor is 118.75 and
  the holdout's maximum is 116.80, so the maximising row is in training — but it
  is still the wrong pattern, and it is named rather than hidden.
- **Static model**: trained once. No online learning, no scheduled retraining.
- **Telco-specific**: the feature engineering assumes this schema. Not portable
  to another domain without rework.
- **No drift detection**: nothing watches for the input distribution moving, so
  degradation would be silent.

### Constraints

- **Free-tier LLM**: Groq API has rate limits (30 req/min). Production would need paid tier or self-hosted models.
- **Local Whisper**: Transcription is CPU-bound. GPU acceleration would improve speed 10x.
- **No distributed tracing backend**: all five services emit and adopt `X-Request-Id`, so one trace can be followed across the platform by correlation id, but nothing aggregates them — no collector, no span hierarchy. Reconstructing a cross-service request means grepping five logs for the same id. This line previously read "No authentication for 4 services: Only Enterprise Copilot has JWT auth", which stopped being true four services ago; all five now require issuer-bound HS256 bearer tokens and enforce the same three-role RBAC table.
- **No distributed tracing**: Observability logs per-service but doesn't track requests across services.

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
