/**
 * Entry point: wiring and lifecycle.
 *
 * Everything the agent needs is constructed here and injected, so no module
 * reaches for a global. The previous version built an agent and started an HTTP
 * listener as import side effects, which made the wiring impossible to exercise
 * from a test — importing the module bound a port.
 */

import { PlanningAgent } from "./agent.js";
import { ToolExecutor } from "./executor.js";
import { InMemoryLogger } from "./logger.js";
import { LLMPlanner } from "./planner.js";
import { createAgentServer, RunTracker } from "./server.js";
import { InMemoryToolRegistry } from "./toolRegistry.js";
import { calculatorTool } from "./tools/calculator.js";
import { httpApiTool } from "./tools/httpApi.js";
import { searchTool } from "./tools/search.js";
import { DEFAULT_MODEL } from "./groq.js";
import { closeDb, initDb } from "../../shared/db.js";
import { savePromptVersion, selectModel } from "../../shared/llmops.js";
import type { AgentResult, ToolRegistry } from "./types.js";

const PROJECT = "ai-planning-agent";
const DEFAULT_SHUTDOWN_GRACE_MS = 30_000;
const HARD_EXIT_MARGIN_MS = 5_000;

/** Drain budget; `SHUTDOWN_GRACE_MS` overrides, to match the orchestrator's stop timeout. */
const graceMs =
  Number.parseInt(process.env.SHUTDOWN_GRACE_MS ?? "", 10) || DEFAULT_SHUTDOWN_GRACE_MS;

function buildRegistry(): ToolRegistry {
  const registry = new InMemoryToolRegistry();
  registry.register(searchTool);
  registry.register(calculatorTool);
  registry.register(httpApiTool);
  return registry;
}

/**
 * One agent per run.
 *
 * The logger accumulates that run's audit trail and is returned to the caller,
 * so sharing an instance across requests would leak one user's task and tool
 * output into another user's response.
 */
function runAgent(apiKey: string, task: string, model: string): Promise<AgentResult> {
  const logger = new InMemoryLogger();
  const planner = new LLMPlanner(apiKey, { model });
  const executor = new ToolExecutor(buildRegistry(), logger);
  return new PlanningAgent(planner, executor, logger).run(task);
}

async function main(): Promise<void> {
  const apiKey = process.env.GROQ_API_KEY ?? "";
  const port = Number.parseInt(process.env.PORT ?? "4003", 10);

  // Fail fast and name every missing variable at once, rather than surfacing
  // them one restart at a time.
  const missing = [
    ["GROQ_API_KEY", apiKey],
    ["DATABASE_URL", process.env.DATABASE_URL],
  ].filter(([, value]) => !value);
  if (missing.length > 0) {
    console.error(
      `[${PROJECT}] FATAL: missing required environment variables: ` +
        missing.map(([name]) => name).join(", "),
    );
    process.exit(1);
  }

  if (!process.env.JWT_SECRET) {
    console.warn(
      `[${PROJECT}] JWT_SECRET is not set — an ephemeral signing key will be generated. ` +
        `Tokens stay signed and verified, but they do not survive a restart and replicas ` +
        `will not accept each other's.`,
    );
  }
  if (!process.env.TAVILY_API_KEY) {
    console.warn(
      `[${PROJECT}] TAVILY_API_KEY is not set — search falls back to DuckDuckGo's Instant ` +
        `Answer API, which returns markedly thinner results.`,
    );
  }

  await initDb();

  const registry = buildRegistry();
  const tracker = new RunTracker();
  const server = createAgentServer(
    {
      runAgent: (task, model) => runAgent(apiKey, task, model),
      toolNames: () => registry.names(),
    },
    tracker,
  );

  server.listen(port, () => {
    console.log(`[${PROJECT}] listening on port ${port}`);
    console.log(
      `[${PROJECT}] planner default ${DEFAULT_MODEL}; routing ` +
        `low=${selectModel("low")} medium=${selectModel("medium")} high=${selectModel("high")}`,
    );
  });

  // Recorded for the observability dashboard. Non-fatal: the service is useful
  // without prompt-version history.
  savePromptVersion(
    PROJECT,
    "task-planner",
    "See src/planner.ts SYSTEM_PROMPT — decomposes a task into validated tool steps.",
    DEFAULT_MODEL,
  ).catch((error: Error) => console.warn(`[llmops] Could not save prompt version:`, error.message));

  /**
   * Stop accepting runs, let in-flight ones write their final audit record, then
   * close the pool. A run can hold several tool calls and a planner call, so it
   * can outlast a short grace period; the budget is SHUTDOWN_GRACE_MS (default
   * 30s) for the drain, with a hard exit a few seconds after it as a backstop.
   * Closing the pool while a run's final update is pending would drop that row.
   */
  const shutdown = (signal: string): void => {
    console.log(`[${PROJECT}] ${signal} received, shutting down`);
    const force = setTimeout(() => {
      console.error(`[${PROJECT}] shutdown timed out after ${graceMs}ms, exiting`);
      process.exit(1);
    }, graceMs + HARD_EXIT_MARGIN_MS);
    force.unref();

    // Stops new connections; open keep-alive sockets are dealt with by the drain
    // refusing new runs with 503.
    const closed = new Promise<void>((resolve) => server.close(() => resolve()));
    void tracker
      .drain(graceMs)
      .then(async ({ abandoned }) => {
        if (abandoned > 0) {
          console.error(
            `[${PROJECT}] ${abandoned} run(s) still running at shutdown, marked failed`,
          );
        }
        // A finished run still has to write its response; give the listener a
        // moment to flush before the process goes away.
        await Promise.race([closed, new Promise((resolve) => setTimeout(resolve, 2_000))]);
        return closeDb();
      })
      .then(
        () => process.exit(0),
        () => process.exit(1),
      );
  };

  process.on("SIGTERM", () => shutdown("SIGTERM"));
  process.on("SIGINT", () => shutdown("SIGINT"));
}

main().catch((error: Error) => {
  console.error(`[${PROJECT}] FATAL: failed to start:`, error.message);
  process.exit(1);
});
