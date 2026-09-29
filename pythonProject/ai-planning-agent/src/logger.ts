import type { LogEntry, Logger } from "./types.js";

/**
 * Per-run audit trail.
 *
 * One instance per run, not a shared singleton: the entries are returned to the
 * caller and persisted as that run's record, so a shared logger would leak one
 * user's task and tool output into another user's response.
 */
export class InMemoryLogger implements Logger {
  private readonly entries: LogEntry[] = [];

  log(entry: Omit<LogEntry, "timestamp">): void {
    this.entries.push({ ...entry, timestamp: new Date().toISOString() });
  }

  /**
   * Returns a copy. Handing out the live array would let a caller mutate the
   * audit trail after the fact.
   */
  getEntries(): LogEntry[] {
    return [...this.entries];
  }
}
