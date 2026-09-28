import { afterEach, describe, expect, it } from "vitest";
import {
  checkRateLimit,
  securityCheck,
  setRateLimitBackend,
  type RateLimitBackend,
} from "../../shared/security.js";

/**
 * In-process stand-in for Redis that implements the same semantics as the Lua
 * sliding-window script, so the limiter's contract is tested rather than mocked
 * away.
 */
function fakeRedis(): RateLimitBackend {
  const sets = new Map<string, { score: number; member: string }[]>();

  return {
    async eval(_script, keys, args) {
      const [now, window, limit, member] = [
        Number(args[0]),
        Number(args[1]),
        Number(args[2]),
        args[3],
      ];
      const key = keys[0];
      const entries = (sets.get(key) ?? []).filter((entry) => entry.score > now - window);

      if (entries.length >= limit) {
        const oldest = entries.reduce((a, b) => (a.score <= b.score ? a : b));
        sets.set(key, entries);
        return [0, 0, String(oldest.score)];
      }

      entries.push({ score: now, member });
      sets.set(key, entries);
      return [1, limit - entries.length, "0"];
    },
  };
}

function throwingRedis(): RateLimitBackend {
  return {
    async eval() {
      throw new Error("ECONNREFUSED");
    },
  };
}

afterEach(() => {
  setRateLimitBackend(null);
  delete process.env.RATE_LIMIT_FAIL_OPEN;
});

describe("sliding-window rate limiter", () => {
  it("allows requests up to the limit, then blocks with a reset hint", async () => {
    setRateLimitBackend(fakeRedis());
    const limit = 3;

    for (let i = 0; i < limit; i++) {
      const decision = await checkRateLimit("alice", "test-project", limit);
      expect(decision.allowed).toBe(true);
      expect(decision.remaining).toBe(limit - i - 1);
    }

    const blocked = await checkRateLimit("alice", "test-project", limit);
    expect(blocked.allowed).toBe(false);
    expect(blocked.remaining).toBe(0);
    expect(blocked.resetInSeconds).toBeGreaterThan(0);
    expect(blocked.degraded).toBe(false);

    // The window is per user, so a different user is unaffected.
    expect((await checkRateLimit("bob", "test-project", limit)).allowed).toBe(true);
  });

  it("fails closed when the limiter is unreachable", async () => {
    // An unavailable rate limiter must not silently become an unlimited one.
    setRateLimitBackend(throwingRedis());

    const decision = await checkRateLimit("alice", "test-project");
    expect(decision.allowed).toBe(false);
    expect(decision.degraded).toBe(true);

    setRateLimitBackend(throwingRedis());
    const check = await securityCheck("hello", "alice", "test-project", "user", "chat");
    expect(check.passed).toBe(false);
    expect(check.statusCode).toBe(503);
    expect(check.code).toBe("rate_limiter_unavailable");
  });

  it("fails open only when explicitly configured to", async () => {
    process.env.RATE_LIMIT_FAIL_OPEN = "true";
    setRateLimitBackend(throwingRedis());

    const decision = await checkRateLimit("alice", "test-project");
    expect(decision.allowed).toBe(true);
    expect(decision.degraded).toBe(true);
  });
});
