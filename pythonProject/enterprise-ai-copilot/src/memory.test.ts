import { describe, expect, it } from "vitest";
import { InMemoryKVStore, MAX_INTERACTIONS, MemoryStore } from "./memory.js";

const newStore = (): MemoryStore => new MemoryStore(new InMemoryKVStore());

describe("MemoryStore", () => {
  it("round-trips a memory record and reports absence as null", async () => {
    const store = newStore();
    expect(await store.getMemory("nobody")).toBeNull();

    await store.setMemory("alice", {
      userId: "alice",
      role: "admin",
      preferences: { theme: "dark" },
      recentInteractions: ["hello"],
    });

    expect(await store.getMemory("alice")).toEqual({
      userId: "alice",
      role: "admin",
      preferences: { theme: "dark" },
      recentInteractions: ["hello"],
    });
  });

  it("retains only the most recent interactions, oldest first", async () => {
    const store = newStore();
    for (let i = 0; i < MAX_INTERACTIONS + 5; i++) {
      await store.appendInteraction("alice", `question ${i}`);
    }

    const memory = await store.getMemory("alice");
    expect(memory?.recentInteractions).toHaveLength(MAX_INTERACTIONS);
    // The window slides: the earliest questions are gone, the latest is last.
    expect(memory?.recentInteractions[0]).toBe("question 5");
    expect(memory?.recentInteractions.at(-1)).toBe(`question ${MAX_INTERACTIONS + 4}`);
  });

  it("isolates users and clears a single user completely", async () => {
    const store = newStore();
    await store.appendInteraction("alice", "alice question");
    await store.appendInteraction("bob", "bob question");

    await store.clearMemory("alice");

    expect(await store.getMemory("alice")).toBeNull();
    // Clearing one user must not disturb another's record.
    expect((await store.getMemory("bob"))?.recentInteractions).toEqual(["bob question"]);
  });
});
