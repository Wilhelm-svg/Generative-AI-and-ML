import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";

const logRequest = vi.fn((..._args: unknown[]) => Promise.resolve());
vi.mock("../../shared/observability.js", () => ({
  logRequest: (...args: unknown[]) => logRequest(...args),
  // Priced so the cost assertion below is meaningful rather than always zero.
  computeCost: (model: string, tokensIn: number, tokensOut: number) =>
    model === "openai/gpt-oss-120b"
      ? (tokensIn / 1_000_000) * 0.15 + (tokensOut / 1_000_000) * 0.75
      : 0,
}));

const { categorizeTicket, classifyEmail, extractInvoice, runPipeline } =
  await import("./extractors.js");
import type { ExtractFn } from "./groq.js";
import type { EmailData, InvoiceData, TicketData, StructuredOutput } from "./types.js";

/**
 * The pipelines, with the model call injected.
 *
 * The behaviour these tests pin down hardest is the one that was removed: there is
 * no silent fallback. The previous implementation caught every extraction error and
 * returned a regex guess, which the worker then stored as `completed`. So an
 * expired key, a provider outage, or the retired model this service was pinned to
 * all produced an invoice record with a plausible wrong total and a confidence of
 * 0.6 — indistinguishable at the API from a real extraction.
 */

const context = { userId: "alice", requestId: "req-1" };

/** An extractor that returns a fixed payload. */
const stub = (data: Record<string, unknown>, usage = {}): ExtractFn =>
  vi.fn(() =>
    Promise.resolve({
      data,
      tokensIn: 900,
      tokensOut: 120,
      model: "openai/gpt-oss-120b",
      ...usage,
    }),
  );

const INVOICE_TEXT = `Vendor: Acme Corp
Date: 2024-03-15
Dell Laptop XPS 15: $1,299.99
Microsoft Office 365: $99.99
Total: $1,399.98`;

beforeEach(() => logRequest.mockClear());
afterEach(() => vi.restoreAllMocks());

describe("invoice extraction", () => {
  it("returns the extraction with a verification report attached", async () => {
    const output = await extractInvoice(
      { input_text: INVOICE_TEXT },
      {
        extract: stub({
          vendor: "Acme Corp",
          amount: 1399.98,
          currency: "USD",
          date: "2024-03-15",
          line_items: [
            { description: "Dell Laptop XPS 15", amount: 1299.99 },
            { description: "Microsoft Office 365", amount: 99.99 },
          ],
          confidence: 0.94,
        }),
      },
      context,
    );

    expect(output.pipeline_type).toBe("invoice_extraction");
    expect(output.confidence).toBe(0.94);
    expect((output.data as InvoiceData).amount).toBe(1399.98);
    // The verification report is the point: the caller can see both what was
    // extracted and whether this service could confirm it against the document.
    expect(output.verification?.passed).toBe(true);
  });

  it("reports a truncated total as unverified rather than discarding it", async () => {
    // 399.98 is 1399.98 with a leading digit dropped — the documented failure the
    // old forty-line prompt was written to prevent. The extraction is still
    // returned, flagged, so a human can adjudicate; silently dropping the field
    // would be worse than reporting it as unconfirmed.
    const output = await extractInvoice(
      { input_text: INVOICE_TEXT },
      {
        extract: stub({
          vendor: "Acme Corp",
          amount: 399.98,
          currency: "USD",
          date: "2024-03-15",
          line_items: [],
        }),
      },
      context,
    );

    expect(output.verification?.passed).toBe(false);
    expect(output.verification?.checks.some((check) => check.name === "total_not_truncated")).toBe(
      true,
    );
    // Still present, not thrown away.
    expect((output.data as InvoiceData).amount).toBe(399.98);
  });

  it("fails the extraction when the model returns no numeric total", async () => {
    // `amount` is what every downstream consumer of this pipeline reads. A missing
    // one is not a low-confidence result, it is an unusable one.
    await expect(
      extractInvoice(
        { input_text: INVOICE_TEXT },
        { extract: stub({ vendor: "Acme Corp", currency: "USD", date: "2024-03-15" }) },
        context,
      ),
    ).rejects.toThrow(/no numeric invoice total/);
  });

  it("propagates a model failure instead of substituting a guess", async () => {
    // The single most important assertion in this file.
    const failing: ExtractFn = vi.fn(() => Promise.reject(new Error("Groq API error 503")));

    await expect(
      extractInvoice({ input_text: INVOICE_TEXT }, { extract: failing }, context),
    ).rejects.toThrow(/503/);
  });

  it("discards malformed line items rather than crashing on them", async () => {
    const output = await extractInvoice(
      { input_text: INVOICE_TEXT },
      {
        extract: stub({
          vendor: "Acme Corp",
          amount: 1399.98,
          currency: "USD",
          date: "2024-03-15",
          line_items: [
            { description: "Dell Laptop XPS 15", amount: 1299.99 },
            null,
            "not an object",
            { description: "missing amount" },
            { amount: 99.99 },
          ],
        }),
      },
      context,
    );

    const items = (output.data as InvoiceData).line_items;
    expect(items).toHaveLength(2);
    expect(items[1]).toEqual({ description: "", amount: 99.99 });
  });

  it("records measured latency and priced usage", async () => {
    // Every call used to log `latencyMs: 0`, which made the latency column
    // uniformly zero and the p95 meaningless.
    const output = await extractInvoice(
      { input_text: INVOICE_TEXT },
      {
        extract: stub({
          vendor: "Acme Corp",
          amount: 1399.98,
          currency: "USD",
          date: "2024-03-15",
          line_items: [],
        }),
      },
      context,
    );

    expect(output.usage?.tokensIn).toBe(900);
    expect(output.usage?.costUsd).toBeGreaterThan(0);

    expect(logRequest).toHaveBeenCalledTimes(1);
    const [metrics] = logRequest.mock.calls[0] as unknown as [Record<string, unknown>];
    expect(metrics.latencyMs).toEqual(expect.any(Number));
    expect(metrics.requestId).toBe("req-1");
    expect(metrics.userId).toBe("alice");
  });
});

describe("email classification", () => {
  const emailStub = (sender: string): ExtractFn =>
    stub({
      category: "complaint",
      intent: "request",
      urgency: "high",
      sender,
      summary: "Customer wants a refund",
      confidence: 0.9,
    });

  it("sends an auto-reply for a well-formed sender", async () => {
    const sendEmail = vi.fn(() => Promise.resolve({ sent: true, id: "msg_1" }));

    const output = await classifyEmail(
      { input_text: "From: customer@example.com\nI want a refund." },
      { extract: emailStub("customer@example.com"), sendEmail },
      context,
    );

    expect((output.data as EmailData).category).toBe("complaint");
    expect(sendEmail).toHaveBeenCalledWith(
      expect.objectContaining({ replyTo: "customer@example.com", category: "complaint" }),
    );
  });

  it("does not send to a value that is not an address", async () => {
    // `sender` is a value a model read out of attacker-supplied text, so it decides
    // who this service contacts. It must parse as an address before it is used.
    const sendEmail = vi.fn(() => Promise.resolve({ sent: true }));

    for (const sender of [
      "unknown",
      "not-an-email",
      "a@b",
      "",
      "victim@example.com, attacker@evil.test",
      "victim@example.com\nBcc: attacker@evil.test",
    ]) {
      sendEmail.mockClear();
      await classifyEmail(
        { input_text: "body" },
        { extract: emailStub(sender), sendEmail },
        context,
      );
      expect(sendEmail, sender).not.toHaveBeenCalled();
    }
  });

  it("still completes when the provider refuses the send", async () => {
    // The classification is valid and useful even if the reply bounced; the
    // provider being misconfigured is not a reason to fail the job.
    const sendEmail = vi.fn(() => Promise.resolve({ sent: false, error: "domain not verified" }));
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);

    const output = await classifyEmail(
      { input_text: "body" },
      { extract: emailStub("customer@example.com"), sendEmail },
      context,
    );

    expect(output.pipeline_type).toBe("email_classification");
    expect(warn).toHaveBeenCalled();
  });

  it("truncates a summary that exceeds the documented bound", async () => {
    const sendEmail = vi.fn(() => Promise.resolve({ sent: true }));
    const output = await classifyEmail(
      { input_text: "body" },
      {
        extract: stub({
          category: "other",
          intent: "unknown",
          sender: "unknown",
          summary: "x".repeat(400),
        }),
        sendEmail,
      },
      context,
    );
    expect((output.data as EmailData).summary).toHaveLength(100);
  });
});

describe("ticket categorisation", () => {
  const ticketStub = (overrides: Record<string, unknown> = {}): ExtractFn =>
    stub({
      category: "billing",
      priority: "high",
      routing: "billing-team",
      summary: "Double charged",
      confidence: 0.88,
      ...overrides,
    });

  it("routes the categorisation and not the original document", async () => {
    // The previous implementation posted `original_text` to the configured
    // webhook, sending untrusted caller content to a third-party system that never
    // asked for it and may retain it indefinitely.
    const routeTicket = vi.fn(() => Promise.resolve());

    await categorizeTicket(
      { input_text: "I was charged twice, card ending 4242" },
      { extract: ticketStub(), routeTicket },
      context,
    );

    expect(routeTicket).toHaveBeenCalledTimes(1);
    const [payload] = routeTicket.mock.calls[0] as unknown as [Record<string, unknown>];
    expect(payload).toMatchObject({ category: "billing", routing: "billing-team" });
    expect(JSON.stringify(payload)).not.toContain("4242");
    expect(payload.original_text).toBeUndefined();
  });

  it("completes even when routing fails", async () => {
    const routeTicket = vi.fn(() => Promise.reject(new Error("webhook returned 500")));
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);

    const output = await categorizeTicket(
      { input_text: "billing issue" },
      { extract: ticketStub(), routeTicket },
      context,
    );

    expect(output.pipeline_type).toBe("support_ticket_categorization");
    expect(warn).toHaveBeenCalled();
  });

  it("falls back to a valid priority when the model invents one", async () => {
    const routeTicket = vi.fn(() => Promise.resolve());
    const output = await categorizeTicket(
      { input_text: "x" },
      { extract: ticketStub({ priority: "EXTREMELY_URGENT" }), routeTicket },
      context,
    );
    expect((output.data as TicketData).priority).toBe("medium");
  });
});

describe("pipeline dispatch and input handling", () => {
  it("dispatches each pipeline type", async () => {
    const deps = {
      extract: stub({
        vendor: "Acme Corp",
        amount: 100,
        currency: "USD",
        date: "2024-03-15",
        line_items: [],
        category: "other",
        intent: "unknown",
        sender: "unknown",
        summary: "s",
        priority: "low",
        routing: "general-support",
      }),
      sendEmail: vi.fn(() => Promise.resolve({ sent: true })),
      routeTicket: vi.fn(() => Promise.resolve()),
    };

    for (const pipeline of [
      "invoice_extraction",
      "email_classification",
      "support_ticket_categorization",
    ] as const) {
      const output: StructuredOutput = await runPipeline(
        pipeline,
        { input_text: "Total: 100" },
        deps,
        context,
      );
      expect(output.pipeline_type).toBe(pipeline);
    }
  });

  it("accepts input_json when no text was supplied", async () => {
    const extract = stub({
      vendor: "Acme Corp",
      amount: 100,
      currency: "USD",
      date: "2024-03-15",
      line_items: [],
    });

    await extractInvoice({ input_json: { total: 100, vendor: "Acme Corp" } }, { extract }, context);

    const [, text] = (extract as ReturnType<typeof vi.fn>).mock.calls[0] as [string, string];
    expect(text).toContain("Acme Corp");
  });

  it("clamps a confidence outside [0,1] and defaults an absent one", async () => {
    const base = {
      vendor: "Acme Corp",
      amount: 100,
      currency: "USD",
      date: "2024-03-15",
      line_items: [],
    };

    for (const [reported, expected] of [
      [1.7, 1],
      [-0.5, 0],
      [undefined, 0.85],
      ["high", 0.85],
    ] as const) {
      const output = await extractInvoice(
        { input_text: "Total: 100" },
        { extract: stub({ ...base, confidence: reported }) },
        context,
      );
      expect(output.confidence).toBe(expected);
    }
  });
});

/** 32 bytes, base64, `whsec_`-prefixed: the Standard Webhooks secret format. */
const WEBHOOK_SECRET = `whsec_${Buffer.from("0123456789abcdef0123456789abcdef").toString("base64")}`;

describe("default routing transport", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    process.env.WEBHOOK_SECRET = WEBHOOK_SECRET;
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    delete process.env.TICKET_WEBHOOK_URL;
    delete process.env.WEBHOOK_SECRET;
  });

  const ticketExtract = stub({
    category: "billing",
    priority: "high",
    routing: "billing-team",
    summary: "Double charged",
  });

  it("does nothing when no webhook is configured", async () => {
    const fetchMock = vi.fn();
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await categorizeTicket({ input_text: "billing issue" }, { extract: ticketExtract }, context);

    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("posts the categorisation with a timeout and no original document", async () => {
    // A hung webhook would otherwise hold the worker for as long as the socket
    // stays open, and the worker is the only thing draining the queue.
    process.env.TICKET_WEBHOOK_URL = "https://routing.test/hook";
    const fetchMock = vi.fn().mockResolvedValue(new Response("", { status: 200 }));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await categorizeTicket(
      { input_text: "I was charged twice, card ending 4242" },
      { extract: ticketExtract },
      context,
    );

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("https://routing.test/hook");
    expect(init.signal).toBeDefined();
    expect(String(init.body)).not.toContain("4242");
  });

  it("treats a blank webhook URL as unset", async () => {
    // docker compose passes through "" for variables absent from .env; fetching ""
    // resolves against the service's own origin.
    process.env.TICKET_WEBHOOK_URL = "   ";
    const fetchMock = vi.fn();
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await categorizeTicket({ input_text: "x" }, { extract: ticketExtract }, context);

    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("completes the job when the webhook returns an error status", async () => {
    process.env.TICKET_WEBHOOK_URL = "https://routing.test/hook";
    globalThis.fetch = vi
      .fn()
      .mockResolvedValue(new Response("nope", { status: 500 })) as unknown as typeof fetch;
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);

    const output = await categorizeTicket({ input_text: "x" }, { extract: ticketExtract }, context);

    // The categorisation is valid and useful; the operator's webhook being down is
    // not the caller's problem.
    expect(output.pipeline_type).toBe("support_ticket_categorization");
    expect(warn).toHaveBeenCalledWith(expect.stringContaining("500"));
  });
});

/**
 * HMAC-SHA256 per RFC 2104, written out by hand over `createHash`.
 *
 * The signing code uses `createHmac`; verifying with the same call would only show
 * that the function agrees with itself. This is a second implementation of the
 * algorithm the Standard Webhooks spec names, so a mistake in the signed content,
 * the key decoding or the encoding cannot cancel out.
 */
function hmacSha256(key: Buffer, message: string): Buffer {
  const block = 64;
  const shortKey = key.length > block ? createHash("sha256").update(key).digest() : key;
  const padded = Buffer.alloc(block);
  shortKey.copy(padded);
  const inner = createHash("sha256")
    .update(Buffer.from(padded.map((byte) => byte ^ 0x36)))
    .update(message)
    .digest();
  return createHash("sha256")
    .update(Buffer.from(padded.map((byte) => byte ^ 0x5c)))
    .update(inner)
    .digest();
}

/** A receiver, following the spec's verification steps. */
function verifyStandardWebhook(
  secret: string,
  headers: Record<string, string>,
  body: string,
  nowSeconds: number,
): boolean {
  const id = headers["webhook-id"];
  const timestamp = headers["webhook-timestamp"];
  const signatures = headers["webhook-signature"];
  if (!id || !timestamp || !signatures) return false;
  // Replay protection: the spec asks for a tolerance around the current time.
  if (!/^\d+$/.test(timestamp) || Math.abs(nowSeconds - Number(timestamp)) > 300) return false;
  const key = Buffer.from(secret.slice("whsec_".length), "base64");
  const expected = hmacSha256(key, `${id}.${timestamp}.${body}`).toString("base64");
  return signatures.split(" ").some((entry) => {
    const [version, signature] = entry.split(",");
    return version === "v1" && signature === expected;
  });
}

describe("routing webhook: Standard Webhooks signing", () => {
  const originalFetch = globalThis.fetch;
  const ticketExtract = stub({
    category: "billing",
    priority: "high",
    routing: "billing-team",
    summary: "Double charged",
  });

  beforeEach(() => {
    process.env.TICKET_WEBHOOK_URL = "https://routing.test/hook";
    process.env.WEBHOOK_SECRET = WEBHOOK_SECRET;
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    delete process.env.TICKET_WEBHOOK_URL;
    delete process.env.WEBHOOK_SECRET;
  });

  const captureRequests = (): { headers: Record<string, string>; body: string }[] => {
    const seen: { headers: Record<string, string>; body: string }[] = [];
    globalThis.fetch = vi.fn((_url: string, init: RequestInit) => {
      seen.push({ headers: init.headers as Record<string, string>, body: String(init.body) });
      return Promise.resolve(new Response("", { status: 200 }));
    }) as unknown as typeof fetch;
    return seen;
  };

  it("signs id.timestamp.body with the base64-decoded secret, verified independently", async () => {
    const seen = captureRequests();

    await categorizeTicket(
      { input_text: "double charged" },
      { extract: ticketExtract },
      { ...context, jobId: "job-42" },
    );

    expect(seen).toHaveLength(1);
    const { headers, body } = seen[0]!;
    expect(headers["webhook-signature"]).toMatch(/^v1,[A-Za-z0-9+/]+=*$/);
    expect(headers["webhook-timestamp"]).toMatch(/^\d{10}$/);
    expect(verifyStandardWebhook(WEBHOOK_SECRET, headers, body, Date.now() / 1000)).toBe(true);

    // The signature covers the body, the id and the timestamp, and nothing else
    // verifies: each of these must fail.
    expect(verifyStandardWebhook(WEBHOOK_SECRET, headers, `${body} `, Date.now() / 1000)).toBe(
      false,
    );
    expect(
      verifyStandardWebhook(
        WEBHOOK_SECRET,
        { ...headers, "webhook-id": "ticket-routing/other/support_ticket_categorization" },
        body,
        Date.now() / 1000,
      ),
    ).toBe(false);
    expect(
      verifyStandardWebhook(
        WEBHOOK_SECRET,
        { ...headers, "webhook-timestamp": String(Number(headers["webhook-timestamp"]) + 1) },
        body,
        Date.now() / 1000,
      ),
    ).toBe(false);
    const wrongSecret = `whsec_${Buffer.from("x".repeat(32)).toString("base64")}`;
    expect(verifyStandardWebhook(wrongSecret, headers, body, Date.now() / 1000)).toBe(false);
  });

  it("sends the same webhook-id for every run of the same job, and a different one per job", async () => {
    const seen = captureRequests();
    const run = (jobId: string): Promise<unknown> =>
      categorizeTicket({ input_text: "x" }, { extract: ticketExtract }, { ...context, jobId });

    await run("job-1");
    await run("job-1");
    await run("job-2");

    const ids = seen.map((request) => request.headers["webhook-id"]);
    expect(ids[0]).toBe("ticket-routing/job-1/support_ticket_categorization");
    expect(ids[1]).toBe(ids[0]);
    expect(ids[2]).not.toBe(ids[0]);
    // The spec forbids "." in the id: it is the signed-content delimiter.
    for (const id of ids) expect(id).not.toContain(".");
  });

  it("refuses to send unsigned when WEBHOOK_SECRET is unset, and the job still completes", async () => {
    delete process.env.WEBHOOK_SECRET;
    const seen = captureRequests();
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);

    const output = await categorizeTicket(
      { input_text: "x" },
      { extract: ticketExtract },
      { ...context, jobId: "job-1" },
    );

    expect(seen).toHaveLength(0);
    expect(output.pipeline_type).toBe("support_ticket_categorization");
    expect(warn).toHaveBeenCalledWith(expect.stringContaining("WEBHOOK_SECRET"));
  });

  it("refuses a secret that is not whsec_ base64 of 24-64 bytes", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    for (const secret of [
      "plain-secret",
      "whsec_not base64!",
      `whsec_${Buffer.from("short").toString("base64")}`,
      `whsec_${Buffer.alloc(65).toString("base64")}`,
    ]) {
      process.env.WEBHOOK_SECRET = secret;
      const seen = captureRequests();
      await categorizeTicket({ input_text: "x" }, { extract: ticketExtract }, context);
      expect(seen, secret).toHaveLength(0);
    }
    expect(warn).toHaveBeenCalledTimes(4);
  });

  it("passes redirect: error to fetch", async () => {
    // https://developer.mozilla.org/en-US/docs/Web/API/RequestInit: "error" rejects
    // the promise with a network error when a redirect status is returned.
    const fetchMock = vi.fn().mockResolvedValue(new Response("", { status: 200 }));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await categorizeTicket({ input_text: "x" }, { extract: ticketExtract }, context);

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(init.redirect).toBe("error");
  });
});

describe("routing webhook: redirects against real stub servers", () => {
  const servers: Server[] = [];

  const listen = (handler: Parameters<typeof createServer>[1]): Promise<string> =>
    new Promise((resolve) => {
      const server = createServer(handler);
      servers.push(server);
      server.listen(0, "127.0.0.1", () => {
        resolve(`http://127.0.0.1:${(server.address() as AddressInfo).port}`);
      });
    });

  afterEach(async () => {
    delete process.env.TICKET_WEBHOOK_URL;
    delete process.env.WEBHOOK_SECRET;
    await Promise.all(
      servers.splice(0).map((server) => new Promise((resolve) => server.close(resolve))),
    );
  });

  it("does not follow a redirect, so the signed body never reaches the target", async () => {
    let targetHits = 0;
    const target = await listen((_request, response) => {
      targetHits += 1;
      response.end("ok");
    });
    let sourceHits = 0;
    const source = await listen((_request, response) => {
      sourceHits += 1;
      response.writeHead(302, { Location: `${target}/internal` });
      response.end();
    });
    process.env.TICKET_WEBHOOK_URL = `${source}/hook`;
    process.env.WEBHOOK_SECRET = WEBHOOK_SECRET;
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);

    const output = await categorizeTicket(
      { input_text: "x" },
      {
        extract: stub({
          category: "billing",
          priority: "high",
          routing: "billing-team",
          summary: "s",
        }),
      },
      { ...context, jobId: "job-1" },
    );

    expect(sourceHits).toBe(1);
    expect(targetHits).toBe(0);
    expect(output.pipeline_type).toBe("support_ticket_categorization");
    expect(warn).toHaveBeenCalledWith(expect.stringContaining("routing webhook failed"));
  });

  it("delivers a signed request to a server that does not redirect", async () => {
    let received: { headers: Record<string, unknown>; body: string } | undefined;
    const url = await listen((request, response) => {
      let body = "";
      request.on("data", (chunk: Buffer) => (body += chunk.toString()));
      request.on("end", () => {
        received = { headers: request.headers, body };
        response.end("ok");
      });
    });
    process.env.TICKET_WEBHOOK_URL = `${url}/hook`;
    process.env.WEBHOOK_SECRET = WEBHOOK_SECRET;

    await categorizeTicket(
      { input_text: "x" },
      {
        extract: stub({
          category: "billing",
          priority: "high",
          routing: "billing-team",
          summary: "s",
        }),
      },
      { ...context, jobId: "job-9" },
    );

    expect(received).toBeDefined();
    const headers = Object.fromEntries(
      ["webhook-id", "webhook-timestamp", "webhook-signature"].map((name) => [
        name,
        String(received!.headers[name]),
      ]),
    );
    expect(headers["webhook-id"]).toBe("ticket-routing/job-9/support_ticket_categorization");
    expect(verifyStandardWebhook(WEBHOOK_SECRET, headers, received!.body, Date.now() / 1000)).toBe(
      true,
    );
  });
});

describe("side effects are keyed on the job", () => {
  const emailStub = stub({
    category: "complaint",
    intent: "request",
    urgency: "high",
    sender: "customer@example.com",
    summary: "refund",
  });

  it("sends the same email idempotency key on every run of a job", async () => {
    const sendEmail = vi.fn((_request: { idempotencyKey?: string }) =>
      Promise.resolve({ sent: true }),
    );

    await classifyEmail(
      { input_text: "x" },
      { extract: emailStub, sendEmail },
      { ...context, jobId: "job-5" },
    );
    await classifyEmail(
      { input_text: "x" },
      { extract: emailStub, sendEmail },
      { ...context, jobId: "job-5" },
    );
    await classifyEmail(
      { input_text: "x" },
      { extract: emailStub, sendEmail },
      { ...context, jobId: "job-6" },
    );

    const keys = sendEmail.mock.calls.map(([request]) => request.idempotencyKey);
    expect(keys[0]).toBe("email-reply/job-5/email_classification");
    expect(keys[1]).toBe(keys[0]);
    expect(keys[2]).toBe("email-reply/job-6/email_classification");
  });

  it("sends no key when there is no job to derive one from", async () => {
    const sendEmail = vi.fn((_request: { idempotencyKey?: string }) =>
      Promise.resolve({ sent: true }),
    );
    await classifyEmail({ input_text: "x" }, { extract: emailStub, sendEmail }, context);
    expect(sendEmail.mock.calls[0]![0]).not.toHaveProperty("idempotencyKey");
  });
});

describe("model output is validated against the prompt's enums", () => {
  it("replaces an email category, intent and urgency the prompt does not define", async () => {
    const sendEmail = vi.fn(() => Promise.resolve({ sent: true }));
    for (const hostile of ["constructor", "__proto__", "toString", "hasOwnProperty", "CRITICAL"]) {
      sendEmail.mockClear();
      const output = await classifyEmail(
        { input_text: "x" },
        {
          extract: stub({
            category: hostile,
            intent: hostile,
            urgency: hostile,
            sender: "customer@example.com",
            summary: "s",
          }),
          sendEmail,
        },
        context,
      );
      expect(output.data, hostile).toMatchObject({
        category: "other",
        intent: "unknown",
        urgency: "medium",
      });
      // What reaches the email tool is the validated value.
      expect(sendEmail, hostile).toHaveBeenCalledWith(
        expect.objectContaining({ category: "other" }),
      );
    }
  });

  it("passes every defined email value through unchanged", async () => {
    for (const category of ["inquiry", "complaint", "support", "spam", "other"]) {
      const output = await classifyEmail(
        { input_text: "x" },
        {
          extract: stub({
            category,
            intent: "feedback",
            urgency: "low",
            sender: "unknown",
            summary: "s",
          }),
        },
        context,
      );
      expect(output.data).toMatchObject({ category, intent: "feedback", urgency: "low" });
    }
  });

  it("leaves urgency absent when the model returned none", async () => {
    const output = await classifyEmail(
      { input_text: "x" },
      { extract: stub({ category: "other", intent: "unknown", sender: "unknown", summary: "s" }) },
      context,
    );
    expect(output.data).not.toHaveProperty("urgency");
  });

  it("replaces a ticket category and routing the prompt does not define", async () => {
    const routeTicket = vi.fn((_payload: Record<string, unknown>) => Promise.resolve());
    for (const hostile of ["constructor", "__proto__", "ops-team", "billing"]) {
      routeTicket.mockClear();
      const output = await categorizeTicket(
        { input_text: "x" },
        {
          extract: stub({
            category: hostile === "billing" ? "billing" : hostile,
            priority: "high",
            routing: hostile,
            summary: "s",
          }),
          routeTicket,
        },
        context,
      );
      const data = output.data as TicketData;
      expect(data.routing, hostile).toBe("general-support");
      expect(data.category, hostile).toBe(hostile === "billing" ? "billing" : "general");
      // The routed payload carries the validated values too.
      expect(routeTicket.mock.calls[0]![0]).toMatchObject({ routing: "general-support" });
    }
  });

  it("passes every defined ticket category and route through unchanged", async () => {
    const routeTicket = vi.fn(() => Promise.resolve());
    for (const [category, routing] of [
      ["billing", "billing-team"],
      ["technical", "engineering-team"],
      ["account", "account-support"],
      ["feature_request", "product-team"],
      ["general", "general-support"],
    ] as const) {
      const output = await categorizeTicket(
        { input_text: "x" },
        { extract: stub({ category, priority: "low", routing, summary: "s" }), routeTicket },
        context,
      );
      expect(output.data).toMatchObject({ category, routing });
    }
  });
});

describe("telemetry failures are reported, not swallowed", () => {
  it("logs when usage cannot be recorded but still returns the extraction", async () => {
    // The previous code wrote `.catch(() => {})`, so telemetry that stopped
    // writing looked exactly like a service with no traffic.
    const error = vi.spyOn(console, "error").mockImplementation(() => undefined);
    logRequest.mockRejectedValueOnce(new Error("request_logs is missing"));

    const output = await extractInvoice(
      { input_text: "Vendor: Acme Corp\nTotal: $100\nDate: 2024-03-15" },
      {
        extract: stub({
          vendor: "Acme Corp",
          amount: 100,
          currency: "USD",
          date: "2024-03-15",
          line_items: [],
        }),
      },
      context,
    );

    expect(output.pipeline_type).toBe("invoice_extraction");
    // Give the detached rejection a turn to surface.
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(error).toHaveBeenCalledWith(
      expect.stringContaining("usage not recorded"),
      expect.stringContaining("request_logs is missing"),
    );
  });
});
