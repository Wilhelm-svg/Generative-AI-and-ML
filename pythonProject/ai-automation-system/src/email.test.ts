import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { sendAutoReply } from "./email.js";

/**
 * Auto-reply delivery.
 *
 * The control being tested is that document content never chooses a recipient. The
 * "sender" of a classified email is a value a language model read out of
 * caller-supplied text, so if it were used as the `to` address, anyone could submit
 * `From: victim@example.com` and have this service mail a stranger on their behalf.
 * Replies go to one operator-configured mailbox instead, and the claimed address is
 * reported in the body.
 */

const originalFetch = globalThis.fetch;

const request = {
  replyTo: "customer@example.com",
  category: "complaint",
  summary: "Customer wants a refund",
};

function stubFetch(response: Response | Promise<Response>): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(response));
  globalThis.fetch = fetchMock as unknown as typeof fetch;
  return fetchMock;
}

const okResponse = (): Response =>
  new Response(JSON.stringify({ id: "msg_123" }), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });

beforeEach(() => {
  process.env.RESEND_API_KEY = "re_test";
  process.env.EMAIL_RECIPIENT = "ops@company.test";
  delete process.env.EMAIL_FROM;
});

afterEach(() => {
  globalThis.fetch = originalFetch;
  delete process.env.RESEND_API_KEY;
  delete process.env.EMAIL_RECIPIENT;
  delete process.env.EMAIL_FROM;
});

describe("recipient control", () => {
  it("never sends to the extracted address", async () => {
    const fetchMock = stubFetch(okResponse());

    const result = await sendAutoReply(request);

    expect(result.sent).toBe(true);
    expect(result.id).toBe("msg_123");

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("https://api.resend.com/emails");
    const body = JSON.parse(String(init.body)) as { to: string[]; text: string; subject: string };

    // The whole control, in one assertion.
    expect(body.to).toEqual(["ops@company.test"]);
    expect(body.to).not.toContain("customer@example.com");
    // The claimed address is still reported, so an operator can act on it.
    expect(body.text).toContain("customer@example.com");
  });

  it("refuses to send when no verified mailbox is configured", async () => {
    // Falling back to a placeholder address, as the previous version did with
    // "noreply@example.com", means mail is addressed to a domain nobody owns.
    delete process.env.EMAIL_RECIPIENT;
    const fetchMock = stubFetch(okResponse());

    const result = await sendAutoReply(request);

    expect(result.sent).toBe(false);
    expect(result.error).toMatch(/EMAIL_RECIPIENT/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("reports the tool as disabled without an API key", async () => {
    delete process.env.RESEND_API_KEY;
    const fetchMock = stubFetch(okResponse());

    const result = await sendAutoReply(request);

    expect(result.sent).toBe(false);
    expect(result.error).toMatch(/RESEND_API_KEY/);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("idempotency", () => {
  // https://resend.com/docs/dashboard/emails/idempotency-keys: the key goes in the
  // `Idempotency-Key` header, 1-256 characters, remembered for 24 hours.
  it("sends the key as the Idempotency-Key header", async () => {
    const fetchMock = stubFetch(okResponse());

    await sendAutoReply({ ...request, idempotencyKey: "email-reply/job-1/email_classification" });

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    const headers = init.headers as Record<string, string>;
    expect(headers["Idempotency-Key"]).toBe("email-reply/job-1/email_classification");
    expect(headers.Authorization).toBe("Bearer re_test");
  });

  it("sends the same key on a repeat of the same job", async () => {
    const fetchMock = stubFetch(okResponse());
    const key = "email-reply/job-1/email_classification";

    await sendAutoReply({ ...request, idempotencyKey: key });
    await sendAutoReply({ ...request, idempotencyKey: key });

    const keys = fetchMock.mock.calls.map(
      ([, init]) => ((init as RequestInit).headers as Record<string, string>)["Idempotency-Key"],
    );
    expect(keys).toEqual([key, key]);
  });

  it("omits the header when no key is given", async () => {
    const fetchMock = stubFetch(okResponse());
    await sendAutoReply(request);
    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(init.headers as Record<string, string>).not.toHaveProperty("Idempotency-Key");
  });

  it("keeps a key for a real job id inside Resend's 256-character limit", async () => {
    const { sideEffectKey } = await import("./idempotency.js");
    const key = sideEffectKey(
      "123e4567-e89b-12d3-a456-426614174000",
      "email_classification",
      "email-reply",
    );
    expect(key.length).toBeGreaterThanOrEqual(1);
    expect(key.length).toBeLessThanOrEqual(256);
  });

  it("reports Resend's 409 for a reused key with a different payload, and does not throw", async () => {
    // `invalid_idempotent_request`: the earlier attempt's email already exists, and
    // re-running the model produced a different summary. Resend refuses to send it.
    stubFetch(
      new Response(JSON.stringify({ name: "invalid_idempotent_request" }), { status: 409 }),
    );

    const result = await sendAutoReply({ ...request, idempotencyKey: "email-reply/job-1/x" });

    expect(result.sent).toBe(false);
    expect(result.error).toMatch(/409/);
  });
});

describe("header injection", () => {
  it("strips newlines from the claimed address before it reaches a header", async () => {
    // The extracted value was interpolated straight into `subject`. A newline there
    // ends the header and begins another, which is how a Bcc gets added.
    const fetchMock = stubFetch(okResponse());

    await sendAutoReply({
      ...request,
      replyTo: "customer@example.com\r\nBcc: attacker@evil.test",
    });

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    const body = JSON.parse(String(init.body)) as { subject: string };

    expect(body.subject).not.toMatch(/[\r\n]/);
    expect(body.subject).toContain("Bcc: attacker@evil.test".replace(/\r?\n/, " "));
    // Still only one recipient, whatever the input tried.
    expect((JSON.parse(String(init.body)) as { to: string[] }).to).toEqual(["ops@company.test"]);
  });

  it("bounds the claimed address so it cannot crowd out the subject", async () => {
    const fetchMock = stubFetch(okResponse());
    await sendAutoReply({ ...request, replyTo: `${"a".repeat(500)}@evil.test` });

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    const { subject } = JSON.parse(String(init.body)) as { subject: string };
    expect(subject.length).toBeLessThan(200);
  });
});

describe("templates and failure handling", () => {
  it("uses a category-specific template and falls back for an unknown category", async () => {
    for (const [category, marker] of [
      ["complaint", "within 24 hours"],
      ["support", "4-8 business hours"],
      ["inquiry", "one business day"],
      ["spam", "classified as spam"],
      ["not-a-category", "Thank you for your message"],
    ] as const) {
      const fetchMock = stubFetch(okResponse());
      await sendAutoReply({ ...request, category });
      const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
      const { text } = JSON.parse(String(init.body)) as { text: string };
      expect(text, category).toContain(marker);
    }
  });

  it("does not throw on a category that names an Object.prototype member", async () => {
    // `TEMPLATES["constructor"]` resolves to `Object`, which has no `body`, so
    // building the message threw and the email was lost. The category is model
    // output, so any string can arrive here.
    for (const category of ["constructor", "toString", "__proto__", "hasOwnProperty", "valueOf"]) {
      const fetchMock = stubFetch(okResponse());
      const result = await sendAutoReply({ ...request, category });
      expect(result.sent, category).toBe(true);
      const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
      const { text } = JSON.parse(String(init.body)) as { text: string };
      expect(text, category).toContain("Thank you for your message");
    }
  });

  it("honours EMAIL_FROM and treats a blank value as unset", async () => {
    // docker compose passes through "" for variables absent from .env, and an
    // empty From is rejected by the provider.
    process.env.EMAIL_FROM = "   ";
    const fetchMock = stubFetch(okResponse());
    await sendAutoReply(request);

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    const { from } = JSON.parse(String(init.body)) as { from: string };
    expect(from).toMatch(/@/);
  });

  it("reports a provider rejection with its status rather than throwing", async () => {
    // The caller records this against the job; a throw here would fail a
    // classification that actually succeeded.
    stubFetch(new Response("domain not verified", { status: 403 }));

    const result = await sendAutoReply(request);

    expect(result.sent).toBe(false);
    expect(result.error).toMatch(/403/);
  });

  it("reports a transport failure rather than rejecting", async () => {
    globalThis.fetch = vi
      .fn()
      .mockRejectedValue(new TypeError("fetch failed")) as unknown as typeof fetch;

    const result = await sendAutoReply(request);

    expect(result.sent).toBe(false);
    expect(result.error).toMatch(/fetch failed/);
  });

  it("succeeds even when the provider omits an id", async () => {
    stubFetch(new Response(JSON.stringify({}), { status: 200 }));
    const result = await sendAutoReply(request);
    expect(result.sent).toBe(true);
    expect(result.id).toBeUndefined();
  });
});
