import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { parseWebhookSecret, signedWebhookHeaders, webhookSecretProblem } from "./webhook.js";

/**
 * The signing primitives, against the algorithm in the Standard Webhooks spec:
 * https://github.com/standard-webhooks/standard-webhooks/blob/main/spec/standard-webhooks.md
 *
 * signature = base64(HMAC-SHA256(key = base64-decoded secret after `whsec_`,
 *                                msg = "msg_id.timestamp.payload"))
 */

/** RFC 2104 by hand, so the expected value does not come from the code under test. */
function hmacSha256(key: Buffer, message: string): string {
  const padded = Buffer.alloc(64);
  key.copy(padded);
  const inner = createHash("sha256")
    .update(Buffer.from(padded.map((byte) => byte ^ 0x36)))
    .update(message)
    .digest();
  return createHash("sha256")
    .update(Buffer.from(padded.map((byte) => byte ^ 0x5c)))
    .update(inner)
    .digest("base64");
}

const KEY = Buffer.from("0123456789abcdef0123456789abcdef");
const SECRET = `whsec_${KEY.toString("base64")}`;

describe("signedWebhookHeaders", () => {
  it("produces the three spec headers with a v1 signature over id.timestamp.body", () => {
    const body = '{"category":"billing"}';
    const headers = signedWebhookHeaders(SECRET, "msg_abc", body, 1_674_087_231_999);

    expect(headers["webhook-id"]).toBe("msg_abc");
    // Integer unix seconds, truncated rather than rounded.
    expect(headers["webhook-timestamp"]).toBe("1674087231");
    expect(headers["webhook-signature"]).toBe(
      `v1,${hmacSha256(KEY, `msg_abc.1674087231.${body}`)}`,
    );
  });

  it("changes the signature when any of id, timestamp or body changes", () => {
    const base = signedWebhookHeaders(SECRET, "msg_a", "{}", 1_000_000)["webhook-signature"];
    expect(signedWebhookHeaders(SECRET, "msg_b", "{}", 1_000_000)["webhook-signature"]).not.toBe(
      base,
    );
    expect(signedWebhookHeaders(SECRET, "msg_a", "{}", 1_001_000)["webhook-signature"]).not.toBe(
      base,
    );
    expect(signedWebhookHeaders(SECRET, "msg_a", "{ }", 1_000_000)["webhook-signature"]).not.toBe(
      base,
    );
  });

  it("rejects an id containing a full stop, the signed-content delimiter", () => {
    expect(() => signedWebhookHeaders(SECRET, "msg.1", "{}")).toThrow(/'\.'/);
    expect(() => signedWebhookHeaders(SECRET, "", "{}")).toThrow();
  });
});

describe("parseWebhookSecret", () => {
  it("decodes whsec_ base64 of 24 to 64 bytes", () => {
    expect(parseWebhookSecret(SECRET).equals(KEY)).toBe(true);
    expect(parseWebhookSecret(`whsec_${Buffer.alloc(24, 1).toString("base64")}`)).toHaveLength(24);
    expect(parseWebhookSecret(`whsec_${Buffer.alloc(64, 1).toString("base64")}`)).toHaveLength(64);
  });

  it("rejects a missing prefix, bad base64 and out-of-range lengths", () => {
    expect(() => parseWebhookSecret(KEY.toString("base64"))).toThrow(/whsec_/);
    expect(() => parseWebhookSecret("whsec_***")).toThrow(/base64/);
    expect(() => parseWebhookSecret(`whsec_${Buffer.alloc(23).toString("base64")}`)).toThrow(/23/);
    expect(() => parseWebhookSecret(`whsec_${Buffer.alloc(65).toString("base64")}`)).toThrow(/65/);
  });
});

describe("webhookSecretProblem", () => {
  it("is null for a usable secret and names the problem otherwise", () => {
    expect(webhookSecretProblem(SECRET)).toBeNull();
    expect(webhookSecretProblem(undefined)).toMatch(/not set/);
    expect(webhookSecretProblem("   ")).toMatch(/not set/);
    expect(webhookSecretProblem("nope")).toMatch(/whsec_/);
  });
});
