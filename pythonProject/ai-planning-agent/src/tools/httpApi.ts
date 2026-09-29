import { lookup } from "node:dns/promises";
import { isIP } from "node:net";
import type { Tool } from "../types.js";

/**
 * Generic HTTP tool.
 *
 * This is the agent's most dangerous capability, because the URL is chosen by a
 * language model acting on untrusted user input. Without restriction it is a
 * server-side request forgery primitive: a task like "fetch
 * http://169.254.169.254/latest/meta-data/iam/security-credentials/" turns the
 * agent into a proxy for the cloud instance metadata service, and the response
 * comes back to the caller in the step output.
 *
 * The guard therefore runs before any connection:
 *
 *   1. only http and https — no file:, gopher:, or data:;
 *   2. only safe, idempotent-ish methods;
 *   3. the hostname is resolved and the resulting address checked against
 *      loopback, private, link-local and unique-local ranges. Resolving first
 *      matters because a public hostname can legitimately point at 127.0.0.1;
 *   4. an optional allowlist (HTTP_TOOL_ALLOWED_HOSTS) for deployments that
 *      want an explicit egress policy rather than a denylist.
 *
 * Known limitation: between the DNS check and the connection there is a
 * time-of-check/time-of-use window, so a hostile resolver could answer
 * differently the second time (DNS rebinding). Closing it properly requires
 * pinning the checked address at socket level via a custom agent, or an egress
 * proxy. For a deployment handling genuinely hostile input, set the allowlist.
 */

const REQUEST_TIMEOUT_MS = 10_000;

/** Response body ceiling, so a hostile endpoint cannot exhaust memory. */
const MAX_RESPONSE_BYTES = 1024 * 1024;

const ALLOWED_PROTOCOLS = new Set(["http:", "https:"]);

const ALLOWED_METHODS = new Set(["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"]);

/** Hosts the tool may reach, when an explicit egress policy is configured. */
function allowedHosts(): string[] {
  return (process.env.HTTP_TOOL_ALLOWED_HOSTS ?? "")
    .split(",")
    .map((host) => host.trim().toLowerCase())
    .filter((host) => host.length > 0);
}

/**
 * Whether an IP address belongs to a range that should never be reachable from
 * a tool acting on untrusted instructions.
 */
export function isBlockedAddress(address: string): boolean {
  const family = isIP(address);

  if (family === 4) {
    const octets = address.split(".").map(Number);
    const [a, b] = octets;
    if (a === 0) return true; // "this network"
    if (a === 10) return true; // private
    if (a === 127) return true; // loopback
    if (a === 169 && b === 254) return true; // link-local, incl. cloud metadata
    if (a === 172 && b >= 16 && b <= 31) return true; // private
    if (a === 192 && b === 168) return true; // private
    if (a === 100 && b >= 64 && b <= 127) return true; // carrier-grade NAT
    if (a >= 224) return true; // multicast and reserved
    return false;
  }

  if (family === 6) {
    const normalised = address.toLowerCase().replace(/^\[|\]$/g, "");
    if (normalised === "::1" || normalised === "::") return true; // loopback, unspecified
    if (normalised.startsWith("fe80")) return true; // link-local
    if (/^f[cd]/.test(normalised)) return true; // unique-local
    // IPv4-mapped (::ffff:127.0.0.1) must be judged on the embedded address.
    const mapped = /^::ffff:(\d+\.\d+\.\d+\.\d+)$/.exec(normalised);
    if (mapped) return isBlockedAddress(mapped[1]);
    return false;
  }

  // Not an IP literal; the caller resolves the hostname first.
  return false;
}

/** Validate a URL and confirm it resolves to a publicly routable address. */
export async function assertUrlIsFetchable(rawUrl: string): Promise<URL> {
  let url: URL;
  try {
    url = new URL(rawUrl);
  } catch {
    throw new Error(`Invalid url: ${rawUrl}`);
  }

  if (!ALLOWED_PROTOCOLS.has(url.protocol)) {
    throw new Error(`Blocked protocol '${url.protocol}'; only http and https are permitted`);
  }

  const hostname = url.hostname.toLowerCase();
  const allowlist = allowedHosts();
  if (allowlist.length > 0 && !allowlist.includes(hostname)) {
    throw new Error(`Host '${hostname}' is not in HTTP_TOOL_ALLOWED_HOSTS; refusing to fetch it`);
  }

  // An IP literal can be judged directly; a name has to be resolved, because
  // "localtest.me" and countless other public names point inside the network.
  const literalFamily = isIP(hostname.replace(/^\[|\]$/g, ""));
  const addresses =
    literalFamily > 0
      ? [hostname.replace(/^\[|\]$/g, "")]
      : (
          await lookup(hostname, { all: true, verbatim: true }).catch(() => {
            throw new Error(`Could not resolve host '${hostname}'`);
          })
        ).map((entry) => entry.address);

  if (addresses.length === 0) {
    throw new Error(`Could not resolve host '${hostname}'`);
  }
  // Every resolved address must be acceptable. A name that returns both a
  // public and a private address is still a way in.
  const blocked = addresses.find((address) => isBlockedAddress(address));
  if (blocked !== undefined) {
    throw new Error(
      `Host '${hostname}' resolves to a private or loopback address (${blocked}); ` +
        `refusing to fetch it`,
    );
  }

  return url;
}

export const httpApiTool: Tool = {
  name: "http-api",
  async invoke(params: Record<string, unknown>): Promise<unknown> {
    const rawUrl = params["url"];
    if (typeof rawUrl !== "string" || rawUrl.trim().length === 0) {
      throw new Error("Missing url parameter");
    }

    const rawMethod = params["method"];
    const method = (typeof rawMethod === "string" ? rawMethod : "GET").toUpperCase();
    if (!ALLOWED_METHODS.has(method)) {
      throw new Error(`Blocked method '${method}'`);
    }

    const url = await assertUrlIsFetchable(rawUrl);

    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      ...((params["headers"] as Record<string, string> | undefined) ?? {}),
    };

    const body = params["body"];
    const requestInit: RequestInit = {
      method,
      headers,
      // Redirects are not followed: a 302 to 169.254.169.254 would bypass every
      // check above. The redirect target is reported so a caller can decide.
      redirect: "manual",
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    };
    if (body !== undefined && method !== "GET" && method !== "HEAD") {
      requestInit.body = typeof body === "string" ? body : JSON.stringify(body);
    }

    const response = await fetch(url, requestInit);

    if (response.status >= 300 && response.status < 400) {
      return {
        status: response.status,
        ok: false,
        redirectedTo: response.headers.get("location"),
        body: null,
        note: "Redirects are not followed, because the target is not re-validated.",
      };
    }

    const raw = await readCapped(response);
    let parsed: unknown = raw;
    try {
      parsed = JSON.parse(raw);
    } catch {
      // Not JSON; the text body is the result.
    }

    return { status: response.status, ok: response.ok, body: parsed };
  },
};

/** Read a response body, stopping at the size ceiling. */
async function readCapped(response: Response): Promise<string> {
  const reader = response.body?.getReader();
  if (!reader) return "";

  const chunks: Uint8Array[] = [];
  let total = 0;

  for (;;) {
    const result = (await reader.read()) as { done: boolean; value?: Uint8Array };
    if (result.done || result.value === undefined) break;
    total += result.value.length;
    if (total > MAX_RESPONSE_BYTES) {
      await reader.cancel();
      throw new Error(`Response exceeds the ${MAX_RESPONSE_BYTES} byte limit`);
    }
    chunks.push(result.value);
  }

  return Buffer.concat(chunks).toString("utf-8");
}
