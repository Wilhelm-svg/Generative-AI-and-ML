import { lookup as dnsLookup } from "node:dns/promises";
import http from "node:http";
import https from "node:https";
import { isIP, type LookupFunction } from "node:net";
import { DestinationError, ToolInputError } from "../errors.js";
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
 * The controls, in the order they run:
 *
 *   1. protocol allowlist — http and https only; no `file:`, `gopher:`, `data:`;
 *   2. method allowlist;
 *   3. optional host allowlist (`HTTP_TOOL_ALLOWED_HOSTS`) for deployments that
 *      want an explicit egress policy rather than a denylist;
 *   4. **address pinning** — see below;
 *   5. redirects are never followed, since a 302 to a private address would
 *      bypass every check above it;
 *   6. a 10s timeout and a 1 MiB response ceiling.
 *
 * ── Why a custom DNS hook, and not just "resolve then fetch" ─────────────────
 *
 * The obvious implementation resolves the hostname, checks the addresses, and
 * then hands the *hostname* to `fetch`. That leaves a
 * time-of-check/time-of-use hole: the HTTP client resolves the name a second
 * time, and a hostile resolver can answer differently on that second lookup —
 * public on the check, `169.254.169.254` on the connection. This is DNS
 * rebinding, and it defeats the guard completely while leaving it looking
 * correct.
 *
 * So there is no second lookup. `createPinningLookup` is installed as the
 * `lookup` option on the request, which makes resolution and validation the
 * same operation: Node asks us for an address, we resolve, we reject the whole
 * request if *any* returned address is private, and the socket connects to the
 * address we just approved.
 *
 * The hostname is still what goes into the `Host` header and the TLS SNI /
 * certificate check, because only the socket's destination is pinned — so HTTPS
 * remains correctly validated against the name the caller asked for, which is
 * what you lose if you naively rewrite the URL to an IP.
 *
 * As defence in depth, the peer address is re-checked once the socket is
 * connected. With the hook installed that can never fire; it exists so that a
 * future refactor which drops the `lookup` option fails closed instead of
 * silently reopening the hole.
 */

const REQUEST_TIMEOUT_MS = 10_000;

/** Response body ceiling, so a hostile endpoint cannot exhaust memory. */
const MAX_RESPONSE_BYTES = 1024 * 1024;

const ALLOWED_PROTOCOLS = new Set(["http:", "https:"]);

const ALLOWED_METHODS = new Set(["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"]);

/** Request body ceiling, so a model-built payload cannot be arbitrarily large. */
export const MAX_REQUEST_BODY_BYTES = 64 * 1024;

export const MAX_HEADER_COUNT = 20;
const MAX_HEADER_NAME_LENGTH = 64;
const MAX_HEADER_VALUE_LENGTH = 1024;

/**
 * Headers the model may not set.
 *
 * These are the ones that describe the connection or the message framing rather
 * than the request: letting a model choose them enables request smuggling
 * (Content-Length, Transfer-Encoding, TE, Trailer), a Host that disagrees with
 * the pinned address, or a protocol switch (Connection, Upgrade, Keep-Alive).
 * Node also rejects some of them with a synchronous error, which is how an
 * unvalidated value used to be retried three times and counted as a failure.
 */
const FORBIDDEN_HEADERS = new Set([
  "host",
  "content-length",
  "transfer-encoding",
  "connection",
  "keep-alive",
  "upgrade",
  "te",
  "trailer",
  "expect",
  "proxy-authorization",
  "proxy-connection",
]);

/** RFC 9110 token characters: the only ones a header name may contain. */
const HEADER_NAME = /^[!#$%&'*+.^_`|~0-9A-Za-z-]+$/;

/** The characters Node itself refuses in a header value (control characters). */
const INVALID_HEADER_VALUE = /[^\t\x20-\x7e\x80-\xff]/;

/**
 * Check model-supplied headers before they reach `http.request`.
 *
 * Node throws a synchronous TypeError for a non-string value or an illegal
 * character, which is an input problem and must not look like an outage.
 */
export function validateHeaders(raw: unknown): Record<string, string> {
  if (raw === undefined) return {};
  if (raw === null || typeof raw !== "object" || Array.isArray(raw)) {
    throw new ToolInputError("Parameter 'headers' must be an object of string values");
  }

  const entries = Object.entries(raw as Record<string, unknown>);
  if (entries.length > MAX_HEADER_COUNT) {
    throw new ToolInputError(
      `Parameter 'headers' has ${entries.length} entries; the limit is ${MAX_HEADER_COUNT}`,
    );
  }

  const headers: Record<string, string> = {};
  for (const [name, value] of entries) {
    if (name.length === 0 || name.length > MAX_HEADER_NAME_LENGTH || !HEADER_NAME.test(name)) {
      throw new ToolInputError(`Header name '${name.slice(0, 40)}' is not valid`);
    }
    if (FORBIDDEN_HEADERS.has(name.toLowerCase())) {
      throw new ToolInputError(`Header '${name}' may not be set`);
    }
    if (typeof value !== "string") {
      throw new ToolInputError(`Header '${name}' must be a string`);
    }
    if (value.length > MAX_HEADER_VALUE_LENGTH) {
      throw new ToolInputError(
        `Header '${name}' exceeds ${MAX_HEADER_VALUE_LENGTH} characters (received ${value.length})`,
      );
    }
    if (INVALID_HEADER_VALUE.test(value)) {
      throw new ToolInputError(`Header '${name}' contains an illegal character`);
    }
    headers[name] = value;
  }
  return headers;
}

/** Serialise and bound the request body. Strings are sent as given, objects as JSON. */
export function validateBody(raw: unknown): string | undefined {
  if (raw === undefined) return undefined;
  if (raw === null || (typeof raw !== "string" && typeof raw !== "object")) {
    throw new ToolInputError("Parameter 'body' must be a string, object or array");
  }
  let body: string;
  try {
    body = typeof raw === "string" ? raw : JSON.stringify(raw);
  } catch {
    throw new ToolInputError("Parameter 'body' could not be serialised to JSON");
  }
  const bytes = Buffer.byteLength(body);
  if (bytes > MAX_REQUEST_BODY_BYTES) {
    throw new ToolInputError(
      `Parameter 'body' is ${bytes} bytes; the limit is ${MAX_REQUEST_BODY_BYTES}`,
    );
  }
  return body;
}

/** Hosts the tool may reach, when an explicit egress policy is configured. */
function allowedHosts(): string[] {
  return (process.env.HTTP_TOOL_ALLOWED_HOSTS ?? "")
    .split(",")
    .map((host) => host.trim().toLowerCase())
    .filter((host) => host.length > 0);
}

/**
 * Expand an IPv6 literal that `isIP` has already accepted to its eight 16-bit
 * groups. Handles `::` compression, a dotted IPv4 tail and a zone id.
 */
function expandIPv6(address: string): number[] {
  let text = address.toLowerCase();
  const zone = text.indexOf("%");
  if (zone !== -1) text = text.slice(0, zone);

  const tail = /(\d+)\.(\d+)\.(\d+)\.(\d+)$/.exec(text);
  if (tail) {
    const [a, b, c, d] = tail.slice(1).map(Number);
    text = `${text.slice(0, tail.index)}${((a << 8) | b).toString(16)}:${((c << 8) | d).toString(16)}`;
  }

  // `isIP` has already vouched for the shape, so there is at most one `::`.
  const parse = (part: string): number[] =>
    part === "" ? [] : part.split(":").map((group) => parseInt(group, 16));
  const [head, rest = ""] = text.split("::");
  const before = parse(head);
  const after = parse(rest);
  return [...before, ...new Array<number>(8 - before.length - after.length).fill(0), ...after];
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
    const hextets = expandIPv6(address);
    const [h0, h1, h2, h3, h4, h5, h6, h7] = hextets;

    if (hextets.slice(0, 7).every((h) => h === 0) && (h7 === 0 || h7 === 1)) return true; // ::, ::1
    if ((h0 & 0xffc0) === 0xfe80) return true; // fe80::/10 link-local
    if ((h0 & 0xfe00) === 0xfc00) return true; // fc00::/7 unique-local
    if ((h0 & 0xff00) === 0xff00) return true; // ff00::/8 multicast

    // Forms that carry an IPv4 address are judged on that address, or the
    // private ranges are reachable through them. The WHATWG URL parser rewrites
    // http://[::ffff:127.0.0.1]/ to [::ffff:7f00:1], so the dotted spelling is
    // not the only one a caller or a resolver can present.
    const ipv4 = (high: number, low: number): string =>
      `${high >> 8}.${high & 0xff}.${low >> 8}.${low & 0xff}`;
    const upperZero = h0 === 0 && h1 === 0 && h2 === 0 && h3 === 0 && h4 === 0;
    if (upperZero && h5 === 0xffff) return isBlockedAddress(ipv4(h6, h7)); // ::ffff:0:0/96 mapped
    if (upperZero && h5 === 0) return isBlockedAddress(ipv4(h6, h7)); // ::/96 compatible
    if (h0 === 0x64 && h1 === 0xff9b && h2 === 0 && h3 === 0 && h4 === 0 && h5 === 0) {
      return isBlockedAddress(ipv4(h6, h7)); // 64:ff9b::/96 NAT64
    }
    if (h0 === 0x2002) return isBlockedAddress(ipv4(h1, h2)); // 2002::/16 6to4
    return false;
  }

  // Not an IP literal; the caller resolves the hostname first.
  return false;
}

/** Resolves a hostname to every address it maps to. Injectable for tests. */
export type Resolver = (hostname: string) => Promise<string[]>;

const systemResolver: Resolver = async (hostname) => {
  const entries = await dnsLookup(hostname, { all: true, verbatim: true }).catch(
    (error: NodeJS.ErrnoException) => {
      // A name that does not exist is the caller's mistake; a resolver that is
      // down or timing out (EAI_AGAIN and friends) is infrastructure.
      if (error.code === "ENOTFOUND") {
        throw new ToolInputError(`Could not resolve host '${hostname}'`);
      }
      throw new Error(`Could not resolve host '${hostname}'`);
    },
  );
  return entries.map((entry) => entry.address);
};

const stripBrackets = (host: string): string => host.replace(/^\[|\]$/g, "");

/**
 * Resolve a host and return its addresses, or throw if any of them is private.
 *
 * "Any", not "all": a name that returns both a public and a private address is
 * still a way in, so one bad answer rejects the whole request rather than being
 * filtered out and connected to on the remaining address.
 */
async function resolveAndValidate(hostname: string, resolve: Resolver): Promise<string[]> {
  const bare = stripBrackets(hostname.toLowerCase());

  // An IP literal can be judged directly; a name has to be resolved, because
  // "localtest.me" and countless other public names point inside the network.
  if (isIP(bare) > 0) {
    if (isBlockedAddress(bare)) {
      throw new ToolInputError(
        `Host '${hostname}' is a private or loopback address (${bare}); refusing to fetch it`,
      );
    }
    return [bare];
  }

  const addresses = await resolve(bare);
  if (addresses.length === 0) {
    throw new ToolInputError(`Could not resolve host '${hostname}'`);
  }

  const blocked = addresses.find((address) => isBlockedAddress(address));
  if (blocked !== undefined) {
    throw new ToolInputError(
      `Host '${hostname}' resolves to a private or loopback address (${blocked}); ` +
        `refusing to fetch it`,
    );
  }

  return addresses;
}

/**
 * A `dns.lookup`-shaped hook that validates as it resolves.
 *
 * Installed as the request's `lookup` option, so the address the socket connects
 * to is the address that was checked — there is no second resolution for a
 * hostile resolver to answer differently.
 */
export function createPinningLookup(resolve: Resolver = systemResolver): LookupFunction {
  return (hostname, options, callback) => {
    void resolveAndValidate(hostname, resolve).then(
      (addresses) => {
        // Node asks for every address when it is choosing a family itself, and
        // for one otherwise. Both shapes have to be answered correctly or the
        // connection fails for the wrong reason.
        if ((options as { all?: boolean }).all === true) {
          callback(
            null,
            addresses.map((address) => ({ address, family: isIP(address) })),
          );
          return;
        }
        const [first] = addresses;
        callback(null, first, isIP(first));
      },
      (error: Error) => callback(error, ""),
    );
  };
}

/** Validate a URL's protocol and host policy, and confirm where it resolves. */
export async function assertUrlIsFetchable(
  rawUrl: string,
  resolve: Resolver = systemResolver,
): Promise<URL> {
  let url: URL;
  try {
    url = new URL(rawUrl);
  } catch {
    throw new ToolInputError(`Invalid url: ${rawUrl}`);
  }

  if (!ALLOWED_PROTOCOLS.has(url.protocol)) {
    throw new ToolInputError(
      `Blocked protocol '${url.protocol}'; only http and https are permitted`,
    );
  }

  const hostname = url.hostname.toLowerCase();
  const allowlist = allowedHosts();
  if (allowlist.length > 0 && !allowlist.includes(stripBrackets(hostname))) {
    throw new ToolInputError(
      `Host '${hostname}' is not in HTTP_TOOL_ALLOWED_HOSTS; refusing to fetch it`,
    );
  }

  // Resolved and checked here so a blocked host is reported as a clear tool
  // error rather than as a socket failure from inside the lookup hook. The hook
  // repeats the check at connect time, which is what actually closes the
  // rebinding window; this call is for the error message.
  await resolveAndValidate(hostname, resolve);

  return url;
}

// ── Transport ──────────────────────────────────────────────────────────────

export interface HttpResponse {
  status: number;
  headers: Record<string, string | string[] | undefined>;
  body: string;
  /** Peer address the socket actually reached, when the transport reports one. */
  remoteAddress?: string;
}

export interface HttpRequestOptions {
  url: URL;
  method: string;
  headers: Record<string, string>;
  body?: string;
  timeoutMs: number;
  maxResponseBytes: number;
  /** Resolves and validates in one step; see createPinningLookup. */
  lookup: LookupFunction;
  /**
   * Policy for the post-connect peer check. Injected rather than hard-coded so
   * the transport's own tests can drive a loopback fixture; the tool always
   * passes the real policy.
   */
  isPeerBlocked?: (address: string) => boolean;
}

export type HttpTransport = (options: HttpRequestOptions) => Promise<HttpResponse>;

/**
 * Default transport, on `node:http` / `node:https` rather than `fetch`.
 *
 * `fetch` cannot be given a DNS hook, so it always performs its own second
 * resolution. That is the only reason this is hand-rolled: everything else here
 * (no redirects, a timeout, a size ceiling) `fetch` would have done too.
 */
export const nodeTransport: HttpTransport = (options) =>
  new Promise<HttpResponse>((resolve, reject) => {
    const client = options.url.protocol === "https:" ? https : http;
    let settled = false;
    let peerAddress: string | undefined;

    const succeed = (value: HttpResponse): void => {
      if (settled) return;
      settled = true;
      resolve(value);
    };
    const fail = (error: Error): void => {
      if (settled) return;
      settled = true;
      reject(error);
    };

    const request = client.request(
      {
        protocol: options.url.protocol,
        // `hostname`, not `host`: the Host header and the TLS certificate check
        // stay bound to the name, while `lookup` decides where the socket goes.
        hostname: stripBrackets(options.url.hostname),
        port: options.url.port === "" ? undefined : Number(options.url.port),
        path: `${options.url.pathname}${options.url.search}`,
        method: options.method,
        headers: options.headers,
        lookup: options.lookup,
        signal: AbortSignal.timeout(options.timeoutMs),
      },
      (response) => {
        const chunks: Buffer[] = [];
        let total = 0;

        response.on("data", (chunk: Buffer) => {
          total += chunk.length;
          if (total > options.maxResponseBytes) {
            response.destroy();
            request.destroy();
            fail(new ToolInputError(`Response exceeds the ${options.maxResponseBytes} byte limit`));
            return;
          }
          chunks.push(chunk);
        });

        response.on("end", () =>
          succeed({
            status: response.statusCode ?? 0,
            headers: response.headers,
            body: Buffer.concat(chunks).toString("utf-8"),
            remoteAddress: peerAddress,
          }),
        );
        response.on("error", fail);
      },
    );

    /**
     * Defence in depth: confirm the socket landed where the hook said it would.
     *
     * With `lookup` installed this cannot fire. It is here so that a refactor
     * which drops the hook fails closed rather than quietly reopening the
     * rebinding hole.
     */
    const isPeerBlocked = options.isPeerBlocked ?? isBlockedAddress;
    request.on("socket", (socket) => {
      const verify = (): void => {
        const peer = socket.remoteAddress;
        // Captured here rather than read off the response: by the time the
        // response ends the socket may already have been detached, leaving
        // `response.socket.remoteAddress` undefined.
        if (peer !== undefined) peerAddress = peer;
        if (peer !== undefined && isPeerBlocked(peer)) {
          request.destroy(
            new Error(`Connection reached blocked address ${peer}; refusing to continue`),
          );
        }
      };
      if (socket.connecting) socket.once("connect", verify);
      else verify();
    });

    request.on("error", (error: Error & { name?: string }) => {
      // AbortSignal.timeout surfaces as an AbortError, which says nothing useful
      // about which limit was hit.
      if (error.name === "AbortError" || error.name === "TimeoutError") {
        fail(new Error(`Request to ${options.url.host} timed out after ${options.timeoutMs}ms`));
        return;
      }
      fail(error);
    });

    if (options.body !== undefined) request.write(options.body);
    request.end();
  });

// ── Tool ───────────────────────────────────────────────────────────────────

export interface HttpApiToolOptions {
  /** Swappable so the tool's behaviour can be tested without a network. */
  transport?: HttpTransport;
  /** Swappable so resolution outcomes can be tested deterministically. */
  resolve?: Resolver;
  timeoutMs?: number;
  maxResponseBytes?: number;
}

export function createHttpApiTool(options: HttpApiToolOptions = {}): Tool {
  const transport = options.transport ?? nodeTransport;
  const resolve = options.resolve ?? systemResolver;
  const timeoutMs = options.timeoutMs ?? REQUEST_TIMEOUT_MS;
  const maxResponseBytes = options.maxResponseBytes ?? MAX_RESPONSE_BYTES;

  return {
    name: "http-api",
    async invoke(params: Record<string, unknown>): Promise<unknown> {
      const rawUrl = params["url"];
      if (typeof rawUrl !== "string" || rawUrl.trim().length === 0) {
        throw new ToolInputError("Missing url parameter");
      }

      const rawMethod = params["method"];
      const method = (typeof rawMethod === "string" ? rawMethod : "GET").toUpperCase();
      if (!ALLOWED_METHODS.has(method)) {
        throw new ToolInputError(`Blocked method '${method}'`);
      }

      // Validated before any network work, so malformed model output fails as an
      // input error instead of as a synchronous throw from `http.request`.
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
        ...validateHeaders(params["headers"]),
      };
      const validatedBody = validateBody(params["body"]);
      const body = method === "GET" || method === "HEAD" ? undefined : validatedBody;

      let response: HttpResponse;
      try {
        const url = await assertUrlIsFetchable(rawUrl, resolve);
        response = await transport({
          url,
          method,
          headers,
          body,
          timeoutMs,
          maxResponseBytes,
          lookup: createPinningLookup(resolve),
        });
      } catch (error) {
        // Policy refusals are input errors already. Everything else here is
        // the destination (or the resolver on the way to it) failing, which is
        // not evidence about this service's own health; see DestinationError.
        if (error instanceof ToolInputError) throw error;
        throw new DestinationError(error instanceof Error ? error.message : String(error), {
          cause: error,
        });
      }

      if (response.status >= 300 && response.status < 400) {
        const location = response.headers["location"];
        return {
          status: response.status,
          ok: false,
          redirectedTo: Array.isArray(location) ? location[0] : (location ?? null),
          body: null,
          note: "Redirects are not followed, because the target is not re-validated.",
        };
      }

      let parsed: unknown = response.body;
      try {
        parsed = JSON.parse(response.body);
      } catch {
        // Not JSON; the text body is the result.
      }

      return {
        status: response.status,
        ok: response.status >= 200 && response.status < 300,
        body: parsed,
      };
    },
  };
}

export const httpApiTool: Tool = createHttpApiTool();
