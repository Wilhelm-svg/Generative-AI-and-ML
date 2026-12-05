# Build context is the repository's pythonProject directory, which is the npm
# workspace root. This service compiles against the sibling shared/ library and
# installs from the root lockfile:
#   docker build -f ai-decision-system/Dockerfile .

# Node 24 "Krypton", the Active LTS line. This image was on node:20-alpine, which
# reached end of life on 2026-04-30 — an unsupported runtime receiving no security
# patches, which is exactly what an image scan is for.
FROM node:24-alpine@sha256:c20202e30389495313c0525dea9595a486ff2b09dda6bdf40bf95706e2498a54 AS builder
WORKDIR /workspace

# Every workspace manifest, then the root lockfile. `npm ci` in a workspace root
# validates the lockfile against the full set of workspaces and refuses to run if
# any manifest is missing.
COPY package.json package-lock.json ./
COPY shared/package.json ./shared/
COPY enterprise-ai-copilot/package.json ./enterprise-ai-copilot/
COPY ai-planning-agent/package.json ./ai-planning-agent/
COPY ai-automation-system/package.json ./ai-automation-system/
COPY ai-decision-system/package.json ./ai-decision-system/
COPY tests/package.json ./tests/
RUN npm ci --ignore-scripts

COPY shared ./shared
COPY ai-decision-system/tsconfig.json ./ai-decision-system/
COPY ai-decision-system/src ./ai-decision-system/src

RUN npm run build --workspace=ai-decision-system

# ── Runtime ──────────────────────────────────────────────────────────────────
FROM node:24-alpine@sha256:c20202e30389495313c0525dea9595a486ff2b09dda6bdf40bf95706e2498a54
WORKDIR /app
ENV NODE_ENV=production

COPY package.json package-lock.json ./
COPY shared/package.json ./shared/
COPY enterprise-ai-copilot/package.json ./enterprise-ai-copilot/
COPY ai-planning-agent/package.json ./ai-planning-agent/
COPY ai-automation-system/package.json ./ai-automation-system/
COPY ai-decision-system/package.json ./ai-decision-system/
COPY tests/package.json ./tests/

# --omit=dev, not the deprecated --only=production this image used to pass.
# Strip the package manager out of the runtime image.
#
# Not cosmetic, and not a suppression. `image-scan` reported seven fixable HIGH
# vulnerabilities against every one of these four images, and all seven were in
# npm's own bundled dependencies under
# /usr/local/lib/node_modules/npm/node_modules — brace-expansion (four DoS
# CVEs), ip-address (an SSRF parsing inconsistency), tar and undici. Alpine's own
# package set scanned clean: zero findings. So nothing in this repository's
# lockfile could fix them, and bumping the base tag only helps when Node
# upstream ships a newer npm.
#
# The honest fix is that none of it belongs here. npm is a build-time tool: it
# runs on the line above to install production dependencies, and then nothing
# invokes it again — the entrypoint is `node`, there is no postinstall, and a
# running container has no reason to be able to resolve and execute packages
# from the network. A package manager left in a production image is both the
# source of these findings and a textbook post-exploitation convenience.
#
# Removing it in the same layer that uses it keeps the files out of the image
# rather than merely shadowing them in a later layer, which would still ship
# the bytes. corepack and the bundled yarn go for the same reason: nothing here
# calls them.
#
# What this deliberately does NOT do is pass `--severity` something quieter or
# add an ignore file. The gate is meant to fail when there is vulnerable
# software in the image; the correct response was to stop shipping the software.
RUN npm ci --omit=dev --ignore-scripts --workspace=ai-decision-system \
 && rm -rf /usr/local/lib/node_modules/npm \
           /usr/local/lib/node_modules/corepack \
           /usr/local/bin/npm /usr/local/bin/npx /usr/local/bin/corepack \
           /usr/local/bin/yarn /usr/local/bin/yarnpkg /opt/yarn-* \
           /root/.npm

COPY --from=builder /workspace/ai-decision-system/dist ./dist

# Declare the compiled output CommonJS, scoped to dist/.
#
# Without this the image builds and then dies on its first line:
#
#   ReferenceError: exports is not defined in ES module scope
#
# This service compiles to CommonJS (`"module": "CommonJS"` in tsconfig.json),
# but Node decides a `.js` file's module system from the nearest package.json
# walking up from the file — and in this image that is `/app/package.json`, the
# workspace root manifest copied in above for `npm ci`, which declares
# `"type": "module"` for the three ESM services. So every emitted file was being
# parsed as an ES module.
#
# It never showed up locally, because outside the container the nearest manifest
# above `dist/` is `ai-decision-system/package.json`, which does not set `type`
# and therefore means CommonJS. And it never showed up in CI either: the image
# could not be built at all until the phantom `frontend` COPY was removed, so
# the build failed before anything got as far as running. Two defects, each
# hiding the other.
#
# A `dist/package.json` is the precise fix rather than a workaround — it scopes
# the declaration to exactly the tree it describes, which is the same mechanism
# dual-module packages use. The alternative is converting this service to ESM to
# match its three siblings; that is a larger change and wants its own pass, and
# `"type"` is recorded in the service manifest too so the intent is not implicit
# in the absence of a field.
RUN printf '{"type":"commonjs"}' > ./dist/package.json

# There used to be a `COPY ai-decision-system/frontend ./frontend` here. That
# directory does not exist and never has, so this image could not be built at all —
# `docker build` fails resolving the path, which means the `docker-build` CI job has
# been red for this service for as long as the job has existed. Nothing in the
# service reads from a frontend directory, so the line is removed rather than the
# directory invented.
USER node

EXPOSE 4000

# Liveness only, which is why it probes /health and not /predictions.
#
# This used to be `wget -qO- http://localhost:4000/predictions`. That endpoint now
# requires a bearer token, so it answers 401, wget exits non-zero, and the
# container would be marked unhealthy forever — with `restart: unless-stopped` in
# compose, a permanent restart loop on a service that is working perfectly.
#
# It was also wrong before authentication existed: /predictions queries Postgres,
# so a database outage would have failed the healthcheck and killed a container
# that a restart cannot fix. /health deliberately touches no dependencies;
# readiness, including database reachability, is reported by /status.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD wget -qO- http://localhost:4000/health || exit 1

CMD ["node", "dist/ai-decision-system/src/index.js"]
