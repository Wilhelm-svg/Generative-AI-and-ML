# Build context is the repository's pythonProject directory, which is the npm
# workspace root. This service compiles against the sibling shared/ library and
# installs from the root lockfile:
#   docker build -f enterprise-ai-copilot/Dockerfile .

# Node 24 "Krypton" — the Active LTS line, supported until 2028-04-30. Node 20
# reached end of life on 2026-04-30, so the images were running on an unsupported
# runtime; it is also below the floor vitest 5 requires.
FROM node:25-alpine@sha256:bdf2cca6fe3dabd014ea60163eca3f0f7015fbd5c7ee1b0e9ccb4ced6eb02ef4 AS builder
WORKDIR /workspace

# Every workspace manifest, then the root lockfile.
#
# `npm ci` in a workspace root validates the lockfile against the full set of
# workspaces and refuses to run if any manifest is missing, so all of them have to
# be present even though this image only builds one service. Copying manifests
# before sources keeps the install in a layer that source edits do not invalidate.
COPY package.json package-lock.json ./
COPY shared/package.json ./shared/
COPY enterprise-ai-copilot/package.json ./enterprise-ai-copilot/
COPY ai-planning-agent/package.json ./ai-planning-agent/
COPY ai-automation-system/package.json ./ai-automation-system/
COPY ai-decision-system/package.json ./ai-decision-system/
COPY tests/package.json ./tests/
RUN npm ci --ignore-scripts

COPY shared ./shared
COPY enterprise-ai-copilot/tsconfig.json ./enterprise-ai-copilot/
COPY enterprise-ai-copilot/src ./enterprise-ai-copilot/src

RUN npm run build --workspace=enterprise-ai-copilot

# ── Runtime ──────────────────────────────────────────────────────────────────
FROM node:25-alpine@sha256:bdf2cca6fe3dabd014ea60163eca3f0f7015fbd5c7ee1b0e9ccb4ced6eb02ef4
WORKDIR /app
ENV NODE_ENV=production

COPY package.json package-lock.json ./
COPY shared/package.json ./shared/
COPY enterprise-ai-copilot/package.json ./enterprise-ai-copilot/
COPY ai-planning-agent/package.json ./ai-planning-agent/
COPY ai-automation-system/package.json ./ai-automation-system/
COPY ai-decision-system/package.json ./ai-decision-system/
COPY tests/package.json ./tests/

# --omit=dev, not the deprecated --only=production. Scoped to this one workspace so
# the image does not carry its siblings' dependencies.
#
# `npm ci` installs strictly from the lockfile, which is the detail that broke PDF
# parsing in this image for its entire life. `pdfjs-dist` pulls `@napi-rs/canvas`
# to supply the DOM geometry classes it needs outside a browser, and that package
# ships its native binary as eleven platform-specific optionalDependencies. npm
# records in the lockfile only the ones matching the machine that ran the install
# — this lockfile was generated on Windows, so it held
# `@napi-rs/canvas-win32-x64-msvc` and nothing else.
#
# On Alpine, `npm ci` therefore installed the JS wrapper with no binary behind it,
# silently, because an unmatched optional dependency is not an error. pdf.js then
# failed with "DOMMatrix is not defined" on every PDF.
#
# The fix is in enterprise-ai-copilot/package.json, which now declares the two
# musl binaries as direct optionalDependencies so the lockfile records them for
# every platform. Note that a base-image change would NOT have fixed this: `npm
# ci` would still have had nothing to install.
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
RUN npm ci --omit=dev --ignore-scripts --workspace=enterprise-ai-copilot \
 && rm -rf /usr/local/lib/node_modules/npm \
           /usr/local/lib/node_modules/corepack \
           /usr/local/bin/npm /usr/local/bin/npx /usr/local/bin/corepack \
           /usr/local/bin/yarn /usr/local/bin/yarnpkg /opt/yarn-* \
           /root/.npm

# dist/ goes INSIDE the workspace directory, not beside it, and that placement is
# load-bearing rather than tidiness.
#
# `npm ci --workspace=enterprise-ai-copilot` hoists what it can to
# /app/node_modules, but it cannot hoist `pdfjs-dist`: that package carries a
# platform-specific `@napi-rs` optional native dependency, so npm installs it
# workspace-locally at /app/enterprise-ai-copilot/node_modules/pdfjs-dist.
#
# Node resolves bare imports by walking *up* from the importing file looking for
# node_modules. With dist at /app/dist, the walk from
# /app/dist/enterprise-ai-copilot/src/vectordb.js goes
#
#     /app/dist/enterprise-ai-copilot/node_modules
#     /app/dist/node_modules
#     /app/node_modules          <- pg and redis live here, so they resolved
#
# and never visits /app/enterprise-ai-copilot/node_modules. So PDF ingest failed
# in the image with "Cannot find package 'pdfjs-dist'" while every other
# dependency worked, the build was green, the unit suite was green, and
# `POST /ingest` returned `unparsable_document` for every PDF a user submitted.
#
# Putting dist inside the workspace directory makes the walk pass through both
# locations: /app/enterprise-ai-copilot/node_modules for the unhoistable
# package, then /app/node_modules for the hoisted ones.
#
# `scripts/smoke.mjs` is the only thing that found this, because it is the only
# layer that ingests a real PDF through the real image.
COPY --from=builder /workspace/enterprise-ai-copilot/dist ./enterprise-ai-copilot/dist

# Writable location for the no-database record fallback.
RUN mkdir -p /app/data && chown -R node:node /app/data
USER node

EXPOSE 4002

# /health is dependency-free, so a database outage surfaces through /status
# instead of killing a container that is itself running correctly.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD wget -qO- http://localhost:4002/health || exit 1

CMD ["node", "enterprise-ai-copilot/dist/enterprise-ai-copilot/src/index.js"]
