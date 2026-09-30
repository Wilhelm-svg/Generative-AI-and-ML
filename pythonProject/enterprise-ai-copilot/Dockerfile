# Build context is the repository's pythonProject directory, which is the npm
# workspace root. This service compiles against the sibling shared/ library and
# installs from the root lockfile:
#   docker build -f enterprise-ai-copilot/Dockerfile .

# Node 24 "Krypton" — the Active LTS line, supported until 2028-04-30. Node 20
# reached end of life on 2026-04-30, so the images were running on an unsupported
# runtime; it is also below the floor vitest 5 requires.
FROM node:24-alpine AS builder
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
FROM node:24-alpine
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
RUN npm ci --omit=dev --ignore-scripts --workspace=enterprise-ai-copilot

# dist/ mirrors the source layout and contains both enterprise-ai-copilot/src
# and shared/, hence the nested entrypoint path.
COPY --from=builder /workspace/enterprise-ai-copilot/dist ./dist

# Writable location for the no-database record fallback.
RUN mkdir -p /app/data && chown -R node:node /app/data
USER node

EXPOSE 4002

# /health is dependency-free, so a database outage surfaces through /status
# instead of killing a container that is itself running correctly.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD wget -qO- http://localhost:4002/health || exit 1

CMD ["node", "dist/enterprise-ai-copilot/src/index.js"]
