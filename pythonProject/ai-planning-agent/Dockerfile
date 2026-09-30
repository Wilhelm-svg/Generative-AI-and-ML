# Build context is the repository's pythonProject directory, which is the npm
# workspace root. This service compiles against the sibling shared/ library and
# installs from the root lockfile:
#   docker build -f ai-planning-agent/Dockerfile .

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
COPY ai-planning-agent/tsconfig.json ./ai-planning-agent/
COPY ai-planning-agent/src ./ai-planning-agent/src

RUN npm run build --workspace=ai-planning-agent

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

# --omit=dev, not the deprecated --only=production, which npm warns about. Scoped to
# this one workspace so the image does not carry its siblings' dependencies.
RUN npm ci --omit=dev --ignore-scripts --workspace=ai-planning-agent

# dist/ mirrors the source layout and contains both ai-planning-agent/src and
# shared/, hence the nested entrypoint path.
COPY --from=builder /workspace/ai-planning-agent/dist ./dist

# Runs unprivileged. The base image ships a `node` user for exactly this.
USER node

EXPOSE 4003

# /health, not /status: this is a liveness probe, and /status deliberately
# answers 503 when the database is unreachable. Restarting the container would
# not fix a database outage, it would just remove a working replica.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD wget -qO- http://localhost:4003/health || exit 1

CMD ["node", "dist/ai-planning-agent/src/index.js"]
