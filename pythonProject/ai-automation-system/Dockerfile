# Build context is the repository's pythonProject directory, because this service
# compiles against the sibling shared/ library:
#   docker build -f ai-automation-system/Dockerfile .

# Node 24 "Krypton" — the Active LTS line, supported until 2028-04-30. Node 20
# reached end of life on 2026-04-30, so the previous image ran on an unsupported
# runtime; it is also below the floor vitest 5 requires.
FROM node:24-alpine AS builder
WORKDIR /workspace

# Install dependencies first so that source edits do not invalidate the layer.
COPY shared/package*.json ./shared/
RUN npm --prefix ./shared ci --ignore-scripts

COPY ai-automation-system/package*.json ./ai-automation-system/
RUN npm --prefix ./ai-automation-system ci --ignore-scripts

COPY shared ./shared
COPY ai-automation-system/tsconfig.json ./ai-automation-system/
COPY ai-automation-system/src ./ai-automation-system/src

WORKDIR /workspace/ai-automation-system
RUN npm run build

# ── Runtime ──────────────────────────────────────────────────────────────────
FROM node:24-alpine
WORKDIR /app
ENV NODE_ENV=production

COPY ai-automation-system/package*.json ./
# --omit=dev, not the deprecated --only=production. --ignore-scripts because no
# production dependency here needs a postinstall, and running one would be a
# supply-chain foothold.
RUN npm ci --omit=dev --ignore-scripts

# dist/ mirrors the source layout and contains both ai-automation-system/src and
# shared/, hence the nested entrypoint path. The previous image declared
# `dist/index.js`, which does not exist — the `start` script and `main` field were
# both wrong while the README's command was right.
COPY --from=builder /workspace/ai-automation-system/dist ./dist

# Runs unprivileged. The base image ships a `node` user for exactly this.
USER node

EXPOSE 4001

# /health, not /status: this is a liveness probe, and /status deliberately answers
# 503 when the database is unreachable. Restarting the container would not fix a
# database outage, it would just remove a worker that is still draining its queue.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD wget -qO- http://localhost:4001/health || exit 1

CMD ["node", "dist/ai-automation-system/src/index.js"]
