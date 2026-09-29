# Build context is the repository's pythonProject directory, because this
# service compiles against the sibling shared/ library:
#   docker build -f enterprise-ai-copilot/Dockerfile .

# Node 24 "Krypton" — the Active LTS line, supported until 2028-04-30. Node 20
# reached end of life on 2026-04-30, so the images were running on an unsupported
# runtime; it is also below the floor vitest 5 requires.
FROM node:24-alpine AS builder
WORKDIR /workspace

# Install dependencies first so that source edits do not invalidate the layer.
COPY shared/package*.json ./shared/
RUN npm --prefix ./shared ci --ignore-scripts

COPY enterprise-ai-copilot/package*.json ./enterprise-ai-copilot/
RUN npm --prefix ./enterprise-ai-copilot ci --ignore-scripts

COPY shared ./shared
COPY enterprise-ai-copilot/tsconfig.json ./enterprise-ai-copilot/
COPY enterprise-ai-copilot/src ./enterprise-ai-copilot/src

WORKDIR /workspace/enterprise-ai-copilot
RUN npm run build

# ── Runtime ──────────────────────────────────────────────────────────────────
FROM node:24-alpine
WORKDIR /app
ENV NODE_ENV=production

COPY enterprise-ai-copilot/package*.json ./
RUN npm ci --omit=dev --ignore-scripts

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
