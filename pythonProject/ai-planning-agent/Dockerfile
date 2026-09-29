# Node 24 "Krypton" — the Active LTS line, supported until 2028-04-30. Node 20
# reached end of life on 2026-04-30, so the images were running on an unsupported
# runtime; it is also below the floor vitest 5 requires.
FROM node:24-alpine AS builder
WORKDIR /workspace
COPY shared/package*.json ./shared/
WORKDIR /workspace/shared
RUN npm ci --ignore-scripts
WORKDIR /workspace
COPY shared ./shared
COPY ai-planning-agent/package*.json ./ai-planning-agent/
WORKDIR /workspace/ai-planning-agent
RUN npm ci --ignore-scripts
COPY ai-planning-agent/tsconfig.json ./
COPY ai-planning-agent/src ./src
RUN npm run build

FROM node:24-alpine
WORKDIR /app
ENV NODE_ENV=production
COPY --from=builder /workspace/ai-planning-agent/dist ./dist
COPY ai-planning-agent/package*.json ./
# --omit=dev, not the deprecated --only=production, which npm warns about.
RUN npm ci --omit=dev
EXPOSE 4003
# /health, not /status: this is a liveness probe, and /status deliberately
# answers 503 when the database is unreachable. Restarting the container would
# not fix a database outage, it would just remove a working replica.
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD wget -qO- http://localhost:4003/health || exit 1
CMD ["node", "dist/ai-planning-agent/src/index.js"]
