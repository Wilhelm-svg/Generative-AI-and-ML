# Build context is the repository's pythonProject directory, which is the npm
# workspace root. This service compiles against the sibling shared/ library and
# installs from the root lockfile:
#   docker build -f ai-decision-system/Dockerfile .

# Node 24 "Krypton", the Active LTS line. This image was on node:20-alpine, which
# reached end of life on 2026-04-30 — an unsupported runtime receiving no security
# patches, which is exactly what an image scan is for.
FROM node:24-alpine AS builder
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

# --omit=dev, not the deprecated --only=production this image used to pass.
RUN npm ci --omit=dev --ignore-scripts --workspace=ai-decision-system

COPY --from=builder /workspace/ai-decision-system/dist ./dist

# There used to be a `COPY ai-decision-system/frontend ./frontend` here. That
# directory does not exist and never has, so this image could not be built at all —
# `docker build` fails resolving the path, which means the `docker-build` CI job has
# been red for this service for as long as the job has existed. Nothing in the
# service reads from a frontend directory, so the line is removed rather than the
# directory invented.
USER node

EXPOSE 4000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD wget -qO- http://localhost:4000/predictions || exit 1

CMD ["node", "dist/ai-decision-system/src/index.js"]
