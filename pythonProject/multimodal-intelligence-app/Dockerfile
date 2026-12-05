# Build context is the repository's pythonProject directory, matching the other
# services so one compose file and one CI matrix work for all of them:
#   docker build -f multimodal-intelligence-app/Dockerfile .

FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

# ffmpeg is a runtime requirement, not a build one: yt-dlp shells out to it to
# transcode the downloaded stream. `git` was installed and never used.
# `upgrade` picks up Debian security fixes published after the base image was
# built (openssl, zstd); the image scan fails on those otherwise.
RUN apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Torch first and alone, because it is ~1.8GB and its layer should survive every
# other change. The CPU wheel index is what keeps it that size instead of ~4GB.
#
# requirements-torch.lock is torch and its dependencies, hashed, compiled by
# lock.sh constrained to requirements.lock. So this layer installs exactly the
# torch the full lock names rather than resolving its own, which is the sort of
# drift that produces "works in CI, not in the image". Only a change to the torch
# pin (or its dependencies) rebuilds it.
#
# --require-hashes makes pip refuse any file whose sha256 is not in the lock. The
# `+cpu` wheel exists only on the extra index, so that flag stays; the hashes are
# what stop the same name on PyPI from being substituted.
COPY multimodal-intelligence-app/requirements-torch.lock ./
RUN pip install --no-cache-dir --timeout=600 --retries=10 --require-hashes \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements-torch.lock

# The build tools for openai-whisper next, in a step of their own.
#
# WHY THE BUILD NEEDS SPECIAL HANDLING
#
# openai-whisper publishes only a source distribution, and its `setup.py` begins
# `import pkg_resources`. setuptools removed `pkg_resources` in version 81, and
# pip builds an sdist inside an isolated environment into which it installs the
# *latest* setuptools — so this package stopped building with
# `ModuleNotFoundError: No module named 'pkg_resources'` without a single line
# of this repository changing. It is a dependency of a dependency of a release
# date.
#
# Disabling build isolation and supplying a setuptools that still provides
# pkg_resources is the fix. The alternative, PIP_CONSTRAINT, would also
# constrain the runtime install, which is a wider blast radius than the problem.
#
# The version stays pinned in requirements.txt as well, so the manifest is still
# the complete picture; the install below just builds it differently.
#
# UNDER --require-hashes
#
# Two things have to be hashed: the sdist itself, and the tools that build it.
# The sdist is in requirements.lock like any other package. With
# --no-build-isolation pip does not fetch build dependencies at all; pip's
# documentation says they "must be already installed". So they are installed
# first, from their own hashed lock (requirements-build.lock: setuptools<81 and
# wheel). Nothing in the build is therefore unhashed. torch declares a setuptools
# requirement, so the torch layer above installs a newer one; this step replaces
# it with the 80.x the build needs, and the next step puts the locked one back.
COPY multimodal-intelligence-app/requirements-build.lock ./
RUN pip install --no-cache-dir --timeout=300 --retries=5 --require-hashes \
    -r requirements-build.lock

# Everything else, from the hash-pinned lock.
#
# The previous image did not use requirements.txt at all — it ran four ad-hoc
# `pip install` commands naming bare packages, so the image, CI and the manifest
# each resolved a different dependency set and none of them was reproducible. It
# also installed pytest and hypothesis into the production image.
#
# This is requirements.lock, not requirements.txt: every package pinned with
# hashes, installed with --require-hashes. openai-whisper is built here, without
# build isolation, against the setuptools from the previous step (see above).
# torch is already satisfied by the first layer, so pip skips it.
#
# setuptools is removed afterwards: it was only needed to build openai-whisper,
# and the old version that build requires vendors packages with known CVEs.
COPY multimodal-intelligence-app/requirements.lock ./
RUN pip install --no-cache-dir --timeout=300 --retries=5 --require-hashes \
    --no-build-isolation -r requirements.lock \
    && pip uninstall -y setuptools

# Pre-download the sentence-transformers weights at build time so the first /qa
# request with use_embeddings=true does not pay a ~90MB download, and so the
# container works in a network-restricted runtime. Without this the embedder
# silently falls back to the non-semantic hash implementation.
ENV SENTENCE_TRANSFORMERS_HOME=/opt/models
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Whisper's weights likewise: `base` is ~74MB and is otherwise fetched on first
# transcription, inside the request.
#
# `WHISPER_CACHE_DIR` is not a variable Whisper itself reads — it is this
# service's own, consumed by `config.whisper_download_root()` and passed to
# `whisper.load_model(..., download_root=...)`. That indirection is the point:
# until it existed, this layer downloaded the weights into a directory the
# runtime never looked in, because `load_model()` with no `download_root`
# resolves `~/.cache/whisper` and the process runs as `appuser`. The build-time
# download was pure waste and the first request paid for it again.
ENV WHISPER_CACHE_DIR=/opt/models/whisper
RUN python -c "import whisper; whisper.load_model('base', download_root='/opt/models/whisper')"

COPY multimodal-intelligence-app/app ./app

# There used to be a `COPY multimodal-intelligence-app/static ./static` here. That
# directory does not exist and never has, so `docker build` failed resolving the
# path — meaning this image has never built and the `docker-build` CI job has been
# red for this service for as long as the job has existed. Nothing serves static
# files, so the line is removed rather than the directory invented.

# Runs unprivileged. The previous image ran as root, which for a service whose job
# is to execute a downloader against caller-supplied URLs is the wrong default.
RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app /opt/models
USER appuser

ENV APP_ENV=production
EXPOSE 8000

# /health, not /docs. The previous probe hit the interactive API documentation,
# which answers 200 whether or not the service can do anything — and which is
# disabled by default in a hardened deployment, at which point the probe would
# have failed a perfectly healthy container.
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
  CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)" || exit 1

# One worker. The previous image ran `--workers 2` while sessions lived in a
# module-level dict, so a session created by one worker was invisible to the other
# and /qa returned 404 for roughly half of all valid requests. Sessions are now in
# PostgreSQL, which is what makes more than one worker safe — but Whisper holds a
# model in memory per process, so scaling is by replica rather than by worker.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
