#!/bin/sh
# Regenerates every hash-pinned lock file from the human-edited inputs.
#
#   cd pythonProject/multimodal-intelligence-app
#   docker run --rm -v "$PWD:/src" -w /src python:3.11-slim sh lock.sh
#
# Add `--upgrade` after `sh lock.sh` to move existing pins forward; without it
# uv keeps whatever versions the existing lock files already hold.
#
# Inputs               Outputs
#   requirements.txt     requirements.lock        everything the image installs
#   (torch line)         requirements-torch.lock  torch + its dependencies, so the
#                                                 ~1.8GB layer caches on its own
#   (build tools)        requirements-build.lock  setuptools + wheel for the
#                                                 openai-whisper sdist build
#   requirements-ci.txt  requirements-ci.lock     the lint/type/test gate, held to
#                                                 the same versions as runtime
#
# Why a container: the lock must describe python:3.11-slim on linux/amd64, and a
# lock resolved on a Windows host would pick different wheels. --python-platform
# fixes the wheel tags either way.
#
# Why uv rather than pip-compile: it reads requirements.txt as-is (including its
# --extra-index-url line), takes the target platform as a flag instead of needing
# a matching host, and records sdist hashes.
#
# The uv version is pinned so two people regenerating the lock get the same file.
set -e
UV_VERSION=0.13.13
pip install --disable-pip-version-check --quiet "uv==$UV_VERSION"
# openai-whisper is an sdist whose setup.py imports pkg_resources, which
# setuptools removed in 81. uv has to build it to read its metadata, so the
# build gets the same treatment as the Dockerfile gives it: no isolation, against
# a setuptools that still has pkg_resources.
pip install --disable-pip-version-check --quiet "setuptools<81" wheel

# --index-strategy unsafe-best-match: uv's default (first-index) stops at the
# first index holding a package, which for torch is PyPI and so would lock the
# CUDA build. unsafe-best-match considers PyPI and the CPU index together and
# `X+cpu` outranks `X`. The documented cost is exposure to dependency confusion
# between the two indexes; --require-hashes at install time is what covers that.
common="--generate-hashes --python-version 3.11 --python-platform x86_64-manylinux_2_28 --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu --no-build-isolation --quiet"

# $@ carries --upgrade and friends through to the first compile only. The others
# are constrained to it, so they cannot drift from it.
uv pip compile requirements.txt -o requirements.lock $common "$@"
echo "torch" | uv pip compile - -c requirements.lock -o requirements-torch.lock $common
# Not constrained to requirements.lock: torch declares a setuptools requirement
# and the runtime lock holds a version newer than 80, which is exactly what the
# whisper build cannot use.
printf 'setuptools<81\nwheel\n' | uv pip compile - -o requirements-build.lock $common
uv pip compile requirements-ci.txt -c requirements.lock -o requirements-ci.lock $common "$@"
echo "locked"
