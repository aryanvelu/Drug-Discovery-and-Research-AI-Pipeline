# The FastAPI service (src/bioagents/api) as a container image. The UI is deployed separately (Vercel);
# Postgres is a managed service (see docs/DEPLOY.md). Nothing here runs an agent at build time.
#
# Two stages, because the runtime image must not carry a C toolchain:
#   builder  - compiler + headers, builds a venv at /opt/venv
#   runtime  - python:3.14-slim plus that venv, no compiler, no pip wheels, no root
#
# Python 3.14: pyproject.toml requires >= 3.12, and requirements.txt is a freeze from a clean install on
# 3.14 that passed the full suite (2026-12-16). 3.12 is the floor, 3.14 is what was actually tested.
#
# NO MODEL WEIGHTS ARE IN THIS IMAGE. Embeddings are served by the OpenAI API (text-embedding-3-small,
# 1536 dims), so the container carries no embedding model. The `local` embedder setting still exists and
# still loads BAAI/bge-large-en-v1.5 with `local_files_only=True`, which means it will fail in THIS image
# with "not in the local HuggingFace cache": running the local embedder in a container needs a build that
# warms the cache, and this is not that build.

# ------------------------------------------------------------------------------------------- builder

FROM python:3.14-slim-bookworm AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

# build-essential is insurance: ViennaRNA, rdkit and gemmi were checked and do publish cp314
# manylinux_2_28 wheels at their pinned versions, but not every pin in requirements.txt was checked, and a
# missing wheel would otherwise fail the build. Present here, absent from the runtime image.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY requirements.txt /tmp/requirements.txt

# torch first, from PyTorch's CPU index. The default linux/amd64 torch wheel on PyPI bundles several GB of
# CUDA libraries this project never uses (README says the same for a Linux laptop install). `==2.15.0`
# matches the `2.15.0+cpu` wheel (PEP 440 ignores a local version the specifier does not name), so the
# second pip call sees the pin as already satisfied and does not replace it.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && pip install -r /tmp/requirements.txt

# ------------------------------------------------------------------------------------------- runtime

FROM python:3.14-slim-bookworm

# Requirement 4: not root. A fixed uid keeps file ownership stable if a volume is ever mounted.
RUN useradd --system --create-home --uid 10001 --shell /usr/sbin/nologin bioagents

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
# The package is put on PYTHONPATH rather than pip-installed: `bioagents.api.runner` resolves the cache,
# work and report directories from `Path(__file__).resolve().parents[3]`, which must be /app. (CLAUDE.md:
# "Needs PYTHONPATH=src (or an editable install)".) requirements.txt is installed above; pyproject.toml is
# copied for provenance only, and no build backend is needed.
COPY src/ /app/src/
COPY pyproject.toml /app/pyproject.toml

# Those three directories: HTTP response cache, docking scratch, generated reports. The code creates them
# under /app at run time, so they exist up front and are owned by the unprivileged user.
RUN mkdir -p /app/.cache /app/.work /app/reports \
 && chown -R bioagents:bioagents /app/.cache /app/.work /app/reports

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# A default only. fly.toml and render.yaml set the operational values; BIOAGENTS_API_KEYS and
# BIOAGENTS_CORS_ORIGINS are never baked into an image. With this set and no keys configured, the app
# refuses to boot (auth.py `require_keys_or_fail`) -- which is the intended loud failure, not a bug.
ENV BIOAGENTS_API_ENV=production

USER bioagents
EXPOSE 8080

# Container-level liveness. Deliberately the same endpoint the platforms poll: GET /health needs no API
# key, no database and no model (app.py: "Liveness: this process is up and serving"). urllib rather than
# curl, so the runtime image needs no extra package.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD ["python", "-c", "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8080')+'/health',timeout=4).read()"]

# Worker count comes from WEB_CONCURRENCY and defaults to 1. The rate limiter keeps its counters in
# Postgres, so workers share one allowance and the configured limits stay the true limits as this number
# rises -- that is what makes raising it safe. It is still 1 by default because each worker holds its own
# connections and its own agent-run threads. `sh -c` so $PORT is honoured (Render sets it); `exec` so
# uvicorn is PID 1 and gets the platform's SIGTERM.
CMD ["sh", "-c", "exec uvicorn bioagents.api.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8080} --workers ${WEB_CONCURRENCY:-1} --timeout-graceful-shutdown 30"]
