# The FastAPI service (src/bioagents/api) as a container image. The UI is deployed separately (Vercel);
# Postgres is a managed service (see docs/DEPLOY.md). Nothing here runs an agent at build time.
#
# Two stages, because the runtime image must not carry a C toolchain:
#   builder  - compiler + headers, builds a venv at /opt/venv and warms the HuggingFace cache at /opt/hf
#   runtime  - python:3.14-slim plus those two directories, no compiler, no pip wheels, no root
#
# Python 3.14: pyproject.toml requires >= 3.12, and requirements.txt is a freeze from a clean install on
# 3.14 that passed the full suite (2026-12-16). 3.12 is the floor, 3.14 is what was actually tested.
#
# THE MODEL WEIGHTS ARE BAKED IN (about 1.3 GB, BAAI/bge-large-en-v1.5). This is a deliberate choice and
# the reason this image is large; see docs/DEPLOY.md "Why the weights are in the image". In short:
# retrieval/local_embedder.py loads the model with `local_files_only=True`, so the application NEVER
# downloads weights at run time -- a run with an empty cache fails with "not in the local HuggingFace
# cache" instead of fetching them. A volume would therefore need a separate warm step on first boot plus a
# live dependency on HuggingFace; the image pays build time and registry size once instead.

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

# Warm the HuggingFace cache so the runtime image has the weights on disk. Downloads here, at build time,
# never during a request.
ENV HF_HOME=/opt/hf
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-large-en-v1.5')" \
 && find /opt/hf -name '*.lock' -delete

# ------------------------------------------------------------------------------------------- runtime

FROM python:3.14-slim-bookworm

# Requirement 4: not root. A fixed uid keeps file ownership stable if a volume is ever mounted.
RUN useradd --system --create-home --uid 10001 --shell /usr/sbin/nologin bioagents

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf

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
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    TQDM_DISABLE=1

# The weights are already in the image, so offline mode makes a cache miss fail loudly at the first
# embedding call instead of reaching out to huggingface.co from production.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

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

# ONE worker, on purpose. bioagents/api/ratelimit.py keeps its counters in memory, per process: with two
# workers each allows BIOAGENTS_RATE_PER_MINUTE requests and BIOAGENTS_MAX_CONCURRENT_RUNS paid agent runs
# independently, so the configured numbers would silently double. Raise capacity by raising the limits, not
# the worker count. `sh -c` so $PORT is honoured (Render sets it); `exec` so uvicorn is PID 1 and gets the
# platform's SIGTERM.
CMD ["sh", "-c", "exec uvicorn bioagents.api.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --timeout-graceful-shutdown 30"]
