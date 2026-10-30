"""Settings loaded from the environment (and .env). Secrets never appear in repr()."""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

from dotenv import dotenv_values
from pydantic import BaseModel, Field, SecretStr

EMBEDDING_DIM = 1536  # text-embedding-3-large shortened; must match vector(1536) in the schema
MIN_PUB_YEAR = 2020   # literature scope: 2020-01-01 onwards
DEFAULT_RETRIEVAL_MIN_SCORE = 0.25  # UNCALIBRATED starting value; see Settings.retrieval_min_score


class Settings(BaseModel):
    """Everything configurable. Models are named here, never inside agent logic."""

    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    ncbi_email: str | None = None
    ncbi_api_key: SecretStr | None = None

    database_url: str = "postgresql://postgres@127.0.0.1:5432/bioagents"
    postgres_password: SecretStr | None = Field(default=None, repr=False)

    agent_model: str = "claude-haiku-5-5"       # loops and bulk steps
    reasoning_model: str = "claude-opus-5-5"    # hard reasoning only
    embedding_model: str = "text-embedding-3-large"
    embedding_dim: int = EMBEDDING_DIM

    # Relevance floor for vector hits (cosine similarity). UNCALIBRATED: 0.25 is a placeholder and must be
    # tuned on the evaluation set in piece 1.3 before anything relies on it.
    retrieval_min_score: float = DEFAULT_RETRIEVAL_MIN_SCORE

    max_steps: int = 12
    llm_timeout_s: float = 120.0

    def dsn(self) -> str:
        """Connection string including the password (never log this)."""
        url = self.database_url
        if self.postgres_password and "@" in url and "://postgres@" in url:
            pw = quote(self.postgres_password.get_secret_value(), safe="")  # keep "/", ":", "@" from breaking the URL
            url = url.replace("://postgres@", f"://postgres:{pw}@", 1)
        return url


def load_settings(env_file: str | os.PathLike[str] | None = ".env", environ: dict[str, str] | None = None) -> Settings:
    """Read `env_file` (if it exists), let real environment variables override it, build Settings."""
    values: dict[str, str | None] = {}
    if env_file and Path(env_file).is_file():
        values.update(dotenv_values(env_file))
    values.update(os.environ if environ is None else environ)

    def get(name: str) -> str | None:
        v = values.get(name)
        return v if v else None

    overrides: dict[str, object] = {}
    for field, env in [
        ("anthropic_api_key", "ANTHROPIC_API_KEY"),
        ("openai_api_key", "OPENAI_API_KEY"),
        ("ncbi_email", "NCBI_EMAIL"),
        ("ncbi_api_key", "NCBI_API_KEY"),
        ("postgres_password", "POSTGRES_PASSWORD"),
        ("database_url", "DATABASE_URL"),
        ("agent_model", "AGENT_MODEL"),
        ("reasoning_model", "REASONING_MODEL"),
    ]:
        if (v := get(env)) is not None:
            overrides[field] = v
    return Settings(**overrides)
