"""Central settings for the research agent.

What: one object, `settings`, that holds every configurable value (data folder,
log level, log format). Why: values come from environment variables or a `.env`
file, so you can change behaviour without editing code. How it fits: almost every
other module imports `settings` or `ROOT` from here instead of reading os.environ.
"""

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Concept: __file__ is this file's path. Going up parents[0] is research_agent/,
# parents[1] is src/, parents[2] is the repo root. We use the repo root as the
# anchor for every relative path, so the project works no matter which folder
# you launch Python from.
ROOT = Path(__file__).resolve().parents[2]


# Concept: pydantic-settings. A BaseSettings class reads each field from an
# environment variable with the same name (DATA_DIR, LOG_LEVEL, LOG_JSON) and
# converts it to the annotated type. Defaults apply when nothing is set.
class Settings(BaseSettings):
    # Concept: env_file. Values in ROOT/.env are loaded too. Anchoring it to ROOT
    # means it is found regardless of the current working directory.
    # extra="ignore" means unknown keys in .env (for example keys meant for other
    # tools) are skipped instead of raising an error. Without it, every stray
    # line in .env would crash the app at startup.
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    data_dir: Path = ROOT / "data"
    log_level: str = "INFO"
    # JSON logs are the default because machines (log tools, dashboards) parse
    # them easily. Set LOG_JSON=false while developing to get readable lines.
    log_json: bool = True

    # Concept: where the vector database lives. Empty means "run Qdrant embedded, storing
    # files under data_dir/qdrant" (no server, works anywhere, same client API). Set
    # QDRANT_URL=http://localhost:6333 to use the server from docker-compose.yml instead.
    qdrant_url: str = ""

    # Concept: the local LLM server. Ollama listens on this port by default. The default
    # model is the grader/router candidate that wins the component eval (changed in one
    # place, recorded in every run manifest).
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "llama3.2:3b"

    # Concept: field_validator. Runs after the value is loaded and can clean it up.
    # A relative DATA_DIR in .env means "relative to the repo", not to whatever
    # folder the command was started from. Otherwise the same .env would point at
    # different folders depending on where you ran the code.
    @field_validator("data_dir")
    @classmethod
    def _resolve_data_dir(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v


# Concept: a single shared instance. Settings() reads the environment and .env
# once, at import time. Every module then uses this same object. Scattered
# os.environ.get() calls would repeat the defaults and conversions in many
# places, and they would drift apart over time.
settings = Settings()
