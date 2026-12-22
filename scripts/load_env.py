"""Load optional local .env into os.environ without overriding existing values."""
from __future__ import annotations

import os
from pathlib import Path


def load_repo_env() -> None:
    """Read KEY=VALUE pairs from the repo-root .env file if it exists."""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


_TRUE = {"1", "true", "yes", "on"}


def env_flag(name: str) -> bool:
    """Return True when an environment variable is an explicit on value."""
    return os.environ.get(name, "").strip().lower() in _TRUE


def cloud_opt_in(cli_flag: bool) -> bool:
    """Paid cloud transfer requires --allow-cloud or VOXBRIDGE_ALLOW_CLOUD."""
    return bool(cli_flag) or env_flag("VOXBRIDGE_ALLOW_CLOUD")
