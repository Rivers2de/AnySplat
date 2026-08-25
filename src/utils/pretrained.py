from __future__ import annotations

import os
from pathlib import Path


def resolve_pretrained_source(
    repo_id: str,
    *,
    env_var: str,
    default_local_dir: str | Path | None = None,
) -> str:
    env_path = os.getenv(env_var)
    if env_path:
        candidate = Path(env_path).expanduser()
        if candidate.exists():
            return str(candidate)

    if default_local_dir is not None:
        candidate = Path(default_local_dir)
        if candidate.exists():
            return str(candidate)

    return repo_id
