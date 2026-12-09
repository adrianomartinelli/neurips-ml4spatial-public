"""The manifest of an artifact: what it is, what made it, and from which parents.

ADR 0004.
"""

import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue

from ml4spatialbio.identity import Identity

Kind = Literal["dataset", "run", "embedding", "eval"]


class Manifest(BaseModel):
    """`manifest.json` of one artifact; written last, it marks the artifact complete."""

    model_config = ConfigDict(extra="forbid")

    kind: Kind
    identity: Identity
    config: dict[str, JsonValue]
    parents: dict[str, Identity]
    git_sha: str
    created_at: datetime


def git_sha() -> str:
    """The commit running here: `snapshot.yaml` in a snapshot, else git HEAD.

    Run from the root of a snapshot or a checkout. A snapshot has no `.git`, and git searches
    parent directories for a repository, so from anywhere else git would answer with the HEAD of
    an enclosing checkout, a commit that did not run here.
    """
    snapshot = Path("snapshot.yaml")
    if snapshot.exists():
        match = re.search(r"^commit: ([0-9a-f]{40})$", snapshot.read_text(), re.M)
        if match is None:
            raise ValueError(f"{snapshot.resolve()} names no commit")
        return match.group(1)
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
    if Path(top.stdout.strip()).resolve() != Path.cwd().resolve():
        raise ValueError(f"{Path.cwd()} is not the root of the repository {top.stdout.strip()}: run from there")
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
