"""Machine-local settings, read from `.env.shared` and then `.env`.

CFG-1 to CFG-3.
"""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _absolute(path: Path) -> Path:
    """Return `path` if it is absolute; refuse a relative one."""
    # A relative root would resolve inside a snapshot when a job runs from one, and the `delete`
    # skill decides what it may delete by comparing absolute paths with `outputs_dir`.
    if not path.is_absolute():
        raise ValueError(f"{path} is relative: write it as an absolute path in .env.shared or .env")
    return path


AbsolutePath = Annotated[Path, AfterValidator(_absolute)]


class Settings(BaseSettings):
    """Machine-local roots and switches; the only reader of the environment (CFG-2).

    Precedence, highest first: environment variables, `.env`, `.env.shared`. Read from the
    repository root (or snapshot root), where both files are.
    """

    # `extra="forbid"` refuses a mistyped key in either file instead of ignoring it.
    model_config = SettingsConfigDict(env_file=(".env.shared", ".env"), extra="forbid")

    data_dir: AbsolutePath
    outputs_dir: AbsolutePath
    slurm_account: Annotated[str, Field(min_length=1)]  # `.env.example` ships it empty
    wandb_mode: Literal["offline", "online"]
