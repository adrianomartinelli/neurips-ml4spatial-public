"""Artifact identity: a hash of a config and its parents' identities.

RUN-1, ADR 0004.
"""

import hashlib
import json
from typing import Annotated, ClassVar

from pydantic import BaseModel, ConfigDict, Field

Identity = Annotated[str, Field(pattern=r"^[0-9a-f]{16}$")]


class Config(BaseModel):
    """Base of every run config: strict keys and the fields to leave unhashed.

    A subclass lists in `_identity_exclude` the fields that change how a run executes but not
    what it computes, each with a one-line reason (RUN-2). Every other field is identity.
    """

    # Frozen: a config changed after its identity was computed would no longer hash to its path.
    model_config = ConfigDict(extra="forbid", frozen=True)

    _identity_exclude: ClassVar[frozenset[str]] = frozenset()


def _exclude(config: Config) -> dict:
    """The `model_dump` exclude spec of `config`, recursing into nested configs."""
    unknown = config._identity_exclude - type(config).model_fields.keys()
    assert not unknown, f"{type(config).__name__}._identity_exclude names no field: {sorted(unknown)}"
    spec: dict = {name: True for name in config._identity_exclude}
    for name in type(config).model_fields.keys() - config._identity_exclude:
        value = getattr(config, name)
        where = f"{type(config).__name__}.{name}"
        # Excludes are applied to nested configs only; models inside a container would keep theirs.
        items = list(value.values()) if isinstance(value, dict) else []
        if isinstance(value, list | tuple | set):
            items = list(value)
        assert not any(isinstance(item, BaseModel) for item in items), f"{where}: no models inside a container"
        if isinstance(value, BaseModel):
            assert isinstance(value, Config), f"{where} is a {type(value).__name__}, not a Config"
            if nested := _exclude(value):
                spec[name] = nested
    return spec


def identity_hash(config: Config, parents: dict[str, str]) -> str:
    """Hash `config` without its execution-only fields, with its parents' identities.

    Canonical JSON (sorted keys, no whitespace) of the dump makes the hash independent of field
    and dict order and the same in every process. 16 hex characters (64 bits) keep paths short;
    a collision among even a million artifacts has a chance of about 3e-8, and the write-once
    writer refuses the occupied path instead of overwriting it.
    """
    payload = {"config": config.model_dump(mode="json", exclude=_exclude(config)), "parents": parents}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]
