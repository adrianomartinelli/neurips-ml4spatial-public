"""Write an artifact once, manifest last; read only complete artifacts.

ART-2, ADR 0005.
"""

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger
from pydantic import ValidationError

from ml4spatialbio.identity import Config, Identity, identity_hash
from ml4spatialbio.manifest import Manifest, git_sha
from ml4spatialbio.paths import ArtifactPaths


def refuse_occupied(paths: ArtifactPaths, config: Config, parents: dict[str, Identity]) -> None:
    """Check paths against config and parents, refuse an occupied root, log the config.

    A step that writes an artifact calls it first, before its computation: misnamed paths (the
    same check as `write_artifact`'s) and an occupied root (outputs are write-once) fail before
    the expensive work, and the job log holds the config from the start, as no manifest is
    written until the job ends.
    """
    if identity_hash(config, parents) != paths.identity:
        raise ValueError(f"{paths.root}: config and parents do not hash to {paths.identity}")
    if paths.manifest_path.exists():
        raise FileExistsError(f"{paths.kind} {paths.root} is complete already: nothing to do (outputs are write-once)")
    if paths.root.exists():
        raise FileExistsError(
            f"{paths.kind} {paths.root} is incomplete (no manifest.json): a failed or still-running job left it. "
            "Check squeue; if no job writes it, delete it and run again."
        )
    # A job that fails or still runs has no manifest: this line is its config record.
    logger.info(json.dumps({"identity": paths.identity, "parents": parents, "config": config.model_dump(mode="json")}))


@contextmanager
def write_artifact(paths: ArtifactPaths, config: Config, parents: dict[str, Identity]) -> Iterator[Path]:
    """Create `paths.root`, yield it for the caller's files, then write the manifest.

    Refuses paths that `config` and `parents` do not hash to, and a root that exists. If the
    caller raises, no manifest is written, and readers refuse the incomplete root until someone
    deletes it.
    """
    # The manifest's writer owns this check: a caller that built `paths` from another config or
    # other parents would file this artifact under a wrong identity.
    if identity_hash(config, parents) != paths.identity:
        raise ValueError(f"{paths.root}: config and parents do not hash to {paths.identity}")
    manifest = Manifest(
        kind=paths.kind,
        identity=paths.identity,
        config=config.model_dump(mode="json"),
        parents=parents,
        git_sha=git_sha(),
        created_at=datetime.now(UTC),
    )
    # No exist_ok: a root that another job created since `refuse_occupied` is refused here.
    paths.root.mkdir(parents=True)
    logger.info(f"writing {paths.kind} {paths.root}")
    yield paths.root
    # Written under another name and renamed, so a manifest.json that exists is a complete one.
    paths.partial_manifest_path.write_text(
        manifest.model_copy(update={"created_at": datetime.now(UTC)}).model_dump_json(indent=2)
    )
    os.replace(paths.partial_manifest_path, paths.manifest_path)


def read_artifact(paths: ArtifactPaths, creator: str) -> Manifest:
    """The manifest of the complete artifact at `paths.root`.

    `creator` is the command that writes this artifact; a missing artifact's error names it.
    """
    if not paths.root.exists():
        raise FileNotFoundError(f"{paths.kind} {paths.root} does not exist. Create it with: {creator}")
    if not paths.manifest_path.exists():
        raise FileNotFoundError(
            f"{paths.kind} {paths.root} is incomplete: it has no manifest.json. Delete it and run again: {creator}"
        )
    try:
        manifest = Manifest.model_validate_json(paths.manifest_path.read_text())
    except ValidationError as error:
        raise ValueError(f"{paths.manifest_path} is no valid manifest: {error}") from None
    if (manifest.kind, manifest.identity) != (paths.kind, paths.identity):
        raise ValueError(
            f"{paths.manifest_path} describes {manifest.kind} {manifest.identity}, not {paths.kind} {paths.identity}"
        )
    return manifest
