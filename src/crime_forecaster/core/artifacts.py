"""Lightweight runtime sync for DVC-tracked data and model artifacts."""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml

from crime_forecaster.core.config import get_settings

logger = logging.getLogger(__name__)

_HEX_MD5_RE = re.compile(r"^[0-9a-f]{32}$")
_REMOTE_SECTION_RE = re.compile(r"""^['"]?remote\s+["']([^"']+)["']['"]?$""")


@dataclass(frozen=True)
class DvcArtifact:
    """Output file descriptor resolved from dvc.lock."""

    rel_path: str
    md5: str
    size: int | None = None


def parse_dvc_remote_url(dvc_config_path: Path) -> str | None:
    """Resolve the default DVC remote URL from `.dvc/config`."""
    if not dvc_config_path.is_file():
        return None

    parser = configparser.ConfigParser()
    parser.read(dvc_config_path, encoding="utf-8")

    remote_name = parser.get("core", "remote", fallback="origin").strip().strip("\"'")
    for section in parser.sections():
        stripped = section.strip()
        if stripped in {f"'remote \"{remote_name}\"'", f'remote "{remote_name}"'}:
            url = parser.get(section, "url", fallback="").strip()
            return url.rstrip("/") if url else None
        match = _REMOTE_SECTION_RE.match(stripped)
        if match and match.group(1) == remote_name:
            url = parser.get(section, "url", fallback="").strip()
            return url.rstrip("/") if url else None
    return None


def _is_runtime_artifact(rel_path: str) -> bool:
    return (rel_path.startswith("data/processed/") and rel_path.endswith(".parquet")) or (
        rel_path.startswith("artifacts/models/") and rel_path.endswith(".pkl")
    )


def parse_dvc_lock_artifacts(dvc_lock_path: Path) -> list[DvcArtifact]:
    """Extract runtime `.parquet` and `.pkl` artifacts declared in `dvc.lock`."""
    if not dvc_lock_path.is_file():
        return []

    raw = yaml.safe_load(dvc_lock_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return []

    stages = raw.get("stages")
    if not isinstance(stages, dict):
        return []

    artifacts: list[DvcArtifact] = []
    seen_paths: set[str] = set()
    for stage_data in stages.values():
        if not isinstance(stage_data, dict):
            continue
        outs = stage_data.get("outs")
        if not isinstance(outs, list):
            continue
        for entry in outs:
            if not isinstance(entry, dict):
                continue
            raw_path = entry.get("path")
            raw_md5 = entry.get("md5")
            if not isinstance(raw_path, str) or not isinstance(raw_md5, str):
                continue
            rel_path = Path(raw_path).as_posix().lstrip("./")
            md5 = raw_md5.strip().lower()
            if not _is_runtime_artifact(rel_path) or not _HEX_MD5_RE.match(md5):
                continue
            if rel_path in seen_paths:
                continue
            seen_paths.add(rel_path)
            raw_size = entry.get("size")
            size = int(raw_size) if isinstance(raw_size, int) else None
            artifacts.append(DvcArtifact(rel_path=rel_path, md5=md5, size=size))

    return artifacts


def _file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_artifact(
    client: httpx.Client,
    remote_base: str,
    artifact: DvcArtifact,
    target: Path,
    auth: tuple[str, str] | None,
) -> None:
    prefix, rest = artifact.md5[:2], artifact.md5[2:]
    primary_url = f"{remote_base}/files/md5/{prefix}/{rest}"
    fallback_url = f"{remote_base}/{prefix}/{rest}"

    response = client.get(primary_url, auth=auth)
    if response.status_code == 404:
        response = client.get(fallback_url, auth=auth)
    response.raise_for_status()

    actual_md5 = hashlib.md5(response.content).hexdigest()
    if actual_md5 != artifact.md5:
        raise ValueError(
            f"MD5 mismatch for {artifact.rel_path}: expected {artifact.md5}, got {actual_md5}"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    try:
        tmp_path.write_bytes(response.content)
        tmp_path.replace(target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def sync_dvc_artifacts(
    project_root: Path,
    remote_url: str | None = None,
    username: str | None = None,
    password: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, str]:
    """Ensure DVC-tracked runtime artifacts from `dvc.lock` exist locally with matching MD5."""
    artifacts = parse_dvc_lock_artifacts(project_root / "dvc.lock")
    if not artifacts:
        return {}

    resolved_remote = (
        remote_url.strip().rstrip("/") if remote_url and remote_url.strip() else None
    ) or parse_dvc_remote_url(project_root / ".dvc" / "config")

    auth = (username, password) if (username and password) else None
    statuses: dict[str, str] = {}
    owned_client: httpx.Client | None = None

    try:
        for artifact in artifacts:
            target = project_root / artifact.rel_path
            if target.is_file() and _file_md5(target) == artifact.md5:
                statuses[artifact.rel_path] = "cached"
                continue

            if not resolved_remote:
                logger.warning(
                    "No DVC remote URL configured; cannot fetch missing artifact %s.",
                    artifact.rel_path,
                )
                statuses[artifact.rel_path] = "failed"
                continue

            if client is None and owned_client is None:
                owned_client = httpx.Client(timeout=60.0, follow_redirects=True)
            active_client = client or owned_client
            if active_client is None:  # pragma: no cover
                raise RuntimeError("HTTP client unavailable for artifact download.")

            try:
                _download_artifact(active_client, resolved_remote, artifact, target, auth=auth)
                statuses[artifact.rel_path] = "downloaded"
                logger.info("Synced DVC artifact %s (%s)", artifact.rel_path, artifact.md5[:8])
            except (httpx.HTTPError, OSError, ValueError) as exc:
                statuses[artifact.rel_path] = "failed"
                logger.warning("Failed to sync DVC artifact %s: %s", artifact.rel_path, exc)
    finally:
        if owned_client is not None:
            owned_client.close()

    return statuses


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync DVC runtime artifacts from dvc.lock.")
    parser.add_argument("--remote-url", default=None, help="Optional DVC remote override")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 if any DVC runtime output fails to resolve.",
    )
    args = parser.parse_args()

    settings = get_settings()
    expected_artifacts = parse_dvc_lock_artifacts(settings.project_root / "dvc.lock")
    result = sync_dvc_artifacts(
        project_root=settings.project_root,
        remote_url=args.remote_url or settings.dvc_remote_url,
        username=settings.effective_dvc_username,
        password=settings.effective_dvc_password,
    )
    print(json.dumps(result, indent=2))
    if args.strict:
        unresolved = [
            artifact.rel_path
            for artifact in expected_artifacts
            if result.get(artifact.rel_path) not in {"cached", "downloaded"}
        ]
        if unresolved or any(status == "failed" for status in result.values()):
            sys.exit(1)


if __name__ == "__main__":
    main()
