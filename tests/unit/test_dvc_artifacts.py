"""Unit tests for runtime DVC artifact parsing and sync."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import httpx
import pytest

from crime_forecaster.core import artifacts as artifacts_mod
from crime_forecaster.core.artifacts import (
    parse_dvc_lock_artifacts,
    parse_dvc_remote_url,
    sync_dvc_artifacts,
)
from crime_forecaster.core.config import Settings


def _write_sample_dvc_files(root: Path, files_to_hashes: dict[str, str]) -> None:
    dvc_dir = root / ".dvc"
    dvc_dir.mkdir(parents=True, exist_ok=True)
    (dvc_dir / "config").write_text(
        "[core]\n    remote = origin\n['remote \"origin\"']\n    url = https://dagshub.com/org/repo.dvc\n",
        encoding="utf-8",
    )
    outs_yaml = "\n".join(
        f"    - path: {rel_path}\n      hash: md5\n      md5: {md5}\n      size: 12"
        for rel_path, md5 in files_to_hashes.items()
    )
    (root / "dvc.lock").write_text(
        f"schema: '2.0'\nstages:\n  stage_one:\n    outs:\n{outs_yaml}\n",
        encoding="utf-8",
    )


def test_parse_dvc_remote_url_and_lock_filtering(tmp_path: Path) -> None:
    parquet_md5 = hashlib.md5(b"chicago-parquet").hexdigest()
    model_md5 = hashlib.md5(b"chicago-model").hexdigest()
    meta_md5 = hashlib.md5(b"chicago-metadata").hexdigest()
    _write_sample_dvc_files(
        tmp_path,
        {
            "data/processed/chicago.parquet": parquet_md5,
            "artifacts/models/chicago/model.pkl": model_md5,
            "artifacts/models/chicago/metadata.json": meta_md5,
        },
    )

    assert parse_dvc_remote_url(tmp_path / ".dvc" / "config") == (
        "https://dagshub.com/org/repo.dvc"
    )
    artifacts = parse_dvc_lock_artifacts(tmp_path / "dvc.lock")
    assert [a.rel_path for a in artifacts] == [
        "data/processed/chicago.parquet",
        "artifacts/models/chicago/model.pkl",
    ]


def test_sync_dvc_artifacts_downloads_caches_and_supports_fallback_url(tmp_path: Path) -> None:
    parquet_bytes = b"parquet-payload"
    model_bytes = b"pickle-payload"
    parquet_md5 = hashlib.md5(parquet_bytes).hexdigest()
    model_md5 = hashlib.md5(model_bytes).hexdigest()
    _write_sample_dvc_files(
        tmp_path,
        {
            "data/processed/chicago.parquet": parquet_md5,
            "artifacts/models/chicago/model.pkl": model_md5,
        },
    )

    requests_seen: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((str(request.url), request.headers.get("authorization")))
        url_str = str(request.url)
        if url_str.endswith(f"/files/md5/{parquet_md5[:2]}/{parquet_md5[2:]}"):
            return httpx.Response(200, content=parquet_bytes)
        if url_str.endswith(f"/files/md5/{model_md5[:2]}/{model_md5[2:]}"):
            return httpx.Response(404)
        if url_str.endswith(f"/{model_md5[:2]}/{model_md5[2:]}"):
            return httpx.Response(200, content=model_bytes)
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first_run = sync_dvc_artifacts(
            project_root=tmp_path,
            username="alice",
            password="secret-token",
            client=client,
        )
        second_run = sync_dvc_artifacts(
            project_root=tmp_path,
            username="alice",
            password="secret-token",
            client=client,
        )

    assert first_run == {
        "data/processed/chicago.parquet": "downloaded",
        "artifacts/models/chicago/model.pkl": "downloaded",
    }
    assert second_run == {
        "data/processed/chicago.parquet": "cached",
        "artifacts/models/chicago/model.pkl": "cached",
    }
    assert (tmp_path / "data/processed/chicago.parquet").read_bytes() == parquet_bytes
    assert (tmp_path / "artifacts/models/chicago/model.pkl").read_bytes() == model_bytes
    assert len(requests_seen) == 3
    assert all(auth and auth.startswith("Basic ") for _, auth in requests_seen)


def test_sync_dvc_artifacts_handles_unauthorized_and_checksum_mismatch(tmp_path: Path) -> None:
    expected_md5 = hashlib.md5(b"expected").hexdigest()
    _write_sample_dvc_files(tmp_path, {"data/processed/chicago.parquet": expected_md5})

    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(401))) as unauth:
        res_401 = sync_dvc_artifacts(project_root=tmp_path, client=unauth)
    assert res_401 == {"data/processed/chicago.parquet": "failed"}
    assert not (tmp_path / "data/processed/chicago.parquet").exists()

    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"corrupted"))
    ) as corrupt:
        res_corrupt = sync_dvc_artifacts(project_root=tmp_path, client=corrupt)
    assert res_corrupt == {"data/processed/chicago.parquet": "failed"}
    assert not (tmp_path / "data/processed/chicago.parquet").exists()


def test_sync_dvc_artifacts_verifies_local_cache_without_remote_url(tmp_path: Path) -> None:
    parquet_bytes = b"bundled-parquet"
    model_bytes = b"bundled-model"
    parquet_md5 = hashlib.md5(parquet_bytes).hexdigest()
    model_md5 = hashlib.md5(model_bytes).hexdigest()

    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "chicago.parquet").write_bytes(parquet_bytes)
    (tmp_path / "dvc.lock").write_text(
        "schema: '2.0'\nstages:\n  stage_one:\n    outs:\n"
        f"    - path: data/processed/chicago.parquet\n      hash: md5\n      md5: {parquet_md5}\n"
        "    - path: artifacts/models/chicago/model.pkl\n"
        f"      hash: md5\n      md5: {model_md5}\n",
        encoding="utf-8",
    )

    statuses = sync_dvc_artifacts(project_root=tmp_path)
    assert statuses == {
        "data/processed/chicago.parquet": "cached",
        "artifacts/models/chicago/model.pkl": "failed",
    }


def test_artifacts_cli_strict_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parquet_bytes = b"cached-output"
    parquet_md5 = hashlib.md5(parquet_bytes).hexdigest()
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir(parents=True)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "dvc.lock").write_text(
        "schema: '2.0'\nstages:\n  stage_one:\n    outs:\n"
        f"    - path: data/processed/chicago.parquet\n      hash: md5\n      md5: {parquet_md5}\n",
        encoding="utf-8",
    )

    custom_settings = Settings(
        configs_dir=configs_dir,
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    )
    monkeypatch.setattr(artifacts_mod, "get_settings", lambda: custom_settings)

    # Missing output with no remote fails strictly
    monkeypatch.setattr(sys, "argv", ["artifacts", "--strict"])
    with pytest.raises(SystemExit) as exc_info:
        artifacts_mod.main()
    assert exc_info.value.code == 1
    assert '"failed"' in capsys.readouterr().out

    # Present MD5-verified output passes strictly even without a remote URL
    (tmp_path / "data" / "processed" / "chicago.parquet").write_bytes(parquet_bytes)
    artifacts_mod.main()
    assert '"cached"' in capsys.readouterr().out
