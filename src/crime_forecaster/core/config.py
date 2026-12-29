"""Central application settings and declarative city config loader."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

from crime_forecaster.core.contracts import CityConfig
from crime_forecaster.core.exceptions import CityNotFoundError


def _default_project_root() -> Path:
    """Resolve repository root cleanly for both editable and installed packages."""
    cwd = Path.cwd()
    if (cwd / "configs").is_dir():
        return cwd
    return Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Environment-driven application configuration."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    cors_origin_regex: str | None = None

    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_tracking_username: str | None = None
    mlflow_tracking_password: str | None = None
    auto_fetch_artifacts: bool = False
    enable_live_weather_forecast: bool = True
    dvc_remote_url: str | None = None
    dvc_username: str | None = None
    dvc_password: str | None = None
    socrata_app_token: str | None = None
    acled_api_email: str | None = None
    acled_api_key: str | None = None

    configs_dir: Path = _default_project_root() / "configs"
    data_dir: Path = _default_project_root() / "data"
    artifacts_dir: Path = _default_project_root() / "artifacts"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def effective_cors_origin_regex(self) -> str | None:
        if not self.cors_origin_regex:
            return None
        cleaned = self.cors_origin_regex.strip()
        return cleaned or None

    @property
    def effective_dvc_username(self) -> str | None:
        raw = self.dvc_username or self.mlflow_tracking_username
        return raw.strip() if raw and raw.strip() else None

    @property
    def effective_dvc_password(self) -> str | None:
        raw = self.dvc_password or self.mlflow_tracking_password
        return raw.strip() if raw and raw.strip() else None

    @property
    def project_root(self) -> Path:
        return self.configs_dir.parent


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def load_city_configs(configs_dir: Path | None = None) -> dict[str, CityConfig]:
    """Load all enabled city YAML configs from configs/cities/."""
    base_dir = configs_dir or get_settings().configs_dir
    cities_dir = base_dir / "cities"
    configs: dict[str, CityConfig] = {}
    if not cities_dir.exists():
        return configs

    for path in sorted(cities_dir.glob("*.yaml")):
        with path.open("r", encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh)
        cfg = CityConfig.model_validate(raw)
        if cfg.enabled:
            configs[cfg.city] = cfg
    return configs


def get_city_config(city: str, configs_dir: Path | None = None) -> CityConfig:
    """Fetch a single city configuration or raise CityNotFoundError."""
    configs = load_city_configs(configs_dir)
    if city not in configs:
        raise CityNotFoundError(
            f"City '{city}' is not configured. Available cities: {sorted(configs.keys())}"
        )
    return configs[city]


def load_pipeline_config(configs_dir: Path | None = None) -> dict[str, Any]:
    """Load global ML/XAI/Monitoring thresholds from configs/pipeline.yaml."""
    base_dir = configs_dir or get_settings().configs_dir
    pipeline_path = base_dir / "pipeline.yaml"
    with pipeline_path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh)
    return data
