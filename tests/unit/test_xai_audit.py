"""Unit tests for the ICAI 2026 XAI Robustness, Fidelity & Trust Certification module."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline

from crime_forecaster.core.config import Settings
from crime_forecaster.core.contracts import FeatureContribution
from crime_forecaster.features.builder import ALL_FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS
from crime_forecaster.modeling.split import TemporalSplit
from crime_forecaster.modeling.train import build_model_pipeline
from crime_forecaster.xai import benchmark as benchmark_module
from crime_forecaster.xai.audit import (
    audit_explanation,
    compute_fidelity,
    compute_robustness,
    compute_trust_score,
    normalize_attribution_distribution,
)
from crime_forecaster.xai.benchmark import benchmark_xai_audit
from crime_forecaster.xai.explainer import (
    build_lime_explainer,
    explain_with_lime,
    explain_with_treeshap,
)


def test_zero_attribution_vector_never_produces_nan() -> None:
    """Guards against the XGBoost+SHAP NaN edge case documented in ICAI 2026 Section 4.3.2."""
    dist = normalize_attribution_distribution(np.zeros(5))
    assert np.all(np.isfinite(dist))
    assert float(dist.sum()) == pytest.approx(1.0)


def test_constant_explainer_achieves_perfect_robustness() -> None:
    x = np.array([10.0, 5.0, 2.0, 1.0])
    stds = np.array([2.0, 1.0, 0.5, 0.2])
    robustness = compute_robustness(
        explain_fn=lambda _v: np.array([0.5, 0.3, 0.15, 0.05]),
        x=x,
        feature_stds=stds,
        n_perturbations=15,
    )
    assert robustness == pytest.approx(1.0, abs=1e-6)


def test_audit_explanation_returns_valid_trust_score() -> None:
    weights = np.array([0.6, 0.3, 0.1, 0.0])
    x = np.array([12.0, 8.0, 4.0, 1.0])
    means = np.array([10.0, 7.0, 3.5, 1.0])
    stds = np.array([2.0, 1.5, 1.0, 0.5])

    def predict_fn(v: np.ndarray) -> float:
        return float(np.dot(weights, v))

    def explain_fn(v: np.ndarray) -> np.ndarray:
        return weights * (v - means)

    score = audit_explanation(
        predict_fn=predict_fn,
        explain_fn=explain_fn,
        x=x,
        feature_means=means,
        feature_stds=stds,
        n_perturbations=15,
    )
    assert 0.0 <= score.robustness <= 1.0
    assert 0.0 <= score.fidelity <= 1.0
    assert score.trust_score == pytest.approx(
        compute_trust_score(score.robustness, score.fidelity), abs=1e-3
    )


def test_compute_fidelity_stays_bounded() -> None:
    x = np.array([20.0, 10.0, 2.0])
    base = np.array([5.0, 5.0, 2.0])
    f = compute_fidelity(
        predict_fn=lambda v: float(v[0] * 0.8 + v[1] * 0.2),
        x=x,
        attributions=np.array([12.0, 1.0, 0.0]),
        baseline_values=base,
    )
    assert 0.0 <= f <= 1.0


def test_benchmark_xai_audit_summarizes_sampled_rows() -> None:
    class LinearModel:
        def predict(self, frame: pd.DataFrame) -> np.ndarray:
            weights = np.arange(1, len(NUMERIC_FEATURE_COLUMNS) + 1, dtype=float)
            return frame[list(NUMERIC_FEATURE_COLUMNS)].to_numpy(dtype=float) @ weights

    rows = []
    for row_idx in range(5):
        row = {
            column: float(row_idx + idx + 1) for idx, column in enumerate(NUMERIC_FEATURE_COLUMNS)
        }
        row.update({"area_id": str(row_idx), "crime_family": "property"})
        rows.append(row)
    test_rows = pd.DataFrame(rows, columns=ALL_FEATURE_COLUMNS)
    means = test_rows[list(NUMERIC_FEATURE_COLUMNS)].mean().to_numpy(dtype=float)
    stds = test_rows[list(NUMERIC_FEATURE_COLUMNS)].std(ddof=0).to_numpy(dtype=float)

    result = benchmark_xai_audit(
        model=LinearModel(),
        test_rows=test_rows,
        feature_means=means,
        feature_stds=stds,
        n_samples=3,
        audit_config={"n_perturbations": 5},
    )

    assert result["n_samples"] == 3
    for metric in ("robustness", "fidelity", "trust_score"):
        assert 0.0 <= float(result[f"{metric}_mean"]) <= 1.0
        assert 0.0 <= float(result[f"{metric}_std"]) <= 1.0
    assert 0.0 <= float(result["certified_pct"]) <= 100.0
    assert float(result["mean_latency_ms"]) >= 0.0


def test_treeshap_wrapper_supports_fitted_tree_pipeline() -> None:
    pytest.importorskip("shap")
    rows = [
        {column: float(row_idx + idx + 1) for idx, column in enumerate(NUMERIC_FEATURE_COLUMNS)}
        | {"area_id": str(row_idx), "crime_family": "property"}
        for row_idx in range(8)
    ]
    frame = pd.DataFrame(rows, columns=ALL_FEATURE_COLUMNS)
    target = np.arange(8, dtype=float)
    model = build_model_pipeline("random_forest", random_seed=42)
    model.fit(frame[list(ALL_FEATURE_COLUMNS)], target)

    contributions = explain_with_treeshap(
        model=model,
        row_df=frame.iloc[[0]],
        numeric_features=NUMERIC_FEATURE_COLUMNS,
    )

    assert contributions
    assert {contribution.feature for contribution in contributions}.issubset(
        set(NUMERIC_FEATURE_COLUMNS)
    )
    assert all(np.isfinite(contribution.shap_value) for contribution in contributions)


def test_lime_wrapper_supports_fitted_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    if importlib.util.find_spec("lime") is None:
        from types import ModuleType

        class _StubExplanation:
            def __init__(self, n_features: int) -> None:
                self.local_exp = {1: [(idx, float(n_features - idx)) for idx in range(n_features)]}

        class _StubLimeTabularExplainer:
            def __init__(self, training_data: np.ndarray, **_kwargs: object) -> None:
                self.n_features = training_data.shape[1]

            def explain_instance(
                self, instance: np.ndarray, predict_fn: object, **_kwargs: object
            ) -> _StubExplanation:
                preds = predict_fn(np.vstack([instance, instance]))  # type: ignore[operator]
                assert len(preds) == 2
                return _StubExplanation(self.n_features)

        lime_pkg = ModuleType("lime")
        lime_tabular_mod = ModuleType("lime.lime_tabular")
        lime_tabular_mod.LimeTabularExplainer = _StubLimeTabularExplainer  # type: ignore[attr-defined]
        lime_pkg.lime_tabular = lime_tabular_mod  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "lime", lime_pkg)
        monkeypatch.setitem(sys.modules, "lime.lime_tabular", lime_tabular_mod)

    rows = [
        {column: float(row_idx + idx + 1) for idx, column in enumerate(NUMERIC_FEATURE_COLUMNS)}
        | {"area_id": str(row_idx), "crime_family": "property"}
        for row_idx in range(8)
    ]
    frame = pd.DataFrame(rows, columns=ALL_FEATURE_COLUMNS)
    target = np.arange(8, dtype=float)
    model = build_model_pipeline("hist_gradient_boosting_poisson", random_seed=42)
    model.fit(frame[list(ALL_FEATURE_COLUMNS)], target)

    explainer = build_lime_explainer(
        frame,
        NUMERIC_FEATURE_COLUMNS,
        classification=False,
    )
    contributions = explain_with_lime(
        model=model,
        row_df=frame.iloc[[0]],
        numeric_features=NUMERIC_FEATURE_COLUMNS,
        explainer=explainer,
        num_samples=50,
    )

    assert len(contributions) == len(NUMERIC_FEATURE_COLUMNS)
    assert all(isinstance(c, FeatureContribution) for c in contributions)


def test_benchmark_cli_accepts_external_model_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    data_path = tmp_path / "data" / "processed" / "chicago.parquet"
    data_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "period_start": pd.to_datetime(["2025-12-29"]),
            **{column: [float(index + 1)] for index, column in enumerate(NUMERIC_FEATURE_COLUMNS)},
        }
    ).to_parquet(data_path, index=False)
    weather_path = tmp_path / "data" / "processed" / "chicago_weather.parquet"
    weather_path.write_bytes(b"placeholder")

    model_path = tmp_path / "models" / "random_forest" / "model.pkl"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"external model")

    settings = Settings(
        configs_dir=tmp_path / "configs",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    )
    pipeline_config = {
        "pipeline": {"random_seed": 42},
        "temporal_split": {"train_end": "2024-12-31", "val_end": "2025-12-31"},
        "xai_audit": {
            "benchmark_n_samples": 30,
            "perturbation_sigma": 0.1,
            "n_perturbations": 30,
            "alpha_robustness": 0.5,
            "beta_fidelity": 0.5,
            "min_certified_trust_score": 0.75,
        },
    }
    train_frame = pd.DataFrame({column: [1.0, 2.0] for column in NUMERIC_FEATURE_COLUMNS})
    test_frame = pd.DataFrame({column: [3.0] for column in NUMERIC_FEATURE_COLUMNS})

    monkeypatch.setattr(benchmark_module, "get_settings", lambda: settings)
    monkeypatch.setattr(
        benchmark_module,
        "load_pipeline_config",
        lambda _configs_dir: pipeline_config,
    )
    monkeypatch.setattr(
        benchmark_module,
        "get_city_config",
        lambda _city, _configs_dir: SimpleNamespace(country_code="US"),
    )
    seen_weather_paths: list[Path | None] = []

    def stub_build_features(
        frame: pd.DataFrame, country_code: str, weather_path: Path | None = None
    ) -> pd.DataFrame:
        seen_weather_paths.append(weather_path)
        return frame

    monkeypatch.setattr(
        benchmark_module,
        "build_features",
        stub_build_features,
    )
    monkeypatch.setattr(
        benchmark_module,
        "temporal_train_val_test_split",
        lambda _frame, train_end, val_end: TemporalSplit(
            train=train_frame,
            val=test_frame,
            test=test_frame,
        ),
    )
    monkeypatch.setattr(benchmark_module.joblib, "load", lambda _path: object())
    monkeypatch.setattr(
        benchmark_module,
        "benchmark_xai_audit",
        lambda **_kwargs: {
            "n_samples": 30,
            "robustness_mean": 0.9,
            "robustness_std": 0.1,
            "fidelity_mean": 0.8,
            "fidelity_std": 0.1,
            "trust_score_mean": 0.85,
            "trust_score_std": 0.1,
            "certified_pct": 100.0,
            "mean_latency_ms": 10.0,
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--city",
            "chicago",
            "--model-name",
            "random_forest",
            "--model-path",
            str(model_path),
        ],
    )

    benchmark_module.main()

    output_path = settings.artifacts_dir / "reports" / "chicago_xai_benchmark_random_forest.json"
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["city"] == "chicago"
    assert payload["model_name"] == "random_forest"
    assert seen_weather_paths == [weather_path]
    assert json.loads(capsys.readouterr().out)["model_name"] == "random_forest"


def _sample_pipeline(estimator: object) -> tuple[Pipeline, pd.DataFrame]:
    df = pd.DataFrame(
        {
            "lag_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "lag_2": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
        }
    )
    y = np.array([2.0, 3.0, 5.0, 6.0, 8.0, 9.0])
    pre = ColumnTransformer([("num", "passthrough", ["lag_1", "lag_2"])])
    pipe = Pipeline([("preprocessor", pre), ("model", estimator)])
    pipe.fit(df, y)
    return pipe, df


def test_explain_with_treeshap_supports_hist_gb_and_poisson_fallback() -> None:
    if importlib.util.find_spec("shap") is None:
        pytest.skip("optional 'shap' dependency not installed")

    hgb_pipe, df = _sample_pipeline(HistGradientBoostingRegressor(max_iter=10, random_state=42))
    hgb_contribs = explain_with_treeshap(hgb_pipe, df.iloc[[0]], ["lag_1", "lag_2"])
    assert len(hgb_contribs) == 2
    assert all(isinstance(c, FeatureContribution) for c in hgb_contribs)
    assert {c.feature for c in hgb_contribs} == {"lag_1", "lag_2"}

    poisson_pipe, _ = _sample_pipeline(PoissonRegressor())
    poisson_contribs = explain_with_treeshap(
        poisson_pipe,
        df.iloc[[0]],
        ["lag_1", "lag_2"],
        background_means={"lag_1": 3.5, "lag_2": 3.5},
    )
    assert len(poisson_contribs) == 2
    assert all(isinstance(c, FeatureContribution) for c in poisson_contribs)
    assert {c.feature for c in poisson_contribs} == {"lag_1", "lag_2"}


def test_explain_with_lime_returns_feature_contributions() -> None:
    pipe, df = _sample_pipeline(PoissonRegressor())

    class _StubExplanation:
        def __init__(self) -> None:
            self.local_exp = {1: [(1, 0.75), (0, -0.25)]}

    class _StubLimeExplainer:
        def explain_instance(
            self, instance: np.ndarray, predict_fn: object, **_kwargs: object
        ) -> object:
            preds = predict_fn(np.vstack([instance, instance]))  # type: ignore[operator]
            assert len(preds) == 2
            return _StubExplanation()

    contribs = explain_with_lime(pipe, df.iloc[[0]], ["lag_1", "lag_2"], _StubLimeExplainer())
    assert [c.feature for c in contribs] == ["lag_2", "lag_1"]
    assert all(isinstance(c, FeatureContribution) for c in contribs)
    assert contribs[0].shap_value == pytest.approx(0.75)


def test_benchmark_compare_cli_exports_trust_table_fast_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Build minimal synthetic featured rows compatible with ALL_FEATURE_COLUMNS
    rows = pd.DataFrame(
        {
            col: [1.0, 2.0, 3.0, 4.0] if col in NUMERIC_FEATURE_COLUMNS else ["1", "1", "2", "2"]
            for col in ALL_FEATURE_COLUMNS
        }
    )
    rows["period_start"] = pd.to_datetime(
        ["2024-01-01", "2024-01-08", "2026-01-05", "2026-01-12"]
    ).date
    rows["incident_count"] = [5, 6, 7, 8]
    rows["city"] = "chicago"
    rows["area_name"] = "Area"
    rows["time_step"] = "week"

    full_pipe = build_model_pipeline("hist_gradient_boosting_poisson", random_seed=42)
    full_pipe.fit(rows[list(ALL_FEATURE_COLUMNS)], rows["incident_count"])

    means = rows[list(NUMERIC_FEATURE_COLUMNS)].mean().to_numpy(dtype=float)
    stds = rows[list(NUMERIC_FEATURE_COLUMNS)].std(ddof=0).to_numpy(dtype=float)
    fast_cfg = {"n_perturbations": 2, "perturbation_sigma": 0.1}

    occ_res = benchmark_xai_audit(
        model=full_pipe,
        test_rows=rows.iloc[2:],
        feature_means=means,
        feature_stds=stds,
        n_samples=2,
        audit_config=fast_cfg,
        seed=42,
        explainer="occlusion",
    )
    assert occ_res["explainer"] == "occlusion"
    assert np.isfinite(float(occ_res["trust_score_mean"]))

    if importlib.util.find_spec("shap") is not None:
        shap_res = benchmark_xai_audit(
            model=full_pipe,
            test_rows=rows.iloc[2:],
            feature_means=means,
            feature_stds=stds,
            n_samples=2,
            audit_config=fast_cfg,
            seed=42,
            explainer="treeshap",
        )
        assert shap_res["explainer"] == "treeshap"
        assert np.isfinite(float(shap_res["trust_score_mean"]))

    settings = Settings(
        configs_dir=Path(__file__).resolve().parents[2] / "configs",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    )
    (settings.data_dir / "processed").mkdir(parents=True, exist_ok=True)
    rows.to_parquet(settings.data_dir / "processed" / "chicago.parquet", index=False)
    model_path = settings.artifacts_dir / "models" / "chicago" / "model.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_pipe, model_path)

    monkeypatch.setattr(benchmark_module, "get_settings", lambda: settings)
    monkeypatch.setattr(
        benchmark_module,
        "load_pipeline_config",
        lambda _dir: {
            "pipeline": {"random_seed": 42},
            "temporal_split": {"train_end": "2024-12-31", "val_end": "2025-12-31"},
            "xai_audit": {
                "benchmark_n_samples": 2,
                "n_perturbations": 2,
                "perturbation_sigma": 0.1,
            },
        },
    )
    monkeypatch.setattr(
        benchmark_module,
        "build_features",
        lambda raw_df, **_kw: raw_df,
    )
    logged_calls: list[Path] = []
    monkeypatch.setattr(
        benchmark_module,
        "_log_trust_table_to_mlflow",
        lambda _city, _model, path, _rows: logged_calls.append(path),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark.py", "--city", "chicago", "--compare", "--n-samples", "2"],
    )

    benchmark_module.main()

    table_path = settings.artifacts_dir / "reports" / "xai_trust_table_chicago.json"
    assert table_path.is_file()
    assert logged_calls == [table_path]
    payload = json.loads(table_path.read_text(encoding="utf-8"))
    assert payload["n_samples"] == 2
    assert len(payload["explainers"]) >= 1
    for row in payload["explainers"]:
        assert np.isfinite(row["robustness_mean"])
        assert np.isfinite(row["fidelity_mean"])
        assert np.isfinite(row["trust_score_mean"])
