import { useEffect, useState } from "react";
import {
  fetchCities,
  fetchExplanation,
  fetchForecast,
  fetchMonitoring,
} from "./api/client";
import { EthicsBanner } from "./components/EthicsBanner";
import { HotspotMap } from "./components/map/HotspotMap";
import { XaiTrustPanel } from "./components/XaiTrustPanel";
import type {
  CitySummary,
  ExplainResponse,
  ForecastResponse,
  MonitoringResponse,
} from "./types/api";

export function App() {
  const [cities, setCities] = useState<CitySummary[]>([]);
  const [selectedCityKey, setSelectedCityKey] = useState<string>("chicago");
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [monitoring, setMonitoring] = useState<MonitoringResponse | null>(null);
  const [selectedAreaId, setSelectedAreaId] = useState<string | null>(null);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [explainError, setExplainError] = useState<string | null>(null);

  useEffect(() => {
    fetchCities()
      .then((list) => {
        setCities(list);
        if (list.length > 0 && !list.some((c) => c.city === selectedCityKey)) {
          setSelectedCityKey(list[0].city);
        }
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  useEffect(() => {
    setError(null);
    setExplanation(null);
    Promise.all([
      fetchForecast(selectedCityKey),
      fetchMonitoring(selectedCityKey),
    ])
      .then(([fc, mon]) => {
        setForecast(fc);
        setMonitoring(mon);
        if (fc.forecasts.length > 0) {
          setSelectedAreaId(fc.forecasts[0].area_id);
        }
      })
      .catch((err: Error) => setError(err.message));
  }, [selectedCityKey]);

  useEffect(() => {
    if (!selectedAreaId) {
      setExplanation(null);
      return;
    }

    let cancelled = false;

    setExplainLoading(true);
    setExplanation(null);
    setExplainError(null);

    fetchExplanation(selectedCityKey, selectedAreaId)
      .then((result) => {
        if (cancelled) return;

        // Never display an explanation belonging to another area.
        if (result.area_id.trim() !== selectedAreaId.trim()) {
          setExplanation(null);
          setExplainError(
            `The API returned an explanation for ${result.area_name}, ` +
              `but the selected area has ID ${selectedAreaId}.`,
          );
          return;
        }

        setExplanation(result);
      })
      .catch((err: Error) => {
        if (!cancelled) {
          setExplainError(err.message);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setExplainLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [selectedCityKey, selectedAreaId]);

  const activeCity = cities.find((c) => c.city === selectedCityKey) ?? null;

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div>
          <h1>Crime Hotspot Forecaster</h1>
          <p className="subtitle">
            Country-Agnostic MLOps Pipeline · Evidently Monitoring · ICAI 2026
            XAI Audit
          </p>
        </div>

        <div className="controls">
          <label htmlFor="city-select">Location:</label>
          <select
            id="city-select"
            value={selectedCityKey}
            onChange={(e) => setSelectedCityKey(e.target.value)}
          >
            {cities.map((c) => (
              <option key={c.city} value={c.city}>
                {c.display_name} ({c.time_step})
              </option>
            ))}
          </select>

          {monitoring && (
            <span
              className={`pill ${
                monitoring.status.should_retrain ? "pill--warn" : "pill--ok"
              }`}
            >
              {monitoring.status.should_retrain
                ? "Drift / Retrain Triggered"
                : "Monitoring Healthy"}{" "}
              · Drift{" "}
              {(monitoring.status.drifted_feature_share * 100).toFixed(0)}%
            </span>
          )}
        </div>
      </header>

      {error && (
        <div className="error-banner">
          API unreachable ({error}). Start backend with{" "}
          <code>make run-api</code>.
        </div>
      )}

      {activeCity && forecast && (
        <EthicsBanner
          caveat={forecast.ethical_caveat}
          targetScope={activeCity.target_scope}
          isDemoFallback={forecast.is_demo_fallback}
        />
      )}

      <main className="grid-layout">
        <section className="card map-card">
          <div className="card-header">
            <h2>
              Next {activeCity?.time_step ?? "period"} Forecast:{" "}
              {forecast?.target_period ?? "—"}
            </h2>
            <small>Model: {forecast?.model_name ?? "loading..."}</small>
          </div>
          {activeCity && forecast && (
            <HotspotMap
              city={activeCity}
              forecasts={forecast.forecasts}
              selectedAreaId={selectedAreaId}
              onSelectArea={setSelectedAreaId}
              isDemoFallback={forecast.is_demo_fallback}
            />
          )}
        </section>

        <aside className="side-stack">
          <XaiTrustPanel
            explanation={explanation}
            loading={explainLoading}
            error={explainError}
          />

          <div className="card">
            <h3>Top Forecasted Areas ({activeCity?.area_unit ?? "Area"})</h3>
            <table className="hotspot-table">
              <thead>
                <tr>
                  <th>Area</th>
                  <th>Forecast</th>
                  <th>95% CI</th>
                  <th>Delta</th>
                </tr>
              </thead>
              <tbody>
                {(forecast?.forecasts ?? []).slice(0, 8).map((row) => (
                  <tr
                    key={row.area_id}
                    className={
                      row.area_id === selectedAreaId ? "row-selected" : ""
                    }
                    onClick={() => setSelectedAreaId(row.area_id)}
                  >
                    <td>{row.area_name}</td>
                    <td>{row.predicted_count.toFixed(1)}</td>
                    <td>
                      {row.lower_bound.toFixed(0)}–{row.upper_bound.toFixed(0)}
                    </td>
                    <td>
                      {row.delta_pct !== null
                        ? `${row.delta_pct >= 0 ? "+" : ""}${row.delta_pct.toFixed(1)}%`
                        : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </aside>
      </main>
    </div>
  );
}
