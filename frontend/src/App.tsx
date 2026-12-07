import { useEffect, useMemo, useState } from "react";
import {
  fetchCities,
  fetchExplanation,
  fetchForecast,
  fetchMonitoring,
} from "./api/client";
import { EthicsBanner } from "./components/EthicsBanner";
import { HotspotMap } from "./components/map/HotspotMap";
import { XaiTrustPanel } from "./components/XaiTrustPanel";
import { Icon } from "./components/Icon";
import type {
  CitySummary,
  ExplainResponse,
  ForecastResponse,
  MonitoringResponse,
} from "./types/api";

type Theme = "light" | "dark";

const numberFormat = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 1,
});

function formatDelta(value: number | null) {
  if (value === null) return "—";
  return `${value > 0 ? "+" : ""}${value.toFixed(1)}%`;
}

function getRiskLevel(value: number, max: number) {
  const ratio = max > 0 ? value / max : 0;
  if (ratio >= 0.72) return "high";
  if (ratio >= 0.4) return "elevated";
  return "lower";
}

export function App() {
  const [cities, setCities] = useState<CitySummary[]>([]);
  const [selectedCityKey, setSelectedCityKey] = useState<string>("chicago");
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [monitoring, setMonitoring] = useState<MonitoringResponse | null>(null);
  const [selectedAreaId, setSelectedAreaId] = useState<string | null>(null);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [explainError, setExplainError] = useState<string | null>(null);
  const [searchTerm, setSearchTerm] = useState("");
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = window.localStorage.getItem("sentinel-theme");
    return saved === "light" || saved === "dark" ? saved : "light";
  });
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("sentinel-theme", theme);
  }, [theme]);

  useEffect(() => {
    let cancelled = false;
    fetchCities()
      .then((list) => {
        if (cancelled) return;
        setCities(list);
        if (
          list.length > 0 &&
          !list.some((city) => city.city === selectedCityKey)
        ) {
          setSelectedCityKey(list[0].city);
        }
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    setIsLoading(true);
    setError(null);
    setForecast(null);
    setMonitoring(null);
    setExplanation(null);
    setSelectedAreaId(null);

    Promise.all([
      fetchForecast(selectedCityKey),
      fetchMonitoring(selectedCityKey),
    ])
      .then(([nextForecast, nextMonitoring]) => {
        if (cancelled) return;
        setForecast(nextForecast);
        setMonitoring(nextMonitoring);
        if (nextForecast.forecasts.length > 0) {
          const ranked = [...nextForecast.forecasts].sort(
            (a, b) => b.predicted_count - a.predicted_count,
          );
          setSelectedAreaId(ranked[0].area_id);
        }
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setIsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedCityKey, refreshKey]);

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
        if (result.area_id.trim() !== selectedAreaId.trim()) {
          setExplanation(null);
          setExplainError(
            `The API returned an explanation for ${result.area_name}, but the selected area has ID ${selectedAreaId}.`,
          );
          return;
        }
        setExplanation(result);
      })
      .catch((err: Error) => {
        if (!cancelled) setExplainError(err.message);
      })
      .finally(() => {
        if (!cancelled) setExplainLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedCityKey, selectedAreaId]);

  const activeCity =
    cities.find((city) => city.city === selectedCityKey) ?? null;
  const forecasts = forecast?.forecasts ?? [];
  const maxForecast = Math.max(
    1,
    ...forecasts.map((item) => item.predicted_count),
  );
  const rankedForecasts = useMemo(
    () =>
      [...forecasts]
        .sort((a, b) => b.predicted_count - a.predicted_count)
        .filter((item) =>
          `${item.area_name} ${item.area_id}`
            .toLowerCase()
            .includes(searchTerm.trim().toLowerCase()),
        ),
    [forecasts, searchTerm],
  );
  const selectedForecast = forecasts.find(
    (item) => item.area_id === selectedAreaId,
  );
  const highestForecast = forecasts.reduce<
    ForecastResponse["forecasts"][number] | null
  >(
    (highest, item) =>
      !highest || item.predicted_count > highest.predicted_count
        ? item
        : highest,
    null,
  );
  const totalPredicted = forecasts.reduce(
    (sum, item) => sum + item.predicted_count,
    0,
  );
  const isDrifted = monitoring?.status.should_retrain ?? false;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-lockup">
          <div className="brand-mark" aria-hidden="true">
            <Icon name="radar" size={23} />
          </div>
          <div className="brand-wordmark">
            <strong>Crime Hotspot</strong>
            <span>FORECASTER</span>
          </div>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <div className="sidebar-section-title">
          <span>Forecast explorer</span>
          <span className="live-indicator">
            <i /> LIVE
          </span>
        </div>

        <label className="field-label" htmlFor="city-select">
          City &amp; region
        </label>
        <div className="select-wrap">
          <Icon name="map-pin" size={16} />
          <select
            id="city-select"
            value={selectedCityKey}
            onChange={(event) => setSelectedCityKey(event.target.value)}
          >
            {cities.map((city) => (
              <option key={city.city} value={city.city}>
                {city.display_name}
              </option>
            ))}
          </select>
          <Icon name="chevron-down" size={15} />
        </div>

        <div className="sidebar-divider" />
        <div className="list-heading">
          <div>
            <span className="eyebrow">RISK OVERVIEW</span>
            <h2>Priority areas</h2>
          </div>
          <span className="count-chip">{forecasts.length}</span>
        </div>
        <label className="search-field">
          <Icon name="search" size={16} />
          <input
            aria-label="Search areas"
            value={searchTerm}
            onChange={(event) => setSearchTerm(event.target.value)}
            placeholder="Search an area..."
          />
          {searchTerm && (
            <button
              className="icon-button compact"
              type="button"
              aria-label="Clear search"
              onClick={() => setSearchTerm("")}
            >
              <Icon name="x" size={14} />
            </button>
          )}
        </label>

        <div className="area-list" aria-label="Forecasted areas">
          {isLoading && (
            <div className="list-empty">Loading forecast areas…</div>
          )}
          {!isLoading && rankedForecasts.length === 0 && (
            <div className="list-empty">No matching areas found.</div>
          )}
          {rankedForecasts.slice(0, 12).map((item, index) => {
            const risk = getRiskLevel(item.predicted_count, maxForecast);
            const active = item.area_id === selectedAreaId;
            return (
              <button
                className={`area-row ${active ? "is-selected" : ""}`}
                key={item.area_id}
                type="button"
                onClick={() => setSelectedAreaId(item.area_id)}
                aria-pressed={active}
              >
                <span className={`area-rank risk-${risk}`}>
                  {String(index + 1).padStart(2, "0")}
                </span>
                <span className="area-copy">
                  <strong>{item.area_name}</strong>
                  <span>{item.crime_family.replaceAll("_", " ")}</span>
                  <span className="area-meter">
                    <i
                      style={{
                        width: `${Math.min(100, (item.predicted_count / maxForecast) * 100)}%`,
                      }}
                    />
                  </span>
                </span>
                <span className="area-value">
                  <strong>{numberFormat.format(item.predicted_count)}</strong>
                  <small>{formatDelta(item.delta_pct)}</small>
                </span>
              </button>
            );
          })}
        </div>

        <div className="sidebar-bottom">
          <div className="integrity-card">
            <div className="integrity-icon">
              <Icon name="shield-check" size={17} />
            </div>
            <div>
              <strong>Responsible by design</strong>
              <p>Area-level patterns, not individual risk.</p>
            </div>
          </div>
          <div className="sidebar-footnote">CRIME FORECAST SYSTEM 1.0</div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <Icon name="chevron-right" size={14} />
            <strong>Forecast map</strong>
          </div>
          <div className="topbar-actions">
            {monitoring && (
              <div
                className={`system-status ${isDrifted ? "status-warning" : ""}`}
              >
                <i />
                <span>
                  {isDrifted
                    ? "Model review required"
                    : "Model systems healthy"}
                </span>
              </div>
            )}
            <button
              className="icon-button"
              type="button"
              title="Refresh forecast"
              aria-label="Refresh forecast"
              onClick={() => setRefreshKey((key) => key + 1)}
              disabled={isLoading}
            >
              <Icon name="refresh-cw" size={17} />
            </button>
            <div className="topbar-divider" />
            <button
              className="theme-toggle"
              type="button"
              onClick={() =>
                setTheme((value) => (value === "light" ? "dark" : "light"))
              }
              aria-label={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
              title={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
            >
              <Icon name={theme === "light" ? "moon" : "sun"} size={17} />
              <span>{theme === "light" ? "Dark mode" : "Light mode"}</span>
            </button>
            <div className="avatar">S</div>
          </div>
        </header>

        <div className="page-heading">
          <div>
            <div className="eyebrow accent-eyebrow">
              <span /> PREDICTIVE INTELLIGENCE
            </div>
            <h1>Explore your city.</h1>
            <p>Understand where reported incidents may concentrate next.</p>
          </div>
          <div className="period-chip">
            <span className="period-icon">
              <Icon name="calendar-days" size={16} />
            </span>
            <span>
              <small>FORECAST WINDOW</small>
              <strong>{forecast?.target_period ?? "Preparing forecast"}</strong>
            </span>
          </div>
        </div>

        {error && (
          <div className="error-banner" role="alert">
            <Icon name="alert-circle" size={19} />
            <div>
              <strong>We couldn’t load the forecast.</strong>
              <p>
                {error}. Start the backend with <code>make run-api</code>, then
                refresh.
              </p>
            </div>
          </div>
        )}

        {activeCity && forecast && (
          <EthicsBanner
            caveat={forecast.ethical_caveat}
            targetScope={activeCity.target_scope}
            isDemoFallback={forecast.is_demo_fallback}
          />
        )}

        <section className="metric-strip" aria-label="Forecast summary">
          <div className="summary-metric">
            <div className="metric-icon metric-icon-blue">
              <Icon name="activity" size={18} />
            </div>
            <div>
              <span>Predicted incidents</span>
              <strong>
                {isLoading ? "—" : numberFormat.format(totalPredicted)}
              </strong>
            </div>
            <small className="metric-context">Across mapped areas</small>
          </div>
          <div className="summary-metric">
            <div className="metric-icon metric-icon-orange">
              <Icon name="map" size={18} />
            </div>
            <div>
              <span>Areas monitored</span>
              <strong>{isLoading ? "—" : forecasts.length}</strong>
            </div>
            <small className="metric-context">
              {activeCity?.area_unit ?? "areas"}
            </small>
          </div>
          <div className="summary-metric">
            <div className="metric-icon metric-icon-violet">
              <Icon name="crosshair" size={18} />
            </div>
            <div>
              <span>Highest forecast</span>
              <strong>
                {highestForecast
                  ? numberFormat.format(highestForecast.predicted_count)
                  : "—"}
              </strong>
            </div>
            <small className="metric-context">
              {highestForecast?.area_name ?? "No forecast available"}
            </small>
          </div>
          <div className="summary-metric summary-model">
            <div
              className={`metric-icon ${isDrifted ? "metric-icon-orange" : "metric-icon-green"}`}
            >
              <Icon name="shield-check" size={18} />
            </div>
            <div>
              <span>Model status</span>
              <strong className="model-status-text">
                {monitoring ? (isDrifted ? "Review needed" : "Healthy") : "—"}
              </strong>
            </div>
            <small className="metric-context">
              {monitoring
                ? `Feature drift ${(monitoring.status.drifted_feature_share * 100).toFixed(1)}%`
                : "Monitoring unavailable"}
            </small>
          </div>
        </section>

        <div className="workspace-grid">
          <section className="map-panel">
            <div className="map-panel-heading">
              <div>
                <div className="map-title-row">
                  <span className="map-live-dot" />
                  <h2>City risk map</h2>
                  <span className="map-subtitle">
                    {activeCity?.display_name ?? "Loading location"}
                  </span>
                </div>
                <p>
                  Explore forecast intensity by area · Select a region to
                  inspect its drivers
                </p>
              </div>
              <div className="map-legend" aria-label="Risk legend">
                <span>
                  <i className="legend-low" /> Lower
                </span>
                <span>
                  <i className="legend-mid" /> Elevated
                </span>
                <span>
                  <i className="legend-high" /> Higher
                </span>
              </div>
            </div>
            <div className="map-frame">
              {activeCity && forecast && (
                <HotspotMap
                  city={activeCity}
                  forecasts={forecast.forecasts}
                  selectedAreaId={selectedAreaId}
                  onSelectArea={setSelectedAreaId}
                  isDemoFallback={forecast.is_demo_fallback}
                  theme={theme}
                />
              )}
              {isLoading && (
                <div className="map-loading">
                  <span className="loading-spinner" /> Preparing geographic
                  intelligence…
                </div>
              )}
              {!isLoading && !forecast && !error && (
                <div className="map-loading">Waiting for forecast data…</div>
              )}
              <div className="map-overlay-label">
                <Icon name="layers" size={14} /> FORECAST LAYER <span>·</span>{" "}
                {forecast?.model_name ?? "MODEL"}
              </div>
              <div className="map-overlay-note">
                <Icon name="mouse-pointer-2" size={13} /> Select a highlighted
                area to view its forecast
              </div>
            </div>
            <div className="map-footnote">
              <span>
                <Icon name="info" size={14} /> Predictions are estimates, not
                observed incident counts.
              </span>
              <span>
                Map data © OpenStreetMap contributors · Basemap © CARTO
              </span>
            </div>
          </section>

          <aside className="inspector-column">
            <section className="selected-area-card">
              <div className="inspector-card-heading">
                <span className="eyebrow">AREA INSIGHT</span>
                <span className="selection-indicator">
                  <i /> SELECTED
                </span>
              </div>
              {selectedForecast ? (
                <>
                  <h2>{selectedForecast.area_name}</h2>
                  <p className="area-id-label">
                    {activeCity?.area_unit ?? "Area"} ID ·{" "}
                    {selectedForecast.area_id}
                  </p>
                  <div className="selected-number-row">
                    <div>
                      <strong>
                        {numberFormat.format(selectedForecast.predicted_count)}
                      </strong>
                      <span>Predicted incidents</span>
                    </div>
                    <span
                      className={`delta-chip ${selectedForecast.delta_pct !== null && selectedForecast.delta_pct > 0 ? "delta-up" : "delta-down"}`}
                    >
                      {formatDelta(selectedForecast.delta_pct)}{" "}
                      <small>vs previous</small>
                    </span>
                  </div>
                  <div className="confidence-block">
                    <div className="confidence-label">
                      <span>95% confidence interval</span>
                      <strong>
                        {selectedForecast.lower_bound.toFixed(0)} —{" "}
                        {selectedForecast.upper_bound.toFixed(0)}
                      </strong>
                    </div>
                    <div className="confidence-track">
                      <i />
                    </div>
                  </div>
                  <div className="selected-meta-row">
                    <span>Category</span>
                    <strong>
                      {selectedForecast.crime_family.replaceAll("_", " ")}
                    </strong>
                  </div>
                  <div className="selected-meta-row">
                    <span>Forecast period</span>
                    <strong>{selectedForecast.period_start}</strong>
                  </div>
                </>
              ) : (
                <div className="empty-insight">
                  <Icon name="mouse-pointer-click" size={22} />
                  <strong>Select an area</strong>
                  <p>
                    Choose a region on the map or in the priority list to see
                    its forecast details.
                  </p>
                </div>
              )}
            </section>

            <XaiTrustPanel
              explanation={explanation}
              loading={explainLoading}
              error={explainError}
            />

            {monitoring && (
              <section className="monitor-card">
                <div className="monitor-heading">
                  <span className="eyebrow">MODEL OPERATIONS</span>
                  <Icon name="activity" size={16} />
                </div>
                <div className="monitor-main">
                  <strong>
                    {(monitoring.status.drifted_feature_share * 100).toFixed(1)}
                    %
                  </strong>
                  <span>Feature drift detected</span>
                </div>
                <div className="monitor-track">
                  <i
                    style={{
                      width: `${Math.min(100, monitoring.status.drifted_feature_share * 100)}%`,
                    }}
                  />
                </div>
                <p>
                  {monitoring.status.should_retrain
                    ? "The monitoring system recommends a model review."
                    : "No retraining trigger is active for this model."}
                </p>
              </section>
            )}
          </aside>
        </div>

        <footer className="page-footer">
          <span>
            Crime Hotspot Forecaster <i>·</i> Explainable crime forecasting
          </span>
          <span>Built for transparency, not individual profiling.</span>
        </footer>
      </main>
    </div>
  );
}
