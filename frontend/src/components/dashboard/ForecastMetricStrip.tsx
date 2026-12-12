import { Icon } from "../Icon";
import type { CitySummary, ForecastResponse, MonitoringResponse } from "../../types/api";
import { numberFormat } from "./dashboardUtils";

interface ForecastMetricStripProps {
  activeCity: CitySummary | null;
  forecast: ForecastResponse | null;
  monitoring: MonitoringResponse | null;
  isDrifted: boolean;
  isLoading: boolean;
}

export function ForecastMetricStrip({
  activeCity,
  forecast,
  monitoring,
  isDrifted,
  isLoading,
}: ForecastMetricStripProps) {
  const forecasts = forecast?.forecasts ?? [];
  const totalPredicted = forecasts.reduce(
    (sum, item) => sum + item.predicted_count,
    0,
  );
  const highestForecast = forecasts.reduce<(typeof forecasts)[number] | null>(
    (highest, item) =>
      !highest || item.predicted_count > highest.predicted_count
        ? item
        : highest,
    null,
  );

  return (
    <section className="metric-strip" aria-label="Forecast summary">
      <article className="summary-metric">
        <div className="metric-icon metric-icon-blue">
          <Icon name="activity" size={18} />
        </div>
        <div>
          <span>Predicted incidents</span>
          <strong>{isLoading ? "—" : numberFormat.format(totalPredicted)}</strong>
        </div>
        <small className="metric-context">Across mapped areas</small>
      </article>

      <article className="summary-metric">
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
      </article>

      <article className="summary-metric">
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
      </article>

      <article className="summary-metric summary-model">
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
      </article>
    </section>
  );
}
