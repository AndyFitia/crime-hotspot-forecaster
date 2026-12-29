import { Icon } from "../Icon";
import type {
  CitySummary,
  CrimeFamily,
  ForecastResponse,
  MonitoringResponse,
} from "../../types/api";
import { formatCrimeFamilyLabel, numberFormat } from "./dashboardUtils";

interface ForecastMetricStripProps {
  activeCity: CitySummary | null;
  forecast: ForecastResponse | null;
  monitoring: MonitoringResponse | null;
  selectedCrimeFamily: CrimeFamily;
  isDrifted: boolean;
  isLoading: boolean;
  onOpenModelHealth?: () => void;
}

export function ForecastMetricStrip({
  activeCity,
  forecast,
  monitoring,
  selectedCrimeFamily,
  isDrifted,
  isLoading,
  onOpenModelHealth,
}: ForecastMetricStripProps) {
  const forecasts = forecast?.forecasts ?? [];
  const isUnrest = activeCity?.target_scope === "unrest_and_political_violence";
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

  const canOpenHealth = Boolean(monitoring && onOpenModelHealth);

  return (
    <section className="metric-strip" aria-label="Forecast summary">
      <article className="summary-metric">
        <div className="metric-icon metric-icon-blue">
          <Icon name="activity" size={18} />
        </div>
        <div>
          <span>{isUnrest ? "Predicted events" : "Predicted incidents"}</span>
          <strong>{isLoading ? "—" : numberFormat.format(totalPredicted)}</strong>
        </div>
        <small className="metric-context">
          Across monitored areas ·{" "}
          {formatCrimeFamilyLabel(selectedCrimeFamily, isUnrest)}
        </small>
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

      <article
        className={`summary-metric summary-model ${canOpenHealth ? "is-interactive" : ""}`}
        onClick={canOpenHealth ? onOpenModelHealth : undefined}
        onKeyDown={
          canOpenHealth
            ? (event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  onOpenModelHealth?.();
                }
              }
            : undefined
        }
        role={canOpenHealth ? "button" : undefined}
        tabIndex={canOpenHealth ? 0 : undefined}
        title={canOpenHealth ? "Open model health diagnostics" : undefined}
      >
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
