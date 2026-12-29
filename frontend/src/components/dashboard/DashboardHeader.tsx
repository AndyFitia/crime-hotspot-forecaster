import type { Theme } from "../../types/dashboard";
import type {
  CitySummary,
  ForecastResponse,
  MonitoringResponse,
} from "../../types/api";
import { BrandLogo } from "../BrandLogo";
import { Icon } from "../Icon";

interface DashboardHeaderProps {
  activeCity: CitySummary | null;
  forecast: ForecastResponse | null;
  monitoring: MonitoringResponse | null;
  isDrifted: boolean;
  isLoading: boolean;
  theme: Theme;
  leftPanelOpen: boolean;
  rightPanelOpen: boolean;
  onRefresh: () => void;
  onToggleTheme: () => void;
  onOpenModelHealth?: () => void;
  onToggleLeftPanel: () => void;
  onToggleRightPanel: () => void;
}

export function DashboardHeader({
  activeCity,
  forecast,
  monitoring,
  isDrifted,
  isLoading,
  theme,
  leftPanelOpen,
  rightPanelOpen,
  onRefresh,
  onToggleTheme,
  onOpenModelHealth,
  onToggleLeftPanel,
  onToggleRightPanel,
}: DashboardHeaderProps) {
  const isMonthly = (forecast?.time_step ?? activeCity?.time_step) === "month";
  const horizonSteps = forecast?.forecast_horizon_steps ?? 1;
  const horizonUnit = isMonthly ? "MONTH" : "WEEK";
  const periodKind = isMonthly ? "NEXT-MONTH FORECAST" : "NEXT-WEEK FORECAST";
  const rolledLabel = isMonthly ? "THIS MONTH FORECAST" : "THIS WEEK FORECAST";
  const isLongLag = Boolean(activeCity && activeCity.reporting_lag_days >= 30);
  const cadenceLabel = isMonthly ? "MONTHLY FORECAST" : "WEEKLY FORECAST";
  const isDemo = Boolean(forecast?.is_demo_fallback);
  const lagLabel = isDemo
    ? "SYNTHETIC DEMO · NOT LIVE DATA"
    : horizonSteps > 1
      ? `${rolledLabel} · ${horizonSteps}-${horizonUnit} HORIZON`
      : activeCity
        ? `${isLongLag ? cadenceLabel : periodKind} · ${activeCity.reporting_lag_days}D DATA LAG`
        : periodKind;
  const periodDisplay = forecast
    ? `${isMonthly ? "Month" : "Week"} of ${forecast.target_period}`
    : "Preparing forecast";
  const tooltip =
    forecast && activeCity
      ? isDemo
        ? `Synthetic placeholder forecast for ${activeCity.display_name}. Switch to Chicago, San Francisco, or Toronto for live trained forecasts.`
        : horizonSteps > 1
          ? `Forecast for ${periodDisplay} (${horizonSteps}-step recursive roll-forward from published data through ${forecast.data_through_period ?? "latest snapshot"}).`
          : isLongLag
            ? `${isMonthly ? "Monthly" : "Weekly"} forecast for ${periodDisplay} — the next ${isMonthly ? "month" : "week"} following ${activeCity.display_name}'s latest published release (data through ${forecast.data_through_period ?? "latest snapshot"}, ${activeCity.reporting_lag_days}-day reporting lag).`
            : `Next-period forecast for ${forecast.target_period} based on the latest published data through ${forecast.data_through_period ?? "latest snapshot"} (${activeCity.reporting_lag_days}-day reporting lag).`
      : undefined;

  return (
    <header className="dashboard-header map-workspace-toolbar">
      <div className="toolbar-brand" aria-label="Crime Hotspot Forecaster">
        <div className="brand-mark" aria-hidden="true">
          <BrandLogo />
        </div>
        <div className="brand-wordmark">
          <strong>Crime Hotspot</strong>
          <span>FORECASTER</span>
        </div>
      </div>

      <div className="toolbar-context" title={tooltip}>
        <span
          className={`eyebrow accent-eyebrow ${isDemo ? "accent-eyebrow--demo" : ""}`}
        >
          <span /> {lagLabel}
        </span>
        <strong>{periodDisplay}</strong>
      </div>

      <div className="dashboard-header-actions">
        <button
          className={`panel-toggle ${leftPanelOpen ? "is-active" : ""}`}
          type="button"
          onClick={onToggleLeftPanel}
          aria-label={leftPanelOpen ? "Hide priority areas" : "Show priority areas"}
          aria-expanded={leftPanelOpen}
          aria-controls="priority-areas-panel"
          title={leftPanelOpen ? "Hide priority areas" : "Show priority areas"}
        >
          <Icon name="map" size={16} />
          <span>Areas</span>
        </button>
        <button
          className={`panel-toggle ${rightPanelOpen ? "is-active" : ""}`}
          type="button"
          onClick={onToggleRightPanel}
          aria-label={rightPanelOpen ? "Hide area insights" : "Show area insights"}
          aria-expanded={rightPanelOpen}
          aria-controls="area-inspector-panel"
          title={rightPanelOpen ? "Hide area insights" : "Show area insights"}
        >
          <Icon name="activity" size={16} />
          <span>Insights</span>
        </button>

        {monitoring && (
          <button
            type="button"
            className={`system-status ${isDrifted ? "status-warning" : ""}`}
            onClick={onOpenModelHealth}
            title="Open model health diagnostics"
          >
            <i />
            <span>{isDrifted ? "Model review required" : "Model healthy"}</span>
          </button>
        )}

        <button
          className="icon-button"
          type="button"
          title="Refresh forecast"
          aria-label="Refresh forecast"
          onClick={onRefresh}
          disabled={isLoading}
        >
          <Icon name="refresh-cw" size={16} />
        </button>

        <button
          className="theme-toggle"
          type="button"
          onClick={onToggleTheme}
          aria-label={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
          title={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
        >
          <Icon name={theme === "light" ? "moon" : "sun"} size={16} />
          <span>{theme === "light" ? "Dark" : "Light"}</span>
        </button>
      </div>
    </header>
  );
}
