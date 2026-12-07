import type { Theme } from "../../types/dashboard";
import type { ForecastResponse, MonitoringResponse } from "../../types/api";
import { Icon } from "../Icon";

interface DashboardHeaderProps {
  forecast: ForecastResponse | null;
  monitoring: MonitoringResponse | null;
  isDrifted: boolean;
  isLoading: boolean;
  theme: Theme;
  onRefresh: () => void;
  onToggleTheme: () => void;
}

export function DashboardHeader({
  forecast,
  monitoring,
  isDrifted,
  isLoading,
  theme,
  onRefresh,
  onToggleTheme,
}: DashboardHeaderProps) {
  return (
    <header className="topbar dashboard-header">
      <div className="dashboard-heading-copy">
        <h1>Explore your city.</h1>
        <p>Understand where reported incidents may concentrate next.</p>
      </div>

      <div className="topbar-actions dashboard-header-actions">
        <div className="period-chip">
          <span className="period-icon">
            <Icon name="calendar-days" size={16} />
          </span>
          <span>
            <small>FORECAST WINDOW</small>
            <strong>{forecast?.target_period ?? "Preparing forecast"}</strong>
          </span>
        </div>

        {monitoring && (
          <div className={`system-status ${isDrifted ? "status-warning" : ""}`}>
            <i />
            <span>
              {isDrifted ? "Model review required" : "Model systems healthy"}
            </span>
          </div>
        )}

        <button
          className="icon-button"
          type="button"
          title="Refresh forecast"
          aria-label="Refresh forecast"
          onClick={onRefresh}
          disabled={isLoading}
        >
          <Icon name="refresh-cw" size={17} />
        </button>

        <div className="topbar-divider" />

        <button
          className="theme-toggle"
          type="button"
          onClick={onToggleTheme}
          aria-label={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
          title={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
        >
          <Icon name={theme === "light" ? "moon" : "sun"} size={17} />
          {/* <span>{theme === "light" ? "Dark mode" : "Light mode"}</span> */}
        </button>
      </div>
    </header>
  );
}
