import { Icon } from "../Icon";
import type { AreaForecast, CitySummary } from "../../types/api";
import { formatDelta, getRiskLevel, numberFormat } from "./dashboardUtils";

interface ForecastSidebarProps {
  cities: CitySummary[];
  selectedCityKey: string;
  onCityChange: (cityKey: string) => void;
  forecasts: AreaForecast[];
  rankedForecasts: AreaForecast[];
  maxForecast: number;
  selectedAreaId: string | null;
  onSelectArea: (areaId: string) => void;
  searchTerm: string;
  onSearchTermChange: (value: string) => void;
  isLoading: boolean;
  onClose: () => void;
}

export function ForecastSidebar({
  cities,
  selectedCityKey,
  onCityChange,
  forecasts,
  rankedForecasts,
  maxForecast,
  selectedAreaId,
  onSelectArea,
  searchTerm,
  onSearchTermChange,
  isLoading,
  onClose,
}: ForecastSidebarProps) {
  return (
    <aside
      className="sidebar floating-sidebar"
      id="priority-areas-panel"
      aria-label="Priority forecast areas"
    >
      <div className="brand-lockup">
        <div className="brand-mark" aria-hidden="true">
          <Icon name="radar" size={23} />
        </div>
        <div className="brand-wordmark">
          <strong>Crime Hotspot</strong>
          <span>FORECASTER</span>
        </div>
        <button
          className="panel-dismiss"
          type="button"
          onClick={onClose}
          aria-label="Hide priority areas"
          title="Hide panel"
        >
          <Icon name="x" size={16} />
        </button>
      </div>

      <div className="sidebar-intro">
        <div className="sidebar-section-title">
          <span>Forecast explorer</span>
          <span className="live-indicator">
            <i /> LIVE
          </span>
        </div>
      </div>

      <section
        className="sidebar-control-section"
        aria-label="Forecast filters"
      >
        <label className="field-label" htmlFor="city-select">
          City &amp; region
        </label>
        <div className="select-wrap">
          <Icon name="map-pin" size={16} />
          <select
            id="city-select"
            value={selectedCityKey}
            onChange={(event) => onCityChange(event.target.value)}
          >
            {cities.map((city) => (
              <option key={city.city} value={city.city}>
                {city.display_name}
              </option>
            ))}
          </select>
          <Icon name="chevron-down" size={15} />
        </div>
      </section>

      <div className="sidebar-divider" />

      <section
        className="priority-section"
        aria-label="Priority forecast areas"
      >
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
            onChange={(event) => onSearchTermChange(event.target.value)}
            placeholder="Search an area..."
          />
          {searchTerm && (
            <button
              className="icon-button compact"
              type="button"
              aria-label="Clear search"
              onClick={() => onSearchTermChange("")}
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
            const barWidth = Math.min(
              100,
              (item.predicted_count / maxForecast) * 100,
            );

            return (
              <button
                className={`area-row ${active ? "is-selected" : ""}`}
                key={item.area_id}
                type="button"
                onClick={() => onSelectArea(item.area_id)}
                aria-pressed={active}
              >
                <span className={`area-rank risk-${risk}`}>
                  {String(index + 1).padStart(2, "0")}
                </span>
                <span className="area-copy">
                  <strong>{item.area_name}</strong>
                  <span>{item.crime_family.replaceAll("_", " ")}</span>
                  <span className="area-meter">
                    <i style={{ width: `${barWidth}%` }} />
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
      </section>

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
  );
}
