import { useEffect, useState } from "react";
import { Icon } from "../Icon";
import type { AreaForecast, CitySummary, CrimeFamily } from "../../types/api";
import {
  formatCrimeFamilyLabel,
  formatDelta,
  getCityCrimeFamilyOptions,
  getRiskLevel,
  numberFormat,
} from "./dashboardUtils";
import { FilterDropdown } from "./FilterDropdown";

interface ForecastSidebarProps {
  cities: CitySummary[];
  activeCity: CitySummary | null;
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
  isDemoFallback: boolean;
  hasError: boolean;
  onClose: () => void;
  selectedCrimeFamily: CrimeFamily;
  onCrimeFamilyChange: (family: CrimeFamily) => void;
}

export function ForecastSidebar({
  cities,
  activeCity,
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
  isDemoFallback,
  hasError,
  onClose,
  selectedCrimeFamily,
  onCrimeFamilyChange,
}: ForecastSidebarProps) {
  const [showAllAreas, setShowAllAreas] = useState(false);

  useEffect(() => {
    setShowAllAreas(false);
  }, [selectedCityKey, selectedCrimeFamily]);

  const trimmedSearch = searchTerm.trim();
  const isUnrest = activeCity?.target_scope === "unrest_and_political_violence";
  const periodWord =
    activeCity?.time_step === "month" ? "prev. month" : "prev. week";
  const visibleForecasts =
    trimmedSearch.length > 0 || showAllAreas
      ? rankedForecasts
      : rankedForecasts.slice(0, 12);

  let statusClass = "live-indicator";
  let statusLabel = "LIVE";
  if (hasError) {
    statusClass = "live-indicator live-indicator--offline";
    statusLabel = "OFFLINE";
  } else if (isLoading) {
    statusClass = "live-indicator live-indicator--syncing";
    statusLabel = "SYNCING";
  } else if (isDemoFallback) {
    statusClass = "live-indicator live-indicator--demo";
    statusLabel = "DEMO";
  }

  return (
    <aside
      className="sidebar floating-sidebar"
      id="priority-areas-panel"
      aria-label="Priority forecast areas"
    >
      <div className="floating-panel-heading">
        <div>
          <span className="eyebrow">SPATIAL EXPLORER</span>
          <div className="sidebar-title-row">
            <strong>Forecast explorer</strong>
            <span className={statusClass}>
              <i /> {statusLabel}
            </span>
          </div>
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

      <section className="sidebar-filters" aria-label="Forecast filters">
        <FilterDropdown
          id="city-select"
          label="City & region"
          value={selectedCityKey}
          icon="map-pin"
          options={[...cities]
            .sort((a, b) => {
              if (a.is_demo_fallback !== b.is_demo_fallback) {
                return Number(a.is_demo_fallback) - Number(b.is_demo_fallback);
              }
              return a.display_name.localeCompare(b.display_name);
            })
            .map((city) => ({
              value: city.city,
              label: city.display_name,
              badge: city.is_demo_fallback ? "DEMO" : undefined,
              muted: city.is_demo_fallback,
            }))}
          onChange={onCityChange}
        />

        <FilterDropdown
          id="crime-family-select"
          label="Crime category"
          value={selectedCrimeFamily}
          icon="layers"
          options={getCityCrimeFamilyOptions(
            selectedCityKey,
            activeCity?.target_scope,
          )}
          onChange={(value) => onCrimeFamilyChange(value as CrimeFamily)}
        />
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

          <span className="count-chip">
            {trimmedSearch
              ? `${rankedForecasts.length}/${forecasts.length}`
              : forecasts.length}
          </span>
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

          {!isLoading && forecasts.length === 0 && (
            <div className="list-empty">
              No reported incidents available for this category.
            </div>
          )}

          {!isLoading &&
            forecasts.length > 0 &&
            rankedForecasts.length === 0 && (
              <div className="list-empty">
                No areas match “{trimmedSearch}”.
              </div>
            )}

          {!isLoading &&
            visibleForecasts.map((item, index) => {
              const risk = getRiskLevel(item.predicted_count, maxForecast);
              const active = item.area_id === selectedAreaId;

              const barWidth =
                maxForecast > 0
                  ? Math.min(100, (item.predicted_count / maxForecast) * 100)
                  : 0;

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
                    <span>
                      {formatCrimeFamilyLabel(item.crime_family, isUnrest)}
                    </span>

                    <span className="area-meter">
                      <i style={{ width: `${barWidth}%` }} />
                    </span>
                  </span>

                  <span className="area-value">
                    <strong>{numberFormat.format(item.predicted_count)}</strong>

                    <small className="area-interval">
                      95% PI: {numberFormat.format(item.lower_bound)}–
                      {numberFormat.format(item.upper_bound)}
                    </small>

                    <small className="area-delta">
                      {formatDelta(item.delta_pct)} vs {periodWord}
                    </small>
                  </span>
                </button>
              );
            })}

          {!isLoading && !trimmedSearch && rankedForecasts.length > 12 && (
            <button
              type="button"
              className="area-list-expand-btn"
              onClick={() => setShowAllAreas((prev) => !prev)}
            >
              {showAllAreas
                ? "Show top 12 areas"
                : `Show all ${rankedForecasts.length} areas`}
            </button>
          )}
        </div>
      </section>
    </aside>
  );
}
