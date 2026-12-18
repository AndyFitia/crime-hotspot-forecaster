import { BrandLogo } from "../BrandLogo";
import { Icon } from "../Icon";
import type { AreaForecast, CitySummary, CrimeFamily } from "../../types/api";
import { formatDelta, getRiskLevel, numberFormat } from "./dashboardUtils";
import { FilterDropdown } from "./FilterDropdown";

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
  selectedCrimeFamily: CrimeFamily;
  onCrimeFamilyChange: (family: CrimeFamily) => void;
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
  selectedCrimeFamily,
  onCrimeFamilyChange,
}: ForecastSidebarProps) {
  return (
    <aside
      className="sidebar floating-sidebar"
      id="priority-areas-panel"
      aria-label="Priority forecast areas"
    >
      <div className="brand-lockup">
        <div className="brand-mark" aria-hidden="true">
          <BrandLogo />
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

      <section className="sidebar-filters" aria-label="Forecast filters">
        <FilterDropdown
          id="city-select"
          label="City & region"
          value={selectedCityKey}
          icon="map-pin"
          options={cities.map((city) => ({
            value: city.city,
            label: city.display_name,
          }))}
          onChange={onCityChange}
        />

        <FilterDropdown
          id="crime-family-select"
          label="Crime category"
          value={selectedCrimeFamily}
          icon="layers"
          options={[
            { value: "all", label: "All crime" },
            { value: "violent", label: "Violent crime" },
            { value: "property", label: "Property crime" },
            { value: "vehicle", label: "Vehicle crime" },
            { value: "drugs", label: "Drug-related crime" },
            { value: "public_order", label: "Public order" },
          ]}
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

          {!isLoading &&
            rankedForecasts.slice(0, 12).map((item, index) => {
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
                    <span>{item.crime_family.replaceAll("_", " ")}</span>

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
                      {formatDelta(item.delta_pct)} vs previous
                    </small>
                  </span>
                </button>
              );
            })}
        </div>
      </section>
    </aside>
  );
}
