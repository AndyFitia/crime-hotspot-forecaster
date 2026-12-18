import type { CitySummary, ForecastResponse } from "../../types/api";
import { Icon } from "../Icon";
import { HotspotMap } from "../map/HotspotMap";
import type { Theme } from "../../types/dashboard";

interface CityRiskMapPanelProps {
  activeCity: CitySummary | null;
  forecast: ForecastResponse | null;
  selectedAreaId: string | null;
  onSelectArea: (areaId: string) => void;
  isLoading: boolean;
  hasError: boolean;
  theme: Theme;
}

export function CityRiskMapPanel({
  activeCity,
  forecast,
  selectedAreaId,
  onSelectArea,
  isLoading,
  hasError,
  theme,
}: CityRiskMapPanelProps) {
  return (
    <section
      className="map-panel map-panel--fullscreen"
      aria-label="Interactive city risk map"
    >
      <div className="map-frame">
        {activeCity && forecast && (
          <HotspotMap
            city={activeCity}
            forecasts={forecast.forecasts}
            selectedAreaId={selectedAreaId}
            onSelectArea={onSelectArea}
            isDemoFallback={forecast.is_demo_fallback}
            theme={theme}
          />
        )}

        {isLoading && (
          <div className="map-loading">
            <span className="loading-spinner" />
            Preparing geographic intelligence…
          </div>
        )}
        {!isLoading && !forecast && !hasError && (
          <div className="map-loading">Waiting for forecast data…</div>
        )}

        <div className="map-context-pill">
          <span className="map-live-dot" />
          <strong>
            {activeCity?.target_scope === "unrest_and_political_violence"
              ? "Regional unrest map"
              : "Reported incidents map"}
          </strong>
          <span className="map-context-separator">·</span>
          <span>{activeCity?.display_name ?? "Loading location"}</span>
        </div>

        <div
          className="map-legend map-legend--floating"
          aria-label="Risk legend"
        >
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

        <div className="map-overlay-label">
          <Icon name="layers" size={14} /> FORECAST LAYER <span>·</span>{" "}
          {forecast?.model_name ?? "MODEL"}
        </div>
        <div className="map-overlay-note">
          <Icon name="mouse-pointer-2" size={13} /> Select a highlighted area to
          inspect its forecast
        </div>
      </div>
    </section>
  );
}
