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
    <section className="map-panel" aria-labelledby="city-map-title">
      <div className="map-panel-heading">
        <div>
          <div className="map-title-row">
            <span className="map-live-dot" />
            <h2 id="city-map-title">City risk map</h2>
            <span className="map-subtitle">
              {activeCity?.display_name ?? "Loading location"}
            </span>
          </div>
          <p>Explore forecast intensity by area</p>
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

        <div className="map-overlay-label">
          <Icon name="layers" size={14} /> FORECAST LAYER <span>·</span>{" "}
          {forecast?.model_name ?? "MODEL"}
        </div>
        <div className="map-overlay-note">
          <Icon name="mouse-pointer-2" size={13} /> Select a highlighted area to
          view its forecast
        </div>
      </div>

      <div className="map-footnote">
        <span>
          <Icon name="info" size={14} /> Predictions are estimates, not observed
          incident counts.
        </span>
        <span>Map data © OpenStreetMap contributors · Basemap © CARTO</span>
      </div>
    </section>
  );
}
