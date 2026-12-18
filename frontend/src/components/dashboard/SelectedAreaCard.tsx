import type { AreaForecast, CitySummary } from "../../types/api";
import { Icon } from "../Icon";
import { formatDelta, numberFormat } from "./dashboardUtils";

interface SelectedAreaCardProps {
  selectedForecast: AreaForecast | undefined;
  activeCity: CitySummary | null;
}

export function SelectedAreaCard({
  selectedForecast,
  activeCity,
}: SelectedAreaCardProps) {
  return (
    <section className="selected-area-card inspector-card">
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
            {activeCity?.area_unit ?? "Area"} ID · {selectedForecast.area_id}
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
              <span>95% prediction interval</span>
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
            Choose a region on the map or in the priority list to see its
            forecast details.
          </p>
        </div>
      )}
    </section>
  );
}
