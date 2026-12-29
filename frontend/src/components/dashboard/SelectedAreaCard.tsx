import type { AreaForecast, CitySummary } from "../../types/api";
import { Icon } from "../Icon";
import {
  formatCrimeFamilyLabel,
  formatDelta,
  numberFormat,
} from "./dashboardUtils";

interface SelectedAreaCardProps {
  selectedForecast: AreaForecast | undefined;
  activeCity: CitySummary | null;
  maxForecast: number;
}

export function SelectedAreaCard({
  selectedForecast,
  activeCity,
  maxForecast,
}: SelectedAreaCardProps) {
  const isUnrest = activeCity?.target_scope === "unrest_and_political_violence";
  const periodWord =
    activeCity?.time_step === "month" ? "previous month" : "previous week";

  let deltaClass = "delta-neutral";
  if (selectedForecast?.delta_pct !== null && selectedForecast?.delta_pct !== undefined) {
    if (selectedForecast.delta_pct > 0) deltaClass = "delta-up";
    else if (selectedForecast.delta_pct < 0) deltaClass = "delta-down";
  }

  let lowerPct = 0;
  let spanPct = 0;
  if (selectedForecast) {
    const scaleMax = Math.max(maxForecast, selectedForecast.upper_bound, 1);
    lowerPct = Math.max(
      0,
      Math.min(100, (selectedForecast.lower_bound / scaleMax) * 100),
    );
    const upperPct = Math.max(
      lowerPct,
      Math.min(100, (selectedForecast.upper_bound / scaleMax) * 100),
    );
    spanPct = Math.max(4, upperPct - lowerPct);
  }

  const prevTooltip =
    selectedForecast && selectedForecast.previous_period_count !== null
      ? `Previous period actual: ${numberFormat.format(selectedForecast.previous_period_count)}`
      : undefined;

  return (
    <section className="selected-area-card inspector-card">
      <div className="inspector-card-heading">
        <span className="eyebrow">AREA INSIGHT</span>
        {selectedForecast && (
          <span className="selection-indicator">
            <i /> SELECTED
          </span>
        )}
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
              <span>
                {isUnrest ? "Predicted events" : "Predicted incidents"}
              </span>
            </div>
            <span className={`delta-chip ${deltaClass}`} title={prevTooltip}>
              {formatDelta(selectedForecast.delta_pct)}{" "}
              <small>vs {periodWord}</small>
            </span>
          </div>

          <div className="confidence-block">
            <div className="confidence-label">
              <span>95% prediction interval</span>
              <strong>
                {numberFormat.format(selectedForecast.lower_bound)} —{" "}
                {numberFormat.format(selectedForecast.upper_bound)}
              </strong>
            </div>
            <div className="confidence-track">
              <i style={{ left: `${lowerPct}%`, width: `${spanPct}%` }} />
            </div>
          </div>

          <div className="selected-meta-row">
            <span>Category</span>
            <strong>
              {formatCrimeFamilyLabel(selectedForecast.crime_family, isUnrest)}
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
