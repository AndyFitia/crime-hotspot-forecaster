import type { TargetScope } from "../types/api";
import { Icon } from "./Icon";

interface EthicsBannerProps {
  caveat: string;
  targetScope: TargetScope;
  isDemoFallback: boolean;
}

export function EthicsBanner({
  caveat,
  targetScope,
  isDemoFallback,
}: EthicsBannerProps) {
  const isUnrest = targetScope === "unrest_and_political_violence";

  return (
    <section
      className={`ethics-banner ${isUnrest || isDemoFallback ? "ethics-banner--warning" : ""} ${isDemoFallback ? "ethics-banner--demo" : ""}`}
      aria-label="Data and forecast information"
    >
      <div className="ethics-banner__header">
        <div className="ethics-icon">
          <Icon
            name={isDemoFallback ? "alert-circle" : "shield-check"}
            size={17}
          />
        </div>

        <div className="ethics-copy">
          <strong>
            {isDemoFallback
              ? "Synthetic demo preview — real data not yet connected"
              : isUnrest
                ? "Regional unrest & political violence trends"
                : "Area-level reported incident forecast"}
          </strong>

          <p>
            {isDemoFallback
              ? "Simulated counts and placeholder points only. Select Chicago, San Francisco, or Toronto for live trained forecasts."
              : isUnrest
                ? "Regional event trends from ACLED, not everyday street crime."
                : "Forecasts reflect reported incidents, not all incidents."}
          </p>
        </div>

        {isDemoFallback && <span className="demo-label">SYNTHETIC DEMO</span>}
      </div>

      <details className="ethics-details">
        <summary>About this data</summary>
        <p>{caveat}</p>
      </details>
    </section>
  );
}
