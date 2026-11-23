import type { TargetScope } from "../types/api";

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
    <div className={`ethics-banner ${isUnrest ? "ethics-banner--warning" : ""}`}>
      <div>
        <strong>
          {isUnrest
            ? "Regional Unrest & Political Violence Trends (Not Street Crime)"
            : "Reported Incidents Forecast (Area-Level Only)"}
        </strong>
        <p>{caveat}</p>
      </div>
      {isDemoFallback && (
        <span className="pill pill--demo">Demo Baseline Model</span>
      )}
    </div>
  );
}
