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
    <div
      className={`ethics-banner ${isUnrest ? "ethics-banner--warning" : ""}`}
    >
      <div className="ethics-icon">
        <Icon name="shield-check" size={17} />
      </div>
      <div className="ethics-copy">
        <strong>
          {isUnrest
            ? "Regional unrest & political violence trends"
            : "Area-level reported incident forecast"}
        </strong>
        <p>{caveat}</p>
      </div>
      {isDemoFallback && <span className="demo-label">DEMO MODEL</span>}
    </div>
  );
}
