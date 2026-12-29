import type { MonitoringResponse } from "../../types/api";
import { Icon } from "../Icon";
import { formatModelName } from "./dashboardUtils";

interface ModelHealthTriggerProps {
  monitoring: MonitoringResponse;
  modelName: string | null;
  isDemoFallback: boolean;
  onClick: () => void;
}

export function ModelHealthTrigger({
  monitoring,
  modelName,
  isDemoFallback,
  onClick,
}: ModelHealthTriggerProps) {
  const { status } = monitoring;
  const statusHeading = status.should_retrain
    ? "Model review recommended"
    : status.drift_detected
      ? "Feature drift detected"
      : "Model healthy";

  return (
    <div className="model-health-trigger" aria-label="Model health summary">
      <div className="model-health-trigger__copy">
        <span className="eyebrow">MODEL OPERATIONS</span>
        <strong>{statusHeading}</strong>
        <span title={modelName ?? undefined}>{formatModelName(modelName)}</span>
      </div>
      <div className="model-health-trigger__actions">
        {isDemoFallback && (
          <span className="model-mode model-mode--demo">Demo</span>
        )}
        <button type="button" onClick={onClick} className="model-health-open">
          <Icon name="activity" size={14} />
          <span>View health</span>
          <Icon name="arrow-up-right" size={12} />
        </button>
      </div>
    </div>
  );
}
