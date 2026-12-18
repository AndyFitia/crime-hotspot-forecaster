import type { MonitoringResponse } from "../../types/api";
import { Icon } from "../Icon";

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
  const needsReview = status.should_retrain || status.drift_detected;

  return (
    <div className="model-health-trigger" aria-label="Model health summary">
      <div className="model-health-trigger__copy">
        <span className="eyebrow">MODEL OPERATIONS</span>
        <strong>
          {needsReview ? "Model review recommended" : "No drift detected"}
        </strong>
        <span>{modelName ?? "Model information unavailable"}</span>
      </div>
      <div className="model-health-trigger__actions">
        <span
          className={`model-mode ${isDemoFallback ? "model-mode--demo" : ""}`}
        >
          {isDemoFallback ? "Demo" : ""}
        </span>
        <button type="button" onClick={onClick} className="model-health-open">
          <Icon name="activity" size={14} />
          <span>View health</span>
          <Icon name="arrow-up-right" size={12} />
        </button>
      </div>
    </div>
  );
}
