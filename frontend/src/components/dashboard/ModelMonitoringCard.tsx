import type { MonitoringResponse } from "../../types/api";
import { Icon } from "../Icon";

interface ModelMonitoringCardProps {
  monitoring: MonitoringResponse;
  modelName: string | null;
  isDemoFallback: boolean;
}

function formatModelName(value: string | null): string {
  if (!value) return "Model information unavailable";
  return value
    .split(/[_\s-]+/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export function ModelMonitoringCard({
  monitoring,
  modelName,
  isDemoFallback,
}: ModelMonitoringCardProps) {
  const driftShare = monitoring.status.drifted_feature_share * 100;

  return (
    <section className="monitor-card inspector-card">
      <div className="monitor-heading">
        <span className="eyebrow">MODEL OPERATIONS</span>
        <Icon name="activity" size={16} />
      </div>

      <div className="model-identity">
        <div>
          <span className="model-identity__label">Active model</span>
          <strong>{formatModelName(modelName)}</strong>
          {modelName && <code title={modelName}>{modelName}</code>}
        </div>
        <span
          className={`model-mode ${isDemoFallback ? "model-mode--demo" : "model-mode--live"}`}
        >
          {isDemoFallback ? "Demo fallback" : "Real model"}
        </span>
      </div>

      <div className="monitor-main">
        <strong>{driftShare.toFixed(1)}%</strong>
        <span>Feature drift detected</span>
      </div>
      <div className="monitor-track">
        <i style={{ width: `${Math.min(100, driftShare)}%` }} />
      </div>
      <p>
        {monitoring.status.should_retrain
          ? "The monitoring system recommends a model review."
          : "No retraining trigger is active for this model."}
      </p>
    </section>
  );
}
