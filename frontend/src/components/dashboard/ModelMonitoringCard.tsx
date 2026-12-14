import type { MonitoringResponse } from "../../types/api";
import { Icon } from "../Icon";

interface ModelMonitoringCardProps {
  monitoring: MonitoringResponse;
}

export function ModelMonitoringCard({ monitoring }: ModelMonitoringCardProps) {
  const driftShare = monitoring.status.drifted_feature_share * 100;

  return (
    <section className="monitor-card inspector-card">
      <div className="monitor-heading">
        <span className="eyebrow">MODEL OPERATIONS</span>
        <Icon name="activity" size={16} />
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
