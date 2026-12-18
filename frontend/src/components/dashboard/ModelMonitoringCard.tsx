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

function formatMetric(value: number | null): string {
  return value === null || !Number.isFinite(value) ? "—" : value.toFixed(4);
}

function formatFeatureName(value: string): string {
  return value.replace(/_/g, " ");
}

export function ModelMonitoringCard({
  monitoring,
  modelName,
  isDemoFallback,
}: ModelMonitoringCardProps) {
  const { status, p_values: pValues } = monitoring;
  const driftShare = Number.isFinite(status.drifted_feature_share)
    ? Math.min(100, Math.max(0, status.drifted_feature_share * 100))
    : 0;
  const featureEntries = Object.entries(pValues)
    .filter(([, value]) => Number.isFinite(value))
    .sort(([, a], [, b]) => a - b);
  const driftedFeatures = featureEntries.filter(
    ([, value]) => value < 0.05,
  ).length;
  const hasMae = status.live_mae !== null && status.reference_mae !== null;

  return (
    <section
      className="monitor-card inspector-card"
      aria-label="Model monitoring and drift"
    >
      <div className="monitor-heading">
        <span className="eyebrow">MODEL OPERATIONS</span>
        <span
          className={`monitor-status ${status.drift_detected ? "monitor-status--warning" : "monitor-status--healthy"}`}
        >
          <i /> {status.drift_detected ? "Drift detected" : "No drift detected"}
        </span>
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

      <div className="monitor-section">
        <div className="monitor-section-heading">
          <span>Feature drift share</span>
          <strong>{driftShare.toFixed(1)}%</strong>
        </div>
        <div
          className="monitor-track"
          role="progressbar"
          aria-label="Feature drift share"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={driftShare}
        >
          <i style={{ width: `${driftShare}%` }} />
        </div>
        <small>
          {driftedFeatures} of {featureEntries.length} features have KS p-values
          below 0.05.
        </small>
      </div>

      <div
        className="monitor-mae-grid"
        aria-label="Prediction error comparison"
      >
        <div>
          <span>Live MAE</span>
          <strong>{formatMetric(status.live_mae)}</strong>
        </div>
        <div>
          <span>Reference MAE</span>
          <strong>{formatMetric(status.reference_mae)}</strong>
        </div>
      </div>
      {hasMae && (
        <p className="monitor-mae-note">
          {status.live_mae! <= status.reference_mae!
            ? "Live MAE is at or below the reference error."
            : "Live MAE is above the reference error."}
          {status.mae_degradation_ratio !== null &&
            ` Degradation ratio: ${status.mae_degradation_ratio.toFixed(4)}.`}
        </p>
      )}

      <details className="monitor-details">
        <summary>
          <span>Feature-level KS tests</span>
          <span>
            {featureEntries.length} features{" "}
            <Icon name="chevron-down" size={13} />
          </span>
        </summary>
        <div className="monitor-feature-list">
          {featureEntries.map(([feature, pValue]) => {
            const isDrifted = pValue < 0.05;
            return (
              <div className="monitor-feature-row" key={feature}>
                <span>{formatFeatureName(feature)}</span>
                <code>{pValue.toExponential(2)}</code>
                <span
                  className={
                    isDrifted
                      ? "feature-result feature-result--drift"
                      : "feature-result feature-result--ok"
                  }
                >
                  {isDrifted ? "Drift" : "Stable"}
                </span>
              </div>
            );
          })}
        </div>
        <p className="monitor-method-note">
          A KS p-value below 0.05 is flagged as a distribution shift; this is a
          diagnostic threshold, not a measure of forecast accuracy.
        </p>
      </details>

      <div
        className={`monitor-retrain ${status.should_retrain ? "monitor-retrain--warning" : ""}`}
      >
        <div className="monitor-retrain-heading">
          <Icon
            name={status.should_retrain ? "alert-triangle" : "check-circle"}
            size={14}
          />
          <strong>
            {status.should_retrain
              ? "Model review recommended"
              : "No retraining trigger"}
          </strong>
        </div>
        {status.retrain_reasons.length > 0 ? (
          <ul>
            {status.retrain_reasons.map((reason, index) => (
              <li key={`${reason}-${index}`}>{reason}</li>
            ))}
          </ul>
        ) : (
          <p>No retraining reasons were returned by the monitoring API.</p>
        )}
      </div>

      <div className="monitor-footer">
        <span>Evaluated {new Date(status.evaluated_at).toLocaleString()}</span>
        {status.report_url ? (
          <a href={status.report_url} target="_blank" rel="noreferrer">
            View report <Icon name="external-link" size={12} />
          </a>
        ) : (
          <span className="monitor-report-unavailable">
            No report available
          </span>
        )}
      </div>
      <p className="monitor-disclaimer">
        Monitoring diagnostics describe the returned data distribution and error
        metrics. They do not by themselves establish that a model is unsafe or
        inaccurate.
      </p>
    </section>
  );
}
