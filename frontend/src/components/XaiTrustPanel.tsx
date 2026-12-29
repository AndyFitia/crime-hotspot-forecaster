import type { CrimeFamily, ExplainResponse } from "../types/api";
import {
  formatCrimeFamilyLabel,
  formatFeatureLabel,
  numberFormat,
} from "./dashboard/dashboardUtils";

interface XaiTrustPanelProps {
  explanation: ExplainResponse | null;
  selectedCrimeFamily?: CrimeFamily;
  loading: boolean;
  error?: string | null;
}

export function XaiTrustPanel({
  explanation,
  selectedCrimeFamily,
  loading,
  error,
}: XaiTrustPanelProps) {
  if (loading) {
    return (
      <section className="xai-card">
        <div className="xai-card-heading">
          <span className="eyebrow">MODEL TRANSPARENCY</span>
          <span className="subtle-status">ANALYZING</span>
        </div>
        <div className="xai-loading">
          <span className="loading-spinner" />
          <div>
            <strong>Running trust audit</strong>
            <p>Computing feature contributions and model checks…</p>
          </div>
        </div>
      </section>
    );
  }

  if (error) {
    return (
      <section className="xai-card" role="alert">
        <div className="xai-card-heading">
          <span className="eyebrow">MODEL TRANSPARENCY</span>
        </div>
        <div className="xai-empty">
          <strong>Explanation unavailable</strong>
          <p>{error}</p>
        </div>
      </section>
    );
  }

  if (!explanation) {
    return (
      <section className="xai-card">
        <div className="xai-card-heading">
          <span className="eyebrow">MODEL TRANSPARENCY</span>
          <span className="subtle-status">XAI AUDIT</span>
        </div>
        <div className="xai-empty">
          <div className="xai-empty-mark">✳</div>
          <strong>See what drives the forecast</strong>
          <p>
            Select an area to inspect its leading contributing factors and the
            model’s trust certification.
          </p>
        </div>
      </section>
    );
  }

  const { audit, contributions } = explanation;
  const maxAbs = Math.max(
    ...contributions.map((item) => Math.abs(item.shap_value)),
    0.01,
  );

  return (
    <section className="xai-card">
      <div className="xai-card-heading">
        <span className="eyebrow">MODEL TRANSPARENCY</span>
        <span
          className={`certification ${audit.certified ? "certified" : "needs-review"}`}
        >
          <i />
          {audit.certified ? "Certified" : "Review needed"}
        </span>
      </div>
      <h3>Why this forecast?</h3>
      <p className="xai-area-caption">
        {explanation.area_name} <span>·</span>{" "}
        {formatCrimeFamilyLabel(explanation.crime_family)} <span>·</span>{" "}
        {numberFormat.format(explanation.predicted_count)} predicted
      </p>
      {selectedCrimeFamily === "all" && (
        <p className="xai-context-note">
          Explanation shown for the{" "}
          {explanation.crime_family.replaceAll("_", " ")} category; select a
          specific category filter to explain another.
        </p>
      )}

      <div className="trust-score-row">
        <div className="trust-score-number">
          <strong>
            {(audit.trust_score * 100).toFixed(0)}
            <small>%</small>
          </strong>
          <span>Trust score T(x)</span>
        </div>

        <div className="trust-score-detail">
          <div className="trust-score-track">
            <i
              style={{
                width: `${Math.max(0, Math.min(100, audit.trust_score * 100))}%`,
              }}
            />
            <span className="trust-threshold-marker" />
          </div>

          <div className="trust-threshold-labels">
            <span>0%</span>
            <strong>75% certification threshold</strong>
            <span>100%</span>
          </div>

          <p>Certification requires meeting the model's trust threshold.</p>
        </div>
      </div>

      <div className="trust-metrics">
        <div>
          <span>Robustness R(x)</span>
          <strong>{(audit.robustness * 100).toFixed(0)}%</strong>
        </div>

        <div>
          <span>Fidelity F(x)</span>
          <strong>{(audit.fidelity * 100).toFixed(0)}%</strong>
        </div>

        <div>
          <span>Trust Score T(x)</span>
          <strong>{(audit.trust_score * 100).toFixed(0)}%</strong>
        </div>
      </div>

      <div className="drivers-heading">
        <div>
          <h4>Top contributing factors</h4>
          <span>{audit.explainer} feature impact</span>
        </div>
        <span className="drivers-legend">
          <i className="impact-positive" /> Increases{" "}
          <i className="impact-negative" /> Decreases
        </span>
      </div>
      <div className="contrib-list">
        {contributions.slice(0, 5).map((item) => {
          const widthPct = Math.min(
            100,
            (Math.abs(item.shap_value) / maxAbs) * 100,
          );
          const positive = item.shap_value >= 0;
          return (
            <div key={item.feature} className="contrib-item">
              <div className="contrib-topline">
                <span title={item.feature}>
                  {formatFeatureLabel(item.feature)}
                </span>
                <strong
                  className={positive ? "contrib-positive" : "contrib-negative"}
                >
                  {positive ? "+" : ""}
                  {item.shap_value.toFixed(2)}
                </strong>
              </div>
              <div className="contrib-bar-wrap">
                <i
                  className={positive ? "bar-positive" : "bar-negative"}
                  style={{ width: `${widthPct}%` }}
                />
              </div>
              <span className="contrib-feature-value">
                Observed feature value · {item.feature_value.toFixed(2)}
              </span>
            </div>
          );
        })}
      </div>
      <div className="xai-footnote">
        Trust metrics are model diagnostics, not a measure of safety for people
        or places.
      </div>
    </section>
  );
}
