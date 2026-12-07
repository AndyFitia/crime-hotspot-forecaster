import type { ExplainResponse } from "../types/api";

interface XaiTrustPanelProps {
  explanation: ExplainResponse | null;
  loading: boolean;
  error?: string | null;
}

export function XaiTrustPanel({
  explanation,
  loading,
  error,
}: XaiTrustPanelProps) {
  if (loading) {
    return (
      <div className="card">Computing SHAP &amp; ICAI 2026 Trust Audit…</div>
    );
  }

  if (error) {
    return (
      <div className="card" role="alert">
        <h3>Explanation unavailable</h3>
        <p>{error}</p>
      </div>
    );
  }

  if (!explanation) {
    return (
      <div className="card">
        Click any area on the map or table to inspect local SHAP drivers and its
        ICAI 2026 Trust Certification Score.
      </div>
    );
  }

  const { audit, contributions } = explanation;
  const maxAbs = Math.max(
    ...contributions.map((c) => Math.abs(c.shap_value)),
    0.01,
  );

  return (
    <div className="card">
      <div className="card-header">
        <h3>
          XAI Audit: {explanation.area_name} ({explanation.crime_family})
        </h3>
        <span className={`pill ${audit.certified ? "pill--ok" : "pill--warn"}`}>
          {audit.certified ? "Trust Certified" : "Review Needed"} · T ={" "}
          {(audit.trust_score * 100).toFixed(1)}%
        </span>
      </div>

      <div className="trust-grid">
        <div className="metric-box">
          <span className="metric-label">Robustness R(x)</span>
          <strong>{(audit.robustness * 100).toFixed(1)}%</strong>
          <small>Gaussian noise + JS divergence</small>
        </div>
        <div className="metric-box">
          <span className="metric-label">Fidelity F(x)</span>
          <strong>{(audit.fidelity * 100).toFixed(1)}%</strong>
          <small>Top-k feature ablation</small>
        </div>
        <div className="metric-box">
          <span className="metric-label">Trust Score T(x)</span>
          <strong>{(audit.trust_score * 100).toFixed(1)}%</strong>
          <small>
            α={audit.alpha}, β={audit.beta} (ICAI 2026)
          </small>
        </div>
      </div>

      <h4>
        Top Feature Drivers (Forecast: {explanation.predicted_count.toFixed(1)})
      </h4>
      <div className="contrib-list">
        {contributions.slice(0, 6).map((c) => {
          const widthPct = Math.min(
            100,
            (Math.abs(c.shap_value) / maxAbs) * 100,
          );
          const positive = c.shap_value >= 0;
          return (
            <div key={c.feature} className="contrib-row">
              <span className="contrib-name">
                {c.feature} <small>({c.feature_value.toFixed(2)})</small>
              </span>
              <div className="contrib-bar-wrap">
                <div
                  className={`contrib-bar ${positive ? "bar-pos" : "bar-neg"}`}
                  style={{ width: `${widthPct}%` }}
                />
              </div>
              <span className="contrib-val">
                {positive ? "+" : ""}
                {c.shap_value.toFixed(2)}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
