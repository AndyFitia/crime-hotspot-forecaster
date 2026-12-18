import { useEffect } from "react";
import type { MonitoringResponse } from "../../types/api";
import { Icon } from "../Icon";
import { ModelMonitoringCard } from "./ModelMonitoringCard";

interface ModelHealthDrawerProps {
  monitoring: MonitoringResponse;
  modelName: string | null;
  isDemoFallback: boolean;
  cityName: string;
  onClose: () => void;
}

export function ModelHealthDrawer({
  monitoring,
  modelName,
  isDemoFallback,
  cityName,
  onClose,
}: ModelHealthDrawerProps) {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  return (
    <div
      className="model-health-overlay"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <aside
        className="model-health-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="model-health-title"
      >
        <header className="model-health-drawer__header">
          <div>
            <span className="eyebrow">MODEL OPERATIONS</span>
            <h2 id="model-health-title">Model health</h2>
            <p>{cityName} · Monitoring diagnostics</p>
          </div>
          <button
            type="button"
            className="panel-dismiss"
            onClick={onClose}
            aria-label="Close model health"
            autoFocus
          >
            <Icon name="x" size={17} />
          </button>
        </header>
        <div className="model-health-drawer__content">
          {isDemoFallback && (
            <div className="model-health-demo-note" role="note">
              <Icon name="info" size={15} />
              <p>
                This city is using demo fallback forecasts. These diagnostics
                should not be interpreted as evidence of an independently
                trained production model.
              </p>
            </div>
          )}
          <ModelMonitoringCard
            monitoring={monitoring}
            modelName={modelName}
            isDemoFallback={isDemoFallback}
          />
        </div>
      </aside>
    </div>
  );
}
