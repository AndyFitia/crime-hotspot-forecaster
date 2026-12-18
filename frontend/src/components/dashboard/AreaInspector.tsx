import type {
  AreaForecast,
  CitySummary,
  ExplainResponse,
  MonitoringResponse,
} from "../../types/api";
import { XaiTrustPanel } from "../XaiTrustPanel";
import { ModelMonitoringCard } from "./ModelMonitoringCard";
import { SelectedAreaCard } from "./SelectedAreaCard";

interface AreaInspectorProps {
  activeCity: CitySummary | null;
  selectedForecast: AreaForecast | undefined;
  explanation: ExplainResponse | null;
  explainLoading: boolean;
  explainError: string | null;
  monitoring: MonitoringResponse | null;
  modelName: string | null;
  isDemoFallback: boolean;
}

export function AreaInspector({
  activeCity,
  selectedForecast,
  explanation,
  explainLoading,
  explainError,
  monitoring,
  modelName,
  isDemoFallback,
}: AreaInspectorProps) {
  return (
    <div className="inspector-column" aria-label="Selected area details">
      <SelectedAreaCard
        activeCity={activeCity}
        selectedForecast={selectedForecast}
      />
      <XaiTrustPanel
        explanation={explanation}
        loading={explainLoading}
        error={explainError}
      />
      {monitoring && (
        <ModelMonitoringCard
          monitoring={monitoring}
          modelName={modelName}
          isDemoFallback={isDemoFallback}
        />
      )}
    </div>
  );
}
