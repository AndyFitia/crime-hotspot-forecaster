import type {
  AreaForecast,
  CitySummary,
  ExplainResponse,
  MonitoringResponse,
} from "../../types/api";
import { XaiTrustPanel } from "../XaiTrustPanel";
import { ModelHealthTrigger } from "./ModelHealthTrigger";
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
  onOpenModelHealth: () => void;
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
  onOpenModelHealth,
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
        <ModelHealthTrigger
          monitoring={monitoring}
          modelName={modelName}
          isDemoFallback={isDemoFallback}
          onClick={onOpenModelHealth}
        />
      )}
    </div>
  );
}
