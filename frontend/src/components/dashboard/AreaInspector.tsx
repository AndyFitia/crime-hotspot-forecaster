import type {
  AreaForecast,
  CitySummary,
  CrimeFamily,
  ExplainResponse,
  MonitoringResponse,
  WeatherSource,
} from "../../types/api";
import { XaiTrustPanel } from "../XaiTrustPanel";
import { ModelHealthTrigger } from "./ModelHealthTrigger";
import { SelectedAreaCard } from "./SelectedAreaCard";

interface AreaInspectorProps {
  activeCity: CitySummary | null;
  selectedForecast: AreaForecast | undefined;
  maxForecast: number;
  selectedCrimeFamily: CrimeFamily;
  explanation: ExplainResponse | null;
  explainLoading: boolean;
  explainError: string | null;
  monitoring: MonitoringResponse | null;
  modelName: string | null;
  isDemoFallback: boolean;
  dataThroughPeriod?: string | null;
  forecastHorizonSteps?: number;
  weatherSource?: WeatherSource;
  onOpenModelHealth: () => void;
}

export function AreaInspector({
  activeCity,
  selectedForecast,
  maxForecast,
  selectedCrimeFamily,
  explanation,
  explainLoading,
  explainError,
  monitoring,
  modelName,
  isDemoFallback,
  dataThroughPeriod = null,
  forecastHorizonSteps = 1,
  weatherSource = "none",
  onOpenModelHealth,
}: AreaInspectorProps) {
  return (
    <div className="inspector-column" aria-label="Selected area details">
      <SelectedAreaCard
        activeCity={activeCity}
        selectedForecast={selectedForecast}
        maxForecast={maxForecast}
        dataThroughPeriod={dataThroughPeriod}
        forecastHorizonSteps={forecastHorizonSteps}
        weatherSource={weatherSource}
      />
      <XaiTrustPanel
        explanation={explanation}
        selectedCrimeFamily={selectedCrimeFamily}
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
