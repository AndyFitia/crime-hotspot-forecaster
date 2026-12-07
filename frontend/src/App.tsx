import { useEffect, useMemo, useState } from "react";
import {
  fetchCities,
  fetchExplanation,
  fetchForecast,
  fetchMonitoring,
} from "./api/client";
import { EthicsBanner } from "./components/EthicsBanner";
import { Icon } from "./components/Icon";
import { AreaInspector } from "./components/dashboard/AreaInspector";
import { CityRiskMapPanel } from "./components/dashboard/CityRiskMapPanel";
import { DashboardHeader } from "./components/dashboard/DashboardHeader";
import { ForecastMetricStrip } from "./components/dashboard/ForecastMetricStrip";
import { ForecastSidebar } from "./components/dashboard/ForecastSidebar";
import { getHighestForecast } from "./components/dashboard/dashboardUtils";
import type { Theme } from "./types/dashboard";
import type {
  CitySummary,
  ExplainResponse,
  ForecastResponse,
  MonitoringResponse,
} from "./types/api";

export function App() {
  const [cities, setCities] = useState<CitySummary[]>([]);
  const [selectedCityKey, setSelectedCityKey] = useState<string>("chicago");
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [monitoring, setMonitoring] = useState<MonitoringResponse | null>(null);
  const [selectedAreaId, setSelectedAreaId] = useState<string | null>(null);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [explainError, setExplainError] = useState<string | null>(null);
  const [searchTerm, setSearchTerm] = useState("");
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = window.localStorage.getItem("sentinel-theme");
    return saved === "light" || saved === "dark" ? saved : "light";
  });
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("sentinel-theme", theme);
  }, [theme]);

  useEffect(() => {
    let cancelled = false;

    fetchCities()
      .then((list) => {
        if (cancelled) return;
        setCities(list);

        if (
          list.length > 0 &&
          !list.some((city) => city.city === selectedCityKey)
        ) {
          setSelectedCityKey(list[0].city);
        }
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;

    setIsLoading(true);
    setError(null);
    setForecast(null);
    setMonitoring(null);
    setExplanation(null);
    setSelectedAreaId(null);

    Promise.all([
      fetchForecast(selectedCityKey),
      fetchMonitoring(selectedCityKey),
    ])
      .then(([nextForecast, nextMonitoring]) => {
        if (cancelled) return;

        setForecast(nextForecast);
        setMonitoring(nextMonitoring);

        const highestForecast = getHighestForecast(nextForecast.forecasts);
        if (highestForecast) setSelectedAreaId(highestForecast.area_id);
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setIsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedCityKey, refreshKey]);

  useEffect(() => {
    if (!selectedAreaId) {
      setExplanation(null);
      return;
    }

    let cancelled = false;
    setExplainLoading(true);
    setExplanation(null);
    setExplainError(null);

    fetchExplanation(selectedCityKey, selectedAreaId)
      .then((result) => {
        if (cancelled) return;

        if (result.area_id.trim() !== selectedAreaId.trim()) {
          setExplanation(null);
          setExplainError(
            `The API returned an explanation for ${result.area_name}, but the selected area has ID ${selectedAreaId}.`,
          );
          return;
        }

        setExplanation(result);
      })
      .catch((err: Error) => {
        if (!cancelled) setExplainError(err.message);
      })
      .finally(() => {
        if (!cancelled) setExplainLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedCityKey, selectedAreaId]);

  const activeCity =
    cities.find((city) => city.city === selectedCityKey) ?? null;
  const forecasts = forecast?.forecasts ?? [];
  const maxForecast = Math.max(
    1,
    ...forecasts.map((item) => item.predicted_count),
  );

  const rankedForecasts = useMemo(
    () =>
      [...forecasts]
        .sort((a, b) => b.predicted_count - a.predicted_count)
        .filter((item) =>
          `${item.area_name} ${item.area_id}`
            .toLowerCase()
            .includes(searchTerm.trim().toLowerCase()),
        ),
    [forecasts, searchTerm],
  );

  const selectedForecast = forecasts.find(
    (item) => item.area_id === selectedAreaId,
  );
  const isDrifted = monitoring?.status.should_retrain ?? false;

  function handleThemeToggle() {
    setTheme((currentTheme) => (currentTheme === "light" ? "dark" : "light"));
  }

  return (
    <div className="app-shell app-shell--spacious">
      <ForecastSidebar
        cities={cities}
        selectedCityKey={selectedCityKey}
        onCityChange={setSelectedCityKey}
        forecasts={forecasts}
        rankedForecasts={rankedForecasts}
        maxForecast={maxForecast}
        selectedAreaId={selectedAreaId}
        onSelectArea={setSelectedAreaId}
        searchTerm={searchTerm}
        onSearchTermChange={setSearchTerm}
        isLoading={isLoading}
      />

      <main className="main-content">
        <DashboardHeader
          forecast={forecast}
          monitoring={monitoring}
          isDrifted={isDrifted}
          isLoading={isLoading}
          theme={theme}
          onRefresh={() => setRefreshKey((key) => key + 1)}
          onToggleTheme={handleThemeToggle}
        />

        {error && (
          <div className="error-banner" role="alert">
            <Icon name="alert-circle" size={19} />
            <div>
              <strong>We couldn’t load the forecast.</strong>
              <p>
                {error}. Start the backend with <code>make run-api</code>, then
                refresh.
              </p>
            </div>
          </div>
        )}

        {activeCity && forecast && (
          <EthicsBanner
            caveat={forecast.ethical_caveat}
            targetScope={activeCity.target_scope}
            isDemoFallback={forecast.is_demo_fallback}
          />
        )}

        <ForecastMetricStrip
          activeCity={activeCity}
          forecast={forecast}
          monitoring={monitoring}
          isDrifted={isDrifted}
          isLoading={isLoading}
        />

        <div className="workspace-grid">
          <CityRiskMapPanel
            activeCity={activeCity}
            forecast={forecast}
            selectedAreaId={selectedAreaId}
            onSelectArea={setSelectedAreaId}
            isLoading={isLoading}
            hasError={Boolean(error)}
            theme={theme}
          />

          <AreaInspector
            activeCity={activeCity}
            selectedForecast={selectedForecast}
            explanation={explanation}
            explainLoading={explainLoading}
            explainError={explainError}
            monitoring={monitoring}
          />
        </div>

        <footer className="page-footer">
          <span>
            Crime Hotspot Forecaster <i>·</i> Explainable crime forecasting
          </span>
          <span>Built for transparency, not individual profiling.</span>
        </footer>
      </main>
    </div>
  );
}
