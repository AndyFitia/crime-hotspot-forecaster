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
import { ModelHealthDrawer } from "./components/dashboard/ModelHealthDrawer";
import { getHighestForecast } from "./components/dashboard/dashboardUtils";
import type { Theme } from "./types/dashboard";
import type {
  CitySummary,
  CrimeFamily,
  ExplainResponse,
  ForecastResponse,
  MonitoringResponse,
} from "./types/api";

const isWideScreen = () =>
  typeof window !== "undefined" &&
  window.matchMedia("(min-width: 1121px)").matches;

export function App() {
  const [cities, setCities] = useState<CitySummary[]>([]);
  const [selectedCityKey, setSelectedCityKey] = useState<string>("chicago");
  const [selectedCrimeFamily, setSelectedCrimeFamily] =
    useState<CrimeFamily>("all");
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
  const [leftPanelOpen, setLeftPanelOpen] = useState(isWideScreen);
  const [rightPanelOpen, setRightPanelOpen] = useState(isWideScreen);
  const [modelHealthOpen, setModelHealthOpen] = useState(false);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("sentinel-theme", theme);
  }, [theme]);

  useEffect(() => {
    const media = window.matchMedia("(min-width: 1121px)");
    const syncPanels = (event: MediaQueryListEvent) => {
      setLeftPanelOpen(event.matches);
      setRightPanelOpen(event.matches);
    };

    media.addEventListener("change", syncPanels);
    return () => media.removeEventListener("change", syncPanels);
  }, []);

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
    setModelHealthOpen(false);
    setExplanation(null);
    setSelectedAreaId(null);

    Promise.all([
      fetchForecast(selectedCityKey, selectedCrimeFamily),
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
  }, [selectedCityKey, selectedCrimeFamily, refreshKey]);

  useEffect(() => {
    if (!selectedAreaId) {
      setExplanation(null);
      return;
    }

    let cancelled = false;
    setExplainLoading(true);
    setExplanation(null);
    setExplainError(null);

    const explainFamily =
      selectedCrimeFamily === "all" ? "property" : selectedCrimeFamily;

    fetchExplanation(selectedCityKey, selectedAreaId, explainFamily)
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
  }, [selectedCityKey, selectedAreaId, selectedCrimeFamily]);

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
  const isLocalHost =
    typeof window !== "undefined" &&
    (window.location.hostname === "localhost" ||
      window.location.hostname === "127.0.0.1");

  const handleCityChange = (nextCity: string) => {
    setSelectedCityKey(nextCity);
    setSearchTerm("");
    setSelectedCrimeFamily("all");
  };

  return (
    <div
      className={`app-shell app-shell--map-workspace ${
        leftPanelOpen ? "has-left-panel" : "is-left-panel-closed"
      } ${rightPanelOpen ? "has-right-panel" : "is-right-panel-closed"}`}
    >
      <CityRiskMapPanel
        activeCity={activeCity}
        forecast={forecast}
        selectedAreaId={selectedAreaId}
        onSelectArea={setSelectedAreaId}
        isLoading={isLoading}
        hasError={Boolean(error)}
        theme={theme}
      />

      <DashboardHeader
        activeCity={activeCity}
        forecast={forecast}
        monitoring={monitoring}
        isDrifted={isDrifted}
        isLoading={isLoading}
        theme={theme}
        leftPanelOpen={leftPanelOpen}
        rightPanelOpen={rightPanelOpen}
        onRefresh={() => setRefreshKey((key) => key + 1)}
        onToggleTheme={() =>
          setTheme((currentTheme) =>
            currentTheme === "light" ? "dark" : "light",
          )
        }
        onOpenModelHealth={() => setModelHealthOpen(true)}
        onToggleLeftPanel={() => {
          if (window.matchMedia("(max-width: 1120px)").matches) {
            setRightPanelOpen(false);
          }
          setLeftPanelOpen((open) => !open);
        }}
        onToggleRightPanel={() => {
          if (window.matchMedia("(max-width: 1120px)").matches) {
            setLeftPanelOpen(false);
          }
          setRightPanelOpen((open) => !open);
        }}
      />

      {(error || (activeCity && forecast)) && (
        <div className="map-workspace-notices">
          {error && (
            <div className="error-banner" role="alert">
              <Icon name="alert-circle" size={18} />
              <div>
                <strong>We couldn’t load the forecast.</strong>
                <p>
                  {isLocalHost ? (
                    <>
                      {error}. Start the backend with <code>make run-api</code>,
                      then refresh.
                    </>
                  ) : (
                    <>
                      {error}. The forecast API may be waking up or temporarily
                      unreachable—please click Refresh in a few seconds.
                    </>
                  )}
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
        </div>
      )}

      {leftPanelOpen && (
        <div className="map-workspace-left-rail">
          <ForecastSidebar
            cities={cities}
            activeCity={activeCity}
            selectedCityKey={selectedCityKey}
            onCityChange={handleCityChange}
            forecasts={forecasts}
            rankedForecasts={rankedForecasts}
            maxForecast={maxForecast}
            selectedAreaId={selectedAreaId}
            onSelectArea={setSelectedAreaId}
            searchTerm={searchTerm}
            onSearchTermChange={setSearchTerm}
            isLoading={isLoading}
            isDemoFallback={forecast?.is_demo_fallback ?? false}
            hasError={Boolean(error)}
            onClose={() => setLeftPanelOpen(false)}
            selectedCrimeFamily={selectedCrimeFamily}
            onCrimeFamilyChange={setSelectedCrimeFamily}
          />
        </div>
      )}

      {rightPanelOpen && (
        <aside
          className="map-workspace-right-rail"
          id="area-inspector-panel"
          aria-label="Area intelligence"
        >
          <div className="floating-panel-heading">
            <div>
              <span className="eyebrow">AREA INTELLIGENCE</span>
              <strong>Selected area</strong>
            </div>
            <button
              className="panel-dismiss"
              type="button"
              onClick={() => setRightPanelOpen(false)}
              aria-label="Hide area insights"
              title="Hide panel"
            >
              <Icon name="x" size={16} />
            </button>
          </div>
          <AreaInspector
            activeCity={activeCity}
            selectedForecast={selectedForecast}
            maxForecast={maxForecast}
            selectedCrimeFamily={selectedCrimeFamily}
            explanation={explanation}
            explainLoading={explainLoading}
            explainError={explainError}
            monitoring={monitoring}
            modelName={forecast?.model_name ?? null}
            isDemoFallback={forecast?.is_demo_fallback ?? false}
            dataThroughPeriod={forecast?.data_through_period ?? null}
            forecastHorizonSteps={forecast?.forecast_horizon_steps ?? 1}
            weatherSource={forecast?.weather_source ?? "none"}
            onOpenModelHealth={() => setModelHealthOpen(true)}
          />
        </aside>
      )}

      {modelHealthOpen && monitoring && (
        <ModelHealthDrawer
          monitoring={monitoring}
          modelName={forecast?.model_name ?? null}
          isDemoFallback={forecast?.is_demo_fallback ?? false}
          cityName={activeCity?.display_name ?? selectedCityKey}
          onClose={() => setModelHealthOpen(false)}
        />
      )}

      <div className="map-workspace-metrics">
        <ForecastMetricStrip
          activeCity={activeCity}
          forecast={forecast}
          monitoring={monitoring}
          selectedCrimeFamily={selectedCrimeFamily}
          isDrifted={isDrifted}
          isLoading={isLoading}
          onOpenModelHealth={() => setModelHealthOpen(true)}
        />
      </div>

      <div className="map-workspace-footnote">
        <Icon name="shield-check" size={13} />
        Area-level patterns, not individual risk
      </div>
    </div>
  );
}
