/** TypeScript contract mirroring FastAPI OpenAPI v1 schemas (Contract 5). */

export type TimeStep = "week" | "month";
export type TargetScope = "reported_crime" | "unrest_and_political_violence";
export type WeatherSource =
  | "observed"
  | "open_meteo_forecast"
  | "seasonal_climatology"
  | "none";

export type CrimeFamily =
  | "all"
  | "violent"
  | "property"
  | "vehicle"
  | "drugs"
  | "public_order";

export interface CitySummary {
  city: string;
  display_name: string;
  country_code: string;
  area_unit: string;
  time_step: TimeStep;
  reporting_lag_days: number;
  center_lat: number;
  center_lon: number;
  default_zoom: number;
  target_scope: TargetScope;
  ethical_caveat: string;
  model_ready: boolean;
  is_demo_fallback: boolean;
}

export interface AreaForecast {
  area_id: string;
  area_name: string;
  period_start: string;
  crime_family: string;
  predicted_count: number;
  lower_bound: number;
  upper_bound: number;
  previous_period_count: number | null;
  delta_pct: number | null;
  latitude: number | null;
  longitude: number | null;
}

export interface ForecastResponse {
  city: string;
  display_name: string;
  time_step: TimeStep;
  target_period: string;
  data_through_period?: string | null;
  forecast_horizon_steps?: number;
  weather_source?: WeatherSource;
  model_name: string;
  is_demo_fallback: boolean;
  ethical_caveat: string;
  forecasts: AreaForecast[];
}

export interface FeatureContribution {
  feature: string;
  feature_value: number;
  shap_value: number;
}

export interface XaiAuditScore {
  explainer: string;
  robustness: number;
  fidelity: number;
  trust_score: number;
  alpha: number;
  beta: number;
  certified: boolean;
  n_perturbations: number;
  perturbation_sigma: number;
}

export interface ExplainResponse {
  city: string;
  area_id: string;
  area_name: string;
  target_period: string;
  data_through_period?: string | null;
  forecast_horizon_steps?: number;
  crime_family: string;
  predicted_count: number;
  contributions: FeatureContribution[];
  audit: XaiAuditScore;
  ethical_caveat: string;
}

export interface MonitoringStatus {
  city: string;
  evaluated_at: string;
  drift_detected: boolean;
  drifted_feature_share: number;
  live_mae: number | null;
  reference_mae: number | null;
  mae_degradation_ratio: number | null;
  should_retrain: boolean;
  retrain_reasons: string[];
  report_url: string | null;
}

export interface MonitoringResponse {
  status: MonitoringStatus;
  p_values: Record<string, number>;
}
