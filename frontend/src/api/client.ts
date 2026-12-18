import type {
  CitySummary,
  CrimeFamily,
  ExplainResponse,
  ForecastResponse,
  MonitoringResponse,
} from "../types/api";

const API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(
    /\/$/,
    "",
  ) ?? "http://localhost:8000";

async function fetchJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`);
  if (!response.ok) {
    throw new Error(`API error ${response.status} on ${path}`);
  }
  return (await response.json()) as T;
}

export async function fetchCities(): Promise<CitySummary[]> {
  const data = await fetchJson<{ cities: CitySummary[] }>("/api/v1/cities");
  return data.cities;
}

export async function fetchForecast(
  city: string,
  crimeFamily: CrimeFamily = "all",
): Promise<ForecastResponse> {
  const params = new URLSearchParams({ city, crime_family: crimeFamily });
  return fetchJson<ForecastResponse>(`/api/v1/forecast?${params.toString()}`);
}

export async function fetchExplanation(
  city: string,
  areaId: string,
  crimeFamily: CrimeFamily = "property",
): Promise<ExplainResponse> {
  const params = new URLSearchParams({
    city,
    area_id: areaId,
    crime_family: crimeFamily,
  });
  return fetchJson<ExplainResponse>(`/api/v1/explain?${params.toString()}`);
}

export async function fetchMonitoring(
  city: string,
): Promise<MonitoringResponse> {
  return fetchJson<MonitoringResponse>(
    `/api/v1/monitoring/${encodeURIComponent(city)}`,
  );
}
