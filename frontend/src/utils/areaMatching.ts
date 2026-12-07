import type { AreaForecast } from "../types/api";
import type { ChicagoCommunityAreaProperties } from "../types/geojson";

/**
 * Normalize community names for consistent comparisons.
 * Example: "O'Hare" and "OHARE" both become "ohare".
 */
export function normalizeAreaName(name: string): string {
  return name
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]/g, "");
}

/**
 * Normalize area IDs so "8", "8.0" and 8 become "8".
 */
export function normalizeAreaId(areaId: string | number): string {
  const value = String(areaId).trim();

  if (!value) return "";

  if (/^\d+(?:\.0+)?$/.test(value)) {
    return String(Number(value));
  }

  return value;
}

/**
 * Build a lookup table for retrieving forecasts efficiently.
 * Demo data is matched by name; real data is matched by official ID.
 */
export function createChicagoForecastLookup(
  forecasts: readonly AreaForecast[],
  isDemoFallback: boolean,
): Map<string, AreaForecast> {
  const lookup = new Map<string, AreaForecast>();

  for (const forecast of forecasts) {
    const key = isDemoFallback
      ? normalizeAreaName(forecast.area_name)
      : normalizeAreaId(forecast.area_id);

    if (key) {
      lookup.set(key, forecast);
    }
  }

  return lookup;
}

/**
 * Find the forecast associated with a Chicago geographical feature.
 */
export function findChicagoForecast(
  properties: ChicagoCommunityAreaProperties,
  lookup: Map<string, AreaForecast>,
  isDemoFallback: boolean,
): AreaForecast | undefined {
  const key = isDemoFallback
    ? normalizeAreaName(properties.community)
    : normalizeAreaId(properties.area_numbe);

  return lookup.get(key);
}
