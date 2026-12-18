import type { Feature } from "geojson";
import type {
  CityBoundariesGeoJSON,
  CityBoundaryProperties,
} from "../hooks/useCityBoundaries";

export interface ForecastArea {
  area_id: string | number;
  area_name: string;
}

interface BoundaryConfig {
  nameField: string;
  idField?: string;
  allowNameFallback?: boolean;
}

const BOUNDARY_CONFIG: Record<string, BoundaryConfig> = {
  chicago: {
    nameField: "community",
    idField: "area_numbe",
  },
  san_francisco: {
    nameField: "nhood",
  },
  toronto: {
    nameField: "AREA_NAME",
    idField: "AREA_ID",
  },
  uk_met: {
    nameField: "area_name",
    idField: "area_id",
    allowNameFallback: false,
  },
  madagascar: {
    nameField: "adm1_name",
    idField: "adm1_pcode",
  },
};

function normalizeName(value: string): string {
  return value
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9]/g, "");
}

function normalizeId(value: string | number): string {
  return String(value).trim().replace(/\.0$/, "");
}

export function matchForecastAreaToBoundary(
  city: string,
  forecastArea: ForecastArea,
  geoJson: CityBoundariesGeoJSON,
): Feature<
  CityBoundariesGeoJSON["features"][number]["geometry"],
  CityBoundaryProperties
> | null {
  const config = BOUNDARY_CONFIG[city];

  if (!config) return null;

  // Prefer an official ID when both datasets provide one.
  if (config.idField) {
    const idMatch = geoJson.features.find((feature) => {
      const boundaryId = feature.properties?.[config.idField!];

      return (
        boundaryId !== undefined &&
        normalizeId(String(boundaryId)) === normalizeId(forecastArea.area_id)
      );
    });

    if (idMatch) return idMatch;
  }

  // Some cities require an exact official ID match.
  // Never colour a boundary using a name match if its ID differs.
  if (config.allowNameFallback === false) {
    return null;
  }

  // Fall back to a normalized name match.
  const forecastName = normalizeName(forecastArea.area_name);

  if (!forecastName) return null;

  const nameMatches = geoJson.features.filter((feature) => {
    const boundaryName = feature.properties?.[config.nameField];

    return (
      typeof boundaryName === "string" &&
      normalizeName(boundaryName) === forecastName
    );
  });

  // Ambiguous matches are not safe to colour.
  return nameMatches.length === 1 ? nameMatches[0] : null;
}
