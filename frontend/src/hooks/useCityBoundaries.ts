import { useEffect, useState } from "react";
import type { FeatureCollection, Polygon, MultiPolygon } from "geojson";

export type CityBoundaryProperties = Record<string, unknown>;

export type CityBoundariesGeoJSON = FeatureCollection<
  Polygon | MultiPolygon,
  CityBoundaryProperties
>;

interface UseCityBoundariesResult {
  geoJson: CityBoundariesGeoJSON | null;
  loading: boolean;
  error: string | null;
}

const BOUNDARY_FILES: Record<string, string> = {
  chicago: "/data/chicago-community-areas.geojson",
  san_francisco: "/data/san-francisco-analysis-neighborhoods.geojson",
  toronto: "/data/toronto-neighbourhoods-158.geojson",
  uk_met: "/data/uk-met-police-neighbourhoods.geojson",
  madagascar: "/data/madagascar-admin1-regions.geojson",
};

export function useCityBoundaries(city: string): UseCityBoundariesResult {
  const [geoJson, setGeoJson] = useState<CityBoundariesGeoJSON | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const file = BOUNDARY_FILES[city];

    setGeoJson(null);
    setError(null);

    if (!file) {
      setLoading(false);
      return;
    }

    const controller = new AbortController();

    async function loadBoundaries() {
      setLoading(true);

      try {
        const response = await fetch(file, {
          signal: controller.signal,
        });

        if (!response.ok) {
          throw new Error(
            `Failed to load ${city} boundaries: ${response.status}`,
          );
        }

        const data = (await response.json()) as CityBoundariesGeoJSON;

        const isValid =
          data.type === "FeatureCollection" &&
          Array.isArray(data.features) &&
          data.features.length > 0 &&
          data.features.every(
            (feature) =>
              feature.geometry !== null &&
              (feature.geometry.type === "Polygon" ||
                feature.geometry.type === "MultiPolygon"),
          );

        if (!isValid) {
          throw new Error(`Invalid ${city} boundaries GeoJSON`);
        }

        setGeoJson(data);
      } catch (err) {
        if (!controller.signal.aborted) {
          setError(
            err instanceof Error
              ? err.message
              : "Unknown boundary loading error",
          );
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    }

    void loadBoundaries();

    return () => controller.abort();
  }, [city]);

  return { geoJson, loading, error };
}
