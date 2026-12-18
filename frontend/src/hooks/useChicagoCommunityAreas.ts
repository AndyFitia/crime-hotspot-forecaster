import { useEffect, useState } from "react";
import type { ChicagoCommunityAreasGeoJSON } from "../types/geojson";

interface UseChicagoCommunityAreasResult {
  geoJson: ChicagoCommunityAreasGeoJSON | null;
  loading: boolean;
  error: string | null;
}

export function useChicagoCommunityAreas(
  city: string,
): UseChicagoCommunityAreasResult {
  const [geoJson, setGeoJson] = useState<ChicagoCommunityAreasGeoJSON | null>(
    null,
  );

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (city !== "chicago") {
      setGeoJson(null);
      setLoading(false);
      setError(null);
      return;
    }

    const controller = new AbortController();

    async function loadBoundaries() {
      setLoading(true);
      setError(null);

      try {
        const response = await fetch("/data/chicago-community-areas.geojson", {
          signal: controller.signal,
        });

        if (!response.ok) {
          throw new Error(`Failed to load boundaries: ${response.status}`);
        }

        const data = (await response.json()) as ChicagoCommunityAreasGeoJSON;

        if (
          data.type !== "FeatureCollection" ||
          data.features.length !== 77 ||
          !data.features.every(
            (feature) => feature.geometry.type === "MultiPolygon",
          )
        ) {
          throw new Error("Invalid Chicago Community Areas GeoJSON");
        }

        setGeoJson(data);
      } catch (err) {
        if (!controller.signal.aborted) {
          setError(
            err instanceof Error ? err.message : "Unknown loading error",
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
