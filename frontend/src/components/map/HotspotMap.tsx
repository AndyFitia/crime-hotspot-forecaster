import { useEffect, useMemo, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import type { AreaForecast, CitySummary } from "../../types/api";
import { useChicagoCommunityAreas } from "../../hooks/useChicagoCommunityAreas";
import {
  createChicagoForecastLookup,
  findChicagoForecast,
  normalizeAreaId,
} from "../../utils/areaMatching";
import { ChicagoCommunityAreaProperties } from "../../types/geojson";

interface HotspotMapProps {
  city: CitySummary;
  forecasts: AreaForecast[];
  selectedAreaId: string | null;
  onSelectArea: (areaId: string) => void;
  isDemoFallback: boolean;
}

function createAreaTooltip(
  areaName: string,
  forecast: AreaForecast | undefined,
): HTMLElement {
  const container = document.createElement("div");

  const title = document.createElement("strong");
  title.textContent = areaName;

  const details = document.createElement("div");

  details.textContent = forecast
    ? `Forecast: ${forecast.predicted_count.toFixed(1)} ` +
      `(95% CI: ${forecast.lower_bound.toFixed(0)}–${forecast.upper_bound.toFixed(0)})`
    : "No forecast available";

  container.append(title, details);

  return container;
}

/**
 * Interactive Leaflet hotspot map.
 */
export function HotspotMap({
  city,
  forecasts,
  selectedAreaId,
  onSelectArea,
  isDemoFallback,
}: HotspotMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerGroupRef = useRef<L.LayerGroup | null>(null);

  const { geoJson, loading, error } = useChicagoCommunityAreas(city.city);

  const forecastLookup = useMemo(
    () => createChicagoForecastLookup(forecasts, isDemoFallback),
    [forecasts, isDemoFallback],
  );

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current).setView(
      [city.center_lat, city.center_lon],
      city.default_zoom,
    );
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(map);
    layerGroupRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    const group = layerGroupRef.current;

    if (!map || !group) return;

    map.setView([city.center_lat, city.center_lon], city.default_zoom);

    group.clearLayers();

    // Chicago uses official geographical boundaries.
    if (city.city === "chicago") {
      if (!geoJson) return;

      const maxCount = Math.max(
        1,
        ...forecasts.map((item) => item.predicted_count),
      );

      let geoJsonLayer: L.GeoJSON;

      geoJsonLayer = L.geoJSON(geoJson, {
        style: (feature) => {
          if (!feature) return {};

          const properties =
            feature.properties as ChicagoCommunityAreaProperties;

          const forecast = findChicagoForecast(
            properties,
            forecastLookup,
            isDemoFallback,
          );

          const isSelected = isDemoFallback
            ? forecast?.area_id === selectedAreaId
            : normalizeAreaId(properties.area_numbe) ===
              normalizeAreaId(selectedAreaId ?? "");

          if (!forecast) {
            return {
              fillColor: "#64748b",
              color: isSelected ? "#ffffff" : "#475569",
              weight: isSelected ? 3 : 1,
              fillOpacity: 0.2,
            };
          }

          const intensity = forecast.predicted_count / maxCount;

          const fillColor =
            intensity > 0.7
              ? "#ef4444"
              : intensity > 0.4
                ? "#f59e0b"
                : "#3b82f6";

          return {
            fillColor,
            color: isSelected ? "#ffffff" : "#334155",
            weight: isSelected ? 3 : 1,
            opacity: 0.9,
            fillOpacity: isSelected ? 0.85 : 0.65,
          };
        },

        onEachFeature: (feature, layer) => {
          const properties =
            feature.properties as ChicagoCommunityAreaProperties;

          const forecast = findChicagoForecast(
            properties,
            forecastLookup,
            isDemoFallback,
          );

          layer.bindTooltip(createAreaTooltip(properties.community, forecast));

          layer.on("click", () => {
            if (isDemoFallback && !forecast) {
              return;
            }

            const areaId = isDemoFallback
              ? forecast!.area_id
              : normalizeAreaId(properties.area_numbe);

            onSelectArea(areaId);
          });

          layer.on("mouseover", () => {
            if (layer instanceof L.Path) {
              layer.setStyle({
                weight: 2.5,
                fillOpacity: forecast ? 0.85 : 0.3,
              });
              layer.bringToFront();
            }
          });

          layer.on("mouseout", () => {
            geoJsonLayer.resetStyle(layer);
          });
        },
      });

      geoJsonLayer.addTo(group);

      return;
    }

    // Preserve circle markers for other cities for now.
    const maxCount = Math.max(
      1,
      ...forecasts.map((item) => item.predicted_count),
    );

    for (const item of forecasts) {
      if (item.latitude === null || item.longitude === null) continue;

      const intensity = item.predicted_count / maxCount;

      const color =
        intensity > 0.7 ? "#ef4444" : intensity > 0.4 ? "#f59e0b" : "#3b82f6";

      const isSelected = item.area_id === selectedAreaId;

      const marker = L.circleMarker([item.latitude, item.longitude], {
        radius: 8 + intensity * 14,
        fillColor: color,
        color: isSelected ? "#ffffff" : color,
        weight: isSelected ? 3 : 1.5,
        fillOpacity: 0.65,
      });

      marker.on("click", () => onSelectArea(item.area_id));
      marker.addTo(group);
    }
  }, [
    city,
    forecasts,
    selectedAreaId,
    onSelectArea,
    geoJson,
    forecastLookup,
    isDemoFallback,
  ]);

  return (
    <>
      {loading && <p role="status">Loading Chicago boundaries...</p>}

      {error && <p role="alert">{error}</p>}

      <div ref={containerRef} className="map-canvas" />
    </>
  );
}
