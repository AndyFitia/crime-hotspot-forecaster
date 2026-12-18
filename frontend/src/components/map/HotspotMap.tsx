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

type MapTheme = "light" | "dark";

interface HotspotMapProps {
  city: CitySummary;
  forecasts: AreaForecast[];
  selectedAreaId: string | null;
  onSelectArea: (areaId: string) => void;
  isDemoFallback: boolean;
  theme: MapTheme;
}

function createAreaTooltip(
  areaName: string,
  forecast: AreaForecast | undefined,
): HTMLElement {
  const container = document.createElement("div");
  container.className = "map-tooltip-content";
  const title = document.createElement("strong");
  title.textContent = areaName;
  const details = document.createElement("span");
  details.textContent = forecast
    ? `${forecast.predicted_count.toFixed(1)} predicted incidents · 95% prediction interval: ${forecast.lower_bound.toFixed(0)}–${forecast.upper_bound.toFixed(0)}`
    : "No forecast available";
  container.append(title, details);
  return container;
}

function forecastColor(intensity: number) {
  if (intensity >= 0.72) return "#e56b61";
  if (intensity >= 0.4) return "#e7a34c";
  return "#45a99c";
}

export function HotspotMap({
  city,
  forecasts,
  selectedAreaId,
  onSelectArea,
  isDemoFallback,
  theme,
}: HotspotMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerGroupRef = useRef<L.LayerGroup | null>(null);
  const baseLayerRef = useRef<L.TileLayer | null>(null);
  const { geoJson, loading, error } = useChicagoCommunityAreas(city.city);

  const forecastLookup = useMemo(
    () => createChicagoForecastLookup(forecasts, isDemoFallback),
    [forecasts, isDemoFallback],
  );

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current, {
      zoomControl: false,
      preferCanvas: true,
      scrollWheelZoom: true,
    }).setView([city.center_lat, city.center_lon], city.default_zoom);

    L.control.zoom({ position: "bottomright" }).addTo(map);
    layerGroupRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
      layerGroupRef.current = null;
      baseLayerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (baseLayerRef.current) map.removeLayer(baseLayerRef.current);

    // Light mode uses OpenStreetMap Standard. Dark mode uses CARTO Dark Matter
    // when a key is configured; without one, fall back to OSM instead of showing
    // CARTO's "API key required" watermark.
    const cartoApiKey = import.meta.env.VITE_CARTO_API_KEY?.trim();
    const useCartoDark = theme === "dark" && Boolean(cartoApiKey);
    const tileUrl = useCartoDark
      ? `https://basemaps.cartocdn.com/rastertiles/dark_all/{z}/{x}/{y}.png?key=${encodeURIComponent(cartoApiKey!)}`
      : "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png";
    const attribution = useCartoDark
      ? '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors, &copy; <a href="https://carto.com/attributions">CARTO</a>'
      : '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

    baseLayerRef.current = L.tileLayer(tileUrl, {
      ...(useCartoDark ? {} : { subdomains: "abc" }),
      maxZoom: useCartoDark ? 20 : 19,
      attribution,
    }).addTo(map);
    baseLayerRef.current.bringToBack();
  }, [theme]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    map.setView([city.center_lat, city.center_lon], city.default_zoom);
  }, [city.city, city.center_lat, city.center_lon, city.default_zoom]);

  useEffect(() => {
    const map = mapRef.current;
    const group = layerGroupRef.current;
    if (!map || !group) return;

    group.clearLayers();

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
              fillColor: theme === "dark" ? "#64748b" : "#9ba8b8",
              color: theme === "dark" ? "#334155" : "#ffffff",
              weight: isSelected ? 3 : 1,
              fillOpacity: theme === "dark" ? 0.13 : 0.15,
            };
          }

          const intensity = forecast.predicted_count / maxCount;
          return {
            fillColor: forecastColor(intensity),
            color: isSelected
              ? theme === "dark"
                ? "#f8fafc"
                : "#26384a"
              : theme === "dark"
                ? "#29394a"
                : "#ffffff",
            weight: isSelected ? 3 : 1.2,
            opacity: 1,
            fillOpacity: isSelected ? 0.88 : 0.64,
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
          layer.bindTooltip(createAreaTooltip(properties.community, forecast), {
            className: "sentinel-map-tooltip",
            direction: "top",
            sticky: true,
          });
          layer.on("click", () => {
            if (isDemoFallback && !forecast) return;
            const areaId = isDemoFallback
              ? forecast!.area_id
              : normalizeAreaId(properties.area_numbe);
            onSelectArea(areaId);
          });
          layer.on("mouseover", () => {
            if (layer instanceof L.Path) {
              layer.setStyle({
                weight: 2.5,
                fillOpacity: forecast ? 0.88 : 0.25,
              });
              layer.bringToFront();
            }
          });
          layer.on("mouseout", () => geoJsonLayer.resetStyle(layer));
        },
      });
      geoJsonLayer.addTo(group);
      return;
    }

    const maxCount = Math.max(
      1,
      ...forecasts.map((item) => item.predicted_count),
    );
    for (const item of forecasts) {
      if (item.latitude === null || item.longitude === null) continue;
      const intensity = item.predicted_count / maxCount;
      const color = forecastColor(intensity);
      const isSelected = item.area_id === selectedAreaId;
      const marker = L.circleMarker([item.latitude, item.longitude], {
        radius: 8 + intensity * 14,
        fillColor: color,
        color: isSelected ? (theme === "dark" ? "#ffffff" : "#23354a") : color,
        weight: isSelected ? 3 : 1.5,
        fillOpacity: 0.72,
      });
      marker.bindTooltip(createAreaTooltip(item.area_name, item), {
        className: "sentinel-map-tooltip",
        direction: "top",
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
    theme,
  ]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !selectedAreaId) return;

    let target: L.LatLng | null = null;

    if (city.city === "chicago" && geoJson) {
      const selectedFeature = geoJson.features.find((feature) => {
        const properties = feature.properties as ChicagoCommunityAreaProperties;
        const forecast = findChicagoForecast(
          properties,
          forecastLookup,
          isDemoFallback,
        );

        return isDemoFallback
          ? forecast?.area_id === selectedAreaId
          : normalizeAreaId(properties.area_numbe) ===
              normalizeAreaId(selectedAreaId);
      });

      if (selectedFeature) {
        const bounds = L.geoJSON(selectedFeature).getBounds();
        if (bounds.isValid()) target = bounds.getCenter();
      }
    } else {
      const selectedForecast = forecasts.find(
        (item) => item.area_id === selectedAreaId,
      );
      if (
        selectedForecast?.latitude != null &&
        selectedForecast.longitude != null
      ) {
        target = L.latLng(
          selectedForecast.latitude,
          selectedForecast.longitude,
        );
      }
    }

    if (target) {
      map.flyTo(target, map.getZoom(), {
        animate: true,
        duration: 0.6,
      });
    }
  }, [
    city.city,
    selectedAreaId,
    geoJson,
    forecasts,
    forecastLookup,
    isDemoFallback,
  ]);

  return (
    <>
      {loading && (
        <div className="map-data-status" role="status">
          Loading community boundaries…
        </div>
      )}
      {error && (
        <div className="map-data-status map-data-error" role="alert">
          {error}
        </div>
      )}
      <div
        ref={containerRef}
        className="map-canvas"
        aria-label="Interactive crime forecast map"
      />
    </>
  );
}
