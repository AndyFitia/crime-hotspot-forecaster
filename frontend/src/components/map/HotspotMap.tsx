import { useEffect, useMemo, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

import type { AreaForecast, CitySummary } from "../../types/api";
import { useCityBoundaries } from "../../hooks/useCityBoundaries";
import { matchForecastAreaToBoundary } from "../../utils/areaMatching";
import { numberFormat } from "../dashboard/dashboardUtils";

type MapTheme = "light" | "dark";

interface HotspotMapProps {
  city: CitySummary;
  forecasts: AreaForecast[];
  selectedAreaId: string | null;
  onSelectArea: (areaId: string) => void;
  isDemoFallback: boolean;
  theme: MapTheme;
}

const BOUNDARY_NAME_FIELDS: Record<string, string> = {
  chicago: "community",
  san_francisco: "nhood",
  toronto: "AREA_NAME",
  uk_met: "area_name",
  madagascar: "adm1_name",
};

function getBoundaryName(
  city: string,
  properties: Record<string, unknown>,
): string {
  const field = BOUNDARY_NAME_FIELDS[city];
  const value = field ? properties[field] : undefined;

  return typeof value === "string" ? value : "Mapped area";
}

function createAreaTooltip(
  areaName: string,
  forecast: AreaForecast | undefined,
  isUnrest: boolean,
): HTMLElement {
  const container = document.createElement("div");
  container.className = "map-tooltip-content";

  const title = document.createElement("strong");
  title.textContent = areaName;

  const details = document.createElement("span");
  const noun = isUnrest ? "predicted events" : "predicted incidents";
  details.textContent = forecast
    ? `${numberFormat.format(forecast.predicted_count)} ${noun} · 95% PI: ${numberFormat.format(forecast.lower_bound)}–${numberFormat.format(forecast.upper_bound)}`
    : "No matched forecast available";

  container.append(title, details);
  return container;
}

function forecastColor(intensity: number): string {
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
  const prevCityRef = useRef<string>(city.city);

  const isUnrest = city.target_scope === "unrest_and_political_violence";
  const { geoJson, loading, error } = useCityBoundaries(city.city);

  // Only real forecasts from compatible geographic units can colour polygons.
  // London boroughs are context boundaries, not forecast areas.
  const canColorPolygons = !isDemoFallback && city.city !== "uk_met";

  const matchedForecasts = useMemo(() => {
    const matches = new Map<object, AreaForecast>();

    if (!geoJson || !canColorPolygons) return matches;

    for (const forecast of forecasts) {
      const feature = matchForecastAreaToBoundary(city.city, forecast, geoJson);

      if (feature) {
        matches.set(feature, forecast);
      }
    }

    return matches;
  }, [city.city, forecasts, geoJson, canColorPolygons]);

  const matchedAreaIds = useMemo(
    () =>
      new Set(Array.from(matchedForecasts.values(), (item) => item.area_id)),
    [matchedForecasts],
  );

  // Create the Leaflet map only once.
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

  // Update the background tile layer when the theme changes.
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    if (baseLayerRef.current) {
      map.removeLayer(baseLayerRef.current);
    }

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

  // Move the map to the selected city.
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    map.setView([city.center_lat, city.center_lon], city.default_zoom);
  }, [city.city, city.center_lat, city.center_lon, city.default_zoom]);

  // Render boundaries and forecast markers.
  useEffect(() => {
    const map = mapRef.current;
    const group = layerGroupRef.current;

    if (!map || !group) return;

    group.clearLayers();

    const maxCount = Math.max(
      1,
      ...forecasts.map((item) => item.predicted_count),
    );

    // Render the city's available geographic boundaries.
    if (geoJson) {
      let boundaryLayer: L.GeoJSON;

      boundaryLayer = L.geoJSON(geoJson, {
        style: (feature) => {
          if (!feature) return {};

          const forecast = matchedForecasts.get(feature);
          const isSelected = forecast?.area_id === selectedAreaId;

          // Unmatched boundaries remain neutral.
          if (!forecast) {
            return {
              fillColor: theme === "dark" ? "#64748b" : "#9ba8b8",
              color: theme === "dark" ? "#64748b" : "#64748b",
              weight: isSelected ? 3 : 1,
              fillOpacity: theme === "dark" ? 0.12 : 0.08,
              opacity: 0.8,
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
          const properties = (feature.properties ?? {}) as Record<
            string,
            unknown
          >;

          const areaName = getBoundaryName(city.city, properties);
          const forecast = matchedForecasts.get(feature);

          layer.bindTooltip(createAreaTooltip(areaName, forecast, isUnrest), {
            className: "sentinel-map-tooltip",
            direction: "top",
            sticky: true,
          });

          // Only matched forecast polygons are selectable.
          if (forecast) {
            layer.on("click", () => {
              onSelectArea(forecast.area_id);
            });
          }

          layer.on("mouseover", () => {
            if (layer instanceof L.Path) {
              layer.setStyle({
                weight: 2.5,
                fillOpacity: forecast ? 0.88 : 0.2,
              });

              layer.bringToFront();
            }
          });

          layer.on("mouseout", () => {
            boundaryLayer.resetStyle(layer);
          });
        },
      });

      boundaryLayer.addTo(group);
    }

    // Render circle markers for forecasts that do not have matched polygons.
    for (const item of forecasts) {
      if (matchedAreaIds.has(item.area_id)) continue;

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

      marker.bindTooltip(createAreaTooltip(item.area_name, item, isUnrest), {
        className: "sentinel-map-tooltip",
        direction: "top",
      });

      marker.on("click", () => onSelectArea(item.area_id));
      marker.addTo(group);
    }
  }, [
    city.city,
    forecasts,
    selectedAreaId,
    onSelectArea,
    geoJson,
    matchedForecasts,
    matchedAreaIds,
    theme,
    isUnrest,
  ]);

  // Focus the map on the selected polygon or forecast marker (skip right after city switches).
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !selectedAreaId) return;

    if (prevCityRef.current !== city.city) {
      prevCityRef.current = city.city;
      return;
    }

    const selectedFeature = geoJson?.features.find(
      (feature) => matchedForecasts.get(feature)?.area_id === selectedAreaId,
    );

    let target: L.LatLng | null = null;

    if (selectedFeature) {
      const bounds = L.geoJSON(selectedFeature).getBounds();

      if (bounds.isValid()) {
        target = bounds.getCenter();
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
  }, [city.city, selectedAreaId, geoJson, forecasts, matchedForecasts]);

  return (
    <>
      {loading && (
        <div className="map-data-status" role="status">
          Loading geographic boundaries…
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
        aria-label="Interactive forecast map"
      />
    </>
  );
}
