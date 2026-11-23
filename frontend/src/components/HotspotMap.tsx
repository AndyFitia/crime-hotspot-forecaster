import { useEffect, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import type { AreaForecast, CitySummary } from "../types/api";

interface HotspotMapProps {
  city: CitySummary;
  forecasts: AreaForecast[];
  selectedAreaId: string | null;
  onSelectArea: (areaId: string) => void;
}

/**
 * Interactive Leaflet hotspot map.
 * TODO: replace circle markers with official GeoJSON choropleth layers per city
 * (e.g., Chicago 77 Community Areas).
 */
export function HotspotMap({
  city,
  forecasts,
  selectedAreaId,
  onSelectArea,
}: HotspotMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerGroupRef = useRef<L.LayerGroup | null>(null);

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

    const maxCount = Math.max(...forecasts.map((f) => f.predicted_count), 1);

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

      marker.bindTooltip(
        `<strong>${item.area_name}</strong><br/>` +
          `Forecast: ${item.predicted_count.toFixed(1)} ` +
          `(95% CI: ${item.lower_bound.toFixed(0)}–${item.upper_bound.toFixed(0)})<br/>` +
          `<em>Reported incidents only</em>`,
      );
      marker.on("click", () => onSelectArea(item.area_id));
      marker.addTo(group);
    }
  }, [city, forecasts, selectedAreaId, onSelectArea]);

  return <div ref={containerRef} className="map-canvas" />;
}
