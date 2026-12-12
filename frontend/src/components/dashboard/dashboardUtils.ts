import type { AreaForecast } from "../../types/api";

export const numberFormat = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 1,
});

export function formatDelta(value: number | null): string {
  if (value === null) return "—";
  return `${value > 0 ? "+" : ""}${value.toFixed(1)}%`;
}

export function getRiskLevel(value: number, max: number): "high" | "elevated" | "lower" {
  const ratio = max > 0 ? value / max : 0;
  if (ratio >= 0.72) return "high";
  if (ratio >= 0.4) return "elevated";
  return "lower";
}

export function getHighestForecast(items: AreaForecast[]): AreaForecast | null {
  return items.reduce<AreaForecast | null>(
    (highest, item) =>
      !highest || item.predicted_count > highest.predicted_count ? item : highest,
    null,
  );
}
