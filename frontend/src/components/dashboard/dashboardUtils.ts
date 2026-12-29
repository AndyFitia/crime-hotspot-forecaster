import type { AreaForecast, CrimeFamily, TargetScope } from "../../types/api";

export const numberFormat = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 1,
});

export function formatDelta(value: number | null): string {
  if (value === null) return "—";
  return `${value > 0 ? "+" : ""}${value.toFixed(1)}%`;
}

export function getRiskLevel(
  value: number,
  max: number,
): "high" | "elevated" | "lower" {
  const ratio = max > 0 ? value / max : 0;
  if (ratio >= 0.72) return "high";
  if (ratio >= 0.4) return "elevated";
  return "lower";
}

export function getHighestForecast(items: AreaForecast[]): AreaForecast | null {
  return items.reduce<AreaForecast | null>(
    (highest, item) =>
      !highest || item.predicted_count > highest.predicted_count
        ? item
        : highest,
    null,
  );
}

export function formatModelName(value: string | null): string {
  if (!value) return "Model information unavailable";
  return value
    .split(/[_\s-]+/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

const FEATURE_LABELS: Record<string, string> = {
  lag_1: "Last period count (lag 1)",
  lag_2: "2 periods ago (lag 2)",
  lag_4: "4 periods ago (lag 4)",
  lag_52: "Same period last year",
  rolling_mean_4: "4-period average",
  rolling_mean_12: "12-period average",
  rolling_std_4: "4-period volatility (std)",
  period_sin: "Seasonal cycle (sin)",
  period_cos: "Seasonal cycle (cos)",
  month: "Calendar month",
  has_public_holiday: "Public holiday in period",
  temp_mean_c: "Mean temperature (°C)",
  precip_sum_mm: "Total precipitation (mm)",
  incident_count: "Reported incident count",
};

export function formatFeatureLabel(feature: string): string {
  return FEATURE_LABELS[feature] ?? feature.replaceAll("_", " ");
}

export function formatCrimeFamilyLabel(
  family: string,
  isUnrest = false,
): string {
  switch (family) {
    case "all":
      return isUnrest ? "All unrest events" : "All categories";
    case "violent":
      return "Violent crime";
    case "property":
      return "Property crime";
    case "vehicle":
      return "Vehicle crime";
    case "drugs":
      return "Drug-related crime";
    case "public_order":
      return "Public order";
    default: {
      const spaced = family.replaceAll("_", " ");
      return spaced.length > 0
        ? spaced.charAt(0).toUpperCase() + spaced.slice(1)
        : spaced;
    }
  }
}

export function formatPValue(value: number): string {
  if (value < 0.0001) return "< 0.0001";
  return value.toFixed(4);
}

export function getCityCrimeFamilyOptions(
  city: string,
  targetScope?: TargetScope,
): Array<{ value: CrimeFamily; label: string }> {
  const isUnrest = targetScope === "unrest_and_political_violence";
  const allOptions: Array<{ value: CrimeFamily; label: string }> = [
    { value: "all", label: formatCrimeFamilyLabel("all", isUnrest) },
    { value: "violent", label: "Violent crime" },
    { value: "property", label: "Property crime" },
    { value: "vehicle", label: "Vehicle crime" },
    { value: "drugs", label: "Drug-related crime" },
    { value: "public_order", label: "Public order" },
  ];

  if (city === "toronto") {
    return allOptions.filter((option) =>
      ["all", "violent", "property", "vehicle"].includes(option.value),
    );
  }

  return allOptions;
}
