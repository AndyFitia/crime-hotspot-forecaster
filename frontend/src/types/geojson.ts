import type { FeatureCollection, MultiPolygon } from "geojson";

export interface ChicagoCommunityAreaProperties {
  area_numbe: number | string;
  community: string;
}

export type ChicagoCommunityAreasGeoJSON = FeatureCollection<
  MultiPolygon,
  ChicagoCommunityAreaProperties
>;
