# Member 5: Frontend & Visualization

## Scope
- **Area**: Interactive web map, XAI Trust Score viewer, and monitoring status UI (`frontend/`, React + Vite + TypeScript + Leaflet)
- **Paths**: `frontend/`
- **Primary Reviewer**: Member 1 (Data)

## Architecture Note
The frontend is a static SPA hosted separately (Vercel, Netlify, or GitHub Pages) that calls the FastAPI backend through `frontend/src/api/client.ts`. This keeps Render's 512 MB RAM free for the API and model inference. Running `make run-api` locally provides working responses for all endpoints using the built-in fallback model so UI work does not block on training.

## Tasks by Phase

### Phase 1: Live Map & Chicago GeoJSON (Week 1)
- [ ] Run `cd frontend && npm install && npm run dev` alongside `make run-api` to verify local map and XAI panel integration.
- [ ] Replace circle markers for Chicago with official Chicago 77 Community Areas GeoJSON polygons (`L.geoJSON`) shaded by forecasted reported-incident count.
- [ ] Deploy the frontend to Vercel / Netlify / GitHub Pages with `VITE_API_BASE_URL` pointing to the Render API URL.

### Phase 2: Filters, Uncertainty & XAI Details (Week 2)
- [ ] Add a crime-family selector (`all`, `violent`, `property`, `vehicle`, `drugs`, `public_order`) wired to `GET /api/v1/forecast?city=...&crime_family=...`.
- [ ] Show 95% uncertainty intervals clearly in map tooltips and the side table.
- [ ] Refine `XaiTrustPanel.tsx` with a clear visual breakdown of Robustness $R(x)$, Fidelity $F(x)$, Trust Score $T(x)$, and top SHAP drivers.

### Phase 3: All 5 Locations & Monitoring View (Week 3)
- [ ] Add GeoJSON boundaries for San Francisco, London Met, Toronto, and Madagascar Admin1 regions.
- [ ] Ensure every map view states **"Reported Incidents Forecast"** and that the Madagascar view displays the ACLED regional unrest/political violence caveat banner.
- [ ] Add a Monitoring & Drift panel showing `GET /api/v1/monitoring/{city}` status, per-feature KS p-values, retrain trigger state, and links to Evidently HTML reports.

## Acceptance Criteria
- `npm run typecheck` and `npm run build` pass with zero errors.
- Layout works cleanly on desktop and mobile screens.
