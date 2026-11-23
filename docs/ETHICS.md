# Ethics, Bias & Responsible Use

Forecasting public-safety incidents carries real social risks. All code, API responses, and UI views follow the rules below.

## 1. Area-Level Scope Only
- We forecast incident counts for **geographic areas and time windows**, never individuals.
- Historically, person-based risk scoring systems such as Chicago's "Strategic Subject List" (which scored nearly 400,000 individuals before being decommissioned on 1 November 2019 following an Inspector General audit) raised serious validity and fairness concerns.
- `src/crime_forecaster/data/validation.py` explicitly rejects any dataset containing person-level PII columns (`person_id`, `suspect_name`, `face_embedding`, etc.).

## 2. Reporting Biases We Disclose
1. **Reported Crime vs. True Crime**: Open police datasets measure reported incidents. Areas with heavier patrolling record more incidents, which can create feedback loops if forecasts are used uncritically.
2. **Uneven Reporting Rates**: Some communities report incidents at lower rates, making raw counts underestimate actual occurrences.
3. **ACLED Reporting Coverage (Madagascar)**: ACLED relies on news and partner reports, so remote regions in Madagascar may be under-represented relative to urban centers.

## 3. Product Safeguards
- Every API forecast and explanation response includes an explicit `ethical_caveat` field.
- Map views clearly state **"Reported Incidents Forecast"** and show **95% uncertainty bounds**.
- The **Madagascar** view is labeled **"Regional Unrest & Political Violence Trends (ACLED)"** rather than everyday street crime or a neighbourhood "danger map".
- **No Raw Cross-Country Model Transfer**: A model trained on Chicago is never used to generate production forecasts for another city or country; the pipeline always retrains on local data.
