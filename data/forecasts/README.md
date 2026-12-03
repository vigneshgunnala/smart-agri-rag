# Forecasts from smart-irrigation-ireland

`forecasts_2022_2024.csv` holds the thesis model's next-day forecasts for every
county-day in the 2022–2024 test years (7,665 rows), produced by the Ridge
regression in [smart-irrigation-ireland](https://github.com/vigneshgunnala/smart-irrigation-ireland).

| Column | Meaning |
|---|---|
| `issued_on`, `forecast_for` | the forecast is made on day t for day t+1 |
| `predicted_nir_mm`, `actual_nir_mm` | forecast and true net irrigation requirement (mm) |
| `decision`, `actual_decision` | IRRIGATE if 1 mm or more, else SKIP |
| `rain_today_mm`, `rain_7d_mm`, `et0_today_mm`, `et0_7d_mm`, `days_since_rain` | conditions on day t |
| `baseline_mm` | the model's average forecast (its intercept) |
| `c_*` | each input group's contribution in mm; `baseline_mm` + all `c_*` = forecast |

Weather data: Open-Meteo.com (CC BY 4.0), based on ERA5 / ERA5-Land reanalysis.
