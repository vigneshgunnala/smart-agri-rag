# How this project models irrigation need

This document describes the method behind the accompanying forecasting model
(`smart-irrigation-ireland`). It is the ground truth the assistant should cite
when asked how the system works, what data it uses, and how well it performs.

## Question the system answers

> "Given everything known today, how much irrigation will this county's crop
> need tomorrow, and is that enough to be worth turning the water on?"

## Data

Daily weather for seven Irish counties (Cork, Dublin, Galway, Kerry, Limerick,
Mayo and Waterford) from 2010 to 2024: 5,479 days per county, 38,353
county-days in total. The data come from the Open-Meteo historical weather
archive, which is built on ECMWF ERA5 and ERA5-Land reanalysis. Each county is
one grid point, placed at a Met Éireann synoptic station where one exists
(Cork Airport, Dublin Airport, Athenry, Valentia, Belmullet) and at the city
centre for Limerick and Waterford. Variables: maximum, minimum and mean
temperature, precipitation, relative humidity, wind speed, shortwave radiation,
and FAO-56 Penman-Monteith reference evapotranspiration (ET0).

Reanalysis is smoother than a single rain gauge, so short local downpours are
under-represented compared with station records.

## Pipeline

1. **Agronomy layer.** ET0 by FAO-56 Penman-Monteith (supplied with the data);
   ETc = ET0 x Kc with a monthly crop coefficient; effective rainfall Pe as a
   fixed 70% of measured rainfall; then `NIR = max(0, ETc - Pe)` as the label.
2. **Feature engineering.** Everything a grower would know on the morning of
   day t: today's weather, today's ET0, ETc, Pe and NIR, lags at 1, 2, 3 and 7
   days, rolling sums and means over 3, 7, 14 and 30 days, days since
   measurable rain, and cyclical day-of-year terms. 47 features in all.
3. **Target.** NIR on day **t+1**. Tomorrow's weather is not used, and is not
   knowable. That is what makes the task a forecast rather than an identity.
4. **Models.** Ridge regression, Random Forest, XGBoost, and an LSTM on 14-day
   sequences, all trained on the same features and years.
5. **Evaluation.** A strictly chronological split: train 2010-2018, validate
   2019-2021, test once on 2022-2024 (7,665 county-days). Metrics are MAE,
   RMSE and R2 on tomorrow's NIR, plus precision, recall and F1 on the
   irrigate/skip decision at a 1 mm threshold.

## Baselines, and why they matter

Every model is compared with two naive predictors:

- **Persistence:** tomorrow's requirement equals today's.
- **Climatology:** the day-of-year county average from the training years.

A model that cannot beat both is not worth deploying, however good its R2 looks
in isolation.

## Results on the 2022-2024 test years

| Model | MAE (mm) | RMSE (mm) | R2 |
|---|---|---|---|
| Ridge regression (best) | 0.733 | 0.980 | 0.437 |
| Random Forest | 0.749 | 0.988 | 0.428 |
| XGBoost | 0.759 | 1.015 | 0.396 |
| LSTM | 0.868 | 1.179 | 0.192 |
| Persistence baseline | 0.737 | 1.193 | 0.166 |
| Climatology baseline | 0.833 | 1.099 | 0.293 |

The best model lowers RMSE by about 18% against persistence and 11% against
climatology, and raises R2 from 0.17 to 0.44. On MAE it only ties persistence,
because on most settled days tomorrow really does look like today. For the
irrigate/skip decision it reaches precision 0.64, recall 0.80 and F1 0.71,
compared with F1 0.65 for persistence.

A simple linear model was enough: the tree models did not beat Ridge, and the
untuned LSTM did worse. The hard part is tomorrow's rain, which today's weather
cannot fully predict, so adding a numerical weather forecast as an input is the
natural next step.

## What drives a forecast

SHAP analysis of the Random Forest shows the strongest drivers are evaporative
demand over the past week (the 7-day ET0 sum), today's irrigation requirement,
and the season. In plain terms: a dry, high-demand spell in summer tends to
continue into tomorrow, and the model has learnt that.

In this assistant, each forecast is explained by grouping the Ridge model's
input contributions into plain-language reasons: recent irrigation need,
evaporative demand, rainfall, temperature, season, sunshine, humidity and wind,
and site. Each reason is the number of millimetres it adds to or removes from
the average forecast of about 1.1 mm.

## A correction worth recording

An earlier version of this work predicted NIR for the *same* day while ETc and
Pe were included as input features. Since NIR is defined as `max(0, ETc - Pe)`,
the model was being given the answer and scored R2 = 1.000. That is target
leakage, not accuracy. Restating the task as a t+1 forecast removed it. The
honest numbers are lower and mean something.

## Known limitations

- Reanalysis data rather than station gauges, so local extremes are smoothed.
- Soil state is approximated by a constant available-water term rather than a
  running water balance.
- Monthly Kc is a regional approximation, not a field-level growth stage.
- Effective rainfall uses a fixed fraction rather than an intensity-aware
  method.
- The labels are agronomic estimates, not measured irrigation applications, so
  the system is validated against a model of reality, not against reality.
