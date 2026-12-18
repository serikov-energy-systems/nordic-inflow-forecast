# nordic-inflow-forecast

Research study on open data: how much do assimilation of observed discharge and machine learning improve 1-7 day inflow forecasts of the Shyft hydrological model (PT_GS_K) in four unregulated Swedish mountain catchments? Not an operational forecast, no data from any utility.

## Data
- Discharge: SMHI open data (corrected archive), stations Ljusnedal (1169, 340 km2), Ankarvattnet (1537, 428), Niavve (591, 1717), Ytterholmen (1123, 1012). Karats (1403) was dropped: 27% of days with unchanged discharge, which points to regulation.
- Weather: Open-Meteo ERA5 daily 1991-2025 at the gauge location (one point per catchment). Forecast weather: archived ECMWF IFS 0.25 degree runs (Open-Meteo previous-runs API), June 2024 - December 2025, day t+k from the run k days earlier.
- Assumed: 10 equal-area elevation zones from the gauge-cell elevation to +600 m, one land-cover mix for all catchments, catchment area from SMHI. No catchment shapes or hypsometry were used.

## Method
1. Shyft PT_GS_K, KGE calibration 1992-2010 (5 starts), start chosen on 2011-2015, test 2016-2025 (scored once).
2. Forecast issued at the end of day t for days t+1..t+7. Methods: persistence; free Shyft run; direct substitution (Kirchner storage scaled to the observed flow each day); particle filter (50 particles, mean-one lognormal precipitation noise sigma 0.3, temperature noise sd 1 C, weights from ln Q error with sigma 0.1, resampling at ESS < 25); gradient boosting and an LSTM (365 days input, 3 seeds, mean of the three) on top of the substitution forecast.
3. Weather in the forecast horizon is ERA5 (perfect weather) in stages 3-4 and the IFS archive in stage 5.
4. Intervals: block bootstrap over weeks, 1000 repeats, seed 0. Everything below is read from `results/`.

## Results (test 2016-2025, RMSE in m3/s at lead 1 / 4 / 7 days, perfect weather)
| Basin | Persistence | Shyft free | + substitution | + particle filter | + gradient boosting | LSTM |
|---|---|---|---|---|---|---|
| Ljusnedal | 3.83 / 8.35 / 10.25 | 6.00 | 2.93 / 5.22 / 5.76 | 3.92 / 5.31 / 5.60 | 2.63 / 4.06 / 4.60 | 2.31 / 4.29 / 4.92 |
| Ankarvattnet | 4.68 / 13.67 / 17.79 | 9.47 | 3.99 / 8.16 / 8.81 | 6.81 / 8.29 / 8.57 | 2.79 / 6.98 / 7.70 | 2.48 / 6.46 / 8.34 |
| Niavve | 11.41 / 32.19 / 41.60 | 28.67 | 9.68 / 21.51 / 25.33 | 21.06 / 25.14 / 26.60 | 6.83 / 16.63 / 21.16 | 5.87 / 15.15 / 19.72 |
| Ytterholmen | 3.47 / 11.76 / 17.04 | 11.92 | 3.61 / 9.14 / 10.90 | 10.94 / 13.45 / 13.98 | 2.25 / 5.44 / 6.67 | 1.37 / 4.53 / 6.76 |

![RMSE by lead](figures/rmse_by_lead.png)

- Shyft free run beats the day-of-year climatology in all four catchments (test NSE 0.63-0.86 against 0.49-0.63; `results/stage2_*.json`).
- Substitution of observed flow is the strongest simple method at short leads. The particle filter (as specified, no tuning) is worse than substitution at leads 1-4 and in Ytterholmen it is worse than the free run from lead 2 on (not significant at leads 2-3). It is better than the free run in the other three catchments (bootstrap interval of the RMSE difference excludes zero at leads 1-3, `results/stage3_table.json`). Mean ESS 23-29 of 50. In a synthetic twin test (Ljusnedal, biased truth forcing) the 1-day RMSE fell from 3.33 (open loop) to 2.47.
- Gradient boosting lowers the RMSE of the substitution forecast in all four catchments at leads 1, 4 and 7 (bootstrap intervals below zero). The LSTM does the same except at lead 7 in Ankarvattnet (interval includes zero). The LSTM is best at lead 1 everywhere; at lead 7 gradient boosting is level with or better than the LSTM except in Niavve.
- Caveat: Shyft parameters were fitted on 1992-2010, so the ML models learn from in-sample Shyft errors that are smaller than the test errors. Gradient boosting and LSTM use perfect weather in the horizon.

## Real weather forecasts (issue days 2024-06-10 to 2025-12-24, 563 days)
![Weather contribution](figures/weather_contribution.png)

The weather contribution is the RMSE with IFS forecasts minus the RMSE with ERA5 for the same states (substitution forecast, lead 1 / 4 / 7, with 95% bootstrap interval): Ljusnedal -0.09 [-0.24, 0.06] / -0.11 [-0.91, 0.68] / 0.69 [-0.48, 1.79]; Ankarvattnet -0.02 [-0.14, 0.08] / 1.15 [0.42, 1.79] / 2.82 [1.58, 3.98]; Niavve -0.39 [-1.31, 0.53] / 0.44 [-2.08, 3.05] / 2.42 [-0.05, 4.79]; Ytterholmen -0.05 [-0.30, 0.23] / -0.28 [-1.27, 0.84] / 0.46 [-0.92, 1.80] (m3/s). Only Ankarvattnet shows a clear loss from forecast weather beyond lead 3. The particle filter ensemble (spread from states only, weather deterministic) has a CRPS above the MAE of the deterministic substitution forecast in all four catchments (e.g. Ljusnedal lead 1: 1.97 against 1.65), so it adds no skill; it is under-dispersed because weather uncertainty is not sampled.

## Limits
One weather point per catchment, assumed zones, 1.5 years of forecast archive, one test period, no snow or discharge-ensemble post-processing, no regulation. Weather-forecast archive leads are approximate (hourly runs 24k hours earlier, aggregated to UTC days).

## Run
`pixi run python scripts/01_data.py`, then `02_calibrate.py`, `03_assimilate.py`, `03b_eval.py`, `03c_synthetic.py`, `04a_features.py`, `04b_ml.py`, `05a_forecast_weather.py`, `05b_real_forecasts.py`, `06_figures_summary.py`. Tests: `pixi run pytest tests` (no network).
