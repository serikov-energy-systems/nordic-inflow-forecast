"""Stage 5 input: archived ECMWF IFS 0.25 forecasts (Open-Meteo previous-runs), daily aggregates for lead 1-7 from 2024-06-01."""
import sys, json; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from data import fetch, STATIONS
VARS = ["temperature_2m", "precipitation", "wind_speed_10m", "relative_humidity_2m", "shortwave_radiation"]
MODEL = "ecmwf_ifs025"
for sid, (name, lat, lon, area) in STATIONS.items():
    if sid == 1403: continue
    parts = []
    for a, z in (("2024-06-01", "2024-12-31"), ("2025-01-01", "2025-06-30"), ("2025-07-01", "2025-12-31")):
        hv = ",".join(f"{v}_previous_day{k}" for v in VARS for k in range(1, 8))
        u = f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&start_date={a}&end_date={z}&hourly={hv}&models={MODEL}&wind_speed_unit=ms&timezone=GMT"
        d = json.loads(fetch(u)); parts.append(pd.DataFrame(d["hourly"]).set_index("time"))
    h = pd.concat(parts); h.index = pd.to_datetime(h.index); out = {}
    for k in range(1, 8):
        g = lambda v: h[f"{v}_previous_day{k}"].groupby(h.index.date)
        out[k] = pd.DataFrame({"temperature_2m_mean": g("temperature_2m").mean(), "precipitation_sum": g("precipitation").sum(min_count=20),
            "wind_speed_10m_mean": g("wind_speed_10m").mean(), "relative_humidity_2m_mean": g("relative_humidity_2m").mean(),
            "shortwave_radiation_sum": g("shortwave_radiation").sum(min_count=20) * 0.0036})
    big = pd.concat(out, names=["lead", "date"]); big.to_csv(f"data/forecast_weather_{sid}.csv")
    print(sid, big.isna().mean().round(3).to_dict(), len(big))
