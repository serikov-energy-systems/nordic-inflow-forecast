"""Download and cache SMHI discharge and Open-Meteo ERA5 daily weather (all responses cached)."""
import csv, io, json, time, hashlib, urllib.request, urllib.error
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
STATIONS = {  # id: (name, lat, lon, catchment km2 from SMHI)
    1169: ("Ljusnedal", 62.5454, 12.6109, 340.3),
    1537: ("Ankarvattnet", 64.8361, 14.2388, 428.0),
    1403: ("Karats", 66.6526, 18.8272, 1174.0),
    591: ("Niavve", 66.8762, 18.2174, 1717.0),
    1123: ("Ytterholmen", 66.1675, 21.8128, 1012.0),
}
DAILY = "temperature_2m_mean,precipitation_sum,wind_speed_10m_mean,relative_humidity_2m_mean,shortwave_radiation_sum"

def fetch(url, pause=2.0):
    f = CACHE / (hashlib.md5(url.encode()).hexdigest() + ".txt")
    if f.exists():
        return f.read_text(encoding="utf-8")
    while True:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "py"})
            txt = urllib.request.urlopen(req, timeout=120).read().decode("utf-8-sig")
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(60); continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(10)
    f.write_text(txt, encoding="utf-8"); time.sleep(pause)
    return txt

def discharge(sid):
    u = f"https://opendata-download-hydroobs.smhi.se/api/version/1.0/parameter/1/station/{sid}/period/corrected-archive/data.csv"
    rows = [r for r in csv.reader(io.StringIO(fetch(u, 0.5)), delimiter=";") if len(r) > 1 and r[0][:2] in ("19", "20") and r[1]]
    return pd.Series({pd.Timestamp(r[0]): float(r[1]) for r in rows}, name="q_m3s").sort_index()

def era5(lat, lon, start="1991-01-01", end="2025-12-31"):
    out = []
    for y0 in range(int(start[:4]), int(end[:4]) + 1, 5):   # 5-year chunks keep responses small
        y1 = min(y0 + 4, int(end[:4]))
        u = (f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={y0}-01-01&end_date={y1}-12-31"
             f"&daily={DAILY}&models=era5&wind_speed_unit=ms&timezone=GMT")
        out.append(json.loads(fetch(u)))
    df = pd.concat([pd.DataFrame(d["daily"]).set_index("time") for d in out]); df.index = pd.to_datetime(df.index)
    return df, out[0]["elevation"]

def build(path=None):
    ds = {}
    for sid, (name, lat, lon, area) in STATIONS.items():
        w, elev = era5(lat, lon); q = discharge(sid).reindex(w.index)
        d = xr.Dataset({"q_m3s": ("time", q.values), **{k: ("time", w[k].values) for k in w.columns}}, coords={"time": w.index})
        d.attrs.update(station=sid, name=name, lat=lat, lon=lon, area_km2=area, elevation_m=elev)
        ds[sid] = d
    return ds
