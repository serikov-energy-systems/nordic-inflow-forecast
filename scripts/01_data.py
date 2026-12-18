import sys; sys.path.insert(0, "src")
import numpy as np, json
from data import build
ds = build(); rep = {}
for sid, d in ds.items():
    q = d.q_m3s.to_series(); t = q.index
    clim = q.groupby(t.dayofyear).mean()
    ratio = clim.loc[130:190].max() / clim.loc[1:60].mean()           # spring flood vs winter
    step = (q.diff().abs() < 1e-9).mean()                              # share of unchanged days (regulation)
    rep[sid] = dict(name=d.name, area_km2=d.area_km2, elev=float(d.elevation_m), n=len(q),
        q_missing_pct=round(float(q.isna().mean() * 100), 2),
        q_missing_pct_1992_2025=round(float(q["1992":].isna().mean() * 100), 2),
        weather_missing_pct=round(float(max(d[k].isnull().mean() for k in d.data_vars if k != "q_m3s") * 100), 3),
        q_first=str(q.first_valid_index().date()), q_mean=round(float(q.mean()), 2),
        spring_to_winter=round(float(ratio), 1), unchanged_day_share=round(float(step), 3))
    d.to_netcdf(f"data/basin_{sid}.nc")
json.dump(rep, open("results/stage1_data_report.json", "w"), indent=1, ensure_ascii=False)
for k, v in rep.items(): print(k, v)
