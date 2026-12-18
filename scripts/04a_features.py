"""Stage 4 inputs: free-run and substitution forecasts for 1991-2025 (needed to train the ML correction), plus snow water equivalent of the free run."""
import sys, json, os; sys.path.insert(0, "src")
import numpy as np, pandas as pd, xarray as xr
from hydro import Basin, m
from da import Stepper, VARS, scale_kirchner
import shyft.hydrology as h
H = 7
for sid in [1169, 1537, 591, 1123]:
    out = f"results/fc_full_{sid}.npz"
    if os.path.exists(out): continue
    ds = xr.open_dataset(f"data/basin_{sid}.nc"); p = m.PTGSKParameter(); p.set(json.load(open(f"results/shyft_params_{sid}.json")))
    b = Basin(ds); b.run(p)
    swe = np.asarray(b.model.statistics.snow_swe([]).values) if hasattr(b.model.statistics, "snow_swe") else None
    st = Stepper(b, p); dates = pd.to_datetime(b.d.time.values); n = b.n; obs = b.obs
    F = {k: b.d[k].values.astype(float) for k in VARS}
    day = lambda i: {k: F[k][i:i + 1] for k in VARS}; win = lambda i: {k: F[k][i + 1:i + 1 + H] for k in VARS}
    st0 = b.model.initial_state; sf = ss = st0
    free = np.full((n, H), np.nan); sub = np.full((n, H), np.nan); simd = np.zeros(n)
    for i in range(n):
        sf, q = st.run(sf, dates[i], day(i)); simd[i] = q[0]
        ss, q = st.run(ss, dates[i], day(i))
        if np.isfinite(obs[i]) and q[0] > 0: ss = scale_kirchner(ss, obs[i] / q[0])
        if i + H < n: free[i] = st.run(sf, dates[i + 1], win(i))[1]; sub[i] = st.run(ss, dates[i + 1], win(i))[1]
    np.savez(out, dates=dates.values, obs=obs, free=free, sub=sub, simd=simd, swe=swe if swe is not None else np.zeros(n))
    print(sid, "swe", None if swe is None else (float(swe.mean()), float(swe.max())), flush=True)
