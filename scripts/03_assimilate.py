"""Stage 3: forecasts 1-7 days ahead from (a) free run, (b) direct substitution, (c) particle filter (50). Perfect (ERA5) weather in the horizon.
Resumable per basin. Evaluation 2016-2025; 2015 is spin-up for the filters."""
import sys, json, time; sys.path.insert(0, "src")
import numpy as np, pandas as pd, xarray as xr
from hydro import Basin, m
from da import Stepper, VARS, particle_filter, scale_kirchner
H = 7
SIDS = [int(s) for s in sys.argv[1:]] or [1169, 1537, 591, 1123]
for sid in SIDS:
    out = f"results/stage3_{sid}.npz"
    import os
    if os.path.exists(out): print("skip", sid); continue
    t_start = time.time()
    ds = xr.open_dataset(f"data/basin_{sid}.nc"); p = m.PTGSKParameter(); p.set(json.load(open(f"results/shyft_params_{sid}.json")))
    pre = Basin(ds, "1991-01-01", "2014-12-31"); pre.run(p); state0 = pre.model.current_state     # free run state at 2015-01-01
    b = Basin(ds, "2015-01-01", "2025-12-31"); st = Stepper(b, p)
    dates = pd.to_datetime(b.d.time.values); n = len(dates); obs = b.obs
    F = {k: b.d[k].values.astype(float) for k in VARS}
    day = lambda i: {k: F[k][i:i + 1] for k in VARS}
    win = lambda i: {k: F[k][i + 1:i + 1 + H] for k in VARS}
    free = np.full((n, H), np.nan); sub = np.full((n, H), np.nan); pf = np.full((n, H), np.nan); ess = np.zeros(n)
    # free run and direct substitution, stepped daily with the same stepper
    sf, ss = state0, state0
    for i in range(n):
        sf, _ = st.run(sf, dates[i], day(i))
        ss, q = st.run(ss, dates[i], day(i))
        if np.isfinite(obs[i]) and q[0] > 0: ss = scale_kirchner(ss, obs[i] / q[0])
        if i + H < n:
            free[i] = st.run(sf, dates[i + 1], win(i))[1]; sub[i] = st.run(ss, dates[i + 1], win(i))[1]
    print(sid, "free+sub done", round(time.time() - t_start), flush=True)
    for i, parts, w, e, _ in particle_filter(st, state0, dates, [day(i) for i in range(n)], obs):
        ess[i] = e
        if i + H < n:
            pf[i] = sum(wj * st.run(pj, dates[i + 1], win(i))[1] for pj, wj in zip(parts, w))
        if i % 500 == 0: print(sid, "pf", i, round(time.time() - t_start), flush=True)
    np.savez(out, dates=dates.values, obs=obs, free=free, sub=sub, pf=pf, ess=ess)
    print(sid, "done", round(time.time() - t_start), flush=True)
