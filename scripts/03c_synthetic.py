"""Synthetic twin test of the particle filter: truth = model with biased forcing, obs = truth * lognormal(0.1) noise;
open loop uses the unbiased forcing. Error of the 1-day-ahead forecast should fall with assimilation."""
import sys, json; sys.path.insert(0, "src")
import numpy as np, pandas as pd, xarray as xr
from hydro import Basin, m
from da import Stepper, VARS, particle_filter
sid = 1169; ds = xr.open_dataset(f"data/basin_{sid}.nc"); p = m.PTGSKParameter(); p.set(json.load(open(f"results/shyft_params_{sid}.json")))
pre = Basin(ds, "1991-01-01", "2014-12-31"); pre.run(p); s0 = pre.model.current_state
b = Basin(ds, "2015-01-01", "2016-12-31"); st = Stepper(b, p); dates = pd.to_datetime(b.d.time.values); n = len(dates)
F = {k: b.d[k].values.astype(float) for k in VARS}; rng = np.random.default_rng(0)
Ft = dict(F); Ft[VARS[1]] = F[VARS[1]] * np.exp(rng.normal(0.15, 0.35, n))      # truth: wetter, noisier precipitation
Ft[VARS[0]] = F[VARS[0]] + 0.7
day = lambda FF, i: {k: FF[k][i:i + 1] for k in VARS}
s_t = s_o = s0; truth = np.zeros(n); open_ = np.zeros(n)
for i in range(n):
    s_t, q = st.run(s_t, dates[i], day(Ft, i)); truth[i] = q[0]
    s_o, q = st.run(s_o, dates[i], day(F, i)); open_[i] = q[0]
obs = truth * np.exp(rng.normal(0, 0.1, n))
pf1 = np.full(n, np.nan)
for i, parts, w, e, _ in particle_filter(st, s0, dates, [day(F, i) for i in range(n)], obs):
    if i + 1 < n: pf1[i] = sum(wj * st.run(pj, dates[i + 1], day(F, i + 1))[1][0] for pj, wj in zip(parts, w))
k = slice(365, n - 1)       # second year
rm = lambda a: float(np.sqrt(np.nanmean((a[k] - truth[1:][k]) ** 2)))
res = dict(rmse_open_loop=rm(open_[1:]), rmse_pf_1day=rm(pf1[:-1]), rmse_obs_noise_only=rm(obs[1:]))
json.dump(res, open("results/stage3_synthetic.json", "w"), indent=1); print(res)
