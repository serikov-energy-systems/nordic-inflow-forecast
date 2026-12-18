"""Stage 2: PT_GS_K calibration 1992-2010 (KGE, 5 starts), selection on 2011-2015, test 2016-2025 (computed once)."""
import sys, json, time, pickle; sys.path.insert(0, "src")
import numpy as np, xarray as xr
from hydro import Basin, calibrate, kge, nse, PARAM_IDX
from pathlib import Path
SIDS = [int(s) for s in sys.argv[1:]] or [1169, 1537, 591, 1123]
for sid in SIDS:
    out = Path(f"results/stage2_{sid}.json")
    if out.exists(): print("skip", sid); continue
    ds = xr.open_dataset(f"data/basin_{sid}.nc"); b = Basin(ds)
    idx = lambda a, z: (int(np.searchsorted(ds.time.values, np.datetime64(a))), int(np.searchsorted(ds.time.values, np.datetime64(z), side="right")))
    cal, val, tst = idx("1992-01-01", "2010-12-31"), idx("2011-01-01", "2015-12-31"), idx("2016-01-01", "2025-12-31")
    runs = []
    for seed in range(5):
        t = time.time(); p = calibrate(b, slice(*cal), seed); sim = b.run(p)
        runs.append(dict(seed=seed, cal_kge=kge(sim[slice(*cal)], b.obs[slice(*cal)]), val_kge=kge(sim[slice(*val)], b.obs[slice(*val)]),
                         params={i: p.get(i) for i in PARAM_IDX}, secs=time.time() - t, allp=[p.get(i) for i in range(p.size())]))
        print(sid, seed, round(runs[-1]["cal_kge"], 3), round(runs[-1]["val_kge"], 3), round(runs[-1]["secs"]), flush=True)
    best = max(runs, key=lambda r: r["val_kge"])
    from shyft.hydrology import pt_gs_k as m
    p = m.PTGSKParameter(); p.set(best["allp"]); sim = b.run(p)
    doy = ds.time.dt.dayofyear.values; o = b.obs
    clim = np.array([np.nanmean(o[cal[0]:cal[1]][doy[cal[0]:cal[1]] == d]) for d in range(1, 367)])[doy - 1]   # train climatology
    T = slice(*tst)
    res = dict(station=sid, name=str(ds.name), best_seed=best["seed"], runs=[{k: v for k, v in r.items() if k != "allp"} for r in runs],
               test=dict(nse=nse(sim[T], o[T]), kge=kge(sim[T], o[T]), nse_clim=nse(clim[T], o[T]), kge_clim=kge(clim[T], o[T])))
    np.save(f"results/shyft_sim_{sid}.npy", sim); json.dump(best["allp"], open(f"results/shyft_params_{sid}.json", "w"))
    json.dump(res, open(out, "w"), indent=1); print(sid, res["test"], flush=True)
