"""Stage 5: forecasts with archived ECMWF IFS weather instead of ERA5, issue days 2024-06-10 to 2025-12-24.
Weather contribution = error with forecast weather minus error with ERA5 weather (same states, same days)."""
import sys, json, time; sys.path.insert(0, "src")
import numpy as np, pandas as pd, xarray as xr
from hydro import Basin, m, nse, kge
from da import Stepper, VARS, particle_filter, scale_kirchner
from evalu import week_bootstrap_diff
H = 7; res = {}
def crps_ens(x, w, y):
    return float((w * np.abs(x - y)).sum() - 0.5 * (w[:, None] * w[None, :] * np.abs(x[:, None] - x[None, :])).sum())
for sid in [1169, 1537, 591, 1123]:
    t_s = time.time(); ds = xr.open_dataset(f"data/basin_{sid}.nc"); p = m.PTGSKParameter(); p.set(json.load(open(f"results/shyft_params_{sid}.json")))
    fw = pd.read_csv(f"data/forecast_weather_{sid}.csv", parse_dates=["date"]).set_index(["lead", "date"])
    pre = Basin(ds, "1991-01-01", "2022-12-31"); pre.run(p); state0 = pre.model.current_state
    b = Basin(ds, "2023-01-01", "2025-12-31"); st = Stepper(b, p); dates = pd.to_datetime(b.d.time.values); n = len(dates); obs = b.obs
    F = {k: b.d[k].values.astype(float) for k in VARS}
    day = lambda i: {k: F[k][i:i + 1] for k in VARS}; era = lambda i: {k: F[k][i + 1:i + 1 + H] for k in VARS}
    fwin = lambda i: {k: np.array([fw.loc[(kk, dates[i + kk]), k] for kk in range(1, H + 1)]) for k in VARS}
    i0, i1 = int(np.searchsorted(dates, pd.Timestamp("2024-06-10"))), n - H
    # substitution and free state, daily
    sf = ss = state0; E = {k: np.full((n, H), np.nan) for k in ("free_era", "free_fc", "sub_era", "sub_fc")}
    for i in range(n):
        sf, _ = st.run(sf, dates[i], day(i)); ss, q = st.run(ss, dates[i], day(i))
        if q[0] > 0: ss = scale_kirchner(ss, obs[i] / q[0])
        if i0 <= i < i1:
            e, f = era(i), fwin(i)
            E["free_era"][i] = st.run(sf, dates[i + 1], e)[1]; E["free_fc"][i] = st.run(sf, dates[i + 1], f)[1]
            E["sub_era"][i] = st.run(ss, dates[i + 1], e)[1]; E["sub_fc"][i] = st.run(ss, dates[i + 1], f)[1]
    # particle filter ensembles with forecast weather and with ERA5 weather (spread from the states only)
    cr = {"pf_fc": np.full((n, H), np.nan), "pf_era": np.full((n, H), np.nan)}; mae_pf = np.full((n, H), np.nan)
    for i, parts, w, e, _ in particle_filter(st, state0, dates, [day(i) for i in range(n)], obs):
        if i0 <= i < i1:
            f = fwin(i); ea = era(i)
            Xf = np.array([st.run(pj, dates[i + 1], f)[1] for pj in parts]); Xe = np.array([st.run(pj, dates[i + 1], ea)[1] for pj in parts])
            for k in range(H):
                cr["pf_fc"][i, k] = crps_ens(Xf[:, k], w, obs[i + k + 1]); cr["pf_era"][i, k] = crps_ens(Xe[:, k], w, obs[i + k + 1])
            E.setdefault("pf_fc", np.full((n, H), np.nan))[i] = w @ Xf; E.setdefault("pf_era", np.full((n, H), np.nan))[i] = w @ Xe
    E["persistence"] = np.array([[obs[i] if i + k < n else np.nan for k in range(1, H + 1)] for i in range(n)])
    tab = {}
    for name, f in E.items():
        rows = []
        for k in range(H):
            idx = np.arange(i0, i1); o = obs[idx + k + 1]; q = f[idx, k]
            rows.append(dict(lead=k + 1, rmse=float(np.sqrt(np.mean((o - q) ** 2))), mae=float(np.mean(np.abs(o - q))), nse=float(nse(q, o)), kge=float(kge(q, o))))
        tab[name] = rows
    boot = {}
    for a, c in (("sub_fc", "sub_era"), ("free_fc", "free_era"), ("pf_fc", "pf_era")):
        rr = []
        for k in range(H):
            idx = np.arange(i0, i1); o = obs[idx + k + 1]; rr.append(dict(zip(("mean", "lo", "hi"), week_bootstrap_diff(E[a][idx, k] - o, E[c][idx, k] - o, idx))))
        boot[f"{a}_minus_{c}_rmse"] = rr
    crps = {k: [float(np.nanmean(v[:, j])) for j in range(H)] for k, v in cr.items()}
    res[sid] = dict(table=tab, boot=boot, crps=crps, n_issue_days=int(i1 - i0)); print(sid, "done", round(time.time() - t_s), flush=True)
    for nme in ("persistence", "free_fc", "sub_era", "sub_fc", "pf_era", "pf_fc"):
        print(" ", nme.ljust(12), " ".join(f"{x['rmse']:6.2f}" for x in tab[nme]), flush=True)
    print("  CRPS pf_fc", np.round(crps["pf_fc"], 2), "MAE sub_fc", [round(x["mae"], 2) for x in tab["sub_fc"]], flush=True)
    np.savez(f"results/stage5_fc_{sid}.npz", obs=obs, dates=dates.values, **E)
json.dump(res, open("results/stage5_table.json", "w"), indent=1)
