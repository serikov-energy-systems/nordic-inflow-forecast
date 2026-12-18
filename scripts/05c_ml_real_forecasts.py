"""Stage 5c: gradient boosting correction of the substitution forecast, scored with archived IFS weather in the horizon.
Same model as in stage 4 (train 1992-2010 and tuning 2011-2015 on ERA5); nothing is fitted on the IFS period.
The run stops if the retrained model does not reproduce the stored stage 4 forecasts."""
import sys, json; sys.path.insert(0, "src")
import numpy as np, pandas as pd, xarray as xr
from sklearn.ensemble import HistGradientBoostingRegressor
from evalu import week_bootstrap_diff
from features import feats
H = 7; res = {}; rmse = lambda e: float(np.sqrt(np.mean(e ** 2))); ln = lambda x: np.log(np.maximum(x, 0.01))
for sid in [1169, 1537, 591, 1123]:
    z = np.load(f"results/fc_full_{sid}.npz"); z4 = np.load(f"results/stage4_fc_{sid}.npz"); z5 = np.load(f"results/stage5_fc_{sid}.npz")
    ds = xr.open_dataset(f"data/basin_{sid}.nc"); dates = pd.to_datetime(z["dates"]); obs, sub, free, swe = z["obs"], z["sub"], z["free"], z["swe"]
    T, Pr = ds.temperature_2m_mean.values, ds.precipitation_sum.values; doy = dates.day_of_year.values
    fw = pd.read_csv(f"data/forecast_weather_{sid}.csv", parse_dates=["date"]).set_index(["lead", "date"])
    at = lambda s: int(dates.searchsorted(pd.Timestamp(s))); off = at(z5["dates"][0])
    tr, va, te = np.arange(at("1992-01-01"), at("2011-01-01")), np.arange(at("2011-01-01"), at("2016-01-01")), np.arange(at("2024-06-10"), len(obs) - H)
    Tf, Pf = (np.array([fw.loc[k, v].reindex(dates[te + k]).values for k in range(1, H + 1)]) for v in ("temperature_2m_mean", "precipitation_sum"))
    assert np.isfinite(Tf).all() and np.isfinite(Pf).all()
    fc = {n: np.empty((len(te), H)) for n in ("gb_era", "gb_fc")}
    for k in range(H):
        X = lambda I: np.array([np.r_[feats(i, obs, T, Pr, swe, doy, None, free[i, k]), T[i + 1:i + k + 2].mean(), Pr[i + 1:i + k + 2].sum()] for i in I])
        y = lambda I: ln(obs[I + k + 1]) - ln(sub[I, k]); Xt, Xv = X(tr), X(va); best = None
        for it in (100, 250, 500):
            g = HistGradientBoostingRegressor(max_iter=it, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=0).fit(Xt, y(tr))
            e = np.mean((g.predict(Xv) - y(va)) ** 2)
            if best is None or e < best[0]: best = (e, g)
        fc["gb_era"][:, k] = np.exp(ln(sub[te, k]) + best[1].predict(X(te)))
        assert np.allclose(fc["gb_era"][:, k], z4["gb_on_substitution"][te, k], rtol=1e-6), "stage 4 model not reproduced"
        sf, ff = z5["sub_fc"][te - off, k], z5["free_fc"][te - off, k]
        Xf = np.array([np.r_[feats(i, obs, T, Pr, swe, doy, None, ff[j]), Tf[:k + 1, j].mean(), Pf[:k + 1, j].sum()] for j, i in enumerate(te)])
        fc["gb_fc"][:, k] = np.exp(ln(sf) + best[1].predict(Xf))
    fc["sub_fc"] = z5["sub_fc"][te - off]; fc["persistence"] = np.repeat(obs[te][:, None], H, 1)
    E = {n: f - np.stack([obs[te + k + 1] for k in range(H)], 1) for n, f in fc.items()}
    boot = {f"{a}_minus_{b}_rmse": [dict(zip(("mean", "lo", "hi"), week_bootstrap_diff(E[a][:, k], E[b][:, k], te))) for k in range(H)]
            for a, b in (("gb_fc", "gb_era"), ("gb_fc", "sub_fc"), ("gb_fc", "persistence"), ("sub_fc", "persistence"))}
    res[sid] = dict(n_issue_days=len(te), rmse={n: [rmse(e[:, k]) for k in range(H)] for n, e in E.items()}, boot=boot)
    print(sid, *(f"\n  {n:12s}" + " ".join(f"{x:6.2f}" for x in v) for n, v in res[sid]["rmse"].items()))
    for n, b in boot.items(): print("  ", n, " ".join(f"{x['mean']:.2f}[{x['lo']:.2f},{x['hi']:.2f}]" for x in b), flush=True)
json.dump(res, open("results/stage5c_table.json", "w"), indent=1)
