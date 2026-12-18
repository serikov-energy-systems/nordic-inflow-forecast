import sys, json; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from hydro import nse, kge
from evalu import lead_arrays, persistence, week_bootstrap_diff
res = {}
for sid in [1169, 1537, 591, 1123]:
    z = np.load(f"results/stage3_{sid}.npz"); dates = pd.to_datetime(z["dates"]); obs = z["obs"]
    t0 = int(np.searchsorted(dates, pd.Timestamp("2016-01-01"))); methods = dict(persistence=persistence(obs), free=z["free"], substitution=z["sub"], particle_filter=z["pf"])
    r = {}
    for name, fc in methods.items():
        fc = fc.copy(); fc[:t0] = np.nan                               # issue days from 2016 only (test period)
        r[name] = [dict(lead=k + 1, rmse=float(np.sqrt(np.mean((o - f) ** 2))), nse=float(nse(f, o)), kge=float(kge(f, o)), n=len(o))
                   for k, (o, f, _) in enumerate(lead_arrays(obs, fc))]
    pf = lead_arrays(obs, np.where(np.arange(len(obs))[:, None] >= t0, z["pf"], np.nan)); fr = lead_arrays(obs, np.where(np.arange(len(obs))[:, None] >= t0, z["free"], np.nan))
    r["rmse_diff_pf_minus_free_boot"] = [dict(zip(("mean", "lo", "hi"), week_bootstrap_diff(pf[k][1] - pf[k][0], fr[k][1] - fr[k][0], pf[k][2]))) for k in range(7)]
    r["mean_ess"] = float(z["ess"][t0:].mean()); res[sid] = r
json.dump(res, open("results/stage3_table.json", "w"), indent=1)
for sid, r in res.items():
    print(sid, "ESS", round(r["mean_ess"], 1))
    for nme in ("persistence", "free", "substitution", "particle_filter"):
        print(" ", nme.ljust(16), " ".join(f"{x['rmse']:6.2f}" for x in r[nme]), "| NSE", " ".join(f"{x['nse']:.2f}" for x in r[nme]))
    print("  boot pf-free RMSE", [(round(x['mean'],2), round(x['lo'],2), round(x['hi'],2)) for x in r["rmse_diff_pf_minus_free_boot"]][:3])
