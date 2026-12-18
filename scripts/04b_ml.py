"""Stage 4: gradient boosting correction of Shyft forecasts and an LSTM. Train 1992-2010, tuning on 2011-2015, test 2016-2025 (scored once)."""
import sys, json, time; sys.path.insert(0, "src")
import numpy as np, pandas as pd, xarray as xr, torch
from sklearn.ensemble import HistGradientBoostingRegressor
from hydro import nse, kge
from evalu import lead_arrays, persistence, week_bootstrap_diff
H = 7; torch.set_num_threads(4)
def ix(dates, a): return int(np.searchsorted(dates, np.datetime64(a)))
def feats(i, o, T, Pr, swe, doy, base, free):
    """Features at issue day i; only data up to day i plus the weather of the forecast window (perfect weather, as in stage 3)."""
    lq = np.log(np.maximum(o, 0.01)); f = [lq[i], lq[i - 1], lq[i - 2], lq[i - 6], lq[i] - lq[i - 3], swe[i], swe[i] - swe[i - 7],
         T[i - 2:i + 1].mean(), T[i - 6:i + 1].mean(), T[i - 29:i + 1].mean(), Pr[i - 2:i + 1].sum(), Pr[i - 6:i + 1].sum(), Pr[i - 29:i + 1].sum(),
         np.sin(2 * np.pi * doy[i] / 365.25), np.cos(2 * np.pi * doy[i] / 365.25), np.log(np.maximum(free, 0.01))]
    return np.array(f)
res = {}; log = {}
for sid in [1169, 1537, 591, 1123]:
    t_s = time.time(); z = np.load(f"results/fc_full_{sid}.npz"); ds = xr.open_dataset(f"data/basin_{sid}.nc")
    dates, obs, free, sub, swe = z["dates"], z["obs"], z["free"], z["sub"], z["swe"]; n = len(obs)
    T, Pr = ds.temperature_2m_mean.values, ds.precipitation_sum.values; doy = pd.to_datetime(dates).dayofyear.values
    a_tr, b_tr, a_va, b_va, a_te, b_te = ix(dates, "1992-01-01"), ix(dates, "2011-01-01"), ix(dates, "2011-01-01"), ix(dates, "2016-01-01"), ix(dates, "2016-01-01"), n - H
    sets = dict(train=range(max(a_tr, 365), b_tr), val=range(a_va, b_va), test=range(a_te, b_te))
    fc = {"persistence": persistence(obs), "shyft_free": free.copy(), "shyft_substitution": sub.copy()}
    for bname, base in (("gb_on_free", free), ("gb_on_substitution", sub)):
        out = np.full((n, H), np.nan)
        for k in range(H):
            X = {s: np.array([np.r_[feats(i, obs, T, Pr, swe, doy, base[i, k], free[i, k]), T[i + 1:i + k + 2].mean(), Pr[i + 1:i + k + 2].sum()] for i in r]) for s, r in sets.items()}
            y = {s: np.array([np.log(max(obs[i + k + 1], 0.01)) - np.log(max(base[i, k], 0.01)) for i in r]) for s, r in sets.items()}
            best = None
            for it in (100, 250, 500):                                   # tuned on validation only
                g = HistGradientBoostingRegressor(max_iter=it, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=0).fit(X["train"], y["train"])
                e = np.mean((g.predict(X["val"]) - y["val"]) ** 2)
                if best is None or e < best[0]: best = (e, it, g)
            for r_i, i in enumerate(sets["test"]): out[i, k] = np.exp(np.log(max(base[i, k], 0.01)) + best[2].predict(X["test"][r_i:r_i + 1])[0])
            log[f"{sid}_{bname}_lead{k+1}_iters"] = best[1]
        fc[bname] = out
    # LSTM: 365 days of [ln q, T, log1p P, swe, sin, cos] + horizon weather, target ln q(t+k) - ln q(t)
    seq = np.stack([np.log(np.maximum(obs, 0.01)), T, np.log1p(Pr), swe, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], 1)
    mu, sd = seq[a_tr:b_tr].mean(0), seq[a_tr:b_tr].std(0) + 1e-9; seqn = (seq - mu) / sd
    fut = lambda i: np.r_[seqn[i + 1:i + H + 1, 1], seqn[i + 1:i + H + 1, 2]]
    tgt = lambda i: np.log(np.maximum(obs[i + 1:i + H + 1], 0.01)) - np.log(np.maximum(obs[i], 0.01))
    make = lambda r: (torch.tensor(np.stack([seqn[i - 364:i + 1] for i in r]), dtype=torch.float32), torch.tensor(np.stack([fut(i) for i in r]), dtype=torch.float32),
                      torch.tensor(np.stack([tgt(i) for i in r]), dtype=torch.float32))
    D = {s: make(r) for s, r in sets.items()}; tsd = D["train"][2].std(0)
    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.l = torch.nn.LSTM(6, 32, batch_first=True); s.o = torch.nn.Sequential(torch.nn.Linear(32 + 2 * H, 32), torch.nn.ReLU(), torch.nn.Linear(32, H))
        def forward(s, x, f): return s.o(torch.cat([s.l(x)[0][:, -1], f], 1))
    preds = []
    for seed in range(3):
        torch.manual_seed(seed); net = Net(); opt = torch.optim.Adam(net.parameters(), 1e-3); best = (1e9, None); bad = 0
        for ep in range(60):
            net.train(); perm = torch.randperm(len(D["train"][0]))
            for j in range(0, len(perm), 64):
                b = perm[j:j + 64]; opt.zero_grad(); l = (((net(D["train"][0][b], D["train"][1][b]) - D["train"][2][b]) / tsd) ** 2).mean(); l.backward(); opt.step()
            net.eval()
            with torch.no_grad(): v = (((net(D["val"][0], D["val"][1]) - D["val"][2]) / tsd) ** 2).mean().item()
            if v < best[0]: best, bad = (v, {k: x.clone() for k, x in net.state_dict().items()}), 0
            else:
                bad += 1
                if bad >= 8: break
        net.load_state_dict(best[1]); net.eval()
        with torch.no_grad(): preds.append(net(D["test"][0], D["test"][1]).numpy())
        log[f"{sid}_lstm_seed{seed}_epochs"] = ep + 1
    for name, P in [(f"lstm_seed{s}", p) for s, p in enumerate(preds)] + [("lstm_mean3", np.mean(preds, 0))]:
        out = np.full((n, H), np.nan)
        for r_i, i in enumerate(sets["test"]): out[i] = np.exp(np.log(max(obs[i], 0.01)) + P[r_i])
        fc[name] = out
    tab = {}
    for name, f in fc.items():
        f = f.copy(); f[:a_te] = np.nan
        tab[name] = [dict(lead=k + 1, rmse=float(np.sqrt(np.mean((o - q) ** 2))), nse=float(nse(q, o)), kge=float(kge(q, o))) for k, (o, q, _) in enumerate(lead_arrays(obs, f))]
    cmp = {}
    for name in ("gb_on_substitution", "gb_on_free", "lstm_mean3", "shyft_free"):
        A = lead_arrays(obs, np.where(np.arange(n)[:, None] >= a_te, fc[name], np.nan)); B = lead_arrays(obs, np.where(np.arange(n)[:, None] >= a_te, sub, np.nan))
        cmp[name + "_minus_substitution_rmse"] = [dict(zip(("mean", "lo", "hi"), week_bootstrap_diff(A[k][1] - A[k][0], B[k][1] - B[k][0], A[k][2]))) for k in range(H)]
    res[sid] = dict(table=tab, boot=cmp); np.savez(f"results/stage4_fc_{sid}.npz", **{k: v for k, v in fc.items()})
    print(sid, "done", round(time.time() - t_s), flush=True)
    for nme in ("persistence", "shyft_free", "shyft_substitution", "gb_on_free", "gb_on_substitution", "lstm_mean3"):
        print(" ", nme.ljust(20), " ".join(f"{x['rmse']:6.2f}" for x in tab[nme]), flush=True)
json.dump(dict(results=res, log=log), open("results/stage4_table.json", "w"), indent=1)
