import sys, json; sys.path.insert(0, "src")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
names = {1169: "Ljusnedal 340 km2", 1537: "Ankarvattnet 428 km2", 591: "Niavve 1717 km2", 1123: "Ytterholmen 1012 km2"}
s3 = json.load(open("results/stage3_table.json")); s4 = json.load(open("results/stage4_table.json"))["results"]; s5 = json.load(open("results/stage5_table.json")); s5c = json.load(open("results/stage5c_table.json"))
L = np.arange(1, 8); out = []
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharex=True)
for a, sid in zip(ax, names):
    t3, t4 = s3[str(sid)], s4[str(sid)]["table"]
    for lab, rows, st in (("persistence", t4["persistence"], ":"), ("Shyft free run", t4["shyft_free"], "-"), ("Shyft + substitution", t4["shyft_substitution"], "-"),
                          ("Shyft + particle filter", t3["particle_filter"], "-"), ("+ gradient boosting", t4["gb_on_substitution"], "--"), ("LSTM (3 seeds)", t4["lstm_mean3"], "--")):
        a.plot(L, [r["rmse"] for r in rows], st, label=lab, marker="o", ms=3)
    a.set_title(names[sid], fontsize=9); a.set_xlabel("lead (days)"); a.grid(alpha=.3)
ax[0].set_ylabel("RMSE (m3/s), test 2016-2025"); ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig("figures/rmse_by_lead.png", dpi=150); plt.close()
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharex=True)
for a, sid in zip(ax, names):
    t = s5[str(sid)]["table"]
    for lab, key, st in (("substitution, ERA5 weather", "sub_era", "-"), ("substitution, IFS forecast", "sub_fc", "-"), ("particle filter, IFS forecast", "pf_fc", "--"), ("persistence", "persistence", ":")):
        a.plot(L, [r["rmse"] for r in t[key]], st, label=lab, marker="o", ms=3)
    a.plot(L, s5c[str(sid)]["rmse"]["gb_fc"], "--", label="+ gradient boosting, IFS forecast", marker="o", ms=3)
    a.set_title(names[sid], fontsize=9); a.set_xlabel("lead (days)"); a.grid(alpha=.3); a.set_ylim(bottom=0)
ax[0].set_ylabel("RMSE (m3/s)"); fig.suptitle("Issue days 2024-06-10 to 2025-12-24", fontsize=10); ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig("figures/weather_contribution.png", dpi=150); plt.close()
print("ok")
