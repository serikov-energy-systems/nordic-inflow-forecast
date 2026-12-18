import numpy as np
from hydro import nse, kge

def lead_arrays(obs, fc, H=7):
    """fc[i, k-1] = forecast issued after day i for day i+k. Returns list over leads of (target_obs, fc, index of issue day)."""
    n = len(obs); out = []
    for k in range(1, H + 1):
        idx = np.arange(0, n - k); o = obs[idx + k]; f = fc[idx, k - 1]; ok = np.isfinite(o) & np.isfinite(f)
        out.append((o[ok], f[ok], idx[ok]))
    return out

def persistence(obs, H=7):
    n = len(obs); return np.array([[obs[i] if i + k < n else np.nan for k in range(1, H + 1)] for i in range(n)])

def week_bootstrap_diff(err_a, err_b, idx, fn=lambda e: np.sqrt(np.mean(e ** 2)), nrep=1000, seed=0):
    """Block bootstrap by calendar weeks of (metric A - metric B). Returns (mean, lo95, hi95)."""
    rng = np.random.default_rng(seed); wk = idx // 7; u = np.unique(wk); groups = [np.where(wk == x)[0] for x in u]; d = []
    for _ in range(nrep):
        pick = rng.integers(0, len(u), len(u)); ii = np.concatenate([groups[g] for g in pick]); d.append(fn(err_a[ii]) - fn(err_b[ii]))
    d = np.array(d); return float(fn(err_a) - fn(err_b)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
