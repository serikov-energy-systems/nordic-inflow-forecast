import sys; sys.path.insert(0, "src"); sys.path.insert(0, "tests")
import numpy as np
from test_basics import synth
from hydro import Basin, m
from da import Stepper, VARS, noisy, scale_kirchner
from evalu import week_bootstrap_diff, lead_arrays

def window(d, i, L): return {k: d[k].values[i:i + L].astype(float) for k in VARS}

def test_noise_precip_mean_one_and_zero_stays_zero():
    f = {k: np.ones(200000) for k in VARS}; f[VARS[1]][:10] = 0.0
    g = noisy(f, np.random.default_rng(0)); assert abs(g[VARS[1]][10:].mean() - 1) < 0.01 and (g[VARS[1]][:10] == 0).all()

def test_stepping_equals_one_long_run():
    d = synth(120); b = Basin(d); sim = b.run(); s = b.model.initial_state; st = Stepper(Basin(d), m.PTGSKParameter()); out = []
    for i in range(30): s, q = st.run(s, __import__("pandas").Timestamp(d.time.values[i]), window(d, i, 1)); out.append(q[0])
    assert np.allclose(out, sim[:30], rtol=1e-6)

def test_scaling_kirchner_raises_next_day_flow():
    import pandas as pd
    d = synth(60); b = Basin(d); b.run(); st = Stepper(b, m.PTGSKParameter()); s = b.model.initial_state
    for i in range(20): s, q = st.run(s, pd.Timestamp(d.time.values[i]), window(d, i, 1))
    _, base = st.run(s, pd.Timestamp(d.time.values[20]), window(d, 20, 1))
    _, up = st.run(scale_kirchner(s, 2.0), pd.Timestamp(d.time.values[20]), window(d, 20, 1))
    assert up[0] > base[0]

def test_bootstrap_detects_known_difference():
    e = np.random.default_rng(0).normal(0, 1, 3000); idx = np.arange(3000)
    mean, lo, hi = week_bootstrap_diff(2 * e, e, idx); assert lo > 0 and mean > 0

def test_lead_alignment():
    obs = np.arange(20.0); fc = np.tile(obs[:, None] + 100, (1, 7)); o, f, _ = lead_arrays(obs, fc)[2]
    assert o[0] == 3.0 and f[0] == 100.0
