"""Day-by-day stepping of the Shyft model from a given state, particle filter, direct substitution."""
import numpy as np
import shyft.time_series as sa
import shyft.hydrology as h
from shyft.hydrology import pt_gs_k as m
from hydro import P

VARS = ["temperature_2m_mean", "precipitation_sum", "wind_speed_10m_mean", "relative_humidity_2m_mean", "shortwave_radiation_sum"]

class Stepper:
    """Runs the model for a short window from a state. `forc` = dict of arrays (length L) in file units."""
    def __init__(self, basin, param):
        self.b = basin; self.mod = basin.model; self.mod.set_region_parameter(param); self.ip = h.InterpolationParameter()

    def run(self, state, date, forc):
        L = len(forc[VARS[0]]); b = self.b
        t0 = sa.Calendar().time(date.year, date.month, date.day); ta = sa.TimeAxis(t0, sa.deltahours(24), L)
        ts = lambda v: sa.TimeSeries(ta, sa.DoubleVector(np.asarray(v, float)), P)
        env = h.ARegionEnvironment(); gp = h.GeoPoint(0., 0., b.elev)
        for vec, cls, v in ((env.temperature, h.TemperatureSource, forc[VARS[0]]),
                            (env.precipitation, h.PrecipitationSource, np.asarray(forc[VARS[1]]) / 24),
                            (env.wind_speed, h.WindSpeedSource, forc[VARS[2]]),
                            (env.rel_hum, h.RelHumSource, np.asarray(forc[VARS[3]]) / 100),
                            (env.radiation, h.RadiationSource, np.asarray(forc[VARS[4]]) * 1e6 / 86400)):
            vec.append(cls(gp, ts(v)))
        self.mod.run_interpolation(self.ip, ta, env)
        self.mod.initial_state = state; self.mod.revert_to_initial_state(); self.mod.run_cells()
        return self.mod.current_state, np.asarray(self.mod.statistics.discharge([]).values)

def scale_kirchner(state, factor):
    """Direct substitution: scale the Kirchner storage so that the simulated flow matches the observed one."""
    for s in state:
        s.kirchner.q = s.kirchner.q * factor
    return state

def noisy(forc, rng, sp=0.3, st=1.0):
    f = {k: np.array(v, float) for k, v in forc.items()}
    f[VARS[1]] = f[VARS[1]] * np.exp(rng.normal(-sp ** 2 / 2, sp, f[VARS[1]].shape))   # mean-one lognormal
    f[VARS[0]] = f[VARS[0]] + rng.normal(0, st, f[VARS[0]].shape)
    return f

def particle_filter(stepper, state0, dates, forcs, obs, n=50, seed=0, sig_q=0.1):
    """Generator: yields (i, particles, weights, ess, weighted prior-mean flow) after each day's update.
    Weights from ln(Q) error; systematic resampling when ESS < n/2. Particle = state only (parameters fixed)."""
    rng = np.random.default_rng(seed); parts = [state0 for _ in range(n)]; w = np.full(n, 1.0 / n)
    for i, d in enumerate(dates):
        qs = np.empty(n); new = []
        for j in range(n):
            s, q = stepper.run(parts[j], d, noisy(forcs[i], rng)); new.append(s); qs[j] = q[0]
        parts = new
        if np.isfinite(obs[i]) and obs[i] > 0:
            ll = -0.5 * ((np.log(np.maximum(qs, 1e-6)) - np.log(obs[i])) / sig_q) ** 2
            w = w * np.exp(ll - ll.max()); w /= w.sum()
        ess = 1.0 / (w ** 2).sum()
        if ess < n / 2:
            u = (rng.random() + np.arange(n)) / n; idx = np.minimum(np.searchsorted(np.cumsum(w), u), n - 1)
            parts = [parts[k] for k in idx]; w = np.full(n, 1.0 / n)
        yield i, parts, w, ess, float((w * qs).sum())
