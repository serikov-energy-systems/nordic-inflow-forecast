"""Shyft PT_GS_K wrapper: build, run, calibrate. Units: precipitation mm/h, radiation W/m2, humidity 0-1."""
import numpy as np
import shyft.time_series as sa
import shyft.hydrology as h
from shyft.hydrology import pt_gs_k as m

P = sa.point_interpretation_policy.POINT_AVERAGE_VALUE
N_ZONES, ZONE_SPAN_M = 10, 600.0       # assumed hypsometry: gauge-cell elevation + 0..600 m, equal areas
PARAM_IDX = {0: (-5, 0), 1: (0, 1.2), 2: (-0.15, -0.02), 4: (-3, 2), 5: (0.5, 6), 16: (0.5, 2.0)}  # as in the template

def kge(a, b, skip=0):
    k = ~np.isnan(b) & ~np.isnan(a); k[:skip] = False; a, b = a[k], b[k]
    if len(a) < 10: return np.nan
    return 1 - ((np.corrcoef(a, b)[0, 1] - 1) ** 2 + (a.std() / b.std() - 1) ** 2 + (a.mean() / b.mean() - 1) ** 2) ** .5

def nse(a, b, skip=0):
    k = ~np.isnan(b) & ~np.isnan(a); k[:skip] = False; a, b = a[k], b[k]
    return 1 - ((a - b) ** 2).sum() / ((b - b.mean()) ** 2).sum()

class Basin:
    def __init__(self, ds, start=None, end=None):
        d = ds.sel(time=slice(start, end)) if start else ds
        self.d, self.n = d, d.sizes["time"]; self.area = float(ds.area_km2)
        self.t0 = sa.Calendar().time(*[int(x) for x in str(d.time.values[0])[:10].split("-")])
        self.ta = sa.TimeAxis(self.t0, sa.deltahours(24), self.n)
        self.elev = float(ds.elevation_m)
        self.obs = d.q_m3s.values.astype(float)
        self.env = self.make_env(d)
        gv = h.GeoCellDataVector()
        for i, z in enumerate(np.linspace(self.elev, self.elev + ZONE_SPAN_M, N_ZONES)):
            gv.append(h.GeoCellData(h.GeoPoint(1000. * i, 0., float(z)), self.area * 1e6 / N_ZONES, 1, 0.9,
                                    h.LandTypeFractions(0., 0.05, 0.02, 0.3, 0.63)))
        self.gv = gv
        self.model = m.PTGSKModel(gv, m.PTGSKParameter())

    def ts(self, v): return sa.TimeSeries(self.ta, sa.DoubleVector(np.asarray(v, float)), P)

    def make_env(self, d, scale_p=None):
        env = h.ARegionEnvironment(); gp = h.GeoPoint(0., 0., self.elev)
        def src(vec, cls, v): vec.append(cls(gp, self.ts(v)))
        src(env.temperature, h.TemperatureSource, d.temperature_2m_mean.values)
        p = d.precipitation_sum.values / 24
        src(env.precipitation, h.PrecipitationSource, p if scale_p is None else p * scale_p)
        src(env.wind_speed, h.WindSpeedSource, d.wind_speed_10m_mean.values)
        src(env.rel_hum, h.RelHumSource, d.relative_humidity_2m_mean.values / 100)
        src(env.radiation, h.RadiationSource, d.shortwave_radiation_sum.values * 1e6 / 86400)
        return env

    def run(self, param=None, q0=0.8):
        mod = self.model
        if param is not None: mod.set_region_parameter(param)
        mod.run_interpolation(h.InterpolationParameter(), self.ta, self.env)
        for c in mod.cells:
            x = c.state; x.kirchner.q = q0; c.state = x
        mod.initial_state = mod.current_state
        mod.revert_to_initial_state(); mod.run_cells()
        return np.asarray(mod.statistics.discharge([]).values)

def vec(p, ch):
    v = [p.get(i) for i in range(p.size())]
    for k, x in ch.items(): v[k] = x
    q = m.PTGSKParameter(); q.set(v); return q

def calibrate(basin, cal_slice, seed, maxn=1500):
    """KGE calibration on cal_slice (slice of day indexes) from a random start; returns (param, cal_kge)."""
    rng = np.random.default_rng(seed); p0 = m.PTGSKParameter()
    start = vec(p0, {k: rng.uniform(*b) for k, b in PARAM_IDX.items()}) if seed else p0
    lo = vec(p0, {k: b[0] for k, b in PARAM_IDX.items()}); hi = vec(p0, {k: b[1] for k, b in PARAM_IDX.items()})
    q = basin.obs.copy(); mask = np.ones(basin.n, bool); mask[cal_slice] = False; q[mask] = np.nan
    basin.run(start)
    opt = m.create_opt_model_clone(basin.model); tg = h.TargetSpecificationVector()
    tg.append(h.TargetSpecificationPts(sa.TsFixed(sa.TimeAxisFixedDeltaT(basin.t0, sa.deltahours(24), basin.n), q.tolist(), P),
                                       [1], 1.0, h.KLING_GUPTA, 1.0, 1.0, 1.0, h.DISCHARGE, "q"))
    o = m.PTGSKOptimizer(opt); o.set_target_specification(tg, lo, hi)
    best = o.optimize(start, maxn, 0.1, 1e-5)
    return best
