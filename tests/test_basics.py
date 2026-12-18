import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, xarray as xr
from hydro import Basin, kge, nse

def synth(n=800):
    t = pd.date_range("2001-01-01", periods=n); r = np.random.default_rng(0); doy = t.dayofyear.values
    return xr.Dataset({"q_m3s": ("time", np.full(n, 5.0)),
        "temperature_2m_mean": ("time", -5 + 15 * np.sin((doy - 110) / 365 * 2 * np.pi)),
        "precipitation_sum": ("time", r.gamma(0.4, 5, n)), "wind_speed_10m_mean": ("time", np.full(n, 3.0)),
        "relative_humidity_2m_mean": ("time", np.full(n, 80.0)), "shortwave_radiation_sum": ("time", 8 + 7 * np.sin((doy - 80) / 365 * 2 * np.pi))},
        coords={"time": t}, attrs=dict(area_km2=300.0, elevation_m=500.0))

def test_metrics_perfect():
    x = np.random.default_rng(1).random(100) + 1
    assert abs(kge(x, x) - 1) < 1e-12 and abs(nse(x, x) - 1) < 1e-12

def test_units_and_runs_finite():
    d = synth(); b = Basin(d); sim = b.run()
    assert len(sim) == len(d.time) and np.isfinite(sim).all() and sim.min() >= 0
    assert 0.1 < sim.mean() < 100          # m3/s of a 300 km2 basin: plausible order, catches mm/h vs mm/day errors

def test_precip_unit_conversion():
    d = synth(); b = Basin(d)
    assert abs(np.asarray(b.env.precipitation[0].ts.v).mean() - d.precipitation_sum.values.mean() / 24) < 1e-9
