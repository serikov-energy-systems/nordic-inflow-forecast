"""Features of the gradient boosting correction (shared by stages 4 and 5c)."""
import numpy as np

def feats(i, o, T, Pr, swe, doy, base, free):
    """Features at issue day i; only data up to day i plus the Shyft forecast of the target day."""
    lq = np.log(np.maximum(o, 0.01)); f = [lq[i], lq[i - 1], lq[i - 2], lq[i - 6], lq[i] - lq[i - 3], swe[i], swe[i] - swe[i - 7],
         T[i - 2:i + 1].mean(), T[i - 6:i + 1].mean(), T[i - 29:i + 1].mean(), Pr[i - 2:i + 1].sum(), Pr[i - 6:i + 1].sum(), Pr[i - 29:i + 1].sum(),
         np.sin(2 * np.pi * doy[i] / 365.25), np.cos(2 * np.pi * doy[i] / 365.25), np.log(np.maximum(free, 0.01))]
    return np.array(f)
