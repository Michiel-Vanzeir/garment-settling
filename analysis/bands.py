"""Progress of the coarse, mid and fine spatial-frequency bands towards the final frame.

The Lab image is split into three bands that add up to the image:
coarse = G8 * x, mid = G2 * x - G8 * x, fine = x - G2 * x, with G a Gaussian
blur of sigma 8 or 2 px at 384x512.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

FINE_SIGMA, COARSE_SIGMA = 2.0, 8.0
START = 1  # progress is measured from step 1: the first estimate of IDM-VTON is almost pure noise


def blur(lab, sigma):
    return np.stack([gaussian_filter(lab[..., c], sigma) for c in range(3)], -1)


def split_bands(lab):
    fine, coarse = blur(lab, FINE_SIGMA), blur(lab, COARSE_SIGMA)
    return {"coarse": coarse, "mid": fine - coarse, "fine": lab - fine}


def distance(x, window):
    return np.sqrt((window[..., None] * x ** 2).sum())


def band_progress(labs, mask):
    """1 - d(t) / d(1) per band, with d the distance of that band to the final
    frame. Also for luminance (L) and chroma (a, b) of the whole image."""
    window = gaussian_filter(mask.astype(np.float64), 3)  # soft edge, a hard one adds fine-band energy
    final = split_bands(labs[-1])
    dist = {k: [] for k in ("coarse", "mid", "fine", "L", "chroma")}
    for lab in labs:
        for name, band in split_bands(lab).items():
            dist[name].append(distance(band - final[name], window))
        diff = lab - labs[-1]
        dist["L"].append(distance(diff[..., :1], window))
        dist["chroma"].append(distance(diff[..., 1:], window))

    progress = {}
    for k, d in dist.items():
        d = np.asarray(d)
        p = np.clip(1.0 - d / d[START], 0.0, 1.0) if d[START] > 0 else np.ones_like(d)
        p[:START] = np.nan
        progress[k] = p.tolist()
    return progress
