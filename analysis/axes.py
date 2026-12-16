"""The garment axes: colour, structure, texture, pattern and stability.

Each score is in [0, 1] and compares a frame with a reference frame inside
a mask. 1 means the frame equals the reference on that axis.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.color import rgb2lab
from skimage.metrics import structural_similarity

DELTA_E = (2.5, 20.0)      # colour score is 1 below 2.5 (just noticeable) and 0 above 20
COLOR_SIGMA = 4.0
STRUCTURE_SIGMA = 2.0
TEXTURE_BAND = (0.1, 0.3)  # radial frequency, 1 = corner of the spectrum
SPECTRUM_SIZE = (128, 128)
N_BINS = 20


def smooth(rgb, sigma):
    return np.stack([gaussian_filter(rgb[..., c], sigma) for c in range(3)], -1)


def to_gray(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def garment_crop(gray, mask):
    """Bounding box of the mask. Pixels outside the mask are set to the mean
    of the garment, otherwise the mask edge dominates the spectrum."""
    ys, xs = np.where(mask)
    box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
    crop, m = gray[box].copy(), mask[box]
    crop[~m] = crop[m].mean()
    return crop


def radius(shape):
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    return np.sqrt(((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2) / np.sqrt(2)


def power_spectrum(gray):
    return np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean()))) ** 2


def detail_fraction(gray):
    """Share of the spectral energy that lies in TEXTURE_BAND."""
    power = power_spectrum(gray)
    if power.sum() == 0:
        return 0.0
    r = radius(gray.shape)
    lo, hi = TEXTURE_BAND
    return float(power[(r > lo) & (r <= hi)].sum() / power.sum())


def radial_profile(gray):
    """Share of the spectral energy in N_BINS rings of equal width."""
    small = Image.fromarray((np.clip(gray, 0, 1) * 255).astype(np.uint8)).resize(SPECTRUM_SIZE, Image.LANCZOS)
    power = power_spectrum(np.asarray(small).astype(np.float32) / 255.0)
    r = radius(SPECTRUM_SIZE[::-1])
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    profile = np.array([power[(r > edges[i]) & (r <= edges[i + 1])].sum() for i in range(N_BINS)])
    return profile / profile.sum() if profile.sum() > 0 else profile


def color_score(lab, ref_lab, mask):
    # linear in log Delta E between the two limits, so a pixel never jumps from 1 to 0
    delta_e = np.linalg.norm(lab - ref_lab, axis=-1)[mask]
    lo, hi = DELTA_E
    score = np.log(hi / np.maximum(delta_e, 1e-12)) / np.log(hi / lo)
    return float(np.clip(score, 0.0, 1.0).mean())


def ssim(gray, ref_gray, mask, sigma=0.0):
    if sigma:
        gray, ref_gray = gaussian_filter(gray, sigma), gaussian_filter(ref_gray, sigma)
    _, ssim_map = structural_similarity(gray, ref_gray, data_range=1.0, full=True)
    return float(np.clip(ssim_map[mask].mean(), 0.0, 1.0))


def profile_similarity(p, q):
    # in log space, because the power drops by orders of magnitude with frequency
    return float(np.exp(-np.abs(np.log10(p + 1e-8) - np.log10(q + 1e-8)).mean()))


def features(rgb, mask):
    gray = to_gray(rgb)
    crop = garment_crop(gray, mask)
    return {"lab": rgb2lab(smooth(rgb, COLOR_SIGMA)), "gray": gray,
            "detail": detail_fraction(crop), "profile": radial_profile(crop)}


def scores(f, ref, mask):
    lo, hi = sorted((f["detail"], ref["detail"]))
    return {"color": color_score(f["lab"], ref["lab"], mask),
            "structure": ssim(f["gray"], ref["gray"], mask, STRUCTURE_SIGMA),
            "texture": 1.0 if hi <= 0 else lo / hi,
            "pattern": profile_similarity(f["profile"], ref["profile"])}


def curves(frames, mask):
    """Scores of every frame against the last one, plus stability (SSIM to the previous frame)."""
    feats = [features(rgb, mask) for rgb in frames]
    out = {k: [] for k in ("color", "structure", "texture", "pattern", "stability")}
    for i, f in enumerate(feats):
        for k, v in scores(f, feats[-1], mask).items():
            out[k].append(v)
        out["stability"].append(float("nan") if i == 0 else ssim(f["gray"], feats[i - 1]["gray"], mask))
    return out
