import numpy as np
from scipy.ndimage import gaussian_filter1d

from .constants import DEFAULT_FPS


def compute_motion(flow):
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    active = mag > 1e-6
    return ((mag * active).sum(1) / np.maximum(active.sum(1).astype(np.float64), 1.0)).astype(np.float64)


def auto_detect_typing_region(flow):
    m = compute_motion(flow)
    t = len(m)
    sm = gaussian_filter1d(m, sigma=max(1, int(2.0 * DEFAULT_FPS)))
    th = np.median(sm) + 0.2 * np.std(sm)
    idx = np.where(sm > th)[0]
    if len(idx) < 10:
        return 0, t
    margin = int(0.5 * DEFAULT_FPS)
    return max(0, idx[0] - margin), min(t, idx[-1] + margin)
