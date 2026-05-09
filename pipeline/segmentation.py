import numpy as np
from scipy import signal as sp_sig

from .constants import DEFAULT_FPS
from .motion import compute_motion


def find_onset_peaks(m):
    t = len(m)
    o = np.maximum(np.gradient(m), 0.0)
    wl = min(7, t - 1)
    if wl >= 5 and wl % 2 == 1:
        o = sp_sig.savgol_filter(o, wl, 2)
    md = max(1, int(0.15 * DEFAULT_FPS))
    pr = max(np.ptp(o) * 0.02, 1e-6)
    pk, _ = sp_sig.find_peaks(o, distance=md, prominence=pr)
    return pk, o


def detect_boundaries_dp(fr, off, num_items, length_priors):
    m = compute_motion(fr)
    pk, _ = find_onset_peaks(m)
    if len(pk) < num_items:
        return None
    gaps = np.diff(pk).astype(np.float64)
    n = len(gaps)
    nb = num_items - 1
    if n < nb:
        return None
    total_prior = sum(length_priors)
    ideal = [len(pk) * k / total_prior for k in length_priors]
    dp = np.full((n + 1, nb + 1), np.inf)
    par = np.full((n + 1, nb + 1), -1, dtype=np.int64)
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        dp[i][0] = 0.0
        for j in range(1, min(i, nb) + 1):
            for pi in range(max(0, j - 1), i):
                seg = i - pi
                score = (seg - ideal[j - 1]) ** 2 * 0.5 - gaps[i - 1] * 0.03
                cand = dp[pi][j - 1] + score
                if cand < dp[i][j]:
                    dp[i][j] = cand
                    par[i][j] = pi
    best_i = int(np.argmin([dp[i][nb] for i in range(nb, n + 1)]) + nb)
    cuts = []
    ci, cj = best_i, nb
    while cj > 0:
        cuts.append(ci - 1)
        ci = par[ci][cj]
        cj -= 1
    cuts.reverse()
    out = []
    prev = 0
    for gi in cuts:
        out.append((int(pk[prev]) + off, int(pk[gi]) + off))
        prev = gi + 1
    out.append((int(pk[prev]) + off, int(pk[-1]) + off))
    return out if len(out) == num_items else None


def keypress_dp(wf, nk):
    m = compute_motion(wf)
    t = len(m)
    if t < max(4, nk * 2):
        return None
    o = np.maximum(np.gradient(m), 0.0)
    md = max(1, int(0.06 * DEFAULT_FPS))
    cand = set()
    for pf in [0.02, 0.01, 0.005]:
        pr = max(np.ptp(o) * pf, 1e-7)
        pk, _ = sp_sig.find_peaks(o, distance=md, prominence=pr)
        cand.update(pk.tolist())
        if len(cand) >= max(30, nk * 3):
            break
    cand = sorted(cand)
    if len(cand) < nk:
        return None
    ca = np.array(cand)
    sa = np.array([o[min(c, len(o) - 1)] for c in cand])
    ig = t / max(1, nk - 1)
    mlen = len(cand)
    dp = np.full((mlen, nk), -np.inf)
    par = np.full((mlen, nk), -1, dtype=np.int64)
    dp[:, 0] = sa
    lam = 0.03
    for j in range(1, nk):
        for i in range(j, mlen):
            pis = np.arange(max(0, j - 1), i)
            vs = dp[pis, j - 1] + sa[i] - lam * (ca[i] - ca[pis] - ig) ** 2
            b = np.argmax(vs)
            dp[i][j] = vs[b]
            par[i][j] = pis[b]
    be = int(np.argmax(dp[:, nk - 1]))
    if not np.isfinite(dp[be][nk - 1]):
        return None
    sel = [be]
    ci, cj = be, nk - 1
    while cj > 0:
        ci = par[ci][cj]
        sel.append(ci)
        cj -= 1
    sel.reverse()
    return np.array([cand[s] for s in sel], dtype=np.int32)
