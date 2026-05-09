import math
from collections import defaultdict

import numpy as np

from .constants import P_CT, P_DW, P_ETA, P_GAMMA
from .keyboard import KB


def conf_temporal_stability(seg):
    if len(seg) < 8:
        return 0.0
    v = np.mean(seg, axis=1)
    q = np.array_split(v, 4)
    w = np.array([x.mean(axis=0) for x in q if len(x) > 0])
    n = np.linalg.norm(w, axis=1)
    cs, cnt = 0.0, 0
    for i in range(len(w)):
        for j in range(i + 1, len(w)):
            if n[i] > 1e-6 and n[j] > 1e-6:
                cs += float(np.dot(w[i], w[j]) / (n[i] * n[j]))
            cnt += 1
    return max(0.0, cs / max(1, cnt))


def load_dictionary(dict_file, max_words=10000):
    by_len = defaultdict(list)
    freq = {}
    with open(dict_file, 'r', encoding='utf-8') as f:
        rank = 0
        for line in f:
            w = line.strip().lower()
            if w.isalpha() and 1 <= len(w) <= 15:
                rank += 1
                by_len[len(w)].append(w)
                freq[w] = math.log(rank + 1.0)
            if rank >= max_words:
                break
    return by_len, freq


def decode_word(wf, kps, wl, by_len, freq, topk):
    if kps is None or len(kps) < wl:
        return []
    words = by_len.get(wl, [])
    if not words:
        return []
    nlt = wl - 1
    obs = np.zeros((nlt, 2), dtype=np.float32)
    cts = np.zeros(nlt, dtype=np.float32)
    for i in range(nlt):
        t0, t1 = int(kps[i]), int(kps[i + 1])
        if t1 - t0 < 2:
            continue
        seg = wf[t0:t1 + 1]
        obs[i] = np.mean(np.mean(seg, axis=1), axis=0)
        cts[i] = conf_temporal_stability(seg)
    mask = (cts >= P_CT).astype(np.float32)
    if mask.sum() == 0:
        return []
    scores = []
    for w in words:
        score = 0.0
        for i in range(nlt):
            if mask[i] < 0.5:
                continue
            d = KB.pos(w[i + 1]) - KB.pos(w[i])
            dn = np.linalg.norm(d) + 1e-6
            on = np.linalg.norm(obs[i]) + 1e-6
            cos = float(np.dot(d, obs[i]) / (dn * on))
            sdir = math.exp(P_GAMMA * (cos - 1.0))
            ratio = min(dn, on) / max(dn, on)
            sdist = ratio ** (P_DW * 0.5)
            score += sdir * sdist
        score -= P_ETA * freq.get(w, 10.0)
        scores.append((score, w))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [w for _, w in scores[:topk]]
