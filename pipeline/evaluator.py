import os

import numpy as np

from dataset_info import WORD_LISTS

from .decoding import decode_word, load_dictionary
from .io_utils import list_numeric_user_dirs
from .motion import auto_detect_typing_region
from .segmentation import detect_boundaries_dp, keypress_dp


def evaluate_words(split_root, dict_file, topk_list, eval_users_limit=0):
    users = list_numeric_user_dirs(split_root)
    if eval_users_limit > 0:
        users = users[:eval_users_limit]

    by_len, freq = load_dictionary(dict_file)
    topk = sorted(set(topk_list))
    max_topk = max(topk)

    word_hit = {k: 0 for k in topk}
    word_total = 0

    for uid in users:
        up = os.path.join(split_root, uid)
        for fi in range(5):
            fp = os.path.join(up, f'word_{fi + 1}.npz')
            if not os.path.exists(fp):
                continue
            flow = np.load(fp, allow_pickle=True)['features'].astype(np.float32)
            gt_words = WORD_LISTS[fi]
            priors = [len(w) + 1 for w in gt_words]
            cs, ce = auto_detect_typing_region(flow)
            intervals = detect_boundaries_dp(flow[cs:ce], cs, len(gt_words), priors)
            if intervals is None:
                continue
            for wi, word in enumerate(gt_words):
                word_total += 1
                s, e = intervals[wi]
                wf = flow[s:e + 1]
                kps = keypress_dp(wf, len(word))
                ranked = decode_word(wf, kps, len(word), by_len, freq, max_topk)
                rank = ranked.index(word) + 1 if word in ranked else 9999
                for k in topk:
                    if rank <= k:
                        word_hit[k] += 1

    return {
        'num_users': len(users),
        'topk': {
            str(k): {
                'hit': word_hit[k],
                'total': word_total,
                'pct': round(word_hit[k] / max(1, word_total) * 100, 2),
            }
            for k in topk
        },
    }
