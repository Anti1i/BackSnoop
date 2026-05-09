import os
import re


def list_numeric_user_dirs(split_root):
    return sorted([d for d in os.listdir(split_root) if d.isdigit()], key=lambda x: int(x))


def parse_sentence_files(user_path):
    all_files = sorted(os.listdir(user_path))
    out = []
    for f in all_files:
        if not (f.startswith('sentence') and f.endswith('.npz')):
            continue
        nums = re.findall(r'\d+', f)
        if not nums:
            continue
        s = int(nums[0])
        e = int(nums[1]) if len(nums) > 1 else s
        out.append((s - 1, e, os.path.join(user_path, f)))
    out.sort(key=lambda x: x[0])
    return out
