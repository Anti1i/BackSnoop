import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pipeline import TOP_K_DEFAULT, evaluate_words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split-root', required=True)
    ap.add_argument('--dict-file', required=True)
    ap.add_argument('--out', default='evaluation_results_public.json')
    ap.add_argument('--eval-users-limit', type=int, default=0)
    ap.add_argument('--topk', type=int, nargs='+', default=TOP_K_DEFAULT)
    args = ap.parse_args()

    result = evaluate_words(
        split_root=args.split_root,
        dict_file=args.dict_file,
        topk_list=args.topk,
        eval_users_limit=args.eval_users_limit,
    )

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f'Saved: {args.out}')


if __name__ == '__main__':
    main()
