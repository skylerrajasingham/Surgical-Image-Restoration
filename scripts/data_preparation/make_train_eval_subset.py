"""Make datasets/SurgClean_AllInOne/train_eval/{gt,input}: symlinks to a fixed random subset of training pairs whose
task mix matches the combined val set (Defog 67, Desmoke 116, Desplash 10), for train-vs-val fit curves
(scripts/analysis/plot_fit_curves.py). Evaluated full-size with the same protocol as val.

Usage: python scripts/data_preparation/make_train_eval_subset.py [--seed 0]
       # fixed-size per-task subset, e.g. the 16-pair memorisation set of the capacity-vs-loss study:
       python scripts/data_preparation/make_train_eval_subset.py --per_task 6 6 4 --out overfit16
"""
import argparse
import os
import random
from os import path as osp

ROOT = osp.join(osp.dirname(osp.abspath(__file__)), '..', '..', 'datasets', 'SurgClean_AllInOne')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--per_task', type=int, nargs=3, default=None, metavar=('DEFOG', 'DESMOKE', 'DESPLASH'),
                    help='pairs per task (default: match the val task mix)')
    ap.add_argument('--out', default='train_eval', help='output dir name under SurgClean_AllInOne')
    args = ap.parse_args()
    val = sorted(os.listdir(osp.join(ROOT, 'val', 'input')))
    train = sorted(os.listdir(osp.join(ROOT, 'train', 'input')))
    rng = random.Random(args.seed)
    picked = []
    for i, task in enumerate(['defog', 'desmoke', 'desplash']):
        n = args.per_task[i] if args.per_task else sum(f.startswith(task + '_') for f in val)
        picked += rng.sample([f for f in train if f.startswith(task + '_')], n)
    for sub in ['gt', 'input']:
        out = osp.join(ROOT, args.out, sub)
        os.makedirs(out, exist_ok=True)
        for f in picked:
            dst = osp.join(out, f)
            if not osp.lexists(dst):
                os.symlink(osp.join('..', '..', 'train', sub, f), dst)
    print(f'{len(picked)} pairs -> {osp.join(ROOT, args.out)}')


if __name__ == '__main__':
    main()
