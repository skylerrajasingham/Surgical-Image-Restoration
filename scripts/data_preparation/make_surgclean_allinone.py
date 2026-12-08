"""Build an all-in-one (multi-degradation) train/val/test split of SurgClean.

Each task's official ``train`` set is split into train/val with a fixed seed (stratified per task).
The ``test`` split holds the official test pairs of every task (no resampling), so results stay comparable with
the paper.

Output layout (all image files are symlinks to the original SurgClean files):

    <out>/train/{gt,input}/<task>_<name>.jpg         combined training set
    <out>/val/{gt,input}/<task>_<name>.jpg           combined validation set
    <out>/val/<Task>/{gt,input}/<task>_<name>.jpg    per-task validation sets
    <out>/test/{gt,input}/<task>_<name>.jpg          combined official test set
    <out>/test/<Task>/{gt,input}/<task>_<name>.jpg   per-task official test sets
    <out>/splits/{train,val,test}_<task>.txt         original filenames in each split
    <out>/splits/excluded_size_mismatch_{train,test}_<task>.txt

Filenames are prefixed with the task name because the same filename (a different image) appears in several tasks.

Pairs whose gt and input images differ in size (mostly site-B frames) are handled by ``--mismatch-mode``:
  exclude (default) leave them out of every split, because BasicSR's paired_random_crop raises on them and metrics
                    need equal shapes. They are listed in ``splits/excluded_size_mismatch_<official split>_<task>.txt``
                    (the ``train`` list covers both train and val).
  keep              keep the raw pairs (alias ``--keep-mismatched``; the loader must then resize or crop them).
  align             add the cropped same-size copies from ``--aligned-root``
                    (``scripts/data_preparation/align_mismatched_pairs.py``), minus the pairs listed in
                    ``<aligned-root>/rejected_after_align.txt``. The equal-size pairs are split exactly as in
                    ``exclude`` mode (same seed, same lists), so the old train/val/test sets are subsets of the new
                    ones. Recovered official-train pairs are split train/val with their own seed (``seed + 1``) and
                    listed in ``splits/recovered_{train,val,test}_<task>.txt``; recovered official-test pairs all go
                    to test. Recovered files are ``<task>_<name>.png`` (lossless crops).

Usage:
    python scripts/data_preparation/make_surgclean_allinone.py \
        --src datasets/SurgClean --out datasets/SurgClean_AllInOne --val-ratio 0.1 --seed 0
    python scripts/data_preparation/make_surgclean_allinone.py --mismatch-mode align \
        --aligned-root datasets/SurgClean_aligned --out datasets/SurgClean_AllInOne_full
"""
import argparse
import math
import os
import random
import shutil
from os import path as osp

from PIL import Image

TASKS = ('Defog', 'Desmoke', 'Desplash')
IMG_EXTS = ('.jpg', '.jpeg', '.png')


def image_size(path):
    """(width, height) read from the image header without decoding pixels."""
    with Image.open(path) as img:
        return img.size


def list_pairs(src, task, split):
    """Return the sorted filenames of a task's official ``split`` set, checking gt/input match."""
    gt_dir = osp.join(src, task, split, 'gt')
    lq_dir = osp.join(src, task, split, 'input')
    gt = {f for f in os.listdir(gt_dir) if f.lower().endswith(IMG_EXTS) and not f.startswith('.')}
    lq = {f for f in os.listdir(lq_dir) if f.lower().endswith(IMG_EXTS) and not f.startswith('.')}
    if gt != lq:
        raise RuntimeError(f'{task}/{split}: gt/input mismatch. Only in gt: {sorted(gt - lq)[:5]}, '
                           f'only in input: {sorted(lq - gt)[:5]}')
    return sorted(gt)


def split_by_size(src, task, split, names):
    """Split ``names`` into pairs with equal gt/input sizes and size-mismatched ones (name, lq_size, gt_size)."""
    kept, mismatched = [], []
    for name in names:
        lq_size = image_size(osp.join(src, task, split, 'input', name))
        gt_size = image_size(osp.join(src, task, split, 'gt', name))
        if lq_size == gt_size:
            kept.append(name)
        else:
            mismatched.append((name, lq_size, gt_size))
    return kept, mismatched


def load_task_split(src, task, split, keep_mismatched):
    """Return (kept names, mismatched pairs) for one task and official split."""
    names = list_pairs(src, task, split)
    if keep_mismatched:
        return names, []
    return split_by_size(src, task, split, names)


def link(src_file, dst_file):
    os.symlink(osp.realpath(src_file), dst_file)


def link_pairs(src, task, split, names, dst_root, repeats=1, aligned_root=None, aligned=()):
    """Symlink gt/input pairs of official ``split`` into ``dst_root/{gt,input}`` with a task prefix.

    Names in ``aligned`` link to the cropped copies ``<aligned_root>/<task>/<split>/{gt,input}/<base>.png``.
    """
    for sub in ('gt', 'input'):
        os.makedirs(osp.join(dst_root, sub), exist_ok=True)
    prefix = task.lower()
    for name in names:
        base, ext = osp.splitext(name)
        root, ext = (aligned_root, '.png') if name in aligned else (src, ext)
        src_name = base + ext
        for r in range(repeats):
            dst_name = f'{prefix}_{base}{ext}' if r == 0 else f'{prefix}_{base}_r{r}{ext}'
            for sub in ('gt', 'input'):
                link(osp.join(root, task, split, sub, src_name), osp.join(dst_root, sub, dst_name))


def read_rejected(aligned_root):
    """{(task, official split, filename)} listed in <aligned_root>/rejected_after_align.txt (absent = none)."""
    path = osp.join(aligned_root, 'rejected_after_align.txt')
    if not osp.exists(path):
        raise SystemExit(f'{path} not found: run align_mismatched_pairs.py reject after the QC run first.')
    with open(path) as f:
        return {tuple(line.split()[:3]) for line in f if line.strip()}


def write_list(path, names):
    with open(path, 'w') as f:
        f.writelines(f'{n}\n' for n in names)


def write_excluded(path, mismatched):
    write_list(path, [f'{n} lq_{lq[0]}x{lq[1]} gt_{gt[0]}x{gt[1]}' for n, lq, gt in mismatched])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--src', default='datasets/SurgClean', help='SurgClean root')
    parser.add_argument('--out', default='datasets/SurgClean_AllInOne', help='output root')
    parser.add_argument('--val-ratio', type=float, default=0.1, help='fraction of each task held out for val')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument(
        '--balance',
        action='store_true',
        help='repeat smaller tasks in the combined train set (round(max_n / n) times) to even out the task mix')
    parser.add_argument(
        '--mismatch-mode',
        choices=['exclude', 'keep', 'align'],
        default='exclude',
        help='pairs whose gt and input sizes differ: exclude them, keep them raw, or use the cropped copies')
    parser.add_argument(
        '--keep-mismatched', action='store_true', help='alias for --mismatch-mode keep (the loader must resize/crop)')
    parser.add_argument('--aligned-root', default='datasets/SurgClean_aligned', help='output of align_mismatched_pairs')
    parser.add_argument('--overwrite', action='store_true', help='delete an existing output dir first')
    args = parser.parse_args()
    if args.keep_mismatched:
        args.mismatch_mode = 'keep'
    args.keep_mismatched = args.mismatch_mode == 'keep'
    align = args.mismatch_mode == 'align'
    rejected = read_rejected(args.aligned_root) if align else set()

    if osp.exists(args.out):
        if not args.overwrite:
            raise SystemExit(f'{args.out} exists; pass --overwrite to rebuild it.')
        shutil.rmtree(args.out)  # contains only symlinks and split lists; targets are not touched

    rng = random.Random(args.seed)
    rng_rec = random.Random(args.seed + 1)  # recovered pairs: own stream, so the equal-size split is unchanged
    splits = {}
    for task in TASKS:
        kept, train_excl = load_task_split(args.src, task, 'train', args.keep_mismatched)
        test, test_excl = load_task_split(args.src, task, 'test', args.keep_mismatched)
        shuffled = kept[:]
        rng.shuffle(shuffled)
        n_val = max(1, math.ceil(len(kept) * args.val_ratio))
        splits[task] = dict(
            train=sorted(shuffled[n_val:]), val=sorted(shuffled[:n_val]), test=test, train_excl=train_excl,
            test_excl=test_excl, rec=dict(train=[], val=[], test=[]))
        if align:
            rec_train = [n for n, _, _ in train_excl if (task, 'train', n) not in rejected]
            rec_test = sorted(n for n, _, _ in test_excl if (task, 'test', n) not in rejected)
            rng_rec.shuffle(rec_train)
            n_rec_val = math.ceil(len(rec_train) * args.val_ratio)
            rec = splits[task]['rec'] = dict(
                train=sorted(rec_train[n_rec_val:]), val=sorted(rec_train[:n_rec_val]), test=rec_test)
            for name in ('train', 'val', 'test'):
                splits[task][name] = sorted(splits[task][name] + rec[name])

    max_train = max(len(s['train']) for s in splits.values())
    os.makedirs(osp.join(args.out, 'splits'))
    print(f'{"task":<10}{"train":>7}{"val":>6}{"tr_excl":>9}{"test":>6}{"te_excl":>9}{"repeat":>8}'
          + (f'{"recovered tr/val/te":>21}' if align else ''))
    for task, s in splits.items():
        repeats = max(1, round(max_train / len(s['train']))) if args.balance else 1
        rec = s['rec']
        kw = dict(aligned_root=args.aligned_root)
        link_pairs(
            args.src, task, 'train', s['train'], osp.join(args.out, 'train'), repeats, aligned=rec['train'], **kw)
        for name, split in (('val', 'train'), ('test', 'test')):
            link_pairs(args.src, task, split, s[name], osp.join(args.out, name), aligned=rec[name], **kw)
            link_pairs(args.src, task, split, s[name], osp.join(args.out, name, task), aligned=rec[name], **kw)
        for name in ('train', 'val', 'test'):
            original = sorted(set(s[name]) - set(rec[name]))  # same lists as exclude mode
            write_list(osp.join(args.out, 'splits', f'{name}_{task.lower()}.txt'), original)
            if align:
                write_list(osp.join(args.out, 'splits', f'recovered_{name}_{task.lower()}.txt'), rec[name])
        if not args.keep_mismatched:
            for split in ('train', 'test'):
                write_excluded(
                    osp.join(args.out, 'splits', f'excluded_size_mismatch_{split}_{task.lower()}.txt'),
                    s[f'{split}_excl'])
        print(f'{task:<10}{len(s["train"]):>7}{len(s["val"]):>6}{len(s["train_excl"]):>9}'
              f'{len(s["test"]):>6}{len(s["test_excl"]):>9}{repeats:>8}'
              + (f'{len(rec["train"]):>13}/{len(rec["val"])}/{len(rec["test"])}' if align else ''))
    if align:
        shutil.copy(osp.join(args.aligned_root, 'rejected_after_align.txt'), osp.join(args.out, 'splits'))

    counts = {name: len(os.listdir(osp.join(args.out, name, 'gt'))) for name in ('train', 'val', 'test')}
    print(f'Combined: train {counts["train"]}, val {counts["val"]}, test {counts["test"]} pairs -> {args.out}')


if __name__ == '__main__':
    main()
