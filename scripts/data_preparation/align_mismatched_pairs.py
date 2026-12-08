"""Make the size-mismatched SurgClean pairs usable by cropping gt and input to a common size (CPU only).

About 706 official pairs (train 570, test 136; mostly site-B ``1000xxxx`` frames) have gt and input images of
different sizes, so ``make_surgclean_allinone.py`` excludes them by default (``splits/excluded_size_mismatch_*``).
A probe on 40 pairs per group (2026-11-27) showed that their gt-input *motion* is the same as that of the equal-size
site-B pairs that already train fine: median |scale - 1| about 1.5%, shift about 40 px, rotation about 0.7 deg. The
mismatch is an independent border crop of each frame, not a rescale. So the fix is a *crop*, not a resize: resizing
would add an anisotropic stretch that no other pair has, and PWC-Net in ``SRModel`` already absorbs the remaining
motion, as it does for every other pair.

``crop`` subcommand: for each pair, crop both images to (min height, min width). The crop windows are placed so
that they cover the same content: a GT-to-input similarity transform (SIFT + RANSAC on a 1000-px copy) gives the
offset of the GT centre in the input. It is used only when it is reliable (>= --min-inliers inliers, scale in
[0.9, 1.1], |rotation| <= 5 deg). Otherwise both images are centre-cropped. Images are never warped, so a bad
registration can at worst shift a crop window. Outputs are lossless PNGs:

    <out>/<Task>/<split>/{gt,input}/<name>.png     cropped pairs (same size)
    <out>/align_report.csv                          one row per pair (method, transform, crop windows, kept area)
    <out>/grids/<method>_<task>_<name>.jpg          side-by-side previews (input | gt) for a sample of pairs

``reject`` subcommand (after QC): read the per-image ``mask_frac`` of an identity test run over ``<out>``
(``options/test/allinone/qc_identity_aligned.yml``, i.e. how much of the PWC-Net GT warp onto the input is valid)
and write ``<out>/rejected_after_align.txt`` with the pairs below --min-mask. ``make_surgclean_allinone.py
--mismatch-mode align`` leaves those out.

Usage:
    python scripts/data_preparation/align_mismatched_pairs.py crop \
        --src datasets/SurgClean --splits datasets/SurgClean_AllInOne/splits --out datasets/SurgClean_aligned
    sbatch scripts/slurm/test_allinone.sbatch qc_identity_aligned        # GPU: PWC-Net mask per pair
    python scripts/data_preparation/align_mismatched_pairs.py reject \
        --out datasets/SurgClean_aligned --qc results/qc_identity_aligned --min-mask 0.5
"""
import argparse
import csv
import glob
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from os import path as osp

import cv2
import numpy as np

TASKS = ('Defog', 'Desmoke', 'Desplash')
REG_SIDE = 1000  # registration runs on copies with this longest side


def read_excluded(splits_dir):
    """(task, official split, filename) for every pair listed in splits/excluded_size_mismatch_*."""
    pairs = []
    for f in sorted(glob.glob(osp.join(splits_dir, 'excluded_size_mismatch_*_*.txt'))):
        split, task = re.search(r'excluded_size_mismatch_(train|test)_(\w+)\.txt$', f).groups()
        task = next(t for t in TASKS if t.lower() == task)
        with open(f) as fh:
            pairs += [(task, split, line.split()[0]) for line in fh if line.strip()]
    return pairs


def register(gt, lq, min_inliers):
    """Similarity transform GT -> input, or None if it is unreliable. Returns (M at full scale, scale, rot, inliers)."""
    s = REG_SIDE / max(lq.shape[:2])

    def small(im):
        return cv2.cvtColor(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(small(gt), None)
    k2, d2 = sift.detectAndCompute(small(lq), None)
    if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
        return None
    matches = [m for m, n in (p for p in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(p) == 2)
               if m.distance < 0.75 * n.distance]
    if len(matches) < min_inliers:
        return None
    p1 = np.float32([k1[m.queryIdx].pt for m in matches]) / s
    p2 = np.float32([k2[m.trainIdx].pt for m in matches]) / s
    M, inl = cv2.estimateAffinePartial2D(p1, p2, ransacReprojThreshold=3 / s)
    if M is None:
        return None
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    n_inl = int(inl.sum())
    if n_inl < min_inliers or not 0.9 <= scale <= 1.1 or abs(rot) > 5:
        return None
    return M, scale, rot, n_inl


def place(len_gt, len_lq, size, shift):
    """Crop offsets (g, l) of length ``size`` in gt and input with l - g as close to ``shift`` as possible.

    ``shift`` = input coordinate minus gt coordinate of the same content. Ties go to the most centred windows.
    """
    best = None
    for g in range(len_gt - size + 1):
        l_ideal = g + shift
        l = int(round(min(max(l_ideal, 0), len_lq - size)))
        cost = (abs(l - l_ideal), abs(g - (len_gt - size) / 2) + abs(l - (len_lq - size) / 2))
        if best is None or cost < best[0]:
            best = (cost, g, l)
    return best[1], best[2]


def crop_pair(job):
    src, out, task, split, name, min_inliers = job
    gt = cv2.imread(osp.join(src, task, split, 'gt', name), cv2.IMREAD_COLOR)
    lq = cv2.imread(osp.join(src, task, split, 'input', name), cv2.IMREAD_COLOR)
    (hg, wg), (hl, wl) = gt.shape[:2], lq.shape[:2]
    h, w = min(hg, hl), min(wg, wl)
    reg = register(gt, lq, min_inliers)
    row = dict(task=task, split=split, name=name, lq=f'{wl}x{hl}', gt=f'{wg}x{hg}', crop=f'{w}x{h}',
               kept_lq_area=round(h * w / (hl * wl), 4), kept_gt_area=round(h * w / (hg * wg), 4))
    if reg is None:
        row.update(method='center', scale='', rot='', inliers='')
        gy, ly = (hg - h) // 2, (hl - h) // 2
        gx, lx = (wg - w) // 2, (wl - w) // 2
    else:
        M, scale, rot, n_inl = reg
        cg = np.array([wg / 2, hg / 2, 1.0])
        tx, ty = M @ cg - cg[:2]  # where the GT centre lands in the input, relative to the same coordinate
        gy, ly = place(hg, hl, h, ty)
        gx, lx = place(wg, wl, w, tx)
        row.update(method='registered', scale=round(scale, 4), rot=round(rot, 2), inliers=n_inl)
    row.update(gt_off=f'{gx},{gy}', lq_off=f'{lx},{ly}')
    base = osp.splitext(name)[0]
    for sub, img, (x, y) in (('gt', gt, (gx, gy)), ('input', lq, (lx, ly))):
        d = osp.join(out, task, split, sub)
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(osp.join(d, f'{base}.png'), img[y:y + h, x:x + w])
    return row


def save_grid(out, row):
    base = osp.splitext(row['name'])[0]
    ims = [cv2.imread(osp.join(out, row['task'], row['split'], sub, f'{base}.png')) for sub in ('input', 'gt')]
    s = 640 / ims[0].shape[1]
    grid = np.hstack([cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for im in ims])
    os.makedirs(osp.join(out, 'grids'), exist_ok=True)
    cv2.imwrite(osp.join(out, 'grids', f'{row["method"]}_{row["task"].lower()}_{row["split"]}_{base}.jpg'), grid)


def cmd_crop(args):
    pairs = read_excluded(args.splits)
    if osp.exists(osp.join(args.out, 'align_report.csv')) and not args.overwrite:
        raise SystemExit(f'{args.out} already has align_report.csv; pass --overwrite to redo it.')
    jobs = [(args.src, args.out, t, s, n, args.min_inliers) for t, s, n in pairs]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(crop_pair, jobs, chunksize=4))
    with open(osp.join(args.out, 'align_report.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rng = random.Random(0)
    for method in ('registered', 'center'):
        group = [r for r in rows if r['method'] == method]
        for r in rng.sample(group, min(args.n_grids, len(group))):
            save_grid(args.out, r)
    kept = np.array([r['kept_lq_area'] for r in rows])
    print(f'{len(rows)} pairs -> {args.out}')
    for task in TASKS:
        for split in ('train', 'test'):
            g = [r for r in rows if r['task'] == task and r['split'] == split]
            if g:
                n_reg = sum(r['method'] == 'registered' for r in g)
                print(f'  {task:<9}{split:<6}{len(g):>5} pairs, registered {n_reg}, centre {len(g) - n_reg}')
    print(f'  input area kept: median {np.median(kept):.3f}, min {kept.min():.3f}, '
          f'< 0.9 for {int((kept < 0.9).sum())} pairs')


def cmd_reject(args):
    with open(osp.join(args.out, 'align_report.csv')) as f:
        report = list(csv.DictReader(f))
    mask = {}
    for p in glob.glob(osp.join(args.qc, 'metrics_qc_*.csv')):
        task, split = re.search(r'metrics_qc_(\w+?)_(train|test)\.csv$', p).groups()
        with open(p) as f:
            for r in csv.DictReader(f):
                mask[(task, split, r['img'])] = float(r['mask_frac'])
    rejected, missing = [], []
    for r in report:
        key = (r['task'].lower(), r['split'], osp.splitext(r['name'])[0])
        if key not in mask:
            missing.append(key)
        elif mask[key] < args.min_mask:
            rejected.append((r['task'], r['split'], r['name'], mask[key]))
    if missing:
        raise SystemExit(f'{len(missing)} pairs have no QC result, e.g. {missing[:3]}; did the QC run finish?')
    with open(osp.join(args.out, 'rejected_after_align.txt'), 'w') as f:
        f.writelines(f'{t} {s} {n} mask_frac={m:.3f}\n' for t, s, n, m in rejected)
    fr = np.array(list(mask.values()))
    print(f'QC: {len(fr)} pairs, mask_frac median {np.median(fr):.3f}, >= 0.9 for {(fr >= 0.9).mean():.0%}; '
          f'rejected {len(rejected)} with mask_frac < {args.min_mask} -> {args.out}/rejected_after_align.txt')
    for task in TASKS:
        for split in ('train', 'test'):
            n = sum(1 for t, s, _, _ in rejected if t == task and s == split)
            if n:
                print(f'  {task:<9}{split:<6} rejected {n}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('crop', help='crop every mismatched pair to a common size')
    c.add_argument('--src', default='datasets/SurgClean')
    c.add_argument('--splits', default='datasets/SurgClean_AllInOne/splits', help='dir with excluded_size_mismatch_*')
    c.add_argument('--out', default='datasets/SurgClean_aligned')
    c.add_argument('--min-inliers', type=int, default=30)
    c.add_argument('--workers', type=int, default=8)
    c.add_argument('--n-grids', type=int, default=12, help='preview grids per method')
    c.add_argument('--overwrite', action='store_true')
    r = sub.add_parser('reject', help='list pairs whose PWC-Net mask after cropping is too small')
    r.add_argument('--out', default='datasets/SurgClean_aligned')
    r.add_argument('--qc', default='results/qc_identity_aligned', help='results dir of the QC identity run')
    r.add_argument('--min-mask', type=float, default=0.5)
    args = ap.parse_args()
    cmd_crop(args) if args.cmd == 'crop' else cmd_reject(args)


if __name__ == '__main__':
    main()
