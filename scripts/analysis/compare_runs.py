"""Compare any number of all-in-one test runs in one markdown table (CPU only).

Each run is results/<dir>/metrics_test_all.csv (from test_*_allinone*.yml) and its saved outputs. Reports, per task:
  - broken outputs (mean |output - input| > --broken_mae, 0-255), from the CSV's out_mae column or the saved images
  - "logged": mean over images with finite metrics (what the test log prints; rewards broken outputs)
  - "clean": mean over the run's own non-broken images with mask_frac >= --min_mask
  - "common": mean over images that are clean for *every* listed run (same pixels-ish, same images)
  - median PSNR gain and LPIPS win rate vs the first run (normally the identity) on the common subset
  - a "macro" table: unweighted mean of the three per-task means, so Desplash (23 of 489 test images) counts as
    much as Desmoke (305). Use it next to "all" when comparing task-balanced runs.

Usage:
  python scripts/analysis/compare_runs.py --out results/analysis_convir/diag.md \
      Identity=test_allinone_identity "EMA 200k (baseline)"=test_allinone_convir_baseline \
      "raw 10k"=test_allinone_convir_diag_raw_10000 ...
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from os import path as osp

import numpy as np

sys.path.insert(0, osp.dirname(__file__))
from analyze_test_results import REPO, TASKS, output_mae  # noqa: E402

METRICS = ['psnr', 'ssim', 'lpips']


def load(d, broken_mae, set_name='test_all'):
    p = osp.join(REPO, 'results', d, f'metrics_{set_name}.csv')
    with open(p) as f:
        rows = {r['img']: {k: float(v) for k, v in r.items() if k != 'img'} for r in csv.DictReader(f)}
    names = sorted(rows)
    if 'out_mae' not in rows[names[0]]:  # older runs: recompute from the saved test images
        assert set_name == 'test_all', f'{d}: no out_mae column in metrics_{set_name}.csv'
        if d.endswith('identity'):
            maes = [0.0] * len(names)
        else:
            with ThreadPoolExecutor(16) as ex:
                maes = list(ex.map(lambda n: output_mae(n, d), names))
        for n, m in zip(names, maes):
            rows[n]['out_mae'] = m
    for r in rows.values():
        r['broken'] = r['out_mae'] > broken_mae
    return rows


def fmean(x):
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='Label=results_dir; the first run is the reference (identity)')
    ap.add_argument('--min_mask', type=float, default=0.9)
    ap.add_argument('--broken_mae', type=float, default=60.0)
    ap.add_argument('--out', default=None, help='also write the markdown here')
    ap.add_argument('--set', default='test_all', help='metrics_<set>.csv to read (e.g. val_all)')
    args = ap.parse_args()

    runs = dict(r.split('=', 1) for r in args.runs)
    data = {lab: load(d, args.broken_mae, args.set) for lab, d in runs.items()}
    labels = list(runs)
    names = sorted(data[labels[0]])
    for lab in labels:
        assert sorted(data[lab]) == names, f'{lab}: different image list'
    tasks = np.array([n.split('_')[0] for n in names])

    def a(lab, k):
        return np.array([data[lab][n][k] for n in names], dtype=np.float64)

    clean = {lab: (a(lab, 'broken') == 0) & (a(lab, 'mask_frac') >= args.min_mask) & np.isfinite(a(lab, 'psnr'))
             for lab in labels}
    common = np.logical_and.reduce([clean[lab] for lab in labels])
    ref = labels[0]

    out = [f'Runs: ' + ', '.join(f'**{lab}** = `results/{d}`' for lab, d in runs.items()), '',
           f'broken = mean |output − input| > {args.broken_mae:g}; clean = not broken and mask ≥ {args.min_mask}; '
           f'common = clean for every run ({int(common.sum())} of {len(names)} images).', '']

    # macro: unweighted mean over tasks of each per-task mean (every degradation weighted equally)
    out += ['### macro (mean of the per-task means; each task weighted equally)', '',
            '| run | broken | clean PSNR | clean SSIM | clean LPIPS | common PSNR | common SSIM | common LPIPS | '
            'common ΔPSNR vs ref |', '|---|---|---|---|---|---|---|---|---|']
    for lab in labels:
        def macro(k, subset):
            return float(np.mean([fmean(a(lab, k)[subset & (tasks == t)]) for t in TASKS]))

        dpm = np.mean([fmean(a(lab, 'psnr')[common & (tasks == t)] - a(ref, 'psnr')[common & (tasks == t)])
                       for t in TASKS])
        out.append(f'| {lab} | {int((a(lab, "broken") > 0).sum())} | {macro("psnr", clean[lab]):.2f} | '
                   f'{macro("ssim", clean[lab]):.4f} | {macro("lpips", clean[lab]):.4f} | '
                   f'{macro("psnr", common):.2f} | '
                   f'{macro("ssim", common):.4f} | {macro("lpips", common):.4f} | '
                   + (f'{dpm:+.2f} |' if lab != ref else '– |'))
    out.append('')
    for t in ['all'] + TASKS:
        sel = np.ones(len(names), bool) if t == 'all' else tasks == t
        out += [f'### {t} (n={int(sel.sum())}, common={int((sel & common).sum())})', '',
                '| run | broken | logged PSNR | clean n | clean PSNR | clean SSIM | clean LPIPS | common PSNR | '
                'common SSIM | common LPIPS | median ΔPSNR vs ref | % LPIPS better |',
                '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for lab in labels:
            c, cm = sel & clean[lab], sel & common
            dp = a(lab, 'psnr')[cm] - a(ref, 'psnr')[cm]
            dl = a(lab, 'lpips')[cm] - a(ref, 'lpips')[cm]
            out.append(
                f'| {lab} | {int((sel & (a(lab, "broken") > 0)).sum())} | {fmean(a(lab, "psnr")[sel]):.2f} | '
                f'{int(c.sum())} | {fmean(a(lab, "psnr")[c]):.2f} | {fmean(a(lab, "ssim")[c]):.4f} | '
                f'{fmean(a(lab, "lpips")[c]):.4f} | {fmean(a(lab, "psnr")[cm]):.2f} | {fmean(a(lab, "ssim")[cm]):.4f} | '
                f'{fmean(a(lab, "lpips")[cm]):.4f} | '
                + (f'{np.median(dp):+.2f} | {100 * (dl < 0).mean():.0f}% |' if lab != ref and cm.any() else '– | – |'))
        out.append('')
    text = '\n'.join(out)
    print(text)
    if args.out:
        os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            f.write(text + '\n')


if __name__ == '__main__':
    main()
