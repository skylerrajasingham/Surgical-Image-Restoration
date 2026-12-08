"""Summarise the downstream depth evaluation (CPU): does restoration improve Depth Anything 3 on SurgClean?

Reads results/depth_da3/metrics_{input,<run>,gt_self}.csv from scripts/depth/depth_eval.py and the image-metric CSVs
(results/<run>/metrics_test_all.csv for out_mae / PSNR, results/test_allinone_identity/... for the input's PSNR).

Subsets:
  - all:   every image with finite depth metrics for both sources
  - clean: input-warp and restored-warp mask_frac >= --min_mask and restored output not broken
           (out_mae <= --broken_mae), the same rule as scripts/analysis/analyze_test_results.py
Paired statistics per task: mean delta (restored - input), fraction of images improved, Wilcoxon signed-rank p.

Usage:
    python scripts/depth/summarize_depth.py [--run test_allinone_convir_selected_70000] [--label "ConvIR 70k"]
"""
import argparse
import csv
import glob
from os import path as osp

import matplotlib
import numpy as np
from scipy.stats import wilcoxon

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

REPO = osp.abspath(osp.join(osp.dirname(__file__), osp.pardir, osp.pardir))
TASKS = ['defog', 'desmoke', 'desplash']
METRICS = [('absrel', 'AbsRel', -1), ('delta1', 'δ<1.25', 1), ('rmse', 'RMSE', -1), ('silog', 'SILog', -1)]
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
C_INPUT, C_REST = '#9c9c9c', '#257de0'
TASK_COLORS = {'defog': '#257de0', 'desmoke': '#f47230', 'desplash': '#00b894'}


def load_csv(path):
    with open(path) as f:
        return {r['img']: r for r in csv.DictReader(f)}


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', default=osp.join(REPO, 'results/depth_da3'))
    ap.add_argument('--run', default='test_allinone_convir_selected_70000')
    ap.add_argument('--label', default='ConvIR 70k')
    ap.add_argument('--identity_run', default='test_allinone_identity')
    ap.add_argument('--min_mask', type=float, default=0.9)
    ap.add_argument('--broken_mae', type=float, default=60.)
    args = ap.parse_args()

    inp = load_csv(osp.join(args.dir, 'metrics_input.csv'))
    rst = load_csv(osp.join(args.dir, f'metrics_{args.run}.csv'))
    gts = load_csv(osp.join(args.dir, 'metrics_gt_self.csv'))
    img_rst = load_csv(osp.join(REPO, 'results', args.run, 'metrics_test_all.csv'))
    img_inp = load_csv(osp.join(REPO, 'results', args.identity_run, 'metrics_test_all.csv'))
    names = sorted(inp)
    assert sorted(rst) == names, 'input and restored depth CSVs cover different images'

    rows = []
    for n in names:
        r = {'img': n, 'task': inp[n]['task'], 'mask_in': fnum(inp[n]['mask_frac']),
             'mask_rs': fnum(rst[n]['mask_frac']), 'out_mae': fnum(img_rst[n]['out_mae']),
             'psnr_in': fnum(img_inp[n]['psnr']), 'psnr_rs': fnum(img_rst[n]['psnr'])}
        for k, _, _ in METRICS:
            r[f'{k}_in'], r[f'{k}_rs'] = fnum(inp[n][k]), fnum(rst[n][k])
        r['finite'] = all(np.isfinite(r[f'{k}_{s}']) for k, _, _ in METRICS for s in ('in', 'rs'))
        r['clean'] = (r['finite'] and r['mask_in'] >= args.min_mask and r['mask_rs'] >= args.min_mask
                      and r['out_mae'] <= args.broken_mae)
        rows.append(r)

    def subset(which, task=None):
        return [r for r in rows if r[which] and (task is None or r['task'] == task)]

    def col(rs, key):
        return np.array([r[key] for r in rs], dtype=np.float64)

    lines = [f'# Downstream depth: Depth Anything 3 on degraded input vs. {args.label}', '',
             f'Test set: SurgClean all-in-one test ({len(rows)} images; size-mismatched pairs excluded). '
             'Reference = DA3 depth on the clean GT frame, warped onto each image with its own PWC-Net flow and mask '
             '(per-method warp). Per-image least-squares scale+shift alignment, then metrics over valid pixels.', '',
             f'Clean subset: both warps mask_frac ≥ {args.min_mask}, restored out_mae ≤ {args.broken_mae}. '
             f'Sanity (DA3(GT) vs. GT depth warped onto GT): AbsRel '
             f'{np.nanmean([fnum(r["absrel"]) for r in gts.values()]):.5f}.', '']
    summary = {}
    for which in ('all', 'clean'):
        key = 'finite' if which == 'all' else 'clean'
        lines += [f'## {which.capitalize()} images', '',
                  '| set | n | metric | input | ' + args.label + ' | Δ | improved | Wilcoxon p |',
                  '|---|---|---|---|---|---|---|---|']
        for task in [None] + TASKS:
            rs = subset(key, task)
            if not rs:
                continue
            for k, lab, sign in METRICS:
                a, b = col(rs, f'{k}_in'), col(rs, f'{k}_rs')
                d = b - a
                p = wilcoxon(b, a).pvalue if len(rs) >= 6 and np.any(d != 0) else np.nan
                summary[(which, task or 'all', k)] = (a, b)
                arrow = '↓' if sign < 0 else '↑'
                lines.append(f'| {task or "all"} | {len(rs)} | {lab} {arrow} | {a.mean():.4f} | {b.mean():.4f} | '
                             f'{d.mean():+.4f} | {np.mean(sign * d > 0):.0%} | {p:.2g} |')
        lines.append('')

    # image-quality gain vs. depth gain (clean subset)
    cl = subset('clean')
    dpsnr = col(cl, 'psnr_rs') - col(cl, 'psnr_in')
    dabs = col(cl, 'absrel_rs') - col(cl, 'absrel_in')
    ok = np.isfinite(dpsnr) & np.isfinite(dabs)
    rho = np.corrcoef(dpsnr[ok], dabs[ok])[0, 1]
    lines += [f'Image PSNR gain vs. depth AbsRel change (clean, n={ok.sum()}): Pearson r = {rho:.3f} '
              '(negative = better restoration ↔ better depth).', '']

    # figure 1: per-task mean AbsRel / delta1, input vs. restored, with bootstrap 95% CI (clean subset)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    groups = ['all'] + TASKS
    x = np.arange(len(groups))
    for ax, (k, lab, sign) in zip(axes, [METRICS[0], METRICS[1]]):
        for j, (src, c, name) in enumerate([(0, C_INPUT, 'Input (no restoration)'), (1, C_REST, args.label)]):
            ms, lo, hi = [], [], []
            for g in groups:
                v = summary[('clean', g, k)][src]
                ci = boot_ci(v)
                ms.append(v.mean()), lo.append(v.mean() - ci[0]), hi.append(ci[1] - v.mean())
            ax.bar(x + (j - 0.5) * 0.38, ms, 0.36, color=c, label=name, yerr=[lo, hi],
                   error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        ax.set_xticks(x, [f'{g}\n(n={len(summary[("clean", g, k)][0])})' for g in groups])
        ax.set_title(f'{lab} ({"lower" if sign < 0 else "higher"} is better)', color=INK, fontsize=10, loc='left')
        style(ax)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle('DA3 depth vs. clean-frame reference, clean subset (95% bootstrap CI)', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(osp.join(args.dir, 'fig_depth_by_task.png'), dpi=150)
    plt.close(fig)

    # figure 2: per-image PSNR gain vs. AbsRel change
    fig, ax = plt.subplots(figsize=(5.5, 4))
    tasks = np.array([r['task'] for r in cl])
    for t in TASKS:
        m = ok & (tasks == t)
        ax.scatter(dpsnr[m], dabs[m], s=14, color=TASK_COLORS[t], alpha=0.75, label=f'{t} (n={m.sum()})',
                   edgecolors='white', linewidths=0.5)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel('Image PSNR gain from restoration (dB)', color=INK2, fontsize=9)
    ax.set_ylabel('Depth AbsRel change (restored − input)', color=INK2, fontsize=9)
    ax.set_title(f'Better image ↔ better depth?  r = {rho:.2f}', color=INK, fontsize=10, loc='left')
    style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(osp.join(args.dir, 'fig_psnr_vs_depth.png'), dpi=150)
    plt.close(fig)

    # figure 3: qualitative rows (fixed sorted picks from depth_eval.py, not cherry-picked)
    vis = sorted(glob.glob(osp.join(args.dir, 'vis', '*.npz')))
    if vis:
        fig, axes = plt.subplots(len(vis), 6, figsize=(15, 2.0 * len(vis)), squeeze=False)
        titles = ['Input', 'DA3(input)', args.label, f'DA3({args.label})', 'GT depth (warped)', '|err| in − rest']
        for i, p in enumerate(vis):
            z = np.load(p)
            ref = z['input__ref']
            lo, hi = np.percentile(ref[z['input__valid']], [2, 98]) if z['input__valid'].any() else (0, 1)
            e_in = np.where(z['input__valid'], np.abs(z['input__pred'] - ref) / np.maximum(ref, 1e-6), np.nan)
            e_rs = np.where(z[f'{args.run}__valid'],
                            np.abs(z[f'{args.run}__pred'] - z[f'{args.run}__ref']) / np.maximum(z[f'{args.run}__ref'],
                                                                                               1e-6), np.nan)
            ims = [(z['input__rgb'], None), (z['input__pred'], 'dep'), (z[f'{args.run}__rgb'], None),
                   (z[f'{args.run}__pred'], 'dep'), (np.where(z['input__valid'], ref, np.nan), 'dep'), (e_in - e_rs, 'err')]
            for j, (im, kind) in enumerate(ims):
                ax = axes[i, j]
                if kind == 'dep':
                    ax.imshow(im, cmap='magma_r', vmin=lo, vmax=hi)
                elif kind == 'err':
                    ax.imshow(im, cmap='RdBu', vmin=-0.3, vmax=0.3)  # blue = restoration reduced the error
                else:
                    ax.imshow(im)
                ax.set_xticks([]), ax.set_yticks([])
                if i == 0:
                    ax.set_title(titles[j], fontsize=9, color=INK)
            axes[i, 0].set_ylabel(osp.basename(p)[:-4], fontsize=8, color=INK2)
        fig.tight_layout()
        fig.savefig(osp.join(args.dir, 'fig_qualitative.png'), dpi=110)
        plt.close(fig)

    lines += ['Figures: `fig_depth_by_task.png`, `fig_psnr_vs_depth.png`, `fig_qualitative.png` '
              '(last column: rel. error reduction, blue = restoration helped).', '']
    out = osp.join(args.dir, 'summary.md')
    with open(out, 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
