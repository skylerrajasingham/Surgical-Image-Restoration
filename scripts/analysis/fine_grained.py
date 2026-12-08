"""Fine-grained test breakdown (CPU): Defog / Desmoke by severity level, Desplash by splash type.

SurgClean ships the official test images regrouped under datasets/SurgClean/levels/<Task>/test/input/<group>/
(Level-1..4 for Defog/Desmoke; bile / blood / fat / tissue fluid for Desplash). The files are byte-identical to
<Task>/test/input/ with the same filenames, so this script only regroups the existing per-image metric CSVs
(no inference). AllInOne image names are <task>_<stem>.

Subsets follow scripts/analysis/compare_runs.py: clean = not broken (out_mae <= --broken_mae) and mask >= --min_mask;
common = clean for every run. All deltas are paired (run - first run, normally the identity) on the common subset,
with bootstrap 95% CIs and Wilcoxon signed-rank p. Optional --depth_run adds the Depth Anything 3 deltas
(results/depth_da3/metrics_{input,<run>}.csv, clean = both warps' mask >= --min_mask and not broken, as in
scripts/depth/summarize_depth.py).

Usage:
    python scripts/analysis/fine_grained.py Identity=test_allinone_identity \
        "ConvIR 200k"=test_allinone_convir_baseline "ConvIR 70k"=test_allinone_convir_selected_70000 \
        --depth_run test_allinone_convir_selected_70000
"""
import argparse
import csv
import glob
import os
import sys
from os import path as osp

import matplotlib
import numpy as np
from scipy.stats import wilcoxon

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, osp.dirname(__file__))
sys.path.insert(0, osp.join(osp.dirname(__file__), osp.pardir, 'depth'))
from analyze_test_results import REPO, TASKS  # noqa: E402
from compare_runs import fmean, load  # noqa: E402
from summarize_depth import boot_ci, style  # noqa: E402

LEVELS_DIR = osp.join(REPO, 'datasets', 'SurgClean', 'levels')
SPLITS_DIR = osp.join(REPO, 'datasets', 'SurgClean_AllInOne', 'splits')
MODEL_COLORS = ['#257de0', '#f47230', '#00b894', '#7b5ea7']  # fixed order, one per non-reference run
INK, INK2 = '#191919', '#666666'


def group_map():
    """{<task>_<stem>: group} over the whole official test set, plus {task: [groups in order]}."""
    gmap, order = {}, {}
    for task in TASKS:
        groups = sorted(d for d in os.listdir(osp.join(LEVELS_DIR, task.capitalize(), 'test', 'input')))
        order[task] = groups
        for g in groups:
            for f in os.listdir(osp.join(LEVELS_DIR, task.capitalize(), 'test', 'input', g)):
                key = f'{task}_{osp.splitext(f)[0]}'
                assert key not in gmap, f'{key} is in two groups'
                gmap[key] = g
    return gmap, order


def excluded(task):
    with open(osp.join(SPLITS_DIR, f'excluded_size_mismatch_test_{task}.txt')) as f:
        return {f'{task}_{osp.splitext(line.split()[0])[0]}' for line in f if line.strip()}


def paired(d):
    """mean, CI lo, CI hi, Wilcoxon p of a paired-difference vector."""
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan, np.nan, np.nan, np.nan
    lo, hi = boot_ci(d) if d.size > 1 else (np.nan, np.nan)
    p = wilcoxon(d).pvalue if d.size >= 6 and np.any(d != 0) else np.nan
    return float(d.mean()), float(lo), float(hi), float(p)


def fmt_d(m, lo, hi, nd=2):
    if not np.isfinite(m):
        return '–'
    ci = f' [{lo:+.{nd}f}, {hi:+.{nd}f}]' if np.isfinite(lo) else ''
    return f'{m:+.{nd}f}{ci}'


def fmt_p(p):
    return '–' if not np.isfinite(p) else (f'{p:.0e}' if p < 1e-3 else f'{p:.3f}')


def load_depth(run, img_rows, min_mask, broken_mae):
    """{img: (dAbsRel, dδ1)} on the depth clean subset (restored - input)."""
    def rd(name):
        with open(osp.join(REPO, 'results', 'depth_da3', f'metrics_{name}.csv')) as f:
            return {r['img']: r for r in csv.DictReader(f)}

    inp, rst = rd('input'), rd(run)
    out = {}
    for n in inp.keys() & rst.keys():
        vals = [float(inp[n][k]) for k in ('mask_frac', 'absrel', 'delta1')] + \
               [float(rst[n][k]) for k in ('mask_frac', 'absrel', 'delta1')]
        if not all(np.isfinite(vals)):
            continue
        if vals[0] >= min_mask and vals[3] >= min_mask and img_rows[n]['out_mae'] <= broken_mae:
            out[n] = (vals[4] - vals[1], vals[5] - vals[2])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='Label=results_dir; the first run is the reference (identity)')
    ap.add_argument('--min_mask', type=float, default=0.9)
    ap.add_argument('--broken_mae', type=float, default=60.0)
    ap.add_argument('--depth_run', default=None, help='results dir with depth CSVs in results/depth_da3/')
    ap.add_argument('--out', default=osp.join(REPO, 'results', 'analysis_convir'))
    args = ap.parse_args()

    runs = dict(r.split('=', 1) for r in args.runs)
    labels, ref = list(runs), list(runs)[0]
    models = labels[1:]
    data = {lab: load(d, args.broken_mae) for lab, d in runs.items()}
    names = sorted(data[ref])
    for lab in labels:
        assert sorted(data[lab]) == names, f'{lab}: different image list'
    gmap, order = group_map()

    # --- sanity: every test image in exactly one group; groups + exclusions = official test set
    missing = [n for n in names if n not in gmap]
    assert not missing, f'{len(missing)} test images have no group, e.g. {missing[:3]}'
    tasks = np.array([n.split('_')[0] for n in names])
    groups = np.array([gmap[n] for n in names])
    counts_lines = []
    for t in TASKS:
        exc = excluded(t)
        assert not (exc & set(names)), f'{t}: excluded images present in the test CSV'
        official = {k for k, g in gmap.items() if k.startswith(f'{t}_')}
        assert official == {n for n in names if n.startswith(f'{t}_')} | exc, f'{t}: groups != kept + excluded'
        parts = [f'{g} {int(((tasks == t) & (groups == g)).sum())}/{sum(1 for k in official if gmap[k] == g)}'
                 for g in order[t]]
        counts_lines.append(f'- **{t}**: ' + ', '.join(parts) + f' (kept/official; {len(exc)} size-mismatched '
                            f'pairs excluded)')

    def a(lab, k):
        return np.array([data[lab][n][k] for n in names], dtype=np.float64)

    clean = {lab: (a(lab, 'broken') == 0) & (a(lab, 'mask_frac') >= args.min_mask) & np.isfinite(a(lab, 'psnr'))
             for lab in labels}
    common = np.logical_and.reduce([clean[lab] for lab in labels])

    depth = None
    if args.depth_run:
        dlab = next((lab for lab, d in runs.items() if d == args.depth_run), args.depth_run)
        depth = load_depth(args.depth_run, data[dlab] if dlab in data else load(args.depth_run, args.broken_mae),
                           args.min_mask, args.broken_mae)

    # --- tables
    md = ['# Fine-grained test breakdown', '',
          'Runs: ' + ', '.join(f'**{lab}** = `results/{d}`' for lab, d in runs.items()), '',
          f'Group membership from `datasets/SurgClean/levels/` (byte-identical to the official test images). '
          f'Metrics on the **common subset** (clean for every run: not broken, out_mae ≤ {args.broken_mae:g}, '
          f'mask ≥ {args.min_mask}). Δ = run − {ref}, mean with bootstrap 95% CI; p = Wilcoxon signed-rank on '
          f'ΔPSNR (– if n < 6). Lower LPIPS is better.', '', '**Group sizes**', ''] + counts_lines + ['']
    csv_rows, fig = [], {}
    for t in TASKS:
        md += [f'## {t}', '',
               '| group | n (common/kept) | run | broken | PSNR | SSIM | LPIPS | ΔPSNR | p | ΔSSIM | ΔLPIPS | '
               '% PSNR up |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for g in order[t] + ['(all)']:
            sel = (tasks == t) & ((groups == g) if g != '(all)' else True)
            cm = sel & common
            for lab in labels:
                row = (f'| {g if lab == ref else ""} | {f"{int(cm.sum())}/{int(sel.sum())}" if lab == ref else ""} | '
                       f'{lab} | {int((sel & (a(lab, "broken") > 0)).sum())} | {fmean(a(lab, "psnr")[cm]):.2f} | '
                       f'{fmean(a(lab, "ssim")[cm]):.4f} | {fmean(a(lab, "lpips")[cm]):.4f} | ')
                if lab == ref:
                    row += '– | – | – | – | – |'
                else:
                    dp = a(lab, 'psnr')[cm] - a(ref, 'psnr')[cm]
                    ds = a(lab, 'ssim')[cm] - a(ref, 'ssim')[cm]
                    dl = a(lab, 'lpips')[cm] - a(ref, 'lpips')[cm]
                    sp, ss, sl = paired(dp), paired(ds), paired(dl)
                    row += (f'{fmt_d(*sp[:3])} | {fmt_p(sp[3])} | {fmt_d(*ss[:3], nd=3)} | {fmt_d(*sl[:3], nd=3)} | '
                            f'{100 * (dp > 0).mean():.0f}% |' if cm.any() else '– | – | – | – | – |')
                    if g != '(all)':
                        fig[(t, g, lab)] = (sp, sl)
                md.append(row)
        md.append('')

        if depth is not None:
            md += [f'**{t}, depth ({args.depth_run} vs input, DA3 clean subset)**', '',
                   '| group | n | ΔAbsRel | p | Δδ1 | % AbsRel better |', '|---|---|---|---|---|---|']
            for g in order[t] + ['(all)']:
                ks = [n for n in names if n.startswith(f'{t}_') and n in depth and (g == '(all)' or gmap[n] == g)]
                d = np.array([depth[n] for n in ks]).reshape(-1, 2)
                sa, s1 = paired(d[:, 0]), paired(d[:, 1])
                md.append(f'| {g} | {len(ks)} | {fmt_d(*sa[:3], nd=4)} | {fmt_p(sa[3])} | {fmt_d(*s1[:3], nd=3)} | '
                          + (f'{100 * (d[:, 0] < 0).mean():.0f}% |' if len(ks) else '– |'))
                if g != '(all)':
                    fig[(t, g, 'depth')] = sa
            md.append('')

    md += ['Desplash groups have only 4–7 common images each: treat their means as anecdotal (CIs are wide and Wilcoxon is '
           'not computed for n < 6).', '']

    # --- per-image CSV
    for i, n in enumerate(names):
        r = {'img': n, 'task': tasks[i], 'group': groups[i], 'common': int(common[i])}
        for lab in labels:
            for k in ('mask_frac', 'out_mae', 'psnr', 'ssim', 'lpips'):
                r[f'{lab}:{k}'] = data[lab][n][k]
        if depth is not None:
            r['depth_clean'] = int(n in depth)
            r['d_absrel'], r['d_delta1'] = depth.get(n, (np.nan, np.nan))
        csv_rows.append(r)
    os.makedirs(args.out, exist_ok=True)
    with open(osp.join(args.out, 'fine_grained.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)

    # --- figure: rows = ΔPSNR, ΔLPIPS (, ΔAbsRel); cols = tasks
    rows = [('ΔPSNR vs input (dB) ↑', 0), ('ΔLPIPS vs input ↓', 1)] + ([('ΔAbsRel vs input (depth) ↓', 2)]
                                                                       if depth is not None else [])
    f, axes = plt.subplots(len(rows), 3, figsize=(13, 3.1 * len(rows)),
                           gridspec_kw={'width_ratios': [len(order[t]) for t in TASKS]}, squeeze=False)
    for c, t in enumerate(TASKS):
        x = np.arange(len(order[t]))
        for r, (ylab, k) in enumerate(rows):
            ax = axes[r, c]
            style(ax)
            ax.axhline(0, color=INK2, lw=1)
            series = models if k < 2 else [args.depth_run]
            w = 0.7 / len(series)
            for j, lab in enumerate(series):
                st = [fig.get((t, g, lab if k < 2 else 'depth')) for g in order[t]]
                st = [(s[k] if k < 2 else s) if s is not None else (np.nan,) * 4 for s in st]
                m = np.array([s[0] for s in st])
                err = np.array([[s[0] - s[1], s[2] - s[0]] for s in st]).T
                col = MODEL_COLORS[j] if k < 2 else MODEL_COLORS[models.index(dlab)] if dlab in models else INK
                ax.bar(x + (j - (len(series) - 1) / 2) * w, m, w - 0.02, color=col, label=lab if k < 2 else dlab,
                       yerr=err, error_kw={'ecolor': INK, 'lw': 1, 'capsize': 2})
            ax.set_xticks(x)
            ns = [int(((tasks == t) & (groups == g) & common).sum()) for g in order[t]]
            ax.set_xticklabels([f'{g}\nn={n}' for g, n in zip(order[t], ns)] if r == len(rows) - 1
                               else [''] * len(x), fontsize=8.5, color=INK2)
            if c == 0:
                ax.set_ylabel(ylab, color=INK, fontsize=9.5)
            if r == 0:
                ax.set_title(t, color=INK, fontsize=11, loc='left')
    axes[0, 0].legend(frameon=False, fontsize=9, loc='best')
    f.suptitle('Fine-grained gains over the degraded input (common subset; bars = mean, whiskers = 95% bootstrap CI;\n'
               'n = image-metric common subset, depth n in fine_grained.md)',
               color=INK, fontsize=11, x=0.01, ha='left')
    f.tight_layout()
    f.savefig(osp.join(args.out, 'fig_fine_grained.png'), dpi=150)

    text = '\n'.join(md) + '\n\n![fine-grained](fig_fine_grained.png)\n'
    with open(osp.join(args.out, 'fine_grained.md'), 'w') as fh:
        fh.write(text)
    print(text)


if __name__ == '__main__':
    main()
