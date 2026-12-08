"""Analyse all-in-one test runs: summary tables, figures and image grids (PNG + Markdown, no display needed).

Reads results/test_allinone_<run>/metrics_test_all.csv written by SRModel in test mode (img, mask_frac, psnr, ssim,
lpips; each method scored with its own PWC-Net warp + mask, as in the paper) and the saved outputs in
results/test_allinone_<run>/visualization/test_all/.

Usage (login node, CPU only):
    python scripts/analysis/analyze_test_results.py [--out results/analysis_convir]
"""
import argparse
import csv
import json
import os
import re
from os import path as osp

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

REPO = osp.abspath(osp.join(osp.dirname(__file__), osp.pardir, osp.pardir))
RUNS = {  # label -> results dir name
    'Identity (input)': 'test_allinone_identity',
    'ConvIR 200k': 'test_allinone_convir_baseline',
    'ConvIR 140k': 'test_allinone_convir_140k',
}
ID = 'Identity (input)'
MODELS = ['ConvIR 200k', 'ConvIR 140k']
TASKS = ['defog', 'desmoke', 'desplash']
METRICS = ['psnr', 'ssim', 'lpips']
COLORS = {'Identity (input)': '#8a8a8a', 'ConvIR 200k': '#2a6fdb', 'ConvIR 140k': '#e07b20'}
TASK_COLORS = {'defog': '#2a9d8f', 'desmoke': '#7b5ea7', 'desplash': '#d1495b'}
TRAIN_LOG_GLOB = 'experiments/allinone_convir_baseline'
TEST_DIR = 'datasets/SurgClean_AllInOne/test'


def load_runs():
    data = {}
    for label, d in RUNS.items():
        with open(osp.join(REPO, 'results', d, 'metrics_test_all.csv')) as f:
            data[label] = {r['img']: {k: (v if k == 'img' else float(v)) for k, v in r.items()} for r in csv.DictReader(f)}
    names = sorted(data[ID])
    for label in RUNS:
        assert sorted(data[label]) == names, f'{label} has a different image list'
    return data, names


def arr(data, label, names, key):
    return np.array([data[label][n][key] for n in names], dtype=np.float64)


def output_mae(n, run):
    """Mean abs difference (0-255) between a saved output and its input: large = the model destroyed the image."""
    a = cv2.imread(osp.join(REPO, TEST_DIR, 'input', f'{n}.jpg')).astype(np.float32)
    b = cv2.imread(osp.join(REPO, 'results', run, 'visualization', 'test_all', f'{n}_{run}.png')).astype(np.float32)
    return float(np.abs(a - b).mean())


def add_failure_flags(data, names, threshold):
    from concurrent.futures import ThreadPoolExecutor
    for label in MODELS:
        with ThreadPoolExecutor(16) as ex:
            maes = list(ex.map(lambda n: output_mae(n, RUNS[label]), names))
        for n, m in zip(names, maes):
            data[label][n]['out_mae'] = m
            data[label][n]['broken'] = float(m > threshold)
    for n in names:
        data[ID][n]['out_mae'] = 0.0
        data[ID][n]['broken'] = 0.0


def finite_mean(x):
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else float('nan')


def check_logged_means(data, names, tasks):
    """The per-image CSV must reproduce the means printed in each test log."""
    for label, d in RUNS.items():
        log = [f for f in os.listdir(osp.join(REPO, 'results', d)) if f.endswith('.log')][0]
        text = open(osp.join(REPO, 'results', d, log)).read()
        for t in ['all'] + TASKS:
            block = text.split(f'Validation test_{t}\n')[1]
            for m in METRICS:
                logged = float(re.search(rf'# {m}: ([\w.\-]+)', block).group(1))
                sel = tasks == t if t != 'all' else np.ones(len(names), bool)
                ours = finite_mean(arr(data, label, names, m)[sel])
                assert abs(logged - ours) < 1e-3, (label, t, m, logged, ours)


def summary_tables(data, names, tasks, common):
    """{view: {task: {label: {metric: mean, 'n': count}}}}"""
    out = {}
    for view, base in [('all', np.ones(len(names), bool)), ('common', common)]:
        out[view] = {}
        for t in ['all'] + TASKS:
            sel = base & ((tasks == t) if t != 'all' else True)
            out[view][t] = {}
            for label in RUNS:
                row = {m: finite_mean(arr(data, label, names, m)[sel]) for m in METRICS}
                row['n'] = int((sel & np.isfinite(arr(data, label, names, 'psnr'))).sum())
                out[view][t][label] = row
    return out


def win_rates(data, names, tasks, common):
    out = {}
    for label in MODELS:
        out[label] = {}
        for t in ['all'] + TASKS:
            sel = common & ((tasks == t) if t != 'all' else True)
            dp = arr(data, label, names, 'psnr')[sel] - arr(data, ID, names, 'psnr')[sel]
            dl = arr(data, label, names, 'lpips')[sel] - arr(data, ID, names, 'lpips')[sel]
            ds = arr(data, label, names, 'ssim')[sel] - arr(data, ID, names, 'ssim')[sel]
            out[label][t] = dict(n=int(sel.sum()), psnr_gain_median=float(np.median(dp)), psnr_win=float((dp > 0).mean()),
                                 ssim_win=float((ds > 0).mean()), lpips_win=float((dl < 0).mean()))
    return out


def parse_val_curve():
    log_dir = osp.join(REPO, TRAIN_LOG_GLOB)
    log = sorted(f for f in os.listdir(log_dir) if f.startswith('train_') and f.endswith('.log'))[-1]
    text = open(osp.join(log_dir, log)).read()
    curve = {t: {'iter': [], 'psnr': [], 'ssim': []} for t in TASKS}
    pat = re.compile(r'Validation val_(\w+)\n\s+# psnr: ([\w.\-]+)\s+Best: [\w.\-]+ @ (\d+) iter\n\s+# ssim: ([\w.\-]+)')
    # "Best @ iter" isn't the current iter; derive the current iter from the preceding training line instead.
    last_iter = None
    for line_block in re.split(r'(?=\n\S)', text):
        m_iter = re.search(r'iter:\s*([\d,]+)', line_block)
        if m_iter:
            last_iter = int(m_iter.group(1).replace(',', ''))
        m = pat.search(line_block.lstrip('\n'))
        if m and last_iter is not None:
            t = m.group(1)
            if last_iter in curve[t]['iter']:  # final re-validation at 200k is logged twice
                continue
            curve[t]['iter'].append(last_iter)
            curve[t]['psnr'].append(float(m.group(2)))
            curve[t]['ssim'].append(float(m.group(4)))
    return curve


# ---------------------------------------------------------------- figures
def fig_metrics_by_task(tables, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    labels = list(RUNS)
    groups = ['all'] + TASKS
    x = np.arange(len(groups))
    w = 0.27
    for row, view in enumerate(['all', 'common']):
        for col, m in enumerate(METRICS):
            ax = axes[row, col]
            for i, label in enumerate(labels):
                vals = [tables[view][g][label][m] for g in groups]
                bars = ax.bar(x + (i - 1) * w, vals, w, label=label, color=COLORS[label])
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.2f}' if m == 'psnr' else f'{v:.3f}', ha='center',
                            va='bottom', fontsize=7)
            ns = [tables[view][g][ID]['n'] for g in groups]
            ax.set_xticks(x, [f'{g}\n(n={n})' for g, n in zip(groups, ns)])
            lo = min(tables[view][g][lab][m] for g in groups for lab in labels)
            hi = max(tables[view][g][lab][m] for g in groups for lab in labels)
            ax.set_ylim(lo - (hi - lo) * 0.4, hi + (hi - lo) * 0.25)
            arrow = '↓ lower is better' if m == 'lpips' else '↑ higher is better'
            title = 'all finite images' if view == 'all' else 'common subset (mask ≥ 0.9 for every method)'
            ax.set_title(f'{m.upper()} ({arrow})\n{title}', fontsize=10)
            ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle('All-in-one ConvIR vs doing nothing, SurgClean test (own PWC-Net mask per method, as in the paper)')
    fig.tight_layout()
    fig.savefig(osp.join(out, 'fig_metrics_by_task.png'), dpi=130)
    plt.close(fig)


def fig_gain_scatter(data, names, tasks, common, out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    for row, m in enumerate(['psnr', 'lpips']):
        for col, label in enumerate(MODELS):
            ax = axes[row, col]
            xi, yi = arr(data, ID, names, m), arr(data, label, names, m)
            for t in TASKS:
                sel = common & (tasks == t)
                ax.scatter(xi[sel], yi[sel], s=10, alpha=0.6, color=TASK_COLORS[t], label=f'{t} (n={sel.sum()})')
            lo, hi = np.nanmin(np.r_[xi[common], yi[common]]), np.nanmax(np.r_[xi[common], yi[common]])
            ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
            better = 'above' if m == 'psnr' else 'below'
            ax.set_title(f'{m.upper()} per image: {label} vs input\n(points {better} the line = model better)',
                         fontsize=10)
            ax.set_xlabel(f'input {m.upper()}')
            ax.set_ylabel(f'{label} {m.upper()}')
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle('Per-image comparison against the unprocessed input (common subset)')
    fig.tight_layout()
    fig.savefig(osp.join(out, 'fig_gain_scatter.png'), dpi=130)
    plt.close(fig)


def fig_mask_vs_psnr(data, names, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True, sharex=True)
    for ax, label in zip(axes, RUNS):
        mf = arr(data, label, names, 'mask_frac')
        p = arr(data, label, names, 'psnr')
        br = arr(data, label, names, 'broken') > 0
        fin = np.isfinite(p)
        cap = 60
        ax.scatter(mf[fin & ~br], p[fin & ~br], s=8, alpha=0.5, color=COLORS[label], label='normal output')
        ax.scatter(mf[fin & br], p[fin & br], s=30, facecolors='none', edgecolors='red',
                   label=f'broken output, finite PSNR ({(fin & br).sum()})')
        ax.scatter(mf[~fin], np.full((~fin).sum(), cap), marker='x', color='red', s=40,
                   label=f'PSNR = inf ({(~fin).sum()}), drawn at {cap}')
        ax.axvline(0.5, color='k', ls=':', lw=1)
        ax.set_xlim(-0.03, 1.03)
        ax.set_title(f'{label}: {(mf < 0.5).sum()} images with mask < 0.5, {br.sum()} broken outputs', fontsize=10)
        ax.set_xlabel('fraction of pixels PWC-Net marks valid (mask_frac)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=True, fontsize=8, loc='upper center')
    axes[0].set_ylabel('PSNR (dB)')
    fig.suptitle('Broken outputs get tiny PWC-Net masks and are scored as near-perfect (PSNR 35-50 dB or inf)')
    fig.tight_layout()
    fig.savefig(osp.join(out, 'fig_mask_vs_psnr.png'), dpi=130)
    plt.close(fig)


def fig_val_curve(curve, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, m in zip(axes, ['psnr', 'ssim']):
        for t in TASKS:
            it = np.array(curve[t]['iter']) / 1000
            v = np.array(curve[t][m])
            fin = np.isfinite(v)
            ax.plot(it[fin], v[fin], '-o', ms=3, color=TASK_COLORS[t], label=f'val_{t}')
            if (~fin).any():
                ax.scatter(it[~fin], np.full((~fin).sum(), np.nanmax(v[fin]) + 0.3 if m == 'psnr' else 1.0),
                           marker='x', color=TASK_COLORS[t], s=50)
        if m == 'ssim':
            ax.set_ylim(0.6, 1.0)
        ax.set_xlabel('iteration (k)')
        ax.set_title(f'validation {m.upper()} during training (× = inf, i.e. a fully masked image)', fontsize=10)
        ax.axvline(140, color='#e07b20', ls=':', lw=1)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(osp.join(out, 'fig_val_curve.png'), dpi=130)
    plt.close(fig)


def load_img(p, width):
    img = cv2.imread(p, cv2.IMREAD_COLOR)
    assert img is not None, p
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
    return img[:, :, ::-1]


def image_grid(data, names_sel, title, path, width=360):
    cols = ['input', 'ConvIR 200k', 'ConvIR 140k', 'GT (adjacent clean frame)']
    fig, axes = plt.subplots(len(names_sel), 4, figsize=(16, 3.3 * len(names_sel)), squeeze=False)
    for r, n in enumerate(names_sel):
        paths = [osp.join(REPO, TEST_DIR, 'input', f'{n}.jpg')]
        paths += [osp.join(REPO, 'results', RUNS[lab], 'visualization', 'test_all', f'{n}_{RUNS[lab]}.png')
                  for lab in MODELS]
        paths.append(osp.join(REPO, TEST_DIR, 'gt', f'{n}.jpg'))
        runs = [ID] + MODELS + [None]
        for c, (p, lab) in enumerate(zip(paths, runs)):
            ax = axes[r, c]
            ax.imshow(load_img(p, width))
            ax.set_xticks([])
            ax.set_yticks([])
            if lab is not None:
                d = data[lab][n]
                ax.set_title(f'{cols[c]}  PSNR {d["psnr"]:.2f}  LPIPS {d["lpips"]:.3f}  mask {d["mask_frac"]:.2f}',
                             fontsize=8)
            else:
                ax.set_title(cols[c], fontsize=8)
            if c == 0:
                ax.set_ylabel(n, fontsize=9)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- markdown
def md_table(tables, view):
    lines = ['| task | n | method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |', '|---|---|---|---|---|---|']
    for t in ['all'] + TASKS:
        for label in RUNS:
            r = tables[view][t][label]
            lines.append(f'| {t} | {r["n"]} | {label} | {r["psnr"]:.2f} | {r["ssim"]:.4f} | {r["lpips"]:.4f} |')
    return '\n'.join(lines)


def write_summary(out, tables, wins, low, n_common, n_total, broken, data, thr):
    wl = ['| model | task | n | median ΔPSNR vs input | % imgs PSNR better | % SSIM better | % LPIPS better |',
          '|---|---|---|---|---|---|---|']
    for label in MODELS:
        for t in ['all'] + TASKS:
            w = wins[label][t]
            wl.append(f'| {label} | {t} | {w["n"]} | {w["psnr_gain_median"]:+.2f} dB | {100 * w["psnr_win"]:.0f}% | '
                      f'{100 * w["ssim_win"]:.0f}% | {100 * w["lpips_win"]:.0f}% |')
    lowl = ['| method | image | mask_frac | PSNR | SSIM |', '|---|---|---|---|---|']
    for label, rows in low.items():
        for n, mf, p, s in rows:
            lowl.append(f'| {label} | {n} | {mf:.3f} | {p:.2f} | {s:.3f} |')
    bl = ['| model | defog | desmoke | desplash | total | images |', '|---|---|---|---|---|---|']
    for lab in MODELS:
        c = {t: sum(1 for n in broken[lab] if n.startswith(t)) for t in TASKS}
        sc = ', '.join(f'{n} (PSNR {data[lab][n]["psnr"]:.1f}, mask {data[lab][n]["mask_frac"]:.2f})'
                       for n in broken[lab])
        bl.append(f'| {lab} | {c["defog"]} | {c["desmoke"]} | {c["desplash"]} | {len(broken[lab])} | {sc} |')
    text = f"""# All-in-one ConvIR: test-set analysis

Generated by `scripts/analysis/analyze_test_results.py`. Runs: identity (input passed through unchanged),
ConvIR EMA weights at 200k (`net_g_latest`) and at 140k (best val). Protocol as in the paper: PWC-Net warps the GT
onto **each method's output**, and metrics are computed on the valid mask only.

## 0. Catastrophic failures (read this first)
Some outputs are destroyed: blown-out white with stripes, or noise. That is detected as mean |output - input| > {thr:g}
(0-255). PWC-Net cannot match such an output to the GT, so its mask is ~0, and **the metric then scores it as
near-perfect** (PSNR 35-50 dB or inf, SSIM ~1). The logged means therefore *reward* these failures. This is what
makes 140k look better than 200k, and what causes the validation spikes at 140k and 180k.

{chr(10).join(bl)}

See `grids/broken_200k.png` and `grids/broken_140k.png`.

## 1. Means over all images with finite metrics (what the test logs report)
{md_table(tables, 'all')}

## 2. Common subset: images where every method has mask ≥ 0.9 and no broken output ({n_common} of {n_total})
Same protocol, but every method is scored on the same images, and images with collapsed alignment or broken outputs are
left out.

{md_table(tables, 'common')}

## 3. Per-image win rate vs the unprocessed input (common subset)
{chr(10).join(wl)}

## 4. Images with mask < 0.5 (scores inflated: few or no pixels compared)
{chr(10).join(lowl)}

## Figures
- `fig_metrics_by_task.png`: means per task (top: all images, bottom: common subset)
- `fig_gain_scatter.png`: per-image PSNR / LPIPS of ConvIR vs input
- `fig_mask_vs_psnr.png`: mask coverage vs PSNR, showing the inflation
- `fig_val_curve.png`: validation curve from the training log
- `grids/*.png`: input | ConvIR 200k | ConvIR 140k | GT (raw, not warped) for best gains, worst losses, broken
  outputs (per checkpoint) and Desplash

## Caveats / limitations
- **Per-method masks.** Each method gets its own warp and mask, so methods are compared on different pixels. An output
  PWC-Net cannot match gets a small mask and an inflated score (inf when the mask is empty). This is the authors'
  protocol and is kept for comparability with the paper; section 2 is the sanity view.
- The test set excludes 136 official pairs whose gt/input sizes differ (Defog 9, Desmoke 122, Desplash 5), so these
  are not exactly the paper's test numbers.
- Desplash has only 23 test images; its means are noisy.
"""
    with open(osp.join(out, 'summary.md'), 'w') as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=osp.join(REPO, 'results', 'analysis_convir'))
    ap.add_argument('--common_min_mask', type=float, default=0.9)
    ap.add_argument('--grid_rows', type=int, default=6)
    ap.add_argument('--broken_mae', type=float, default=60.0,
                    help='output vs input mean abs diff (0-255) above which an output counts as broken')
    args = ap.parse_args()
    os.makedirs(osp.join(args.out, 'grids'), exist_ok=True)

    data, names = load_runs()
    tasks = np.array([n.split('_')[0] for n in names])
    check_logged_means(data, names, tasks)
    add_failure_flags(data, names, args.broken_mae)

    common = np.ones(len(names), bool)
    for label in RUNS:
        common &= arr(data, label, names, 'mask_frac') >= args.common_min_mask
        common &= np.isfinite(arr(data, label, names, 'psnr'))
        common &= arr(data, label, names, 'broken') == 0
    tables = summary_tables(data, names, tasks, common)
    wins = win_rates(data, names, tasks, common)
    curve = parse_val_curve()
    low = {}
    for label in RUNS:
        mf = arr(data, label, names, 'mask_frac')
        low[label] = [(n, mf[i], data[label][n]['psnr'], data[label][n]['ssim']) for i, n in enumerate(names)
                      if mf[i] < 0.5]

    fig_metrics_by_task(tables, args.out)
    fig_gain_scatter(data, names, tasks, common, args.out)
    fig_mask_vs_psnr(data, names, args.out)
    fig_val_curve(curve, args.out)

    # image grids (200k is the reported model; rank by its PSNR gain over the input on the common subset)
    gain = arr(data, 'ConvIR 200k', names, 'psnr') - arr(data, ID, names, 'psnr')
    idx = np.where(common)[0]
    order = idx[np.argsort(gain[idx])]
    k = args.grid_rows
    image_grid(data, [names[i] for i in order[::-1][:k]], 'Largest PSNR gain of ConvIR 200k over the input',
               osp.join(args.out, 'grids', 'best_gain.png'))
    image_grid(data, [names[i] for i in order[:k]], 'Largest PSNR loss of ConvIR 200k vs the input',
               osp.join(args.out, 'grids', 'worst_loss.png'))
    for label, fname in [('ConvIR 200k', 'broken_200k.png'), ('ConvIR 140k', 'broken_140k.png')]:
        br = [n for n in names if data[label][n]['broken']]
        br = sorted(br, key=lambda n: -data[label][n]['out_mae'])[:k]
        image_grid(data, br, f'{label}: broken outputs (largest difference from the input first)',
                   osp.join(args.out, 'grids', fname))
    ds = [n for n in names if n.startswith('desplash')]
    ds = sorted(ds, key=lambda n: data['ConvIR 200k'][n]['psnr'] - data[ID][n]['psnr'])
    pick = ds[:k // 2] + ds[-(k - k // 2):]
    image_grid(data, pick, 'Desplash: 3 worst and 3 best ConvIR 200k PSNR changes vs input',
               osp.join(args.out, 'grids', 'desplash.png'))

    broken = {lab: sorted((n for n in names if data[lab][n]['broken']), key=lambda n: -data[lab][n]['out_mae'])
              for lab in MODELS}
    write_summary(args.out, tables, wins, low, int(common.sum()), len(names), broken, data, args.broken_mae)

    # numbers only (no images) for the web report
    per_image = [{'img': n, 'task': t, **{f'{lab}|{m}': (data[lab][n][m] if np.isfinite(data[lab][n][m]) else None)
                                         for lab in RUNS for m in METRICS + ['mask_frac', 'broken', 'out_mae']}, 'common': bool(c)}
                 for n, t, c in zip(names, tasks, common)]
    with open(osp.join(args.out, 'data.json'), 'w') as f:
        json.dump({'tables': tables, 'wins': wins, 'val_curve': curve, 'per_image': per_image,
                   'low_mask': {k_: [list(map(lambda v: v if not isinstance(v, float) or np.isfinite(v) else None, r))
                                     for r in v] for k_, v in low.items()}}, f)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
