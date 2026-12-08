"""Training stability vs validation from BasicSR train logs (CPU only).

Parses each log's training lines (l_pix, grad_norm, bn_var_max) and its in-training validation lines
("Clean subset val_<task>: ... psnr X"), and writes:
  results/analysis_convir/<name>.md       per-10k-window medians/maxima + macro val PSNR every val_freq
  results/analysis_convir/fig_<name>.png  macro val PSNR, grad_norm and bn_var_max vs iteration

The in-training val scores the EMA weights with BN at init (see bn_diagnostics.py), so use it for trends only; select
checkpoints with select_checkpoint.py on a val sweep.

Usage:
  python scripts/analysis/train_stability.py --name train_stability_v2 \
      "alpha=1"=experiments/allinone_convir_v2/train_allinone_convir_v2_<timestamp>.log "alpha=0.5"=... "alpha=0"=...
  (copies of the three v2 logs used in the report: report/results/train_logs/<exp>.log)
"""
import argparse
import re
from os import path as osp

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

REPO = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
TRAIN_RE = re.compile(r'iter:\s*([\d,]+).*?l_pix: (\S+).*?grad_norm: (\S+).*?bn_var_max: (\S+)')
ITER_RE = re.compile(r'iter:\s*([\d,]+)')
VAL_RE = re.compile(r'Clean subset val_(\w+): (\d+) broken.*?psnr (\S+),')


def parse(path):
    train, val, it = {}, {}, 0
    with open(path) as f:
        for line in f:
            m = TRAIN_RE.search(line)
            if m:
                it = int(m.group(1).replace(',', ''))
                train[it] = [float(x) for x in m.groups()[1:]]
                continue
            m = ITER_RE.search(line)
            if m:
                it = int(m.group(1).replace(',', ''))
            m = VAL_RE.search(line)
            if m:
                val.setdefault(it, {})[m.group(1)] = (float(m.group(3)), int(m.group(2)))
    val = {k: v for k, v in val.items() if len(v) == 3}
    return train, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='Label=train log path')
    ap.add_argument('--name', default='train_stability')
    ap.add_argument('--out', default=osp.join(REPO, 'results', 'analysis_convir'))
    ap.add_argument('--window', type=int, default=10000)
    args = ap.parse_args()
    runs = {r.rsplit('=', 1)[0]: parse(r.rsplit('=', 1)[1]) for r in args.runs}

    md = [f'# Training stability (`scripts/analysis/train_stability.py`)', '',
          'Per window: median l_pix, median / max grad_norm, max bn_var_max (largest BN running_var in the net). '
          'Val = in-training EMA val, clean-subset PSNR, macro = mean of the 3 task means (trend only).', '']
    for lab, (train, val) in runs.items():
        its = np.array(sorted(train))
        a = np.array([train[i] for i in its])
        md += [f'## {lab}', '', '| window | l_pix med | grad med | grad max | bn_var max | val macro at end |',
               '|---|---|---|---|---|---|']
        for lo in range(0, int(its.max()), args.window):
            sel = (its > lo) & (its <= lo + args.window)
            if not sel.any():
                continue
            v = val.get(lo + args.window)
            vm = f'{np.mean([x[0] for x in v.values()]):.2f}' if v else '–'
            md.append(f'| {lo // 1000}–{(lo + args.window) // 1000}k | {np.median(a[sel, 0]):.3f} | '
                      f'{np.median(a[sel, 1]):.2f} | {a[sel, 1].max():.3g} | {a[sel, 2].max():.3g} | {vm} |')
        md.append('')

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for lab, (train, val) in runs.items():
        vi = sorted(val)
        axes[0].plot(np.array(vi) / 1e3, [np.mean([x[0] for x in val[i].values()]) for i in vi], '-o', ms=3, label=lab)
        its = np.array(sorted(train))
        a = np.array([train[i] for i in its])
        # rolling max over 1k iters keeps spikes visible at this scale
        k = max(1, len(its) // 100)
        idx = np.arange(0, len(its) - k + 1, k)
        axes[1].plot(its[idx] / 1e3, [a[i:i + k, 1].max() for i in idx], lw=1, label=lab)
        axes[2].plot(its[idx] / 1e3, [a[i:i + k, 2].max() for i in idx], lw=1, label=lab)
    axes[0].set_ylabel('val macro PSNR (dB)')
    axes[1].set_ylabel('grad_norm (window max)')
    axes[2].set_ylabel('bn_var_max')
    for ax in axes[1:]:
        ax.set_yscale('log')
    axes[2].set_xlabel('iteration (k)')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(osp.join(args.out, f'fig_{args.name}.png'), dpi=130)
    md += [f'Figure: `fig_{args.name}.png`.', '']
    with open(osp.join(args.out, f'{args.name}.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
