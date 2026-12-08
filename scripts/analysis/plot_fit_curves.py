"""Train vs val curves for the all-in-one ConvIR baseline: over/underfitting check (CPU only).

Two kinds of curve:
  A. training loss as logged (l_pix every 100 iters): raw net, train-mode BN, random 256x256 augmented crops, summed
     over the 3 output scales. Shows optimisation progress only; NOT comparable to an eval number.
  B-D. the actual fit check: for every saved checkpoint (EMA + raw BN, ema_rawbn_<it>), 193 *training* images
     (datasets/SurgClean_AllInOne/train_eval, val task mix) and the 193 val images, full size, same PWC-Net masked
     protocol. Masked L1 (= full-scale training-loss term) and PSNR, mean over each run's clean images
     (not broken: out_mae <= 60; mask_frac >= 0.9).

Inputs: results/fit_{train,val}_convir_<it>/metrics_{train_eval,val}_all.csv, results/fit_{train,val}_identity/...
Usage:  python scripts/analysis/plot_fit_curves.py [--out results/analysis_convir]
"""
import argparse
import glob
import os
import re
import sys
from os import path as osp

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, osp.dirname(__file__))
from analyze_test_results import REPO  # noqa: E402
from compare_runs import load  # noqa: E402

EXP = osp.join(REPO, 'experiments', 'allinone_convir_baseline')
SPLITS = {'train': ('fit_train', 'train_eval_all', '#2a6fdb'), 'val': ('fit_val', 'val_all', '#d1495b')}


def parse_train_log():
    log = sorted(glob.glob(osp.join(EXP, 'train_*.log')))[-1]
    it, loss = [], []
    for line in open(log):
        m = re.search(r'iter:\s*([\d,]+).*l_pix: ([\d.e+-]+)', line)
        if m:
            it.append(int(m.group(1).replace(',', '')))
            loss.append(float(m.group(2)))
    return np.array(it), np.array(loss)


def ema_smooth(x, alpha):
    out, s = np.empty_like(x), x[0]
    for i, v in enumerate(x):
        s = alpha * s + (1 - alpha) * v
        out[i] = s
    return out


def summarise(rows, min_mask):
    names = sorted(rows)
    br = np.array([rows[n]['broken'] for n in names])
    mf = np.array([rows[n]['mask_frac'] for n in names])
    ps = np.array([rows[n]['psnr'] for n in names])
    clean = (~br) & (mf >= min_mask) & np.isfinite(ps)
    return dict(broken=int(br.sum()), n=int(clean.sum()),
                **{m: float(np.mean([rows[n][m] for n, c in zip(names, clean) if c])) for m in ['l1', 'psnr', 'lpips']})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=osp.join(REPO, 'results', 'analysis_convir'))
    ap.add_argument('--min_mask', type=float, default=0.9)
    ap.add_argument('--broken_mae', type=float, default=60.0)
    ap.add_argument('--selected', type=int, default=70000)
    args = ap.parse_args()

    iters = sorted(int(re.search(r'_(\d+)$', d).group(1))
                   for d in glob.glob(osp.join(REPO, 'results', 'fit_val_convir_*')))
    S, ident = {}, {}
    for sp, (prefix, set_name, _) in SPLITS.items():
        ident[sp] = summarise(load(f'{prefix}_identity', args.broken_mae, set_name), args.min_mask)
        S[sp] = {it: summarise(load(f'{prefix}_convir_{it}', args.broken_mae, set_name), args.min_mask)
                 for it in iters}
    x = np.array(iters) / 1000

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    # A: training loss as logged
    ax = axes[0, 0]
    ti, tl = parse_train_log()
    ax.plot(ti / 1000, tl, color='#9bb7e0', lw=0.4, alpha=0.6, label='l_pix (every 100 iters, batch of 2 crops)')
    ax.plot(ti / 1000, ema_smooth(tl, 0.98), color='#2a6fdb', lw=2, label='smoothed (EMA, ~5k-iter window)')
    ax.set_yscale('log')
    ax.set_title('A. Training loss as logged (raw net, train-mode BN, 256² crops, sum of 3 scales)\n'
                 'optimisation progress only: not comparable to B–D', fontsize=10)
    ax.set_ylabel('l_pix (log scale)')
    # B, C: eval-protocol L1 / PSNR on train subset vs val
    for ax, m, lab in [(axes[0, 1], 'l1', 'masked L1 (↓)'), (axes[1, 0], 'psnr', 'PSNR dB (↑)')]:
        for sp, (_, _, col) in SPLITS.items():
            ax.plot(x, [S[sp][it][m] for it in iters], '-o', ms=4, color=col, label=f'{sp} (193 imgs)')
            ax.axhline(ident[sp][m], color=col, ls=':', lw=1.2, label=f'{sp}: input vs GT (do nothing)')
        ax.set_title(f'{"B" if m == "l1" else "C"}. {lab}, same weights (EMA) & protocol on train vs val images\n'
                     'mean over clean images (not broken, mask ≥ 0.9)', fontsize=10)
        ax.set_ylabel(lab)
    # D: generalisation gap
    ax = axes[1, 1]
    gap_l1 = [S['val'][it]['l1'] - S['train'][it]['l1'] for it in iters]
    gap_ps = [S['train'][it]['psnr'] - S['val'][it]['psnr'] for it in iters]
    id_ps = ident['train']['psnr'] - ident['val']['psnr']
    ax.plot(x, gap_ps, '-o', ms=4, color='k', label='PSNR gap: train − val (dB)')
    ax.axhline(id_ps, color='k', ls=':', lw=1.2, label=f'same gap for the input itself ({id_ps:+.2f} dB)')
    ax.set_title('D. Generalisation gap (a gap growing above the input\'s own gap = overfitting)', fontsize=10)
    ax.set_ylabel('dB')
    ax2 = ax.twinx()
    ax2.plot(x, gap_l1, '-s', ms=3, color='#7b5ea7', alpha=0.7, label='L1 gap: val − train')
    ax2.set_ylabel('L1 gap', color='#7b5ea7')
    h1, l1_ = ax.get_legend_handles_labels()
    h2, l2_ = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1_ + l2_, frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.axvline(args.selected / 1000, color='#e07b20', ls='--', lw=1)
        for it in iters:
            if S['val'][it]['broken'] or S['train'][it]['broken']:
                ax.axvspan(it / 1000 - 4, it / 1000 + 4, color='red', alpha=0.07, lw=0)
        ax.set_xlabel('iteration (k)   orange = selected 70k; red band = checkpoint with broken outputs')
        ax.spines[['top']].set_visible(False)
        if ax is not axes[1, 1]:
            ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    os.makedirs(args.out, exist_ok=True)
    fig.savefig(osp.join(args.out, 'fig_fit_curves.png'), dpi=130)
    plt.close(fig)

    L = ['# ConvIR all-in-one: train vs val fit curves', '',
         'Generated by `scripts/analysis/plot_fit_curves.py`; figure `fig_fit_curves.png`. Same weights (EMA + raw BN) '
         'and protocol (full-size, PWC-Net masked) on 193 training images (val task mix) and the 193 val images. '
         'Means over each run\'s clean images.', '',
         '| iter | train L1 | val L1 | train PSNR | val PSNR | PSNR gap (train−val) | broken train/val | clean n train/val |',
         '|---|---|---|---|---|---|---|---|']
    for lab, a, b in [('input (identity)', ident['train'], ident['val'])] + \
            [(f'{it // 1000}k', S['train'][it], S['val'][it]) for it in iters]:
        L.append(f'| {lab} | {a["l1"]:.4f} | {b["l1"]:.4f} | {a["psnr"]:.2f} | {b["psnr"]:.2f} | '
                 f'{a["psnr"] - b["psnr"]:+.2f} | {a["broken"]}/{b["broken"]} | {a["n"]}/{b["n"]} |')
    with open(osp.join(args.out, 'fit_curves.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
