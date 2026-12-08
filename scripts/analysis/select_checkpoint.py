"""Select the all-in-one ConvIR checkpoint on the *val* set by clean-subset metrics (CPU only).

Inputs: results/val_sweep_convir_<iter>/metrics_val_all.csv for every saved iteration (EMA weights + raw BN buffers,
options/test/allinone/val_convir_allinone_sweep.yml) and results/val_sweep_identity/metrics_val_all.csv.

Rule (fixed before looking at the numbers):
  selected   = among checkpoints with 0 broken val outputs, the highest clean-subset PSNR by --criterion:
               macro  (default) = unweighted mean of the per-task clean PSNRs, so every degradation counts equally
                                  (val is 67/116/10 Defog/Desmoke/Desplash, a pooled mean is mostly Desmoke);
               pooled           = mean over all val images (the rule used for the 70k ConvIR baseline)
  equivalent = the earliest checkpoint whose paired-bootstrap 95% CI of (PSNR - selected PSNR), over images clean for
               both, contains 0: "how many iterations are actually needed"
broken = mean |output - input| > 60 (0-255); clean = not broken and mask_frac >= 0.9 (as in compare_runs.py / SRModel).

Usage:
  python scripts/analysis/select_checkpoint.py [--out results/analysis_convir] [--prefix val_sweep_convir]
      [--criterion macro|pooled] [--name ckpt_selection]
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
from analyze_test_results import REPO, TASK_COLORS, TASKS  # noqa: E402
from compare_runs import load  # noqa: E402

SET = 'val_all'
N_VAL = 193


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=osp.join(REPO, 'results', 'analysis_convir'))
    ap.add_argument('--min_mask', type=float, default=0.9)
    ap.add_argument('--broken_mae', type=float, default=60.0)
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--prefix', default='val_sweep_convir', help='results/<prefix>_<iter>/ for every checkpoint')
    ap.add_argument('--identity', default='val_sweep_identity', help='results dir of the identity (input) run')
    ap.add_argument('--criterion', choices=['macro', 'pooled'], default='macro')
    ap.add_argument('--name', default='ckpt_selection', help='output basename (<name>.md, fig_<name>.png)')
    ap.add_argument('--n_val', type=int, default=N_VAL, help='expected number of val images (0 = no check)')
    args = ap.parse_args()

    dirs = glob.glob(osp.join(REPO, 'results', f'{args.prefix}_*'))
    iters = sorted(int(m.group(1)) for d in dirs if (m := re.search(r'_(\d+)$', d)))
    assert iters, f'no results/{args.prefix}_<iter> dirs'
    data = {it: load(f'{args.prefix}_{it}', args.broken_mae, SET) for it in iters}
    ident = load(args.identity, args.broken_mae, SET)
    names = sorted(ident)
    assert not args.n_val or len(names) == args.n_val, len(names)
    for it in iters:
        assert sorted(data[it]) == names, f'{it}: different image list'
    tasks = np.array([n.split('_')[0] for n in names])

    def a(rows, k):
        return np.array([rows[n][k] for n in names], dtype=np.float64)

    def clean(rows):
        return (a(rows, 'broken') == 0) & (a(rows, 'mask_frac') >= args.min_mask) & np.isfinite(a(rows, 'psnr'))

    stats = {}
    for it in [None] + iters:  # None = identity
        rows = ident if it is None else data[it]
        c = clean(rows)
        stats[it] = {}
        for t in ['all'] + TASKS:
            sel = np.ones(len(names), bool) if t == 'all' else tasks == t
            cc = c & sel
            stats[it][t] = dict(broken=int((sel & (a(rows, 'broken') > 0)).sum()), n=int(cc.sum()),
                                **{m: float(a(rows, m)[cc].mean()) if cc.any() else float('nan')
                                   for m in ['psnr', 'ssim', 'lpips']})
        stats[it]['macro'] = {m: float(np.mean([stats[it][t][m] for t in TASKS])) for m in ['psnr', 'ssim', 'lpips']}
        stats[it]['macro'].update(broken=stats[it]['all']['broken'], n=stats[it]['all']['n'])

    ok = [it for it in iters if stats[it]['all']['broken'] == 0]
    assert ok, 'every checkpoint has broken val outputs'
    key = 'macro' if args.criterion == 'macro' else 'all'
    best = max(ok, key=lambda it: stats[it][key]['psnr'])
    pooled_best = max(ok, key=lambda it: stats[it]['all']['psnr'])

    # paired bootstrap of PSNR difference vs the selected checkpoint, over images clean for both. For the macro
    # criterion the statistic is the mean of the per-task mean differences, resampled within each task (stratified).
    rng = np.random.default_rng(0)
    cb, pb = clean(data[best]), a(data[best], 'psnr')
    ci = {}
    for it in iters:
        both = cb & clean(data[it])
        diff = a(data[it], 'psnr') - pb
        groups = [diff[both & (tasks == t)] for t in TASKS] if key == 'macro' else [diff[both]]
        groups = [g for g in groups if g.size]
        point = float(np.mean([g.mean() for g in groups]))
        boots = np.mean([g[rng.integers(0, g.size, size=(args.n_boot, g.size))].mean(1) for g in groups], axis=0)
        ci[it] = (point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), int(both.sum()))
    equiv = min(it for it in ok if ci[it][1] <= 0 <= ci[it][2])

    # ---- markdown
    crit = ('macro = unweighted mean of the per-task clean PSNRs'
            if key == 'macro' else 'pooled clean PSNR over all val')
    L = ['# All-in-one: checkpoint selection on val (clean-subset metrics)', '',
         f'Generated by `scripts/analysis/select_checkpoint.py --prefix {args.prefix} --criterion {args.criterion}`. '
         f'Every saved checkpoint (`results/{args.prefix}_<iter>`) on the combined val set ({len(names)} images: '
         + ', '.join(f'{t} {int((tasks == t).sum())}' for t in TASKS) + '). Test was not used for selection.', '',
         f'broken = mean |output − input| > {args.broken_mae:g}; clean = not broken and mask ≥ {args.min_mask}. '
         'Means are over each run\'s own clean images.', '',
         f'**Rule:** among checkpoints with 0 broken val outputs, highest {crit} → **{best // 1000}k** '
         f'({stats[best][key]["psnr"]:.2f} dB; the pooled rule would pick {pooled_best // 1000}k). '
         f'**Earliest equivalent** (paired bootstrap 95% CI of ΔPSNR vs {best // 1000}k contains 0) → '
         f'**{equiv // 1000}k**.', '',
         f'| iter | broken (all/defog/desmoke/desplash) | clean n | PSNR | SSIM | LPIPS | macro PSNR | '
         f'ΔPSNR ({args.criterion}) vs selected [95% CI] (n paired) | defog PSNR | desmoke PSNR | desplash PSNR |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    s0 = stats[None]
    L.append(f'| identity | 0/0/0/0 | {s0["all"]["n"]} | {s0["all"]["psnr"]:.2f} | {s0["all"]["ssim"]:.4f} | '
             f'{s0["all"]["lpips"]:.4f} | {s0["macro"]["psnr"]:.2f} | – | {s0["defog"]["psnr"]:.2f} | '
             f'{s0["desmoke"]["psnr"]:.2f} | {s0["desplash"]["psnr"]:.2f} |')
    for it in iters:
        s = stats[it]
        br = '/'.join(str(s[t]['broken']) for t in ['all'] + TASKS)
        mark = ' **(selected)**' if it == best else (' **(earliest equiv.)**' if it == equiv else '')
        m, lo, hi, n = ci[it]
        L.append(f'| {it // 1000}k{mark} | {br} | {s["all"]["n"]} | {s["all"]["psnr"]:.2f} | {s["all"]["ssim"]:.4f} | '
                 f'{s["all"]["lpips"]:.4f} | {s["macro"]["psnr"]:.2f} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] ({n}) | '
                 f'{s["defog"]["psnr"]:.2f} | '
                 f'{s["desmoke"]["psnr"]:.2f} | {s["desplash"]["psnr"]:.2f} |')
    L += ['', f'Caveats: {len(names)} val images (Desplash only {int((tasks == "desplash").sum())}), so differences '
          'of ~0.1 dB are within noise, and the macro score inherits the wide Desplash CI; '
          'per-method PWC-Net masks as in the paper.', '']
    os.makedirs(args.out, exist_ok=True)
    with open(osp.join(args.out, f'{args.name}.md'), 'w') as f:
        f.write('\n'.join(L))

    # ---- figure
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    x = np.array(iters) / 1000
    for ax, m in zip(axes[:2], ['psnr', 'lpips']):
        for t in ['all', 'macro'] + TASKS:
            col = {'all': 'k', 'macro': '#888888'}.get(t) or TASK_COLORS[t]
            ax.plot(x, [stats[it][t][m] for it in iters], '-o', ms=3, color=col, label=f'{t} (clean)')
            ax.axhline(stats[None][t][m], color=col, ls=':', lw=1)
        arrow = '↓ lower is better' if m == 'lpips' else '↑ higher is better'
        ax.set_title(f'val clean-subset {m.upper()} ({arrow}); dotted = identity', fontsize=10)
    ax = axes[2]
    bottom = np.zeros(len(iters))
    for t in TASKS:
        v = np.array([stats[it][t]['broken'] for it in iters])
        ax.bar(x, v, 6, bottom=bottom, color=TASK_COLORS[t], label=t)
        bottom += v
    ax.set_title('broken val outputs per checkpoint', fontsize=10)
    for ax in axes:
        ax.axvline(best / 1000, color='#2a6fdb', ls='--', lw=1)
        ax.axvline(equiv / 1000, color='#e07b20', ls='--', lw=1)
        ax.set_xlabel('iteration (k)   (blue = selected, orange = earliest equivalent)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(osp.join(args.out, 'fig_val_sweep.png' if args.name == 'ckpt_selection' else f'fig_{args.name}.png'),
                dpi=130)
    plt.close(fig)
    print('\n'.join(L))
    print(f'SELECTED={best} EQUIV={equiv}')


if __name__ == '__main__':
    main()
