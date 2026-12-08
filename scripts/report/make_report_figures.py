"""Make the figures for the course report (report/figures/*.pdf|png). Runs on CPU only.

It runs no inference. Everything comes from files that earlier GPU jobs already wrote:
  results/test_allinone_*/metrics_test_all.csv      per-image test metrics (basicsr/test.py)
  results/test_allinone_*/visualization/test_all/   restored test images
  results/aligned_eval/val_*.csv                    per-image val metrics, both protocols (aligned_eval.py)
  results/analysis_convir/fine_grained.csv          per-image severity level + depth deltas (fine_grained.py)
  datasets/SurgClean_AllInOne{,_full}/              split folders (counted only), test input/GT images

Usage:  python scripts/report/make_report_figures.py            (writes into report/figures/)
"""
import glob
import os
import sys
from os import path as osp

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

REPO = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
RES = osp.join(REPO, 'results')
OUT = osp.join(REPO, 'report', 'figures')
sys.path.insert(0, osp.join(REPO, 'scripts', 'analysis'))
from capacity_vs_loss import split_table  # noqa: E402  (same clean-subset + bootstrap code as the md report)

# One fixed palette for every figure. Colours follow the entity: the same task or method always gets the same colour.
TASK_C = {'defog': '#257de0', 'desmoke': '#f47230', 'desplash': '#00b894'}
TASK_N = {'defog': 'Defog', 'desmoke': 'Desmoke', 'desplash': 'Desplash'}
GRAY, INK, INK2 = '#9a9a9a', '#191919', '#666666'
OURS = '#6a4ce2'  # the fixed loss (v2) variants
BROKEN = 60.0  # mean |out - in| (0-255) above which an output counts as destroyed
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times', 'Nimbus Roman', 'DejaVu Serif'], 'font.size': 8,
    'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#eeeeee',
    'grid.linewidth': 0.6, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})
COL_W = 3.25  # inches, one CVPR column


def task_of(img):
    return img.split('_')[0]


def save(fig, name):
    fig.savefig(osp.join(OUT, name + '.pdf'))
    fig.savefig(osp.join(OUT, name + '.png'))
    plt.close(fig)
    print('wrote', name)


def boot_ci(d, n=5000, seed=0):
    """95% bootstrap CI of the mean of d."""
    d = np.asarray(d)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def load_test(run):
    return pd.read_csv(osp.join(RES, run, 'metrics_test_all.csv')).set_index('img')


# --------------------------------------------------------------------------------------------------------------------
def fig_dataset():
    """Stacked bars: number of pairs per task in each split, filtered vs full (recovered) all-in-one sets."""
    rows = []
    for ds, lab in [('SurgClean_AllInOne', 'filtered'), ('SurgClean_AllInOne_full', 'full')]:
        for split in ['train', 'val', 'test']:
            names = os.listdir(osp.join(REPO, 'datasets', ds, split, 'input'))
            rows.append({'set': f'{split}\n{lab}', **{t: sum(n.startswith(t + '_') for n in names) for t in TASK_C}})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(COL_W, 1.55))
    left = np.zeros(len(df))
    y = np.arange(len(df))[::-1]
    for t, c in TASK_C.items():
        ax.barh(y, df[t], left=left, color=c, height=0.7, edgecolor='white', linewidth=0.8, label=TASK_N[t])
        left += df[t].values
    for yi, tot, r in zip(y, left, rows):
        ax.text(tot + 25, yi, f'{int(tot)}  ({100 * r["desplash"] / tot:.1f}% splash)', va='center', fontsize=6.5,
                color=INK2)
    ax.set_yticks(y, [s.replace('\n', ' ') for s in df['set']])
    ax.set_xlabel('image pairs')
    ax.set_xlim(0, left.max() * 1.42)
    ax.grid(axis='y', visible=False)
    ax.legend(ncol=3, loc='lower right', frameon=False, bbox_to_anchor=(1.0, 1.0), handlelength=1.0)
    save(fig, 'fig_dataset')


# --------------------------------------------------------------------------------------------------------------------
def fig_teaser():
    """Input / ConvIR / adjacent-frame GT for one test image per task (the 75th-percentile ΔPSNR image, so a
    representative good case and not the single best one)."""
    inp, ours = load_test('test_allinone_identity'), load_test('test_allinone_convir_selected_70000')
    d = (ours['psnr'] - inp['psnr']).dropna()
    ok = (ours['mask_frac'] >= 0.9) & (inp['mask_frac'] >= 0.9) & (ours['out_mae'] <= BROKEN)
    picks = []
    for t in TASK_C:
        dt = d[[i for i in d.index if task_of(i) == t and ok.get(i, False)]].sort_values()
        picks.append(dt.index[int(0.75 * (len(dt) - 1))])
    root = osp.join(REPO, 'datasets', 'SurgClean_AllInOne', 'test')
    vis = osp.join(RES, 'test_allinone_convir_selected_70000', 'visualization', 'test_all')
    fig, axes = plt.subplots(3, 3, figsize=(COL_W * 2.05, 3.9), gridspec_kw={'wspace': 0.02, 'hspace': 0.04})
    for r, img in enumerate(picks):
        ims = [Image.open(osp.join(root, 'input', img + '.jpg')).convert('RGB'),
               Image.open(osp.join(vis, f'{img}_test_allinone_convir_selected_70000.png')).convert('RGB'),
               Image.open(osp.join(root, 'gt', img + '.jpg')).convert('RGB')]
        labs = [f'Input  {inp.loc[img, "psnr"]:.1f} dB', f'ConvIR all-in-one  {ours.loc[img, "psnr"]:.1f} dB',
                'Adjacent clean frame (label)']
        for c, (im, lab) in enumerate(zip(ims, labs)):
            ax = axes[r, c]
            ax.imshow(np.asarray(im.resize((480, int(480 * im.height / im.width)))))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.text(0.02, 0.04, lab, transform=ax.transAxes, color='white', fontsize=7,
                    bbox=dict(facecolor='black', alpha=0.55, pad=1.5, linewidth=0))
            if c == 0:
                ax.set_ylabel(TASK_N[task_of(img)], fontsize=8)
    save(fig, 'fig_teaser')
    print('  teaser images:', picks)


# --------------------------------------------------------------------------------------------------------------------
def fig_gaming():
    """Authors' protocol: PSNR against the valid-mask fraction for every test image, ConvIR 140k (raw score) vs
    the input. Outputs the warp cannot match (mask -> 0) get near-perfect or infinite PSNR."""
    p = load_test('test_allinone_convir_140k_penalised')
    inp = load_test('test_allinone_identity')
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    cap = 60.0  # draw inf at the top edge
    ax.scatter(inp['mask_frac'], inp['psnr'].clip(upper=cap), s=6, color=GRAY, alpha=0.6, lw=0,
               label='input (no restoration)')
    ok = p['align_fail'] == 0
    ax.scatter(p.loc[ok, 'mask_frac'], p.loc[ok, 'psnr_raw'].clip(upper=cap), s=6, color='#257de0', alpha=0.6, lw=0,
               label='ConvIR 140k')
    fail = p[~ok]
    ax.scatter(fail['mask_frac'], fail['psnr_raw'].replace(np.inf, cap).clip(upper=cap), s=16, color='#ec4647',
               marker='x', lw=1.0, label=f'ConvIR 140k, mask < 0.5 ({len(fail)} imgs)')
    ax.axvline(0.5, color=INK2, lw=0.7, ls='--')
    ax.text(0.49, 7, 'penalty threshold', fontsize=6.5, color=INK2, ha='right')
    ax.set_xlabel('valid-mask fraction of GT$\\rightarrow$output warp')
    ax.set_ylabel('PSNR, authors\' protocol (dB)')
    ax.set_ylim(5, cap + 2)
    ax.set_yticks([10, 20, 30, 40, 50, 60], ['10', '20', '30', '40', '50', '$\\geq$60/inf'])
    ax.legend(loc='upper right', frameon=True, framealpha=0.9, edgecolor='none', bbox_to_anchor=(1.0, 0.9))
    save(fig, 'fig_gaming')
    n_bad = len(fail)
    print(f'  140k: {n_bad} align_fail; raw mean {p["psnr_raw"].replace(np.inf, np.nan).mean():.2f}'
          f' (finite) -> penalised {p["psnr"].mean():.2f}')


# --------------------------------------------------------------------------------------------------------------------
ABL = [  # (csv label, display name, group)
    ('identity', 'input (no restoration)', 'ref'),
    ('S_40k', 'ConvIR-S, 5.5M', 'cap'),
    ('B_40k', 'ConvIR-B, 8.6M', 'cap'),
    ('L_40k', 'ConvIR-L, 14.8M (authors\' loss)', 'ref'),
    ('norm_only_40k', '+ mask norm. only', 'loss0'),
    ('detach_only_40k', '+ stop-grad flow', 'loss'),
    ('detach_norm_40k', '+ stop-grad + norm.', 'loss'),
    ('input_norm_40k', '+ flow from input + norm.', 'loss'),
    ('percep_005_40k', '+ flow from input + norm. + VGG 0.05', 'loss'),
    ('percep_001_40k', '+ flow from input + norm. + VGG 0.01 (v2)', 'loss'),
]


def fig_ablation():
    """Forest plot of the 40k-iteration val ablations: ΔPSNR (fixed-target protocol) vs ConvIR-L with the authors'
    loss, with a paired bootstrap 95% CI, and fixed-target LPIPS in a second panel."""
    S = split_table('val', 'L_40k')[0]  # {run label: stats on the common clean val images}
    rows = [(lab, name, g, S[lab]) for lab, name, g in ABL if lab in S]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W * 2.05, 2.0), sharey=True,
                                 gridspec_kw={'width_ratios': [1.7, 1], 'wspace': 0.06})
    y = np.arange(len(rows))[::-1]
    col = {'ref': INK2, 'cap': '#257de0', 'loss0': GRAY, 'loss': OURS}
    for yi, (lab, name, g, s) in zip(y, rows):
        m, (lo, hi) = s['d_fix'], s['ci_fix']
        a1.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt='o', ms=4, color=col[g], ecolor=col[g], elinewidth=1.2,
                    capsize=2)
        a1.text(hi + 0.04, yi, f'{m:+.2f}', va='center', fontsize=6.5, color=INK2)
        if s.get('fix_lpips') is not None:
            a2.barh(yi, s['fix_lpips'], color=col[g], height=0.6)
            a2.text(s['fix_lpips'] + 0.003, yi, f'{s["fix_lpips"]:.3f}', va='center', fontsize=6.5, color=INK2)
        else:
            a2.text(0.253, yi, 'not computed', va='center', fontsize=6.5, color=GRAY)
    a1.axvline(0, color=INK2, lw=0.7)
    a1.set_yticks(y, [r[1] for r in rows])
    a1.set_xlabel(f'$\\Delta$PSNR vs ConvIR-L (dB), fixed target, val (n={rows[0][3]["n"]})')
    a1.set_xlim(-1.15, 1.35)
    a2.set_xlabel('LPIPS $\\downarrow$, fixed target')
    a2.set_xlim(0.25, 0.40)
    a2.grid(axis='y', visible=False)
    a1.grid(axis='y', visible=False)
    save(fig, 'fig_ablation')


# --------------------------------------------------------------------------------------------------------------------
def fig_severity():
    """Per-image ΔPSNR and ΔLPIPS of ConvIR 70k vs the input, by official severity level (common clean subset)."""
    fg = pd.read_csv(osp.join(RES, 'analysis_convir', 'fine_grained.csv'))
    fg = fg[fg['common'] == 1]
    fg['dpsnr'] = fg['ConvIR 70k:psnr'] - fg['Identity:psnr']
    fg['dlpips'] = fg['ConvIR 70k:lpips'] - fg['Identity:lpips']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W, 1.6), gridspec_kw={'wspace': 0.65})
    for ax, key, lab in [(a1, 'dpsnr', '$\\Delta$PSNR (dB) $\\uparrow$'), (a2, 'dlpips', '$\\Delta$LPIPS $\\downarrow$')]:
        for k, t in enumerate(['defog', 'desmoke']):
            sub = fg[fg['task'] == t]
            xs = np.arange(1, 5) + (k - 0.5) * 0.22
            for x, lv in zip(xs, range(1, 5)):
                d = sub.loc[sub['group'] == f'Level-{lv}', key].values
                lo, hi = boot_ci(d)
                ax.errorbar(x, d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]], fmt='o', ms=3.5,
                            color=TASK_C[t], elinewidth=1.1, capsize=1.5,
                            label=TASK_N[t] if (lv == 1 and ax is a1) else None)
        ax.axhline(0, color=INK2, lw=0.7)
        ax.set_xticks(range(1, 5), [f'L{i}' for i in range(1, 5)])
        ax.set_xlabel('severity level')
        ax.set_ylabel(lab)
        ax.grid(axis='x', visible=False)
    a1.legend(loc='upper left', frameon=False, handletextpad=0.2)
    save(fig, 'fig_severity')


# --------------------------------------------------------------------------------------------------------------------
def fig_depth():
    """Per-image PSNR gain vs change in Depth Anything 3 AbsRel (restored minus input; < 0 = depth improved)."""
    fg = pd.read_csv(osp.join(RES, 'analysis_convir', 'fine_grained.csv'))
    fg = fg[(fg['depth_clean'] == 1) & fg['d_absrel'].notna()]
    fg['dpsnr'] = fg['ConvIR 70k:psnr'] - fg['Identity:psnr']
    fig, ax = plt.subplots(figsize=(COL_W, 1.8))
    for t, c in TASK_C.items():
        s = fg[fg['task'] == t]
        ax.scatter(s['dpsnr'], s['d_absrel'], s=7, color=c, alpha=0.65, lw=0, label=f'{TASK_N[t]} (n={len(s)})')
    ax.axhline(0, color=INK2, lw=0.7)
    ax.axvline(0, color=INK2, lw=0.7)
    r = np.corrcoef(fg['dpsnr'], fg['d_absrel'])[0, 1]
    ax.text(0.98, 0.95, f'Pearson r = {r:+.2f}\n{100 * (fg["d_absrel"] > 0).mean():.0f}% of images: depth worse',
            transform=ax.transAxes, ha='right', va='top', fontsize=6.5, color=INK2)
    ax.set_xlabel('$\\Delta$PSNR, restored $-$ input (dB)')
    ax.set_ylabel('$\\Delta$AbsRel (depth) $\\downarrow$')
    ylim = np.percentile(np.abs(fg['d_absrel']), 99) * 1.1
    ax.set_ylim(-ylim, ylim)
    ax.legend(loc='lower left', frameon=False, handletextpad=0.1, markerscale=1.5)
    save(fig, 'fig_depth')
    print(f'  depth: n={len(fg)}, r={r:.3f}')


# --------------------------------------------------------------------------------------------------------------------
# Training logs of the three v2 runs. BasicSR writes them to experiments/<exp>/train_<exp>_<timestamp>.log; copies
# are committed in report/results/train_logs/<exp>.log so the figure can be rebuilt without the experiments folder.
V2_RUNS = [('$\\alpha$=1 (natural mix)', 'allinone_convir_v2', '#257de0'),
           ('$\\alpha$=0.5', 'allinone_convir_v2_bal05', '#f47230'),
           ('$\\alpha$=0 (uniform tasks)', 'allinone_convir_v2_bal00', '#00b894')]


def find_train_log(exp):
    """Newest experiments/<exp>/train_<exp>_*.log, else the committed copy in report/results/train_logs/."""
    logs = sorted(glob.glob(osp.join(REPO, 'experiments', exp, f'train_{exp}_*.log')))
    return logs[-1] if logs else osp.join(REPO, 'report', 'results', 'train_logs', f'{exp}.log')


def fig_stability():
    """v2-loss training runs (task-balanced sampling): in-training val macro PSNR (trend only) and the max gradient
    norm per 1k iterations, parsed from the Slurm training logs."""
    from train_stability import parse
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL_W, 2.4), sharex=True, gridspec_kw={'hspace': 0.12})
    for lab, exp, c in V2_RUNS:
        p = find_train_log(exp)
        if not osp.isfile(p):
            print('  missing', p)
            continue
        train, val = parse(p)
        its = sorted(val)
        a1.plot(np.array(its) / 1e3, [np.mean([v[0] for v in val[i].values()]) for i in its], '-o', ms=2.5, lw=1.2,
                color=c, label=lab)
        ti = np.array(sorted(train))
        g = np.array([train[i][1] for i in ti])
        bins = (ti // 1000).astype(int)
        gb = [g[bins == b].max() for b in np.unique(bins)]
        a2.plot(np.unique(bins), gb, lw=0.9, color=c)
    a1.set_ylabel('val macro\nPSNR (dB)')
    a1.legend(frameon=False, loc='lower left', ncol=1, handlelength=1.2)
    a2.set_yscale('log')
    a2.set_ylabel('max grad norm')
    a2.set_xlabel('iteration (k)')
    for a in (a1, a2):
        a.axvspan(70, 100, color='#ec4647', alpha=0.06, lw=0)
    save(fig, 'fig_stability')


def fig_failures():
    """Failure cases: (top) two ConvIR 140k outputs that collapse into stripes yet score well under the authors'
    protocol; (bottom) the Desplash image where ConvIR 70k loses the most PSNR versus the input."""
    root = osp.join(REPO, 'datasets', 'SurgClean_AllInOne', 'test')
    p140 = load_test('test_allinone_convir_140k_penalised')
    inp, ours = load_test('test_allinone_identity'), load_test('test_allinone_convir_selected_70000')
    d = (ours['psnr'] - inp['psnr'])
    spl = d[[i for i in d.index if task_of(i) == 'desplash' and ours.loc[i, 'mask_frac'] >= 0.9]].sort_values()
    rows = [('test_allinone_convir_140k_penalised', 'desmoke_00000089', 'ConvIR 140k'),
            ('test_allinone_convir_140k_penalised', 'defog_10000282', 'ConvIR 140k'),
            ('test_allinone_convir_selected_70000', spl.index[0], 'ConvIR 70k')]
    fig, axes = plt.subplots(3, 3, figsize=(COL_W, 1.95), gridspec_kw={'wspace': 0.02, 'hspace': 0.05})
    for r, (run, img, name) in enumerate(rows):
        m = p140 if '140k' in run else ours
        score = m.loc[img, 'psnr_raw'] if 'psnr_raw' in m.columns else m.loc[img, 'psnr']
        ims = [Image.open(osp.join(root, 'input', img + '.jpg')).convert('RGB'),
               Image.open(osp.join(RES, run, 'visualization', 'test_all', f'{img}_{run}.png')).convert('RGB'),
               Image.open(osp.join(root, 'gt', img + '.jpg')).convert('RGB')]
        labs = [f'input {inp.loc[img, "psnr"]:.1f}', f'{name.split()[1]}: {score:.1f}, mask {m.loc[img, "mask_frac"]:.2f}',
                'label']
        for c, (im, lab) in enumerate(zip(ims, labs)):
            ax = axes[r, c]
            ax.imshow(np.asarray(im.resize((320, int(320 * 9 / 16)))))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.text(0.02, 0.05, lab, transform=ax.transAxes, color='white', fontsize=4.8,
                    bbox=dict(facecolor='black', alpha=0.6, pad=0.8, linewidth=0))
    save(fig, 'fig_failures')
    print('  failure rows:', [r[1] for r in rows])


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for f in [fig_dataset, fig_teaser, fig_gaming, fig_ablation, fig_severity, fig_depth, fig_stability, fig_failures]:
        f()
