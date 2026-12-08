"""Downstream depth estimation on the all-in-one test set: Depth Anything 3 on degraded vs. restored images (GPU).

SurgClean has no depth GT, so the reference is DA3's depth on the clean GT frame. GT frames are adjacent (not
pixel-aligned), so the GT depth is warped onto each evaluated image with that image's own PWC-Net flow (GT -> image)
and validity mask, the same direction and mask as SRModel's image metrics (align_net(gt, output)).

Sources (each gets results/depth_da3/metrics_<source>.csv, one row per image):
  - input:     the degraded input (no restoration, the baseline)
  - <run>:     a restoration run's saved outputs, results/<run>/visualization/test_all/<name>_<run>.png
  - gt_self:   sanity check, DA3(GT) vs. the GT depth warped onto the GT itself (AbsRel should be ~0)

Per image, the prediction is aligned to the reference with least-squares scale and shift over the valid pixels
(standard protocol for relative depth), then AbsRel, delta<1.25, RMSE (reference units) and SILog are computed.

Usage (GPU node; PWC-Net's correlation layer is a cupy kernel):
    python scripts/depth/depth_eval.py --run test_allinone_convir_selected_70000 [--limit 6]
"""
import argparse
import csv
import os
import sys
from os import path as osp

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO = osp.abspath(osp.join(osp.dirname(__file__), osp.pardir, osp.pardir))
sys.path.insert(0, REPO)
from basicsr.archs.pwcnet import PWCNet  # noqa: E402
from basicsr.models.sr_model import DEFAULT_ALIGN_WEIGHTS  # noqa: E402

TEST_DIR = osp.join(REPO, 'datasets/SurgClean_AllInOne/test')
TASKS = ['defog', 'desmoke', 'desplash']
MIN_VALID = 1000  # fewer valid pixels than this -> metrics are NaN
EPS = 1e-6
FIELDS = ['img', 'task', 'mask_frac', 'n_valid', 'scale', 'shift', 'absrel', 'delta1', 'rmse', 'silog']


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_tensor(rgb, device):
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255.).to(device)


class DepthPredictor:
    """DA3 depth at the image's own resolution, cached as float16 .npy per (source, image)."""

    def __init__(self, model_id, process_res, cache_dir, device):
        from depth_anything_3.api import DepthAnything3
        self.model = DepthAnything3.from_pretrained(model_id).to(device).eval()
        self.process_res = process_res
        self.cache_dir = cache_dir

    def __call__(self, source, name, rgb):
        path = osp.join(self.cache_dir, source, f'{name}.npy')
        if osp.exists(path):
            depth = np.load(path).astype(np.float32)
            if depth.shape == rgb.shape[:2]:
                return depth
        pred = self.model.inference(image=[rgb], process_res=self.process_res)
        depth = pred.depth[0].astype(np.float32)
        h, w = rgb.shape[:2]
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)  # processed res keeps aspect ratio
        os.makedirs(osp.dirname(path), exist_ok=True)
        np.save(path, depth.astype(np.float16))
        return depth


def depth_metrics(pred, ref, valid):
    """Scale-and-shift align pred to ref on valid pixels, then AbsRel / delta1 / RMSE / SILog."""
    n = int(valid.sum())
    out = {'n_valid': n, 'scale': np.nan, 'shift': np.nan, 'absrel': np.nan, 'delta1': np.nan, 'rmse': np.nan,
           'silog': np.nan}
    if n < MIN_VALID:
        return out, None
    p = pred[valid].astype(np.float64)
    r = ref[valid].astype(np.float64)
    a_mat = np.stack([p, np.ones_like(p)], 1)
    (s, t), *_ = np.linalg.lstsq(a_mat, r, rcond=None)
    a = np.clip(s * p + t, EPS, None)
    d = np.log(a) - np.log(r)
    out.update(scale=s, shift=t, absrel=float(np.mean(np.abs(a - r) / r)),
               delta1=float(np.mean(np.maximum(a / r, r / a) < 1.25)), rmse=float(np.sqrt(np.mean((a - r)**2))),
               silog=float(np.sqrt(max(np.mean(d**2) - np.mean(d)**2, 0.)) * 100))
    return out, np.clip(s * pred + t, EPS, None)


@torch.no_grad()
def warp_ref(align, gt_rgb, gt_depth, tgt_rgb, device):
    """GT depth warped onto tgt with flow(GT -> tgt). GT is cropped top-left to tgt size like PairedImageDataset."""
    h, w = tgt_rgb.shape[:2]
    gt_rgb, gt_depth = gt_rgb[:h, :w], gt_depth[:h, :w]
    assert gt_rgb.shape[:2] == (h, w), f'GT {gt_rgb.shape} smaller than target {tgt_rgb.shape}'
    flow = align.offset_estimate(to_tensor(gt_rgb, device), to_tensor(tgt_rgb, device))
    dep = torch.from_numpy(np.ascontiguousarray(gt_depth))[None, None].to(device)
    warped, mask = align.get_backwarp(dep, flow)
    return warped[0, 0].cpu().numpy(), mask[0, 0].cpu().numpy() > 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', default=[], help='results/<run> with saved test_all outputs')
    ap.add_argument('--model', default='depth-anything/DA3MONO-LARGE')
    ap.add_argument('--process_res', type=int, default=504)
    ap.add_argument('--out', default=osp.join(REPO, 'results/depth_da3'))
    ap.add_argument('--limit', type=int, default=0, help='first N images per task (smoke test)')
    ap.add_argument('--n_vis', type=int, default=2, help='images per task saved for figures')
    args = ap.parse_args()

    device = torch.device('cuda')
    os.makedirs(args.out, exist_ok=True)
    names = sorted(f[:-4] for f in os.listdir(osp.join(TEST_DIR, 'input')) if f.endswith('.jpg'))
    by_task = {t: [n for n in names if n.startswith(t + '_')] for t in TASKS}
    assert sum(map(len, by_task.values())) == len(names), 'unexpected image name prefix'
    vis_names = {n for t in TASKS for n in by_task[t][::max(1, len(by_task[t]) // args.n_vis)][:args.n_vis]}
    if args.limit:
        names = [n for t in TASKS for n in by_task[t][:args.limit]]
        vis_names = set(names)

    sources = {'gt_self': lambda n: osp.join(TEST_DIR, 'gt', f'{n}.jpg'),
               'input': lambda n: osp.join(TEST_DIR, 'input', f'{n}.jpg')}
    for run in args.run:
        sources[run] = (lambda r: lambda n: osp.join(REPO, 'results', r, 'visualization', 'test_all', f'{n}_{r}.png'))(
            run)

    predictor = DepthPredictor(args.model, args.process_res, osp.join(args.out, 'pred'), device)
    align = PWCNet(load_pretrained=True, weights_path=osp.join(REPO, DEFAULT_ALIGN_WEIGHTS)).to(device).eval()

    rows = {s: [] for s in sources}
    vis_dir = osp.join(args.out, 'vis')
    os.makedirs(vis_dir, exist_ok=True)
    for i, n in enumerate(names):
        gt_rgb = read_rgb(osp.join(TEST_DIR, 'gt', f'{n}.jpg'))
        gt_depth = predictor('gt', n, gt_rgb)
        vis = {}
        for src, path_fn in sources.items():
            rgb = gt_rgb if src == 'gt_self' else read_rgb(path_fn(n))
            pred = gt_depth if src == 'gt_self' else predictor(src, n, rgb)
            ref, mask = warp_ref(align, gt_rgb, gt_depth, rgb, device)
            valid = mask & (ref > EPS) & np.isfinite(pred)
            m, aligned = depth_metrics(pred, ref, valid)
            rows[src].append({'img': n, 'task': n.split('_')[0], 'mask_frac': float(mask.mean()), **m})
            if n in vis_names and src != 'gt_self':
                vis[src] = dict(rgb=cv2.resize(rgb, None, fx=0.5, fy=0.5), pred=aligned, ref=ref, valid=valid)
        if vis:
            np.savez_compressed(osp.join(vis_dir, f'{n}.npz'),
                                **{f'{s}__{k}': (v[::2, ::2] if v is not None and k != 'rgb' else v)
                                   for s, d in vis.items() for k, v in d.items() if v is not None})
        if i % 25 == 0 or i == len(names) - 1:
            msg = ', '.join(f'{s} {rows[s][-1]["absrel"]:.4f}' for s in sources)
            print(f'[{i + 1}/{len(names)}] {n}: absrel {msg}', flush=True)

    for src, rs in rows.items():
        path = osp.join(args.out, f'metrics_{src}.csv')
        with open(path, 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=FIELDS)
            wr.writeheader()
            wr.writerows(rs)
        vals = {k: np.nanmean([r[k] for r in rs]) for k in ('mask_frac', 'absrel', 'delta1', 'rmse', 'silog')}
        print(f'{src}: {len(rs)} images, ' + ', '.join(f'{k} {v:.4f}' for k, v in vals.items()) + f' -> {path}')


if __name__ == '__main__':
    main()
