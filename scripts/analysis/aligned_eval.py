"""Two-protocol evaluation + loss-floor probes for the capacity-vs-loss study (GPU: PWC-Net correlation is cupy).

For each pair in <data>/{gt,input} and one net (a checkpoint, or --identity = output the input unchanged):
  own_*   authors' protocol, as SRModel validation: warp the GT onto *this output*, compare output*mask vs
          warped_gt*mask over all pixels (uint8, basicsr calculate_psnr / l1). Rewards small masks.
  fix_*   fixed target: warp the GT onto the *input* once (independent of the method) and compare on that mask,
          normalised by the valid-pixel count (float). The same target for every method -> cannot be gamed. This is the
          target `train.align_mode: input` trains on.
  fix_lpips   LPIPS (AlexNet, pip lpips) of output*mask vs input-aligned GT*mask (fix mask). The net is built once,
          unlike basicsr calculate_lpips. Needs TORCH_HOME with the cached AlexNet weights.
  edge_share  share of the fix-protocol absolute error that lies on the top-10% gradient pixels of the warped GT.
          ~0.10 = error spread evenly; >>0.10 = error concentrated on edges (residual misalignment a pixel loss cannot
          remove).
  --floor adds floor_l1 / floor_psnr: warp the GT onto a copy of itself shifted by (1.5, 2.5) px with a 3% gain
          change, and measure the residual against that copy. This is PWC-Net + resampling error on content that is
          *identical up to motion*: a lower bound on the loss floor from alignment alone (occlusion/tissue motion add
          more).

Usage (GPU node, repo root):
  PYTHONPATH=. python scripts/analysis/aligned_eval.py --identity --floor --data datasets/SurgClean_AllInOne/val \
      --out results/aligned_eval/val_identity.csv
  PYTHONPATH=. python scripts/analysis/aligned_eval.py --ckpt experiments/diag_convir_s/models/net_g_40000.pth \
      --key params_ema --net num_res=4 --data datasets/SurgClean_AllInOne/val --out results/aligned_eval/val_s_40k.csv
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

REPO = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)
from basicsr.archs.pwcnet import PWCNet  # noqa: E402
from basicsr.metrics.psnr_ssim import calculate_l1, calculate_psnr  # noqa: E402
from basicsr.models.sr_model import resolve_align_weights  # noqa: E402
from basicsr.utils import img2tensor, tensor2img  # noqa: E402


def load_img(p):
    img = cv2.imread(p, cv2.IMREAD_COLOR).astype(np.float32) / 255.
    return img2tensor(img, bgr2rgb=True, float32=True).unsqueeze(0).cuda()


def masked_err(a, b, mask):
    """Mean |a-b| and PSNR over valid pixels only (float, [0,1])."""
    n = mask.sum() * a.shape[1]
    if n < 1:
        return float('nan'), float('nan')
    l1 = ((a - b).abs() * mask).sum() / n
    mse = (((a - b)**2) * mask).sum() / n
    return l1.item(), (10 * torch.log10(1 / mse.clamp_min(1e-12))).item()


def edge_share(err, ref, mask, q=0.9):
    g = ref.mean(1, keepdim=True)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=g.dtype, device=g.device).view(1, 1, 3, 3)
    mag = (F.conv2d(g, kx, padding=1)**2 + F.conv2d(g, kx.transpose(2, 3), padding=1)**2).sqrt()
    valid = mask[:, :1] > 0
    if valid.sum() < 100:
        return float('nan')
    thr = torch.quantile(mag[valid].float()[::max(1, int(valid.sum()) // 200000)], q)
    edge = (mag > thr) & valid
    e = err.mean(1, keepdim=True)
    tot = (e * valid).sum()
    return float((e * edge).sum() / tot) if tot > 0 else float('nan')


def shift(img, dx, dy):
    n, _, h, w = img.shape
    theta = torch.tensor([[1, 0, 2 * dx / w], [0, 1, 2 * dy / h]], dtype=img.dtype, device=img.device).unsqueeze(0)
    grid = F.affine_grid(theta.expand(n, -1, -1), img.shape, align_corners=False)
    return F.grid_sample(img, grid, mode='bilinear', padding_mode='border', align_corners=False)


def build_net(args):
    if args.identity:
        return None
    from basicsr.archs import build_network
    kw = {'type': args.arch}
    for kv in args.net.split(',') if args.net else []:
        k, v = kv.split('=')
        kw[k] = int(v)
    net = build_network(kw).cuda().eval()
    sd = torch.load(args.ckpt, map_location='cpu')
    if args.key == 'ema_rawbn':  # EMA params + the raw net's BN buffers (= derived/ema_rawbn_<it>.pth of the baseline)
        bufs = {k for k, _ in net.named_buffers()}
        sd = {k: (sd['params'][k] if k in bufs else v) for k, v in sd['params_ema'].items()}
    else:
        sd = sd[args.key] if args.key in sd else sd
    net.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=True)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='dir with gt/ and input/')
    ap.add_argument('--out', required=True, help='per-image CSV')
    ap.add_argument('--identity', action='store_true')
    ap.add_argument('--ckpt')
    ap.add_argument('--key', default='params_ema')
    ap.add_argument('--arch', default='ConvIR')
    ap.add_argument('--net', default='', help='int ctor args, e.g. num_res=16,base_channel=64')
    ap.add_argument('--floor', action='store_true')
    args = ap.parse_args()
    assert args.identity or args.ckpt

    align = PWCNet(True, resolve_align_weights({'path': {}})).cuda().eval()
    import lpips
    lp = lpips.LPIPS(net='alex', verbose=False).cuda().eval()
    net = build_net(args)
    names = sorted(os.listdir(osp.join(args.data, 'input')))
    rows = []
    for i, f in enumerate(names):
        lq, gt = load_img(osp.join(args.data, 'input', f)), load_img(osp.join(args.data, 'gt', f))
        if gt.shape != lq.shape:
            gt = gt[..., :lq.shape[-2], :lq.shape[-1]]  # as PairedImageDataset does for val/test
        with torch.no_grad():
            out = lq if net is None else net(lq)
            out = (out[-1] if isinstance(out, (list, tuple)) else out)[..., :lq.shape[-2], :lq.shape[-1]].clamp(0, 1)
            # authors' protocol
            a_own, m_own, _ = align(gt, out)
            o8, g8 = tensor2img([out * m_own]), tensor2img([a_own * m_own])
            row = dict(img=osp.splitext(f)[0], own_mask=m_own.mean().item(),
                       own_psnr=calculate_psnr(o8, g8, 0), own_l1=calculate_l1(o8, g8, 0),
                       out_mae=float(np.abs(tensor2img([out]).astype(np.float32) -
                                            tensor2img([lq]).astype(np.float32)).mean()))
            # fixed, input-aligned target
            a_fix, m_fix, _ = align(gt, lq)
            row['fix_mask'] = m_fix.mean().item()
            row['fix_l1'], row['fix_psnr'] = masked_err(out, a_fix, m_fix)
            row['fix_lpips'] = lp(out * m_fix * 2 - 1, a_fix * m_fix * 2 - 1).item()
            row['edge_share'] = edge_share((out - a_fix).abs(), a_fix, m_fix)
            if args.floor:
                tgt = (shift(gt, 1.5, 2.5) * 1.03).clamp(0, 1)
                a_fl, m_fl, _ = align(gt, tgt)
                row['floor_l1'], row['floor_psnr'] = masked_err(tgt, a_fl, m_fl)
        rows.append(row)
        if i % 50 == 0:
            print(f'{i}/{len(names)} {row}', flush=True)
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    keys = [k for k in rows[0] if k != 'img']
    print('means:', {k: round(float(np.nanmean([r[k] for r in rows if np.isfinite(r[k])])), 4) for k in keys})
    print('wrote', args.out)


if __name__ == '__main__':
    main()
