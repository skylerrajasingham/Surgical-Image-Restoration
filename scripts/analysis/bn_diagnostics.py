"""BatchNorm diagnostics for the all-in-one ConvIR baseline.

Background: BaseModel.model_ema averaged only parameters, never buffers, so `params_ema` kept every BatchNorm at its
init stats (mean 0, var 1). Separately, the running_var of the raw `params` explodes during training.

Subcommands:
  growth                         (CPU) max BN running_var per checkpoint, and the first non-finite one
  derive  --iters 10000 60000    (CPU) write variant checkpoints into <exp>/derived/:
                                   raw_<it>.pth      {'params': raw params}            (variant a)
                                   ema_rawbn_<it>.pth {'params': ema params + raw BN buffers} (variant b)
  recalib --iters 60000 ...      (GPU) ema params, BN stats re-estimated on random train crops (variant c):
                                   ema_recalib_<it>.pth
  rawrange --ckpt ... --imgs ... (GPU) output min/max/mean before clamping, plus the max |BN input| per layer

Usage (--exp <experiments dir name> before the subcommand; default allinone_convir_baseline):
  python scripts/analysis/bn_diagnostics.py growth
  python scripts/analysis/bn_diagnostics.py derive --iters 10000 60000 130000 200000
  PYTHONPATH=./ python scripts/analysis/bn_diagnostics.py recalib --iters 60000 130000 200000   # on a GPU node
"""
import argparse
import glob
import os
import random
import re
from os import path as osp

import cv2
import numpy as np
import torch

REPO = osp.abspath(osp.join(osp.dirname(__file__), osp.pardir, osp.pardir))
EXP = osp.join(REPO, 'experiments', 'allinone_convir_baseline')
TRAIN_LQ = osp.join(REPO, 'datasets', 'SurgClean_AllInOne', 'train', 'input')
TEST_LQ = osp.join(REPO, 'datasets', 'SurgClean_AllInOne', 'test', 'input')
BN_BUF = ('running_mean', 'running_var', 'num_batches_tracked')


def ckpt_path(it):
    return osp.join(EXP, 'models', 'net_g_latest.pth' if it == 'latest' else f'net_g_{it}.pth')


def load(it):
    return torch.load(ckpt_path(it), map_location='cpu', weights_only=False)


def is_buffer(k):
    return k.endswith(BN_BUF)


def cmd_growth(_):
    files = glob.glob(osp.join(EXP, 'models', 'net_g_*0.pth'))
    files.sort(key=lambda f: int(re.search(r'net_g_(\d+)', f).group(1)))
    print(f'{"ckpt":>16} {"max var":>10} {"#nonfinite":>10}  worst layer')
    for f in files:
        sd = torch.load(f, map_location='cpu', weights_only=False)['params']
        worst, wmax, nonfin = None, -1.0, 0
        for k, v in sd.items():
            if not k.endswith('running_var'):
                continue
            nonfin += int((~torch.isfinite(v)).sum())
            fin = v[torch.isfinite(v)]
            m = float('inf') if fin.numel() < v.numel() else float(fin.max())
            if m > wmax:
                worst, wmax = k, m
        print(f'{osp.basename(f):>16} {wmax:10.3g} {nonfin:10d}  {worst.replace(".running_var", "")}')


def cmd_derive(args):
    out = osp.join(EXP, 'derived')
    os.makedirs(out, exist_ok=True)
    for it in args.iters:
        ck = load(it)
        raw, ema = ck['params'], ck['params_ema']
        mixed = {k: (raw[k] if is_buffer(k) else v) for k, v in ema.items()}
        torch.save({'params': raw}, osp.join(out, f'raw_{it}.pth'))
        torch.save({'params': mixed}, osp.join(out, f'ema_rawbn_{it}.pth'))
        print(f'{it}: wrote raw_{it}.pth, ema_rawbn_{it}.pth')


def build_net(state):
    from basicsr.archs.convir_arch import ConvIR
    net = ConvIR(num_res=16)
    net.load_state_dict(state, strict=True)
    return net


def read_img(p):
    img = cv2.imread(p, cv2.IMREAD_COLOR).astype(np.float32) / 255.
    return torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)  # BGR->RGB, CHW (as img2tensor)


@torch.no_grad()
def cmd_recalib(args):
    dev = torch.device('cuda')
    rng = random.Random(args.seed)
    files = sorted(glob.glob(osp.join(TRAIN_LQ, '*')))
    out = osp.join(EXP, 'derived')
    os.makedirs(out, exist_ok=True)
    for it in args.iters:
        net = build_net(load(it)['params_ema']).to(dev)
        bns = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        net.eval()
        for m in bns:
            m.reset_running_stats()
            m.momentum = None  # cumulative average over all batches
            m.train()
        # ConvIR returns 3 scales when self.training; keep the top module in eval so its own forward is the test path
        for _ in range(args.batches):
            batch = []
            for f in rng.sample(files, args.batch_size):
                img = read_img(f)
                _, h, w = img.shape
                s = args.crop
                y, x = rng.randint(0, h - s), rng.randint(0, w - s)
                batch.append(img[:, y:y + s, x:x + s])
            net(torch.stack(batch).to(dev))
        sd = {k: v.cpu() for k, v in net.state_dict().items()}
        torch.save({'params': sd}, osp.join(out, f'ema_recalib_{it}.pth'))
        mx = max(float(m.running_var.max()) for m in bns)
        print(f'{it}: wrote ema_recalib_{it}.pth  (max recalibrated var {mx:.3g})')


@torch.no_grad()
def cmd_rawrange(args):
    dev = torch.device('cuda')
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    net = build_net(ck[args.key]).to(dev).eval()
    bn_in = {}

    def hook(name):
        def f(_, inp, __):
            bn_in[name] = max(bn_in.get(name, 0.), float(inp[0].abs().max()))
        return f

    for n, m in net.named_modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.register_forward_hook(hook(n))
    for name in args.imgs:
        bn_in.clear()
        x = read_img(osp.join(TEST_LQ, f'{name}.jpg'))[None].to(dev)
        y = net(x)
        worst = max(bn_in, key=bn_in.get)
        frac = float(((y < 0) | (y > 1)).float().mean())
        print(f'{name}: out min {float(y.min()):.3g} max {float(y.max()):.3g} mean {float(y.mean()):.3g} '
              f'out-of-[0,1] {frac:.1%} nonfinite {int((~torch.isfinite(y)).sum())} | '
              f'max |BN in| {bn_in[worst]:.3g} @ {worst}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--exp', default='allinone_convir_baseline', help='experiments/<exp> to read/write (before the subcommand)')
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('growth')
    d = sub.add_parser('derive')
    d.add_argument('--iters', nargs='+', required=True)
    r = sub.add_parser('recalib')
    r.add_argument('--iters', nargs='+', required=True)
    r.add_argument('--crop', type=int, default=256)
    r.add_argument('--batch_size', type=int, default=16)
    r.add_argument('--batches', type=int, default=50)
    r.add_argument('--seed', type=int, default=0)
    q = sub.add_parser('rawrange')
    q.add_argument('--ckpt', required=True)
    q.add_argument('--key', default='params_ema')
    q.add_argument('--imgs', nargs='+', required=True)
    args = p.parse_args()
    global EXP
    EXP = osp.join(REPO, 'experiments', args.exp)
    {'growth': cmd_growth, 'derive': cmd_derive, 'recalib': cmd_recalib, 'rawrange': cmd_rawrange}[args.cmd](args)


if __name__ == '__main__':
    main()
