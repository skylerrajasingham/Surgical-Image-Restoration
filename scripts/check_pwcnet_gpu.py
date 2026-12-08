"""GPU sanity check for the environment and the PWC-Net aligner used by SRModel.

Run on a GPU node, e.g.:
    srun --partition=gpunodes -c 2 --mem=8G --gres=gpu:1 -t 20 \
        bash -c 'cd /h/460/srajasin/dev/ci_project && source .venv/bin/activate && python scripts/check_pwcnet_gpu.py'

Checks:
  1. torch / torchvision CUDA ops work (torch is cu130, torchvision cu132).
  2. The cupy correlation kernel (basicsr/archs/correlation.py) matches a pure-PyTorch reference, forward and backward.
  3. PWCNet with the pretrained weights: a frame aligned to itself gives ~zero flow / full mask; reports flow and
     mask coverage for a real lq/gt pair, and forward timings.
"""
import argparse
import glob
import sys
import time
import types
from os import path as osp

ROOT = osp.abspath(osp.join(osp.dirname(__file__), osp.pardir))
# Skip basicsr/__init__.py and basicsr/archs/__init__.py, which import every arch (optional deps like einops).
for name, sub in (('basicsr', 'basicsr'), ('basicsr.archs', 'basicsr/archs')):
    mod = types.ModuleType(name)
    mod.__path__ = [osp.join(ROOT, sub)]
    sys.modules.setdefault(name, mod)

import cv2  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

RESULTS = []


def report(name, ok, detail=''):
    RESULTS.append(ok)
    print(f'[{"PASS" if ok else "FAIL"}] {name} {detail}', flush=True)


def timed(fn, reps=5):
    fn()  # warm-up (kernel compilation, cudnn autotune)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        out = fn()
    torch.cuda.synchronize()
    return out, (time.time() - t0) / reps * 1000


def reference_correlation(first, second, max_disp=4):
    """Pure-PyTorch cost volume: channel-mean of first * shifted second over (2*max_disp+1)^2 displacements."""
    _, _, h, w = first.shape
    padded = F.pad(second, [max_disp] * 4)
    vols = []
    for dy in range(-max_disp, max_disp + 1):  # channel index = (dy+4)*9 + (dx+4), as in the cupy kernel
        for dx in range(-max_disp, max_disp + 1):
            shifted = padded[:, :, max_disp + dy:max_disp + dy + h, max_disp + dx:max_disp + dx + w]
            vols.append((first * shifted).mean(1, keepdim=True))
    return torch.cat(vols, 1)


def check_env():
    import torchvision
    print(f'torch {torch.__version__} (CUDA {torch.version.cuda}), torchvision {torchvision.__version__}')
    ok = torch.cuda.is_available()
    report('torch.cuda.is_available', ok)
    if not ok:
        return False
    print(f'device: {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}')
    try:
        a = torch.randn(512, 512, device='cuda')
        report('torch matmul on GPU', torch.allclose((a @ a).cpu(), a.cpu() @ a.cpu(), atol=1e-2))
        x = torch.randn(1, 3, 64, 64, device='cuda')
        report('torch conv2d on GPU', F.conv2d(x, torch.randn(8, 3, 3, 3, device='cuda')).shape[1] == 8)
    except Exception as e:  # noqa: BLE001
        report('torch GPU ops', False, repr(e))
        return False
    try:
        boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=torch.float, device='cuda')
        keep = torchvision.ops.nms(boxes, torch.tensor([0.9, 0.8, 0.7], device='cuda'), 0.5)
        report('torchvision.ops.nms on GPU', keep.tolist() == [0, 2])
    except Exception as e:  # noqa: BLE001
        report('torchvision.ops.nms on GPU', False, repr(e))
    return True


def check_correlation():
    from basicsr.archs.correlation import FunctionCorrelation
    torch.manual_seed(0)
    for shape in [(2, 16, 24, 32), (1, 196, 12, 20)]:
        f1 = torch.randn(shape, device='cuda', requires_grad=True)
        f2 = torch.randn(shape, device='cuda', requires_grad=True)
        try:
            out = FunctionCorrelation(f1, f2)
        except Exception as e:  # noqa: BLE001
            report(f'cupy correlation forward {shape}', False, repr(e))
            return
        ref = reference_correlation(f1, f2)
        diff = (out - ref).abs().max().item()
        report(f'cupy correlation forward {shape}', diff < 1e-4, f'max|diff|={diff:.2e}')

        g = torch.randn_like(out)
        g1, g2 = torch.autograd.grad(out, (f1, f2), g)
        r1, r2 = torch.autograd.grad(ref, (f1, f2), g)
        d1, d2 = (g1 - r1).abs().max().item(), (g2 - r2).abs().max().item()
        report(f'cupy correlation backward {shape}', max(d1, d2) < 1e-4, f'max|dgrad|={d1:.2e}/{d2:.2e}')


def load_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)[:, :, ::-1].copy()  # BGR -> RGB, as PairedImageDataset feeds models
    return torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).cuda()


def check_pwcnet(args):
    from basicsr.archs.pwcnet import PWCNet
    net = PWCNet(load_pretrained=True, weights_path=args.weights).cuda().eval()

    gts = sorted(glob.glob(osp.join(args.pairs, 'gt', '*.jpg')))
    if not gts:
        report('find lq/gt pairs', False, f'none under {args.pairs}')
        return
    gt_path = gts[len(gts) // 2]
    gt, lq = load_rgb(gt_path), load_rgb(gt_path.replace(f'{osp.sep}gt{osp.sep}', f'{osp.sep}input{osp.sep}'))
    print(f'pair: {osp.basename(gt_path)} {tuple(gt.shape[-2:])}')

    with torch.no_grad():
        (aligned, mask, flow), ms_full = timed(lambda: net(gt, gt))
        flow_mag, cover = flow.abs().mean().item(), mask.mean().item()
        report('self-alignment: ~zero flow, full mask', flow_mag < 0.5 and cover > 0.95,
               f'mean|flow|={flow_mag:.3f}px mask={cover:.3f}')
        err = ((aligned - gt).abs() * mask).sum().item() / max(mask.sum().item() * 3, 1)
        report('self-alignment: warped frame ~ original', err < 0.02, f'mean|diff| in mask={err:.4f}')

        # SRModel aligns the GT to the network output; use lq as a stand-in for the output.
        aligned, mask, flow = net(gt, lq)
        mag = flow.norm(dim=1)
        print(f'gt->lq: mean|flow|={mag.mean().item():.2f}px p95={mag.flatten().quantile(0.95).item():.2f}px '
              f'mask coverage={mask.mean().item():.3f}')
        report('gt->lq alignment runs and returns finite values', bool(torch.isfinite(aligned).all()))

        crop = gt[..., :128, :128].contiguous()
        _, ms_crop = timed(lambda: net(crop, crop))
    print(f'PWCNet forward: {ms_crop:.1f} ms @128x128 (training patch), {ms_full:.1f} ms @{tuple(gt.shape[-2:])}')

    # Training backprops through the aligner (flow depends on the network output).
    out = lq[..., :128, :128].clone().requires_grad_(True)
    aligned, mask, _ = net(crop, out)
    (out * mask - aligned * mask).abs().mean().backward()
    report('backward through PWCNet (training-loss path)', out.grad is not None and bool(torch.isfinite(out.grad).all()))
    print(f'peak GPU memory: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', default=osp.join(ROOT, 'experiments/pretrained_models/pwcnet/network-default.pytorch'))
    parser.add_argument('--pairs', default=osp.join(ROOT, 'datasets/SurgClean_AllInOne/val/Desmoke'),
                        help='folder with gt/ and input/ subfolders')
    args = parser.parse_args()

    if check_env():
        check_correlation()
        check_pwcnet(args)
    n_fail = RESULTS.count(False)
    print(f'\nRESULT: {len(RESULTS) - n_fail}/{len(RESULTS)} checks passed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
