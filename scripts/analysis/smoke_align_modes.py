"""GPU smoke test for SRModel's train.align_mode / train.mask_norm (capacity-vs-loss study). No outputs are written.

Checks, on one real training batch with ConvIR-L:
  1. default (align_mode output, mask_norm false) gives exactly the authors' loss, recomputed by hand;
  2. every mode gives a finite loss and finite grads for net_g;
  3. output_detach / input send no gradient into PWC-Net (align_net params keep .grad None), output does;
Usage (GPU node): PYTHONPATH=. python scripts/analysis/smoke_align_modes.py -opt options/train/allinone/train_convir_diag_input_norm_allinone.yml
"""
import sys
from os import path as osp

import torch
import torch.nn.functional as F

REPO = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)
from basicsr.data import build_dataset  # noqa: E402
from basicsr.models import build_model  # noqa: E402
from basicsr.utils.options import parse_options  # noqa: E402


def authors_loss(model):
    """The loss as it was before align_mode existed (sr_model.py at commit 50328cb)."""
    outputs = model.net_g(model.lq)
    l_pix = 0
    for out in outputs:
        gt = model.gt
        if out.shape[-2:] != gt.shape[-2:]:
            gt = F.interpolate(gt, size=out.shape[-2:], mode='bilinear', align_corners=False)
        aligned, mask, _ = model.align_net(gt, out, scale=1.0)
        l_pix = l_pix + model.cri_pix(out * mask, aligned * mask)
    return l_pix


def main():
    sys.argv += ['--force_yml', 'name=smoke_align_modes', 'logger:use_tb_logger=false']
    opt, _ = parse_options(REPO, is_train=True)
    opt['train']['ema_decay'] = 0
    ds_opt = dict(opt['datasets']['train'], phase='train', scale=1)
    ds = build_dataset(ds_opt)
    batch = torch.utils.data.default_collate([ds[i] for i in range(2)])

    torch.manual_seed(0)
    model = build_model(opt)
    model.feed_data(batch)
    init = {k: v.clone() for k, v in model.net_g.state_dict().items()}
    results = {}
    for mode, norm in [('output', False), ('output_detach', False), ('input', False), ('output_detach', True),
                       ('input', True)]:
        model.net_g.load_state_dict(init)
        model.net_g.train()
        for p in model.align_net.parameters():
            p.grad = None
        model.opt['train']['align_mode'], model.opt['train']['mask_norm'] = mode, norm  # build_model deep-copies opt
        model.optimizer_g.zero_grad()
        model.optimize_parameters(0)  # runs one Adam step; loss is computed before the step
        l = model.log_dict['l_pix']
        n_pwc = sum(p.grad is not None for p in model.align_net.parameters())
        pwc_grad = n_pwc > 0
        net_grad_ok = all(torch.isfinite(p.grad).all() for p in model.net_g.parameters() if p.grad is not None)
        results[(mode, norm)] = l
        print(f'{mode:14s} mask_norm={norm!s:5s} l_pix={l:.6f} mask_frac={model.log_dict["mask_frac"]:.3f} '
              f'grad_norm={model.log_dict["grad_norm"]:.3g} net_grads_finite={net_grad_ok} pwc_grad={pwc_grad}')
        assert torch.isfinite(torch.tensor(l)) and net_grad_ok
        assert pwc_grad == (mode == 'output'), f'unexpected PWC-Net gradient state for {mode}'

    model.net_g.load_state_dict(init)
    model.net_g.train()
    with torch.no_grad():
        torch.manual_seed(0)
        ref = authors_loss(model).item()
    print(f'authors loss recomputed: {ref:.6f} vs default mode {results[("output", False)]:.6f}')
    assert abs(ref - results[('output', False)]) < 1e-5 * max(1.0, abs(ref)), 'default mode changed the loss'
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
