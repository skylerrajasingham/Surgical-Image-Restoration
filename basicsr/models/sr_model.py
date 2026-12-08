import csv
import numpy as np
import torch
from collections import OrderedDict
from os import path as osp
from tqdm import tqdm

from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.metrics import calculate_metric
from basicsr.utils import get_root_logger, imwrite, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY
from .base_model import BaseModel
import torch.nn.functional as F
from basicsr.archs.pwcnet import PWCNet
import math

REPO_ROOT = osp.abspath(osp.join(osp.dirname(__file__), osp.pardir, osp.pardir))
DEFAULT_ALIGN_WEIGHTS = 'experiments/pretrained_models/pwcnet/network-default.pytorch'


def resolve_align_weights(opt):
    """Path of the PWC-Net weights used to align outputs with the (unaligned) GT frames.

    Set ``path: pretrain_network_align`` in the YAML to override; relative paths are resolved against the repo root.
    """
    path = opt['path'].get('pretrain_network_align') or DEFAULT_ALIGN_WEIGHTS
    path = osp.expanduser(path)
    if not osp.isabs(path):
        path = osp.join(REPO_ROOT, path)
    if not osp.isfile(path):
        raise FileNotFoundError(
            f'PWC-Net weights not found at {path}. Download sniklaus/pytorch-pwc network-default.pytorch '
            '(http://content.sniklaus.com/github/pytorch-pwc/network-default.pytorch) there, or set '
            'path: pretrain_network_align in the YAML.')
    return path


@MODEL_REGISTRY.register()
class SRModel(BaseModel):
    """Base SR model for single image super-resolution."""

    def __init__(self, opt):
        super(SRModel, self).__init__(opt)

        # define network
        self.net_g = build_network(opt['network_g'])
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)
        self.align_net = PWCNet(load_pretrained=True, weights_path=resolve_align_weights(self.opt))
        # load pretrained models
        load_path = self.opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            param_key = self.opt['path'].get('param_key_g', 'params')
            self.load_network(self.net_g, load_path, self.opt['path'].get('strict_load_g', True), param_key)

        if self.is_train:
            self.init_training_settings()

    def init_training_settings(self):
        self.net_g.train()
        train_opt = self.opt['train']

        self.ema_decay = train_opt.get('ema_decay', 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(f'Use Exponential Moving Average with decay: {self.ema_decay}')
            # define network net_g with Exponential Moving Average (EMA)
            # net_g_ema is used only for testing on one GPU and saving
            # There is no need to wrap with DistributedDataParallel
            self.net_g_ema = build_network(self.opt['network_g']).to(self.device)
            # load pretrained model
            load_path = self.opt['path'].get('pretrain_network_g', None)
            if load_path is not None:
                self.load_network(self.net_g_ema, load_path, self.opt['path'].get('strict_load_g', True), 'params_ema')
            else:
                self.model_ema(0)  # copy net_g weight
            self.net_g_ema.eval()
        self.align_net = self.align_net.to(self.device)
        # define losses
        if train_opt.get('pixel_opt'):
            self.cri_pix = build_loss(train_opt['pixel_opt']).to(self.device)
        else:
            self.cri_pix = None

        if train_opt.get('perceptual_opt'):
            self.cri_perceptual = build_loss(train_opt['perceptual_opt']).to(self.device)
        else:
            self.cri_perceptual = None

        if self.cri_pix is None and self.cri_perceptual is None:
            raise ValueError('Both pixel and perceptual losses are None.')

        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net_g.named_parameters():
            if v.requires_grad:
                optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'Params {k} will not be optimized.')

        optim_type = train_opt['optim_g'].pop('type')
        self.optimizer_g = self.get_optimizer(optim_type, optim_params, **train_opt['optim_g'])
        self.optimizers.append(self.optimizer_g)

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)
        if 'sam' in data:
            self.sam = data['sam'].to(self.device)
    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq)

        l_total = 0
        loss_dict = OrderedDict()
        # pixel loss
        if self.cri_pix:
            # The GT is an adjacent clean frame, not pixel-aligned: warp it onto the prediction with PWC-Net and
            # compare only where the warp is valid (mask).
            # Multi-scale archs (ConvIR, FocalNet) return [1/4, 1/2, full] outputs in training mode: sum the aligned,
            # masked L1 over every scale against the GT resized to that scale.
            # Diagnostic options (capacity-vs-loss study; defaults = the authors' loss, unchanged):
            #  train.align_mode: 'output' (flow from (gt, out), gradients through PWC-Net), 'output_detach' (same flow,
            #    but estimated from out.detach() without grad, so the net cannot make itself easier to warp), 'input'
            #    (flow from (gt, lq) once per batch: a fixed target independent of the output).
            #  train.mask_norm: divide the masked L1 by the valid-pixel count instead of all pixels, so shrinking the
            #    mask no longer lowers the loss.
            align_mode = self.opt['train'].get('align_mode', 'output')
            mask_norm = self.opt['train'].get('mask_norm', False)
            outputs = self.output if isinstance(self.output, (list, tuple)) else [self.output]
            if align_mode == 'input':
                with torch.no_grad():
                    fixed_target, fixed_mask, _ = self.align_net(self.gt, self.lq, scale=1.0)
            l_pix = 0
            for out in outputs:
                gt = self.gt
                if out.shape[-2:] != gt.shape[-2:]:
                    gt = F.interpolate(gt, size=out.shape[-2:], mode='bilinear', align_corners=False)
                if align_mode == 'output':
                    aligned_pred, mask, _ = self.align_net(gt, out, scale=1.0)
                elif align_mode == 'output_detach':
                    with torch.no_grad():
                        aligned_pred, mask, _ = self.align_net(gt, out.detach(), scale=1.0)
                elif align_mode == 'input':
                    aligned_pred, mask = fixed_target, fixed_mask
                    if out.shape[-2:] != aligned_pred.shape[-2:]:
                        aligned_pred = F.interpolate(aligned_pred, size=out.shape[-2:], mode='bilinear',
                                                     align_corners=False)
                        # a low-res pixel is valid only if every full-res pixel under it is
                        mask = (F.adaptive_avg_pool2d(mask, out.shape[-2:]) > 0.999).float()
                else:
                    raise ValueError(f'Unknown train.align_mode: {align_mode}')
                if mask_norm:
                    l_pix = l_pix + self.cri_pix.loss_weight * (torch.abs(out - aligned_pred) * mask).sum() / (
                        mask.sum() * out.shape[1] + 1e-6)
                else:
                    l_pix = l_pix + self.cri_pix(out * mask, aligned_pred * mask)
            self.output = outputs[-1]
            l_total += l_pix
            loss_dict['l_pix'] = l_pix
            loss_dict['mask_frac'] = mask.detach().mean()  # full-scale valid fraction; falling = net shrinking mask
        # perceptual loss
        if self.cri_perceptual:
            # Against the same PWC-aligned, masked full-scale target as the L1 (the raw GT frame is not pixel-aligned).
            if not self.cri_pix:
                raise ValueError('perceptual_opt needs pixel_opt: it reuses the aligned target and mask of the L1.')
            l_percep, l_style = self.cri_perceptual(self.output * mask, aligned_pred * mask)
            if l_percep is not None:
                l_total += l_percep
                loss_dict['l_percep'] = l_percep
            if l_style is not None:
                l_total += l_style
                loss_dict['l_style'] = l_style

        l_total.backward()
        # train.grad_clip_norm: clip the global grad norm (off when unset). The pre-clip norm is logged either way.
        clip = self.opt['train'].get('grad_clip_norm')
        grad_norm = torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), clip if clip else float('inf'))
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)
        self.log_dict['grad_norm'] = grad_norm.item()
        # Largest BatchNorm running_var: diverging activations show up here long before the loss notices
        # (train-mode BN normalises them away). inf means the stats are already broken.
        bn_vars = [m.running_var.max() for m in self.get_bare_model(self.net_g).modules()
                   if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.running_var is not None]
        if bn_vars:
            self.log_dict['bn_var_max'] = torch.stack(bn_vars).max().item()

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
    def tile_process(self):
        """It will first crop input images to tiles, and then process each tile.
        Finally, all the processed tiles are merged into one images.
        Modified from: https://github.com/ata4/esrgan-launcher
        """
        self.scale=1
        batch, channel, height, width = self.lq.shape
        output_height = height * self.scale
        output_width = width * self.scale
        output_shape = (batch, channel, output_height, output_width)
        tile_size=128
        tile_pad=0
        # start with black image
        self.output = self.lq.new_zeros(output_shape)
        tiles_x = math.ceil(width / tile_size)
        tiles_y = math.ceil(height / tile_size)

        # loop over all tiles
        for y in range(tiles_y):
            for x in range(tiles_x):
                # extract tile from input image
                ofs_x = x * tile_size
                ofs_y = y * tile_size
                # input tile area on total image
                input_start_x = ofs_x
                input_end_x = min(ofs_x + tile_size, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + tile_size, height)

                # input tile area on total image with padding
                input_start_x_pad = max(input_start_x - tile_pad, 0)
                input_end_x_pad = min(input_end_x + tile_pad, width)
                input_start_y_pad = max(input_start_y - tile_pad, 0)
                input_end_y_pad = min(input_end_y + tile_pad, height)

                # input tile dimensions
                input_tile_width = input_end_x - input_start_x
                input_tile_height = input_end_y - input_start_y
                tile_idx = y * tiles_x + x + 1
                input_tile = self.lq[:, :, input_start_y_pad:input_end_y_pad, input_start_x_pad:input_end_x_pad]

                # upscale tile
                if hasattr(self, 'net_g_ema'):
                    self.net_g_ema.eval()
                    with torch.no_grad():
                        output_tile = self.net_g_ema(input_tile)
                else:
                    self.net_g.eval()
                    with torch.no_grad():
                        output_tile = self.net_g(input_tile)
                # except RuntimeError as error:
                #     print('Error', error)
                # print(f'\tTile {tile_idx}/{tiles_x * tiles_y}')

                # output tile area on total image
                output_start_x = input_start_x * self.opt['scale']
                output_end_x = input_end_x * self.opt['scale']
                output_start_y = input_start_y * self.opt['scale']
                output_end_y = input_end_y * self.opt['scale']

                # output tile area without padding
                output_start_x_tile = (input_start_x - input_start_x_pad) * self.opt['scale']
                output_end_x_tile = output_start_x_tile + input_tile_width * self.opt['scale']
                output_start_y_tile = (input_start_y - input_start_y_pad) * self.opt['scale']
                output_end_y_tile = output_start_y_tile + input_tile_height * self.opt['scale']

                # put tile into output image
                self.output[:, :, output_start_y:output_end_y,
                            output_start_x:output_end_x] = output_tile[:, :, output_start_y_tile:output_end_y_tile,
                                                                       output_start_x_tile:output_end_x_tile]


    def test(self):
        # self.tile_process()
        # self.output = self.output.to(self.gt.device)
        # self.lq = torch.flip(self.lq,dims=[-1])
        # self.o_opt = self.output
        # self.tile_process()
        # self.output = torch.flip(self.output,dims=[-1])
        # self.output = self.output.to(self.gt.device)
        # self.output  = (self.output+self.o_opt)/2
        # Archs that downsample without padding internally (e.g. Restormer, /8) need H, W to be multiples of
        # val.pad_multiple: reflect-pad the input and crop the output back.
        pad_multiple = self.opt.get('val', {}).get('pad_multiple', 1) or 1
        h, w = self.lq.shape[-2:]
        pad_h, pad_w = (-h) % pad_multiple, (-w) % pad_multiple
        lq = F.pad(self.lq, (0, pad_w, 0, pad_h), mode='reflect') if pad_h or pad_w else self.lq
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                self.output = self.net_g_ema(lq)
        else:
            self.net_g.eval()
            with torch.no_grad():
                self.output = self.net_g(lq)
            self.net_g.train()
        self.output = self.output[..., :h * self.opt['scale'], :w * self.opt['scale']]

    def test_selfensemble(self):
        # TODO: to be tested
        # 8 augmentations
        # modified from https://github.com/thstkdgus35/EDSR-PyTorch

        def _transform(v, op):
            # if self.precision != 'single': v = v.float()
            v2np = v.data.cpu().numpy()
            if op == 'v':
                tfnp = v2np[:, :, :, ::-1].copy()
            elif op == 'h':
                tfnp = v2np[:, :, ::-1, :].copy()
            elif op == 't':
                tfnp = v2np.transpose((0, 1, 3, 2)).copy()

            ret = torch.Tensor(tfnp).to(self.device)
            # if self.precision == 'half': ret = ret.half()

            return ret

        # prepare augmented data
        lq_list = [self.lq]
        for tf in 'v', 'h', 't':
            lq_list.extend([_transform(t, tf) for t in lq_list])

        # inference
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                out_list = [self.net_g_ema(aug) for aug in lq_list]
        else:
            self.net_g.eval()
            with torch.no_grad():
                out_list = [self.net_g_ema(aug) for aug in lq_list]
            self.net_g.train()

        # merge results
        for i in range(len(out_list)):
            if i > 3:
                out_list[i] = _transform(out_list[i], 't')
            if i % 4 > 1:
                out_list[i] = _transform(out_list[i], 'h')
            if (i % 4) % 2 == 1:
                out_list[i] = _transform(out_list[i], 'v')
        output = torch.cat(out_list, dim=0)

        self.output = output.mean(dim=0, keepdim=True)

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        if self.opt['rank'] == 0:
            self.nondist_validation(dataloader, current_iter, tb_logger, save_img)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metrics') is not None
        use_pbar = self.opt['val'].get('pbar', False)

        if with_metrics:
            if not hasattr(self, 'metric_results'):  # only execute in the first run
                self.metric_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}
            # initialize the best metric results for each dataset_name (supporting multiple validation datasets)
            self._initialize_best_metric_results(dataset_name)
        # zero self.metric_results
        if with_metrics:
            self.metric_results = {metric: 0 for metric in self.metric_results}

        metric_data = dict()
        # per-image rows: name, mask coverage and every metric (also written to CSV in test mode)
        per_image = []
        if use_pbar:
            pbar = tqdm(total=len(dataloader), unit='image')

        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            self.feed_data(val_data)
            self.test()
            # get_current_visuals() replaces self.gt with the GT warped onto the output; keep the raw pair for the
            # alignment-failure penalty below
            gt_raw, lq_raw = getattr(self, 'gt', None), self.lq

            visuals = self.get_current_visuals()
            sr_img = tensor2img([visuals['result']])
            w_img =  tensor2img([visuals['result_o']])
            # mean |output - input| (0-255): a destroyed output (blown-out white / stripes / noise) is far from its input
            out_mae = float(np.abs(w_img.astype(np.float32) - tensor2img([visuals['lq']]).astype(np.float32)).mean())
            metric_data['img'] = sr_img
            if 'gt' in visuals:
                gt_img = tensor2img([visuals['gt']])
                metric_data['img2'] = gt_img
                del self.gt

            # tentative for out of GPU memory
            del self.lq
            del self.output
            torch.cuda.empty_cache()

            if save_img:
                if self.opt['is_train']:
                    save_img_path = osp.join(self.opt['path']['visualization'], img_name,
                                             f'{img_name}_{current_iter}.png')
                else:
                    if self.opt['val']['suffix']:
                        save_img_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                 f'{img_name}_{self.opt["val"]["suffix"]}.png')
                    else:
                        save_img_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                 f'{img_name}_{self.opt["name"]}.png')
                imwrite(w_img, save_img_path)

            row = {'img': img_name, 'mask_frac': visuals['mask_frac'], 'out_mae': out_mae}
            if with_metrics:
                # calculate metrics
                for name, opt_ in self.opt['val']['metrics'].items():
                    row[name] = float(calculate_metric(metric_data, opt_))
                if gt_raw is not None:
                    self._apply_align_fail_penalty(row, gt_raw, lq_raw)
            del gt_raw, lq_raw
            per_image.append(row)
            if use_pbar:
                pbar.update(1)
                pbar.set_description(f'Test {img_name}')
        if use_pbar:
            pbar.close()

        if with_metrics:
            # Metrics compare output*mask with warped_gt*mask. Images whose mask collapsed (would score PSNR ~inf, SSIM ~1)
            # already carry the input's score (_apply_align_fail_penalty); unscorable pairs are NaN. Average the finite
            # values and report the counts (_log_mask_stats).
            for metric in self.metric_results.keys():
                vals = np.array([r[metric] for r in per_image], dtype=np.float64)
                finite = np.isfinite(vals)
                self.metric_results[metric] = float(vals[finite].mean()) if finite.any() else float('nan')
                # update the best metric result
                self._update_best_metric_result(dataset_name, metric, self.metric_results[metric], current_iter)

            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)
            self._log_mask_stats(dataset_name, per_image)
            self._log_clean_metrics(current_iter, dataset_name, per_image, tb_logger)

        if not self.opt['is_train'] and per_image:
            self._write_per_image_csv(dataset_name, per_image)

    def _apply_align_fail_penalty(self, row, gt_raw, lq):
        """Penalise images whose GT->output warp collapsed (mask_frac < val.min_mask_frac, default 0.5).

        With few valid pixels, output*mask and warped_gt*mask are mostly zeros, so the metrics come out near-perfect
        (PSNR 35-57 dB or inf, SSIM ~1) and failures raise the mean. Such an image counts as an alignment failure and gets
        the input's own score on it (GT warped onto the input, same metrics): no better than doing nothing. If the input's
        warp also fails, the pair cannot be aligned for any method and its metrics are NaN (excluded, same for every
        method). The authors'-protocol values are kept as <metric>_raw.
        """
        min_frac = self.opt['val'].get('min_mask_frac', 0.5)
        metrics = self.opt['val']['metrics']
        for name in metrics:
            row[f'{name}_raw'] = row[name]
        row['align_fail'], row['mask_in'] = 0, float('nan')
        if row['mask_frac'] >= min_frac:
            return
        row['align_fail'] = 1
        with torch.no_grad():
            a_in, m_in, _ = self.align_net(gt_raw, lq)
        row['mask_in'] = m_in.float().mean().item()
        if row['mask_in'] < min_frac:
            for name in metrics:
                row[name] = float('nan')
            return
        data = {'img': tensor2img([(lq * m_in).detach().cpu()]), 'img2': tensor2img([(a_in * m_in).detach().cpu()])}
        for name, opt_ in metrics.items():
            row[name] = float(calculate_metric(data, opt_))

    def _log_mask_stats(self, dataset_name, per_image):
        min_frac = self.opt['val'].get('min_mask_frac', 0.5)
        fracs = np.array([r['mask_frac'] for r in per_image])
        n_fail = sum(r.get('align_fail', 0) for r in per_image)
        n_unscorable = sum(1 for r in per_image if r.get('align_fail', 0) and r['mask_in'] < min_frac)
        n_nonfinite = sum(1 for r in per_image if any(
            isinstance(v, float) and not math.isfinite(v)
            for k, v in r.items() if k not in ('img', 'mask_frac', 'mask_in') and not k.endswith('_raw')))
        get_root_logger().info(
            f'Mask stats {dataset_name}: {len(per_image)} images, mask_frac mean {fracs.mean():.4f} '
            f'min {fracs.min():.4f}; {n_fail} alignment failures (mask < {min_frac}) scored as the input, '
            f'{n_unscorable} of them unscorable (input warp also < {min_frac}); '
            f'{n_nonfinite} with a non-finite metric (excluded from the means above)')
        if any('psnr_raw' in r for r in per_image):
            raw = {m: np.array([r[f'{m}_raw'] for r in per_image], dtype=np.float64) for m in self.metric_results}
            get_root_logger().info(
                f'Authors\' protocol {dataset_name} (no failure penalty, finite only; rewards collapsed masks): ' +
                ', '.join(f'{m} {v[np.isfinite(v)].mean():.4f}' for m, v in raw.items() if np.isfinite(v).any()))

    def _log_clean_metrics(self, current_iter, dataset_name, per_image, tb_logger):
        """Broken-output count and means over the clean subset (use these, not the masked means, to pick checkpoints).

        The masked metrics reward broken outputs: PWC-Net cannot match them to the GT, the mask collapses and PSNR goes
        to 35-57 dB or inf. Broken = mean |output - input| > val.broken_mae (default 60, 0-255). Clean = not broken and
        mask_frac >= val.clean_mask_frac (default 0.9). Same rules as scripts/analysis/analyze_test_results.py.
        """
        broken_mae = self.opt['val'].get('broken_mae', 60)
        clean_frac = self.opt['val'].get('clean_mask_frac', 0.9)
        n_broken = sum(r['out_mae'] > broken_mae for r in per_image)
        clean = [r for r in per_image if r['out_mae'] <= broken_mae and r['mask_frac'] >= clean_frac]
        means = {}
        for metric in self.metric_results:
            vals = np.array([r[metric] for r in clean], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            means[metric] = float(vals.mean()) if vals.size else float('nan')
        get_root_logger().info(
            f'Clean subset {dataset_name}: {n_broken} broken outputs (mae > {broken_mae}), {len(clean)}/{len(per_image)} '
            f'clean images (mask >= {clean_frac}): ' + ', '.join(f'{k} {v:.4f}' for k, v in means.items()))
        if tb_logger:
            tb_logger.add_scalar(f'metrics/{dataset_name}/n_broken', n_broken, current_iter)
            tb_logger.add_scalar(f'metrics/{dataset_name}/n_clean', len(clean), current_iter)
            tb_logger.add_scalar(f'metrics/{dataset_name}/n_align_fail',
                                 sum(r.get('align_fail', 0) for r in per_image), current_iter)
            for k, v in means.items():
                tb_logger.add_scalar(f'metrics/{dataset_name}/{k}_clean', v, current_iter)

    def _write_per_image_csv(self, dataset_name, per_image):
        csv_path = osp.join(self.opt['path']['results_root'], f'metrics_{dataset_name}.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
            writer.writeheader()
            writer.writerows(per_image)
        get_root_logger().info(f'Per-image metrics written to {csv_path}')

    def _log_validation_metric_values(self, current_iter, dataset_name, tb_logger):
        log_str = f'Validation {dataset_name}\n'
        for metric, value in self.metric_results.items():
            log_str += f'\t # {metric}: {value:.4f}'
            if hasattr(self, 'best_metric_results'):
                log_str += (f'\tBest: {self.best_metric_results[dataset_name][metric]["val"]:.4f} @ '
                            f'{self.best_metric_results[dataset_name][metric]["iter"]} iter')
            log_str += '\n'

        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(f'metrics/{dataset_name}/{metric}', value, current_iter)

    def get_current_visuals(self):
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq.detach().cpu()
        # if self.align_net.device!=self.output.device:
        self.align_net =self.align_net.to(self.output.device)
        align_gt,mask,_  =self.align_net(self.gt,self.output)
        out_dict['mask_frac'] = mask.float().mean().item()  # fraction of pixels where the GT warp is valid
        self.output_nomask = self.output
        self.output=self.output*mask
        self.gt = align_gt*mask
        out_dict['result'] = self.output.detach().cpu()
        out_dict['result_o']=self.output_nomask.detach().cpu()
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):
        if hasattr(self, 'net_g_ema'):
            self.save_network([self.net_g, self.net_g_ema], 'net_g', current_iter, param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)
