import importlib
from copy import deepcopy
from os import path as osp

from basicsr.utils import get_root_logger, scandir
from basicsr.utils.registry import ARCH_REGISTRY

__all__ = ['build_network']

# automatically scan and import arch modules for registry
# scan all the files under the 'archs' folder and collect files ending with '_arch.py'
arch_folder = osp.dirname(osp.abspath(__file__))
arch_filenames = [osp.splitext(osp.basename(v))[0] for v in scandir(arch_folder) if v.endswith('_arch.py')]
# import all the arch modules. Some archs need optional deps (mamba_ssm, natten, timm, ...) or, like restorerwkv,
# compile missing CUDA sources at import time; a failure there must not break every other model, so it is logged and
# reported only if that arch is actually requested.
# Do NOT log here: get_root_logger() at import time would initialise the 'basicsr' logger before train.py/test.py
# attach their log file, and no .log file would be written. Failures are logged on the first build_network call.
_arch_modules = []
_failed_arch_modules = {}
_failures_logged = False
for file_name in arch_filenames:
    try:
        _arch_modules.append(importlib.import_module(f'basicsr.archs.{file_name}'))
    except Exception as e:  # noqa: BLE001
        _failed_arch_modules[file_name] = f'{type(e).__name__}: {e}'


def build_network(opt):
    global _failures_logged
    if _failed_arch_modules and not _failures_logged:
        _failures_logged = True
        get_root_logger().warning('Skipped arch modules that failed to import: ' +
                                  '; '.join(f'{k} ({v})' for k, v in _failed_arch_modules.items()))
    opt = deepcopy(opt)
    network_type = opt.pop('type')
    try:
        net_cls = ARCH_REGISTRY.get(network_type)
    except KeyError as e:
        failed = '; '.join(f'{k}: {v}' for k, v in _failed_arch_modules.items())
        raise KeyError(f'{e.args[0]} Arch modules that failed to import: {failed or "none"}') from e
    net = net_cls(**opt)
    logger = get_root_logger()
    logger.info(f'Network [{net.__class__.__name__}] is created.')
    return net
