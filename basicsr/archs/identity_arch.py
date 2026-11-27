import torch
from torch import nn

from basicsr.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class Identity(nn.Module):
    """Returns the input unchanged: scores the degraded input against the GT ("do nothing" baseline).

    Has a dummy parameter so the optimizer/EMA/print helpers don't break on an empty network.
    """

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x):
        return x
