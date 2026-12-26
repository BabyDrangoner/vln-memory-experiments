"""Mac device adapters for the unchanged stage-3 policy and rollout code."""

from importlib.util import module_from_spec, spec_from_file_location
from types import ModuleType

import torch
from torch import nn


class _MPSLayerNorm(nn.LayerNorm):
    """Avoid nonfinite affine gradients from native LayerNorm on torch 2.5 MPS."""

    def forward(self, x):
        centered = x - x.mean(-1, keepdim=True)
        inv_std = torch.rsqrt(centered.square().mean(-1, keepdim=True) + self.eps)
        return centered * inv_std * self.weight + self.bias


def _replace_norms(parent):
    for name, child in parent.named_children():
        if isinstance(child, nn.LayerNorm):
            if (
                len(child.normalized_shape) != 1
                or child.weight is None
                or child.bias is None
            ):
                raise ValueError("Expected a one-dimensional affine Router LayerNorm")
            norm = _MPSLayerNorm(child.normalized_shape, eps=child.eps)
            norm.weight, norm.bias = child.weight, child.bias
            setattr(parent, name, norm)
        else:
            _replace_norms(child)


def router(device: str) -> nn.Module:
    from model import Router

    net = Router()
    del net.g_read, net.l_read
    if torch.device(device).type == "mps":
        _replace_norms(net)
    return net.to(device).train()


def batches(device: str) -> ModuleType:
    import batch

    spec = spec_from_file_location("_mac_batch", batch.__file__)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the rollout module")
    local = module_from_spec(spec)
    spec.loader.exec_module(local)

    # Temporary NumPy buffers may be reused immediately after this call.
    def asgpu(array):
        return torch.from_numpy(array).to(device, non_blocking=False)

    local.asgpu = asgpu
    return local
