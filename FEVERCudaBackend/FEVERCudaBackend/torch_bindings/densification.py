import torch

from FEVERCudaBackend import _C


def add_noise(
    raw_scales: torch.Tensor,
    raw_rotations: torch.Tensor,
    raw_opacities: torch.Tensor,
    means: torch.Tensor,
    current_lr: float,
) -> None:
    _C.add_noise(raw_scales, raw_rotations, raw_opacities, means, current_lr)
