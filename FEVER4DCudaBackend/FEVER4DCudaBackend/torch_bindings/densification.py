import torch

from FEVER4DCudaBackend import _C


def compute_dead_mask(
    spatial_means: torch.Tensor,
    raw_spatial_scales: torch.Tensor,
    raw_left_isoclinic_rotations: torch.Tensor,
    raw_right_isoclinic_rotations: torch.Tensor,
    raw_opacities: torch.Tensor,
    camera_centers: torch.Tensor,
    raw_opacity_threshold: float,
    min_camera_distance: float,
) -> torch.Tensor:
    return _C.compute_dead_mask(
        spatial_means, raw_spatial_scales, raw_left_isoclinic_rotations, raw_right_isoclinic_rotations, raw_opacities, camera_centers,
        raw_opacity_threshold, min_camera_distance,
    )
