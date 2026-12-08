"""FasterHTGS4D/utils.py"""

import io
import warnings
import contextlib
from dataclasses import dataclass

import torch

import Framework
from Datasets.Base import BaseDataset
from Datasets.utils import BasicPointCloud, KeyframePointCloud, TemporalPointCloud
from Logging import Logger
from Optim.knn_utils import compute_root_mean_squared_knn_distances


def enable_expandable_segments() -> bool:
    """Return True if 'expandable_segments' allocator feature is available on this device."""
    torch.cuda.memory._set_allocator_settings('expandable_segments:True')
    stderr_buffer = io.StringIO()
    with contextlib.redirect_stderr(stderr_buffer), warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter('always')
        torch.empty(1, device='cuda')  # allocate gpu memory to trigger potential warning
    stderr_output = stderr_buffer.getvalue()
    for warning in caught_warnings:
        if 'expandable_segments' in str(warning.message):
            return False
    if 'expandable_segments' in stderr_output:
        return False
    return True


def carve(points: torch.Tensor, dataset: BaseDataset, in_all_frustums: bool, enforce_alpha: bool) -> torch.Tensor:
    """
    Carves away points based on visibility and alpha.
    - Points that are never in-frustum in any view are removed.
    - If in_all_frustums=True, points not in-frustum in all views are removed.
    - If enforce_alpha=True, points that project to a pixel with alpha=0 in any view (where the point is in-frustum) are removed.
    """
    Logger.log_info(f'removing points that would not be visible in any training view (in_all_frustums={in_all_frustums}, enforce_alpha={enforce_alpha})')
    in_frustum_any = torch.zeros(points.shape[0], dtype=torch.bool, device=points.device)
    in_frustum_all = torch.ones_like(in_frustum_any)
    in_alpha_all = torch.ones_like(in_frustum_any)
    dilation_kernel = torch.ones(1, 1, 3, 3) if enforce_alpha else None
    for view in dataset:
        xy_screen, _, in_frustum = view.project_points(points)
        in_frustum_any |= in_frustum
        if in_all_frustums:
            in_frustum_all &= in_frustum
        if enforce_alpha and in_frustum.any() and (alpha_gt := view.alpha) is not None:
            alpha_gt = torch.nn.functional.conv2d(alpha_gt[None], dilation_kernel, padding=1)[0] > 0
            xy_screen = torch.floor(xy_screen[in_frustum]).long()
            valid_alpha = alpha_gt[0, xy_screen[:, 1], xy_screen[:, 0]] > 0
            in_alpha_all[in_frustum] &= valid_alpha
    valid_mask = in_frustum_any & in_alpha_all & in_frustum_all
    return points[valid_mask].contiguous()


def quaternion_to_left_isoclinic(quaternions: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    # add batch dimension if not present
    if batch_dim_added := quaternions.dim() == 1:
        quaternions = quaternions[None]
    if normalize:
        quaternions = torch.nn.functional.normalize(quaternions)
    R = torch.empty((quaternions.shape[0], 4, 4), dtype=quaternions.dtype, device=quaternions.device)
    a, b, c, d = torch.unbind(quaternions, dim=1)

    R[:, 0, 0] = a
    R[:, 0, 1] = -b
    R[:, 0, 2] = -c
    R[:, 0, 3] = -d
    R[:, 1, 0] = b
    R[:, 1, 1] = a
    R[:, 1, 2] = -d
    R[:, 1, 3] = c
    R[:, 2, 0] = c
    R[:, 2, 1] = d
    R[:, 2, 2] = a
    R[:, 2, 3] = -b
    R[:, 3, 0] = d
    R[:, 3, 1] = -c
    R[:, 3, 2] = b
    R[:, 3, 3] = a
    return R[0] if batch_dim_added else R


def quaternion_to_right_isoclinic(quaternions: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    # add batch dimension if not present
    if batch_dim_added := quaternions.dim() == 1:
        quaternions = quaternions[None]
    if normalize:
        quaternions = torch.nn.functional.normalize(quaternions)
    R = torch.empty((quaternions.shape[0], 4, 4), dtype=quaternions.dtype, device=quaternions.device)
    p, q, r, s = torch.unbind(quaternions, dim=1)

    R[:, 0, 0] = p
    R[:, 0, 1] = -q
    R[:, 0, 2] = -r
    R[:, 0, 3] = -s
    R[:, 1, 0] = q
    R[:, 1, 1] = p
    R[:, 1, 2] = s
    R[:, 1, 3] = -r
    R[:, 2, 0] = r
    R[:, 2, 1] = -s
    R[:, 2, 2] = p
    R[:, 2, 3] = q
    R[:, 3, 0] = s
    R[:, 3, 1] = r
    R[:, 3, 2] = -q
    R[:, 3, 3] = p
    return R[0] if batch_dim_added else R


def build_4d_rotation(quaternions_left: torch.Tensor, quaternions_right: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """Constructs 4x4 rotation matrices from two quaternions representing a left/right isoclinic rotation respectively."""
    R_left = quaternion_to_left_isoclinic(quaternions_left, normalize=normalize)
    R_right = quaternion_to_right_isoclinic(quaternions_right, normalize=normalize)
    R = R_left @ R_right
    return R


def factorize_4d_rotation(R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of build_4d_rotation: the left and right isoclinic quaternions of 4x4 rotation matrices (N, 4, 4)."""
    # the isoclinic matrices L_i R_j are orthogonal with squared norm 4, so projecting R onto them yields the rank-one matrix a b^T
    basis = torch.eye(4, dtype=R.dtype, device=R.device)
    products = quaternion_to_left_isoclinic(basis, normalize=False)[:, None] @ quaternion_to_right_isoclinic(basis, normalize=False)[None]  # (4, 4, 4, 4)
    coefficients = torch.einsum('nkl,ijkl->nij', R, products) / 4.0
    U, S, Vh = torch.linalg.svd(coefficients)
    scale = S[:, :1].sqrt()
    return U[:, :, 0] * scale, Vh[:, 0] * scale


@dataclass(init=False)
class GaussianPointCloud4D(BasicPointCloud):
    """Point cloud with per-point 4d Gaussian attributes, missing attributes default to those of the FasterHTGS4D initialization."""
    timestamps: torch.Tensor  # (N, 1) tensor containing the timestamps in normalized time
    temporal_sigmas: torch.Tensor  # (N, 1) tensor containing the temporal sigmas in normalized time
    velocities: torch.Tensor | None = None  # (N, 3) tensor containing the velocities in scene units per unit of normalized time (optional)
    _scales: torch.Tensor | None = None  # (N, 3) tensor containing the spatial sigmas (optional)
    _initial_scale_multiplier: float = 1.0  # multiplier applied to the default scales
    _initial_opacity: float = 0.1  # opacity of all points

    def __init__(
        self,
        positions: torch.Tensor,
        colors: torch.Tensor | None,
        timestamps: torch.Tensor,
        temporal_sigmas: torch.Tensor,
        velocities: torch.Tensor | None = None,
        scales: torch.Tensor | None = None,
        initial_scale_multiplier: float = 1.0,
        initial_opacity: float = 0.1,
    ) -> None:
        self.positions = positions
        self.colors = colors if colors is not None else torch.full_like(positions, 0.5)
        self.timestamps, self.temporal_sigmas, self.velocities, self._scales = timestamps, temporal_sigmas, velocities, scales
        self._initial_scale_multiplier, self._initial_opacity = initial_scale_multiplier, initial_opacity
        self.__post_init__()

    def __post_init__(self):
        """Validates the input data and moves it to RAM as float32."""
        n_points = self.positions.shape[0]
        for name, shape in (('timestamps', (n_points, 1)), ('temporal_sigmas', (n_points, 1)), ('velocities', (n_points, 3)), ('_scales', (n_points, 3))):
            if (val := getattr(self, name)) is not None and val.shape != shape:
                raise Framework.DatasetError(f'{name.lstrip("_")} must have shape {shape}, got {val.shape}')
        super().__post_init__()

    def __repr__(self):
        return f'GaussianPointCloud4D with {self.n_points:,} points'

    @classmethod
    def from_temporal(
        cls,
        point_cloud: BasicPointCloud | TemporalPointCloud,
        static_scales: torch.Tensor | None = None,
        initial_scale_multiplier: float = 1.0,
        initial_opacity: float = 0.1,
    ) -> 'GaussianPointCloud4D':
        """Static points get a random timestamp and a temporal sigma of sqrt(0.2), keyframe points their timestamp and half the keyframe
        spacing; with static_scales, keyframe points get 0.5 times the rms 3-nn distance."""
        if not isinstance(point_cloud, TemporalPointCloud):
            point_cloud = TemporalPointCloud(point_cloud)
        clouds, keyframes = point_cloud.clouds, point_cloud.keyframes
        n_static = point_cloud.static.n_points if point_cloud.static is not None else 0
        keyframe_times = [keyframe.timestamp for keyframe in keyframes]
        keyframe_sigma = 0.5 * min(b - a for a, b in zip(keyframe_times, keyframe_times[1:])) if len(keyframes) > 1 else 0.2 ** 0.5
        positions = torch.cat([cloud.positions for cloud in clouds])
        colors = torch.cat([cloud.colors if cloud.colors is not None else torch.full_like(cloud.positions, 0.5) for cloud in clouds])
        timestamps = torch.cat([torch.rand(n_static, 1) * 1.2 - 0.1] + [torch.full((keyframe.n_points, 1), keyframe.timestamp) for keyframe in keyframes])
        temporal_sigmas = torch.cat([torch.full((n_static, 1), 0.2 ** 0.5), torch.full((positions.shape[0] - n_static, 1), keyframe_sigma)])
        velocities = None
        if any(keyframe.velocities is not None for keyframe in keyframes):
            velocities = torch.cat([
                cloud.velocities if isinstance(cloud, KeyframePointCloud) and cloud.velocities is not None else torch.zeros_like(cloud.positions) for cloud in clouds
            ])
        scales = None if static_scales is None else torch.cat([static_scales.cpu(), compute_root_mean_squared_knn_distances(positions[n_static:]) * 0.5])[:, None].repeat(1, 3)
        return cls(positions, colors, timestamps, temporal_sigmas, velocities, scales, initial_scale_multiplier, initial_opacity)

    @property
    def scales(self) -> torch.Tensor:
        """Returns the spatial sigmas (N, 3), defaulting to the root mean squared distance to the three nearest neighbors times the initial scale multiplier."""
        scales = self._scales
        if scales is None:
            scales = (compute_root_mean_squared_knn_distances(self.positions) * self._initial_scale_multiplier)[:, None].repeat(1, 3)
        return scales

    @property
    def opacities(self) -> torch.Tensor:
        """Returns the opacities (N, 1), all set to the initial opacity."""
        return torch.full((self.n_points, 1), self._initial_opacity, dtype=torch.float32, device=self.positions.device)

    def covariance(self, min_temporal_sigma: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the 4d covariance as spatial sigmas (N, 3), temporal sigmas (N, 1) and left and right isoclinic quaternions (N, 4):
        axis-aligned without velocities, otherwise A A^T with A = [[diag(s), v sigma_t], [0, sigma_t]], whose temporal slices move with velocity v."""
        temporal_sigmas = self.temporal_sigmas.clamp_min(min_temporal_sigma)
        if self.velocities is None:
            rotations = torch.zeros((self.n_points, 4), dtype=torch.float32, device=self.positions.device)
            rotations[:, 0] = 1.0
            return self.scales, temporal_sigmas, rotations, rotations.clone()
        scales, temporal_sigmas = self.scales.cuda(), temporal_sigmas.cuda()
        A = torch.zeros((self.n_points, 4, 4), dtype=torch.float32, device='cuda')
        A[:, :3, :3] = torch.diag_embed(scales)
        A[:, :3, 3] = self.velocities.cuda() * temporal_sigmas
        A[:, 3, 3] = temporal_sigmas[:, 0]
        U, S, _ = torch.linalg.svd(A)
        order = U[:, 3].abs().argsort(dim=1)  # the axis closest to time becomes the temporal one
        U, S = U.gather(2, order[:, None].expand(-1, 4, -1)), S.gather(1, order)
        U[:, :, 3] *= torch.linalg.det(U).sign()[:, None]  # a proper rotation
        left_isoclinic_rotations, right_isoclinic_rotations = factorize_4d_rotation(U)
        return tuple(tensor.to(self.positions.device) for tensor in (S[:, :3], S[:, 3:], left_isoclinic_rotations, right_isoclinic_rotations))
