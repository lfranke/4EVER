"""FEVER4D/Model.py"""

import math

import torch
import numpy as np

import Framework
from Cameras.Perspective import PerspectiveCamera
from CudaUtils.MortonEncoding import morton_encode
from CudaUtils.MultinomialSampling import multinomial
from Datasets.Base import BaseDataset
from Datasets.utils import View
from Logging import Logger
from Methods.Base.Model import BaseModel
from Methods.FEVER4D.utils import build_4d_rotation, EllipsoidalPointCloud4D
from Methods.FEVER4D.Appearance import create_appearance_model
from Methods.FEVER4D.FEVER4DCudaBackend import FusedAdam, ObservationClock, initialize_density_falloff, update_3d_filter, compute_dead_mask
from Optim.adam_utils import replace_param_group_data, prune_param_groups, extend_param_groups, sort_param_groups, reset_state
from Optim.lr_utils import LRDecayPolicy
from Optim.ppisp import PPISPWrapper
import Thirdparty.TinyCudaNN as tcnn


TRUNCATION_VARIANCE_3DGS = -2 * math.log(1 / 255)  # roughly 11.083
TRUNCATION_SIGMA_3DGS = math.sqrt(TRUNCATION_VARIANCE_3DGS)  # roughly 3.329


def get_min_diameter(scales: torch.Tensor) -> torch.Tensor:
    """Returns the minimum diameter of the primitive."""
    return torch.min(scales, dim=-1, keepdim=True).values.mul(2.0)


def get_max_diameter(scales: torch.Tensor) -> torch.Tensor:
    """Returns the maximum diameter of the primitive."""
    return torch.max(scales, dim=-1, keepdim=True).values.mul(2.0)


class Ellipsoids(torch.nn.Module):
    """Stores a set of 4D ellipsoids."""

    def __init__(self, appearance_config: Framework.ConfigParameterList) -> None:
        super().__init__()
        self.appearance = create_appearance_model(appearance_config)
        self.register_parameter('_spatial_means', None)
        self.register_parameter('_temporal_means', None)
        self.register_parameter('_spatial_scales', None)
        self.register_parameter('_temporal_scales', None)
        self.register_parameter('_left_isoclinic_rotations', None)
        self.register_parameter('_right_isoclinic_rotations', None)
        self.register_parameter('_opacities', None)
        self.register_parameter('_confidences', None)
        self._densification_info = None
        self._relocation_scores = None
        self._structural_errors = None
        self._color_init_iterations = None
        self._color_init_candidates = None
        self.optimizer = None
        self.observation_clock: ObservationClock | None = None
        self.unobserved_relocation_iterations = 0
        self.percent_dense = 0.0
        self.training_cameras_extent = 1.0
        self._filter_3d = None
        self.distance2filter = 0
        self.lr_spatial_means = 0.0
        self.lr_spatial_means_scheduler = None
        self.frame_duration = 0.0
        self.distortion_s_scale = 0.0  # > 0 enables the per-pixel distortion output (render mode 3 or 4); set by the trainer from LOSS config
        self.distortion_normalize = True  # normalize core weights inside the distortion loss; set by the trainer from LOSS config
        self.max_opacity = 0.99  # transmittance floor (matches EVER)
        # activations (the raw opacity is the log optical depth along the maximum spatial diameter)
        self.opacity_activation = lambda x: -torch.expm1(-x.exp())
        self.inverse_opacity_activation = lambda y: (-torch.log1p(-y.clamp_max(self.max_opacity))).log()

    @property
    def spatial_means(self) -> torch.Tensor:
        """Returns the primitives' spatial means (N, 3)."""
        return self._spatial_means

    @property
    def temporal_means(self) -> torch.Tensor:
        """Returns the primitives' temporal means (N, 1)."""
        return self._temporal_means

    @property
    def means(self) -> torch.Tensor:
        """Returns the primitives' means (N, 4)."""
        return torch.cat([self._spatial_means, self._temporal_means], dim=1)

    @property
    def spatial_scales(self) -> torch.Tensor:
        """Returns the primitives' spatial scales (N, 3)."""
        return self._spatial_scales.exp()

    @property
    def raw_spatial_scales(self) -> torch.Tensor:
        """Returns the primitives' spatial scales in logspace (N, 3)."""
        return self._spatial_scales

    @property
    def temporal_scales(self) -> torch.Tensor:
        """Returns the primitives' temporal scales (N, 1)."""
        return self._temporal_scales.exp()

    @property
    def raw_temporal_scales(self) -> torch.Tensor:
        """Returns the primitives' temporal scales in logspace (N, 1)."""
        return self._temporal_scales

    @property
    def scales(self) -> torch.Tensor:
        """Returns the primitives' scales (N, 4)."""
        return torch.cat([self._spatial_scales, self._temporal_scales], dim=1).exp()

    @property
    def raw_scales(self) -> torch.Tensor:
        """Returns the primitives' scales in logspace (N, 4)."""
        return torch.cat([self._spatial_scales, self._temporal_scales], dim=1)

    @property
    def left_isoclinic_rotations(self) -> torch.Tensor:
        """Returns the primitives' left isoclinic rotations as quaternions (N, 4)."""
        return torch.nn.functional.normalize(self._left_isoclinic_rotations)

    @property
    def raw_left_isoclinic_rotations(self) -> torch.Tensor:
        """Returns the primitives' left isoclinic rotations as unnormalized quaternions (N, 4)."""
        return self._left_isoclinic_rotations

    @property
    def right_isoclinic_rotations(self) -> torch.Tensor:
        """Returns the primitives' right isoclinic rotations as quaternions (N, 4)."""
        return torch.nn.functional.normalize(self._right_isoclinic_rotations)

    @property
    def raw_right_isoclinic_rotations(self) -> torch.Tensor:
        """Returns the primitives' right isoclinic rotations as unnormalized quaternions (N, 4)."""
        return self._right_isoclinic_rotations

    @property
    def rotations(self) -> torch.Tensor:
        """Returns the primitives' left and right isoclinic rotations as quaternions (N, 8)."""
        return torch.cat([
            torch.nn.functional.normalize(self._left_isoclinic_rotations),
            torch.nn.functional.normalize(self._right_isoclinic_rotations)
        ], dim=1)

    @property
    def raw_rotations(self) -> torch.Tensor:
        """Returns the primitives' rotations as unnormalized quaternions (N, 8)."""
        return torch.cat([self._left_isoclinic_rotations, self._right_isoclinic_rotations], dim=1)

    @property
    def opacities(self) -> torch.Tensor:
        """Returns the primitives' opacities (N, 1)."""
        return self.opacity_activation(self._opacities)

    @property
    def raw_opacities(self) -> torch.Tensor:
        """Returns the primitives' unactivated opacities (N, 1)."""
        return self._opacities

    @property
    def raw_appearance_parameters(self) -> dict[str, torch.Tensor]:
        """Returns the raw appearance parameters for the fused rasterizer kernels."""
        return self.appearance.raw_parameters

    def precomputed_colors(self, view: View, render_base: bool = True, render_residual: bool = True) -> dict[str, torch.Tensor]:
        """Computes the primitive colors outside the rasterizer (reference/debug path); the appearance models see the spatial means."""
        return self.appearance.precomputed_colors(self._spatial_means, view, render_base, render_residual)

    @property
    def confidences(self) -> torch.Tensor | None:
        """Returns the primitives' confidences (N, 1), if available."""
        return self._confidences.exp() if self._confidences is not None else None

    @property
    def densification_info(self) -> torch.Tensor:
        """Returns the current densification info buffers (2 or 3, N): [visibility count, grad, (absgrad)]."""
        return self._densification_info

    @property
    def relocation_scores(self) -> torch.Tensor:
        """Returns every primitive's largest impact since the last relocation (N,), inf if placed since then."""
        return self._relocation_scores

    @property
    def structural_errors(self) -> torch.Tensor:
        """Returns the structural error every primitive contributed to since the last densification step (N,)."""
        return self._structural_errors

    @property
    def covariances(self) -> torch.Tensor:
        """Returns the primitives' covariance matrices (N, 4, 4)."""
        R = build_4d_rotation(self.left_isoclinic_rotations, self.right_isoclinic_rotations, normalize=False)
        S = torch.diag_embed(self.scales)
        RS = R @ S
        return RS @ RS.transpose(-2, -1)

    def opacity_regularization_loss(self) -> torch.Tensor:
        """Encourages the primitives' opacities to be small."""
        return self.opacities.mean()

    def scale_regularization_loss(self) -> torch.Tensor:
        """Encourages the primitives' spatial scales to be small."""
        return self.spatial_scales.mean()

    def increase_appearance_degree(self) -> None:
        """Increases the used appearance degree."""
        self.appearance.increase_degree()

    def setup_3d_filter(self, dataset: 'BaseDataset') -> None:
        """Sets up a 3D filter (see appendix of https://arxiv.org/abs/2602.09999)."""
        Logger.log_info('using 3d filter with a minimum radius of one pixel')
        max_focal = 1e-12
        for view in dataset:
            if not isinstance(view.camera, PerspectiveCamera):
                raise Framework.ModelError('3d filter only supports perspective cameras')
            if view.camera.distortion is not None:
                Logger.log_warning('3d filter ignores all distortion parameters')
            max_focal = max(max_focal, max(view.camera.focal_x, view.camera.focal_y))
        # assume max_focal is focal length of the highest resolution camera
        self.distance2filter = 1.0 / max_focal
        self.compute_3d_filter(dataset)

    def compute_3d_filter(self, dataset: 'BaseDataset', clipping_tolerance: float = 0.15) -> None:
        """Computes the 3D filter from the spatial means (the temporal dimension is ignored)."""
        positions = self.spatial_means
        filter_3d = torch.full((positions.shape[0], 1), fill_value=torch.finfo(torch.float32).max, device=positions.device, dtype=torch.float32)
        visibility_mask = torch.zeros((positions.shape[0], 1), device=positions.device, dtype=torch.bool)
        # static rigs repeat every camera in each frame, so each camera pose is processed once
        unique_views = {(id(view.camera), view.c2w_numpy.tobytes()): view for view in dataset}
        for view in unique_views.values():
            if not isinstance(view.camera, PerspectiveCamera):
                raise Framework.ModelError('3d filter only supports perspective cameras')
            if view.camera.distortion is not None:
                Logger.log_warning('3d filter ignores all distortion parameters')
            update_3d_filter(
                positions,
                view.w2c,
                filter_3d,
                visibility_mask,
                view.camera.width,
                view.camera.height,
                view.camera.focal_x,
                view.camera.focal_y,
                view.camera.center_x,
                view.camera.center_y,
                view.camera.near_plane,
                view.camera.far_plane,
                clipping_tolerance,
                self.distance2filter,
            )
        filter_3d_max = filter_3d[visibility_mask].max()
        filter_3d = torch.where(visibility_mask, filter_3d, filter_3d_max, out=filter_3d)
        self._filter_3d = filter_3d.log()

    def initialize_from_point_cloud(self, point_cloud: EllipsoidalPointCloud4D, time_range: tuple[float, float], fps: float) -> None:
        """Initializes the model from a point cloud."""
        # temporal anti-aliasing
        duration_in_seconds = time_range[1] - time_range[0]
        self.frame_duration = 1 / (fps * duration_in_seconds)  # in normalized time
        min_temporal_scale = self.frame_duration  # for primitive extent = 2 * scale
        Logger.log_info(f'minimum temporal scale set to {min_temporal_scale:.4f} (extent of 2 frames)')
        # initial means
        spatial_means = point_cloud.positions.cuda()
        n_initial_primitives = spatial_means.shape[0]
        temporal_means = point_cloud.timestamps.cuda()
        Logger.log_info(f'number of primitives at initialization: {n_initial_primitives:,}')
        # initial covariances and opacities (the extent is TRUNCATION_SIGMA_3DGS times the Gaussian sigma)
        spatial_scales, temporal_scales, left_isoclinic_rotations, right_isoclinic_rotations = (tensor.cuda() for tensor in point_cloud.covariance(min_temporal_scale / TRUNCATION_SIGMA_3DGS))
        spatial_scales, temporal_scales = (spatial_scales * TRUNCATION_SIGMA_3DGS).log(), (temporal_scales * TRUNCATION_SIGMA_3DGS).log()
        opacities = self.inverse_opacity_activation(point_cloud.opacities.cuda())
        # initial appearance parameters
        self.appearance.initialize_parameters(n_initial_primitives, point_cloud.colors)
        # setup parameters
        self._spatial_means = torch.nn.Parameter(spatial_means.contiguous())
        self._temporal_means = torch.nn.Parameter(temporal_means.contiguous())
        self._spatial_scales = torch.nn.Parameter(spatial_scales.contiguous())
        self._temporal_scales = torch.nn.Parameter(temporal_scales.contiguous())
        self._left_isoclinic_rotations = torch.nn.Parameter(left_isoclinic_rotations.contiguous())
        self._right_isoclinic_rotations = torch.nn.Parameter(right_isoclinic_rotations.contiguous())
        self._opacities = torch.nn.Parameter(opacities.contiguous())

    def training_setup(self, training_wrapper, training_cameras_extent: float) -> None:
        """Sets up the optimizer."""
        self.percent_dense = training_wrapper.ADC.PERCENT_DENSE
        self.training_cameras_extent = training_cameras_extent

        gamma = training_wrapper.OPTIMIZER.OBSERVATION_CLOCK.GAMMA_GEOMETRY
        param_groups = [
            {'params': [self._spatial_means], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_INIT * self.training_cameras_extent, 'name': 'spatial_means', 'gamma': gamma},
            {'params': [self._temporal_means], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_TEMPORAL_MEANS * self.frame_duration, 'name': 'temporal_means', 'gamma': gamma},
            {'params': [self._spatial_scales], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_SCALES, 'name': 'spatial_scales', 'gamma': gamma},
            {'params': [self._temporal_scales], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_SCALES, 'name': 'temporal_scales', 'gamma': gamma},
            {'params': [self._left_isoclinic_rotations], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_ROTATIONS, 'name': 'left_isoclinic_rotations', 'gamma': gamma},
            {'params': [self._right_isoclinic_rotations], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_ROTATIONS, 'name': 'right_isoclinic_rotations', 'gamma': gamma},
            {'params': [self._opacities], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_OPACITIES, 'name': 'opacities', 'gamma': gamma},
        ]
        if training_wrapper.DENSIFICATION_MODE == 'confidence':
            # confidences in log space, placement iterations of the primitives awaiting color initialization (-1 otherwise)
            self._confidences = torch.nn.Parameter(torch.zeros_like(self._opacities))
            param_groups.append({'params': [self._confidences], 'lr': 0.00025, 'name': 'confidences', 'gamma': gamma})
            self._color_init_iterations = torch.full((self._spatial_means.shape[0],), -1, dtype=torch.int32, device='cuda')

        self.optimizer = FusedAdam(param_groups, lr=0.0, eps=1e-15)
        self.lr_spatial_means_scheduler = LRDecayPolicy(
            lr_init=training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_INIT * self.training_cameras_extent,
            lr_final=training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_FINAL * self.training_cameras_extent,
            max_steps=training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_MAX_STEPS
        )
        self.appearance.setup_optimizer(training_wrapper.OPTIMIZER)
        if training_wrapper.OPTIMIZER.OBSERVATION_CLOCK.USE:
            Logger.log_info(f'using the observation clock (gamma geometry {gamma}, appearance {training_wrapper.OPTIMIZER.OBSERVATION_CLOCK.GAMMA_APPEARANCE})')
            self.observation_clock = ObservationClock(
                self._spatial_means.shape[0],
                training_wrapper.OPTIMIZER.OBSERVATION_CLOCK.MIN_VISIBILITY,
                training_wrapper.OPTIMIZER.OBSERVATION_CLOCK.VISIBILITY_EMA_DECAY,
            )
            self.unobserved_relocation_iterations = training_wrapper.OPTIMIZER.OBSERVATION_CLOCK.UNOBSERVED_RELOCATION_ITERATIONS

    def update_learning_rate(self, iteration: int) -> None:
        """Computes the current learning rates for the given iteration."""
        self.lr_spatial_means = self.lr_spatial_means_scheduler(iteration)
        for param_group in self.optimizer.param_groups:
            if param_group['name'] == 'spatial_means':
                param_group['lr'] = self.lr_spatial_means
        self.appearance.update_learning_rate(iteration)

    def optimizer_step(self) -> None:
        """Performs an optimizer step on all primitive parameters."""
        if self.observation_clock is not None:
            # the means get no regularizer gradient, so a nonzero mean gradient means the primitive was rendered this step
            grad = self._spatial_means.grad
            visible = grad.ne(0.0).any(dim=1) if grad is not None else self._spatial_means.new_zeros(self._spatial_means.shape[0], dtype=torch.bool)
            self.observation_clock.update(visible)
        self.optimizer.step(self.observation_clock)
        self.optimizer.zero_grad()
        self.appearance.optimizer_step(self.observation_clock)

    def reset_opacities(self) -> None:
        """Resets the opacities to a fixed value."""
        target_opacities = self.opacities.clamp_max(0.005)  # matches EVER
        scales = self.spatial_scales
        target_opacities_raw = self.inverse_opacity_activation(target_opacities) + (get_min_diameter(scales) / get_max_diameter(scales)).log()  # along the minimum diameter
        replace_param_group_data(self.optimizer, target_opacities_raw, 'opacities')

    def _assign_parameters(self, param_groups: dict[str, torch.nn.Parameter]) -> None:
        """Assign the given primitive parameters."""
        self._spatial_means = param_groups['spatial_means']
        self._temporal_means = param_groups['temporal_means']
        self._spatial_scales = param_groups['spatial_scales']
        self._temporal_scales = param_groups['temporal_scales']
        self._left_isoclinic_rotations = param_groups['left_isoclinic_rotations']
        self._right_isoclinic_rotations = param_groups['right_isoclinic_rotations']
        self._opacities = param_groups['opacities']
        if 'confidences' in param_groups:
            self._confidences = param_groups['confidences']

    def prune(self, prune_mask: torch.Tensor) -> None:
        """Prunes primitives that are not visible or too large."""
        valid_mask = ~prune_mask
        self._assign_parameters(prune_param_groups(self.optimizer, valid_mask))
        self.appearance.prune_parameters(valid_mask)

        if self._densification_info is not None:
            self._densification_info = self._densification_info[:, valid_mask].contiguous()
        if self._relocation_scores is not None:
            self._relocation_scores = self._relocation_scores[valid_mask].contiguous()
        if self._structural_errors is not None:
            self._structural_errors = self._structural_errors[valid_mask].contiguous()
        if self._color_init_iterations is not None:
            self._color_init_iterations = self._color_init_iterations[valid_mask].contiguous()
            self._color_init_candidates = None
        if self._filter_3d is not None:
            self._filter_3d = self._filter_3d[valid_mask].contiguous()
        if self.observation_clock is not None:
            self.observation_clock.prune(valid_mask)

    def sort(self, ordering: torch.Tensor) -> None:
        """Applies the given ordering to the primitives."""
        self._assign_parameters(sort_param_groups(self.optimizer, ordering))
        self.appearance.sort_parameters(ordering)

        if self._densification_info is not None:
            self._densification_info = self._densification_info[:, ordering].contiguous()
        if self._relocation_scores is not None:
            self._relocation_scores = self._relocation_scores[ordering].contiguous()
        if self._structural_errors is not None:
            self._structural_errors = self._structural_errors[ordering].contiguous()
        if self._color_init_iterations is not None:
            self._color_init_iterations = self._color_init_iterations[ordering].contiguous()
            self._color_init_candidates = None
        if self._filter_3d is not None:
            self._filter_3d = self._filter_3d[ordering].contiguous()
        if self.observation_clock is not None:
            self.observation_clock.sort(ordering)

    def reset_relocation_scores(self) -> None:
        """Resets the relocation scores to zero."""
        self._relocation_scores = torch.zeros(self._spatial_means.shape[0], dtype=torch.float32, device='cuda')

    def reset_densification_info(self, use_abs_grad: bool = False) -> None:
        """Resets the densification info buffers to zero."""
        n_rows = 3 if use_abs_grad else 2
        self._densification_info = torch.zeros((n_rows, self._spatial_means.shape[0]), dtype=torch.float32, device='cuda')

    def reset_structural_errors(self) -> None:
        """Resets the structural errors to zero."""
        self._structural_errors = torch.zeros(self._spatial_means.shape[0], dtype=torch.float32, device='cuda')

    def adaptive_density_control(self, grad_threshold: float, min_opacity: float, prune_large_primitives: bool, long_axis_split: bool) -> None:
        """Densify primitives and prune those that are not visible or too large."""
        raw_opacity_threshold = math.log(-math.log1p(-min_opacity))
        densification_mask = self.densification_info[1] >= grad_threshold * self.densification_info[0].clamp_min(1.0)
        is_small = torch.max(self._spatial_scales, dim=1).values <= math.log(self.percent_dense * self.training_cameras_extent)

        # duplicate small primitives
        duplicate_mask = densification_mask & is_small
        n_new_primitives_duplicate = duplicate_mask.sum().item()
        duplicated_spatial_means = self._spatial_means[duplicate_mask]
        duplicated_temporal_means = self._temporal_means[duplicate_mask]
        duplicated_spatial_scales = self._spatial_scales[duplicate_mask]
        duplicated_temporal_scales = self._temporal_scales[duplicate_mask]
        duplicated_left_isoclinic_rotations = self._left_isoclinic_rotations[duplicate_mask]
        duplicated_right_isoclinic_rotations = self._right_isoclinic_rotations[duplicate_mask]
        duplicated_opacities = self._opacities[duplicate_mask]
        duplicated_appearance = self.appearance.select_parameters(duplicate_mask)

        # split large primitives, elongated ones along their longest axis (the parent stays as one of the two children)
        split_mask = densification_mask & ~is_small
        tiled_indices = torch.where(split_mask)[0]
        tiled_indices = tiled_indices[self._is_elongated(tiled_indices)] if long_axis_split else tiled_indices[:0]
        split_mask[tiled_indices] = False
        n_new_primitives_split = 2 * split_mask.sum().item()
        split_spatial_scales = self._spatial_scales[split_mask].exp().expand(2, -1, -1).flatten(end_dim=1)
        split_temporal_scales = self._temporal_scales[split_mask].exp().expand(2, -1, -1).flatten(end_dim=1)
        split_left_isoclinic_rotations = self._left_isoclinic_rotations[split_mask].expand(2, -1, -1).flatten(end_dim=1)
        split_right_isoclinic_rotations = self._right_isoclinic_rotations[split_mask].expand(2, -1, -1).flatten(end_dim=1)
        split_scales = torch.cat([split_spatial_scales, split_temporal_scales], dim=1)
        offsets = (build_4d_rotation(split_left_isoclinic_rotations, split_right_isoclinic_rotations) @ (split_scales * torch.randn_like(split_scales))[..., None])[..., 0]
        split_spatial_means = self._spatial_means[split_mask].expand(2, -1, -1).flatten(end_dim=1) + offsets[..., :3]
        split_temporal_means = self._temporal_means[split_mask].expand(2, -1, -1).flatten(end_dim=1) + offsets[..., 3:4]
        split_spatial_scales = split_spatial_scales.mul(0.625).log()  # 1 / 1.6 = 0.625
        split_temporal_scales = split_temporal_scales.mul(0.625).log()  # 1 / 1.6 = 0.625
        split_opacities = self._opacities[split_mask].expand(2, -1, -1).flatten(end_dim=1)
        split_appearance = self.appearance.select_parameters(split_mask, n_copies=2)
        n_new_primitives_tiled = tiled_indices.shape[0]
        tiled_opacities = (self._opacities[tiled_indices] - math.log(2.0)).clamp_min(raw_opacity_threshold)  # halves the optical depth
        self._opacities[tiled_indices] = tiled_opacities
        tiled_appearance = self.appearance.select_parameters(tiled_indices)

        # incorporate
        n_new_primitives = n_new_primitives_duplicate + n_new_primitives_split + n_new_primitives_tiled
        self._assign_parameters(extend_param_groups(self.optimizer, {
            'spatial_means': torch.cat([duplicated_spatial_means, split_spatial_means, self._spatial_means[tiled_indices]]),
            'temporal_means': torch.cat([duplicated_temporal_means, split_temporal_means, self._temporal_means[tiled_indices]]),
            'spatial_scales': torch.cat([duplicated_spatial_scales, split_spatial_scales, self._spatial_scales[tiled_indices]]),
            'temporal_scales': torch.cat([duplicated_temporal_scales, split_temporal_scales, self._temporal_scales[tiled_indices]]),
            'left_isoclinic_rotations': torch.cat([duplicated_left_isoclinic_rotations, split_left_isoclinic_rotations, self._left_isoclinic_rotations[tiled_indices]]),
            'right_isoclinic_rotations': torch.cat([duplicated_right_isoclinic_rotations, split_right_isoclinic_rotations, self._right_isoclinic_rotations[tiled_indices]]),
            'opacities': torch.cat([duplicated_opacities, split_opacities, tiled_opacities]),
        }))
        self.appearance.extend_parameters(duplicated_appearance, split_appearance, tiled_appearance)
        if long_axis_split:
            self._long_axis_split(tiled_indices, torch.arange(self._spatial_means.shape[0] - n_new_primitives_tiled, self._spatial_means.shape[0], device='cuda'))
        if self.observation_clock is not None:
            self.observation_clock.extend(n_new_primitives)

        # if they were set, densification info and 3d filter are now no longer valid
        self._densification_info = None
        self._filter_3d = None

        # prune
        prune_mask = torch.cat([split_mask, torch.zeros(n_new_primitives, dtype=torch.bool, device='cuda')])
        prune_mask |= self._opacities.flatten() < raw_opacity_threshold
        prune_mask |= self._left_isoclinic_rotations.mul(self._left_isoclinic_rotations).sum(dim=1) < 1e-8
        prune_mask |= self._right_isoclinic_rotations.mul(self._right_isoclinic_rotations).sum(dim=1) < 1e-8
        if prune_large_primitives:
            prune_mask |= self._spatial_scales.max(dim=1).values > math.log(0.1 * self.training_cameras_extent)
        self.prune(prune_mask)

    def _spatial_axis_lengths(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the 4d rotations (M, 4, 4), scales (M, 4), and the spatial extent of every axis (M, 4) of the given primitives."""
        rotations = build_4d_rotation(self.left_isoclinic_rotations[indices], self.right_isoclinic_rotations[indices])
        scales = self.scales[indices]
        return rotations, scales, scales * rotations[:, :3, :].norm(dim=1)

    def _is_elongated(self, indices: torch.Tensor) -> torch.Tensor:
        """Whether the spatially longest axis is at least 1.5 times the second longest and stays within the sequence in time (a slight
        tilt makes the temporal axis of a long-lived primitive its spatially longest, and copies tiled along it would land outside)."""
        rotations, scales, lengths = self._spatial_axis_lengths(indices)
        sorted_lengths, order = lengths.sort(dim=1, descending=True)
        temporal_extents = (scales * rotations[:, 3, :].abs()).gather(1, order[:, :1])[:, 0]
        return (sorted_lengths[:, 0] >= 1.5 * sorted_lengths[:, 1]) & (temporal_extents <= 1.0)

    def _long_axis_split(self, sampled_indices: torch.Tensor, copy_indices: torch.Tensor) -> None:
        """Distributes elongated sampled primitives and their copies along their spatially longest 4d axis (see https://arxiv.org/abs/2508.12313);
        the tilt of a moving primitive's axis spreads the copies along the motion in time as well."""
        # rank of each copy among the copies of the same sampled primitive
        _, inverse, counts_per_unique = sampled_indices.unique(sorted=False, return_inverse=True, return_counts=True)
        order = torch.argsort(inverse, stable=True)
        group_start = torch.cumsum(counts_per_unique, dim=0) - counts_per_unique
        ranks = torch.empty_like(inverse)
        ranks[order] = torch.arange(sampled_indices.shape[0], device=sampled_indices.device) - group_start[inverse[order]]
        counts = counts_per_unique[inverse] + 1  # +1 for the original primitive
        tiled = self._is_elongated(sampled_indices)
        sampled_indices, copy_indices, ranks, counts = sampled_indices[tiled], copy_indices[tiled], ranks[tiled], counts[tiled].float()
        rotations, scales, lengths = self._spatial_axis_lengths(sampled_indices)
        axis = lengths.argmax(dim=1)
        length = scales.gather(1, axis[:, None])[:, 0]
        directions = rotations.gather(2, axis[:, None, None].expand(-1, 4, 1))[..., 0]
        means = torch.cat([self._spatial_means[sampled_indices], self._temporal_means[sampled_indices]], dim=1)
        # place the sampled primitive and its copies evenly along the longest axis, scale them down to the local cross-section
        for indices, members in ((sampled_indices, torch.zeros_like(counts)), (copy_indices, ranks + 1.0)):
            offsets = length * ((2.0 * members + 1.0) / counts - 1.0)
            member_scales = scales * torch.sqrt((1.0 - (offsets / length).square()).clamp_min(0.0)).clamp_min(0.05)[:, None]
            member_scales.scatter_(1, axis[:, None], (1.1 * length / counts)[:, None])
            member_means = means + offsets[:, None] * directions
            self._spatial_means[indices] = member_means[:, :3]
            self._temporal_means[indices] = member_means[:, 3:]
            self._spatial_scales[indices] = member_scales[:, :3].log()
            self._temporal_scales[indices] = member_scales[:, 3:].log()

    def mcmc_densification(self, min_opacity: float, cap_max: int, camera_centers: torch.Tensor, min_camera_distance: float, long_axis_split: bool) -> None:
        """Relocates low-opacity/degenerate primitives and adds new ones up to a cap."""
        # relocate
        raw_opacity_threshold = math.log(-math.log1p(-min_opacity))
        dead_mask = compute_dead_mask(
            self._spatial_means, self._spatial_scales, self._left_isoclinic_rotations, self._right_isoclinic_rotations, self._opacities,
            camera_centers, raw_opacity_threshold, min_camera_distance,
        )
        if self.unobserved_relocation_iterations > 0 and self.observation_clock is not None:
            # the clock freezes unobserved primitives, so the regularizers can no longer fade them into the dead mask
            dead_mask |= self.observation_clock.unobserved(self.unobserved_relocation_iterations)
        n_dead_primitives = dead_mask.sum().item()
        if n_dead_primitives > 0:
            # sample existing primitives to copy to the dead ones, with probability proportional to opacity
            dead_indices = torch.where(dead_mask)[0]
            alive_indices = torch.where(~dead_mask)[0]
            opacities = self.opacities.flatten()
            sampled_indices = multinomial(opacities[alive_indices], n_dead_primitives)
            sampled_indices = alive_indices[sampled_indices]

            # compute the adjusted opacities
            _, inverse, counts_per_unique = sampled_indices.unique(sorted=False, return_inverse=True, return_counts=True)
            counts = counts_per_unique[inverse] + 1  # +1 for the original primitive
            adjusted_opacities = self._opacities[sampled_indices] - counts.float().log()[:, None]
            adjusted_opacities = adjusted_opacities.clamp_min(raw_opacity_threshold)

            # update existing sampled primitives
            self._opacities[sampled_indices] = adjusted_opacities

            # copy sampled primitives to the dead ones
            self._spatial_means[dead_indices] = self._spatial_means[sampled_indices]
            self._temporal_means[dead_indices] = self._temporal_means[sampled_indices]
            self._spatial_scales[dead_indices] = self._spatial_scales[sampled_indices]
            self._temporal_scales[dead_indices] = self._temporal_scales[sampled_indices]
            self._left_isoclinic_rotations[dead_indices] = self._left_isoclinic_rotations[sampled_indices]
            self._right_isoclinic_rotations[dead_indices] = self._right_isoclinic_rotations[sampled_indices]
            self._opacities[dead_indices] = adjusted_opacities
            self.appearance.copy_parameters(dead_indices, sampled_indices)
            if long_axis_split:
                self._long_axis_split(sampled_indices, dead_indices)

            # reset optimizer state for the sampled primitives and the clock for them and their copies
            reset_state(self.optimizer, indices=sampled_indices)
            self.appearance.reset_optimizer_state(sampled_indices)
            if self.observation_clock is not None:
                self.observation_clock.reset(torch.cat([sampled_indices, dead_indices]))

            # if it was set, densification info is now no longer valid
            self._densification_info = None

        # add new primitives
        current_n_primitives = self._spatial_means.shape[0]
        n_target = min(cap_max, int(1.05 * current_n_primitives))
        n_added_primitives = max(0, n_target - current_n_primitives)
        if n_added_primitives > 0:
            # sample existing primitives to duplicate, with probability proportional to opacity
            opacities = self.opacities.flatten()
            sampled_indices = multinomial(opacities, n_added_primitives)

            # compute the adjusted opacities
            _, inverse, counts_per_unique = sampled_indices.unique(sorted=False, return_inverse=True, return_counts=True)
            counts = counts_per_unique[inverse] + 1  # +1 for the original primitive
            adjusted_opacities = self._opacities[sampled_indices] - counts.float().log()[:, None]
            adjusted_opacities = adjusted_opacities.clamp_min(raw_opacity_threshold)

            # update existing sampled primitives
            self._opacities[sampled_indices] = adjusted_opacities

            # add new primitives by duplicating the sampled ones
            sampled_appearance = self.appearance.select_parameters(sampled_indices)
            self._assign_parameters(extend_param_groups(self.optimizer, {
                'spatial_means': self._spatial_means[sampled_indices],
                'temporal_means': self._temporal_means[sampled_indices],
                'spatial_scales': self._spatial_scales[sampled_indices],
                'temporal_scales': self._temporal_scales[sampled_indices],
                'left_isoclinic_rotations': self._left_isoclinic_rotations[sampled_indices],
                'right_isoclinic_rotations': self._right_isoclinic_rotations[sampled_indices],
                'opacities': adjusted_opacities,
            }))
            self.appearance.extend_parameters(sampled_appearance)
            if long_axis_split:
                self._long_axis_split(sampled_indices, torch.arange(current_n_primitives, current_n_primitives + n_added_primitives, device='cuda'))

            # reset optimizer state for the sampled primitives
            reset_state(self.optimizer, indices=sampled_indices)
            self.appearance.reset_optimizer_state(sampled_indices)
            if self.observation_clock is not None:
                self.observation_clock.reset(sampled_indices)
                self.observation_clock.extend(n_added_primitives)

            # if they were set, densification info and 3d filter are now no longer valid
            self._densification_info = None
            self._filter_3d = None

    def confidence_densification(self, min_opacity: float, cap_max: int, iteration: int, relocate: bool, camera_centers: torch.Tensor, min_camera_distance: float, long_axis_split: bool, relocate_huge_faint: bool) -> None:
        """Relocates the lowest-impact and the faint primitives and adds new ones up to a cap, copying mostly high-gradient, low-confidence primitives."""
        # relocate
        n_primitives = self._spatial_means.shape[0]
        raw_opacity_threshold = math.log(-math.log1p(-min_opacity))
        # primitives at the cameras and unobserved ones, as in MCMC
        dead_mask = compute_dead_mask(
            self._spatial_means, self._spatial_scales, self._left_isoclinic_rotations, self._right_isoclinic_rotations, self._opacities,
            camera_centers, -math.inf, min_camera_distance,
        )
        if self.unobserved_relocation_iterations > 0 and self.observation_clock is not None:
            dead_mask |= self.observation_clock.unobserved(self.unobserved_relocation_iterations)
        if relocate:
            # the 10 % with the lowest impact (until 5k only those that never contributed, fading out after 10k)
            share = 0.1 if iteration < 10_000 else 0.1 * math.exp(-0.5 * ((iteration - 10_000) / 5_000) ** 2)
            n_relocated = int(share * n_primitives)
            if iteration < 5_000:
                n_relocated = min(n_relocated, (self._relocation_scores == 0.0).sum().item())
            if n_relocated > 0:
                dead_mask[torch.topk(self._relocation_scores, n_relocated, largest=False, sorted=False).indices] = True
            # faint primitives too, as they keep their full footprint (the rasterizer culls Gaussians below 1/255 opacity)
            optical_depths = self._opacities.flatten()
            if relocate_huge_faint:
                # huge low-density primitives count as faint (optical depth over at most a tenth of the camera extent)
                optical_depths = optical_depths + (math.log(0.05 * self.training_cameras_extent) - self._spatial_scales.max(dim=1).values).clamp_max(0.0)
            dead_mask |= optical_depths <= raw_opacity_threshold
            self.reset_relocation_scores()
        n_dead_primitives = dead_mask.sum().item()

        # refill the dead primitives and add new ones up to the cap
        n_target = min(cap_max, int(1.05 * n_primitives))
        n_added_primitives = max(0, n_target - n_primitives)
        n_sampled = n_dead_primitives + n_added_primitives
        if n_sampled > 0:
            # sample existing primitives to copy: 80 % by gradient rank (increasingly weighted by inverse confidence rank until 5k),
            # 20 % by structural error; faint primitives and those awaiting color initialization are skipped
            dead_indices = torch.where(dead_mask)[0]
            alive_indices = torch.where(~dead_mask)[0]
            n_alive = alive_indices.shape[0]
            normalized_ranks = torch.arange(n_alive, dtype=torch.float32, device='cuda') / (n_alive - 1)
            grads = self._densification_info[2, alive_indices] / self._densification_info[0, alive_indices].clamp_min(1.0)
            grad_ranks = torch.empty_like(grads).scatter_(0, grads.argsort(), normalized_ranks)
            confidence_ranks = torch.empty_like(grads).scatter_(0, self._confidences[alive_indices, 0].argsort(), normalized_ranks)
            confidence_weight = min(iteration / 5_000, 1.0)
            weights = grad_ranks * ((1.0 - confidence_weight) + confidence_weight * (1.2 - confidence_ranks))
            faint_or_pending = (self.opacities[alive_indices, 0] <= min_opacity) | (self._color_init_iterations[alive_indices] >= 0)
            weights[faint_or_pending] = 0.0
            if weights.sum() <= 0.0:
                weights = torch.ones_like(weights)
            structural_errors = self._structural_errors[alive_indices].masked_fill(faint_or_pending, 0.0)
            n_structural_samples = int(0.2 * n_sampled) if structural_errors.sum() > 0.0 else 0
            sampled_indices = alive_indices[torch.cat([
                multinomial(structural_errors, n_structural_samples),
                multinomial(weights, n_sampled - n_structural_samples),
            ])]

            # compute the adjusted opacities
            _, inverse, counts_per_unique = sampled_indices.unique(sorted=False, return_inverse=True, return_counts=True)
            counts = counts_per_unique[inverse] + 1  # +1 for the original primitive
            adjusted_opacities = self._opacities[sampled_indices] - counts.float().log()[:, None]
            adjusted_opacities = adjusted_opacities.clamp_min(raw_opacity_threshold)

            # sample the spatial means of the copies within the equivalent Gaussians at their own time
            RS = build_4d_rotation(self.left_isoclinic_rotations[sampled_indices], self.right_isoclinic_rotations[sampled_indices]) * (self.scales[sampled_indices] / TRUNCATION_SIGMA_3DGS)[:, None, :]
            RS_spatial, rs_temporal = RS[:, :3, :], RS[:, 3:, :]
            conditional_factor = RS_spatial - (RS_spatial @ rs_temporal.transpose(-2, -1)) @ rs_temporal / rs_temporal.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
            new_spatial_means = self._spatial_means[sampled_indices] + (conditional_factor @ torch.randn((n_sampled, 4, 1), device='cuda'))[..., 0]

            # update existing sampled primitives
            self._opacities[sampled_indices] = adjusted_opacities

            # copy the first sampled primitives to the dead ones
            relocated_sources = sampled_indices[:n_dead_primitives]
            self._spatial_means[dead_indices] = new_spatial_means[:n_dead_primitives]
            self._temporal_means[dead_indices] = self._temporal_means[relocated_sources]
            self._spatial_scales[dead_indices] = self._spatial_scales[relocated_sources]
            self._temporal_scales[dead_indices] = self._temporal_scales[relocated_sources]
            self._left_isoclinic_rotations[dead_indices] = self._left_isoclinic_rotations[relocated_sources]
            self._right_isoclinic_rotations[dead_indices] = self._right_isoclinic_rotations[relocated_sources]
            self._opacities[dead_indices] = adjusted_opacities[:n_dead_primitives]
            self._confidences[dead_indices] = self._confidences[relocated_sources]
            self.appearance.copy_parameters(dead_indices, relocated_sources)

            # add new primitives by duplicating the remaining sampled ones
            added_sources = sampled_indices[n_dead_primitives:]
            added_appearance = self.appearance.select_parameters(added_sources)
            self._assign_parameters(extend_param_groups(self.optimizer, {
                'spatial_means': new_spatial_means[n_dead_primitives:],
                'temporal_means': self._temporal_means[added_sources],
                'spatial_scales': self._spatial_scales[added_sources],
                'temporal_scales': self._temporal_scales[added_sources],
                'left_isoclinic_rotations': self._left_isoclinic_rotations[added_sources],
                'right_isoclinic_rotations': self._right_isoclinic_rotations[added_sources],
                'opacities': adjusted_opacities[n_dead_primitives:],
                'confidences': self._confidences[added_sources],
            }))
            self.appearance.extend_parameters(added_appearance)

            # optionally distribute the copies along the longest axis
            if long_axis_split:
                self._long_axis_split(sampled_indices, torch.cat([dead_indices, torch.arange(n_primitives, n_primitives + n_added_primitives, device='cuda')]))

            # reset optimizer state for the sampled primitives and the clock for them and their copies
            relocated_indices = torch.cat([sampled_indices, dead_indices])
            reset_state(self.optimizer, indices=sampled_indices)
            self.appearance.reset_optimizer_state(sampled_indices)
            if self.observation_clock is not None:
                self.observation_clock.reset(relocated_indices)
                self.observation_clock.extend(n_added_primitives)

            # exempt sampled primitives and their copies from the next relocation
            self._relocation_scores[relocated_indices] = float('inf')
            self._relocation_scores = torch.cat([self._relocation_scores, torch.full((n_added_primitives,), float('inf'), dtype=torch.float32, device='cuda')])
            # relocated primitives await color initialization, added ones get a single attempt
            self._color_init_iterations[dead_indices] = iteration
            self._color_init_iterations = torch.cat([self._color_init_iterations, torch.zeros(n_added_primitives, dtype=torch.int32, device='cuda')])

            # if they were set, color initialization candidates and 3d filter are now no longer valid
            self._color_init_candidates = None
            self._filter_3d = None

        # reset statistics
        self.reset_densification_info(use_abs_grad=True)
        self.reset_structural_errors()

    def color_init_candidates(self) -> torch.Tensor:
        """Returns the indices of the primitives that may await color initialization (cached until the next densification or sorting)."""
        if self._color_init_candidates is None:
            self._color_init_candidates = torch.where(self._color_init_iterations >= 0)[0]
        return self._color_init_candidates

    @torch.no_grad()
    def initialize_colors(self, view: View, rgb_gt: torch.Tensor, iteration: int, candidates: torch.Tensor, visible: torch.Tensor, n_iterations: int) -> None:
        """Sets the base colors of pending primitives seen small and in front of the camera to the ground truth colors at their projected centers."""
        if candidates.shape[0] == 0:
            return
        camera = view.camera
        placement_iterations = self._color_init_iterations[candidates]
        # the centers at the view's time are the conditional spatial means
        RS = build_4d_rotation(self.left_isoclinic_rotations[candidates], self.right_isoclinic_rotations[candidates]) * self.scales[candidates][:, None, :]
        RS_spatial, rs_temporal = RS[:, :3, :], RS[:, 3:, :]
        velocities = (RS_spatial @ rs_temporal.transpose(-2, -1))[..., 0] / rs_temporal.square().sum(dim=-1).clamp_min(1e-12)
        means = self._spatial_means[candidates] + velocities * (view.timestamp - self._temporal_means[candidates])
        positions_view = means @ view.w2c[:3, :3].T + view.w2c[:3, 3]
        depths = positions_view[:, 2]
        x = positions_view[:, 0] / depths * camera.focal_x + camera.center_x
        y = positions_view[:, 1] / depths * camera.focal_y + camera.center_y
        radii = camera.focal_x * self._spatial_scales[candidates].amax(dim=1).exp() / TRUNCATION_SIGMA_3DGS / depths  # sigma of the equivalent Gaussian
        initialize = (placement_iterations >= 0) & visible & (depths > 0.2) & (x >= 0.0) & (x <= camera.width) & (y >= 0.0) & (y <= camera.height) & (radii < 16.0)
        grid = torch.stack([x / camera.width * 2.0 - 1.0, y / camera.height * 2.0 - 1.0], dim=-1)
        rgbs = torch.nn.functional.grid_sample(rgb_gt[None], grid[None, None], mode='bilinear', align_corners=False)[0, :, 0].T
        self.appearance.initialize_colors(candidates, initialize, means, view.position, view.timestamp, rgbs)
        expired = initialize | (iteration - placement_iterations >= n_iterations)
        self._color_init_iterations[candidates] = placement_iterations.masked_fill(expired, -1)

    def apply_morton_ordering(self) -> None:
        """Applies Morton ordering to the primitives."""
        morton_encoding = morton_encode(self._spatial_means.data)
        order = torch.argsort(morton_encoding)
        self.sort(order)
        bins_per_unit_time = 1.0 / (10.0 * self.frame_duration)  # bins of 10 frames
        temporal_bins = (self._temporal_means.data.squeeze() - self._temporal_means.data.min()).mul(bins_per_unit_time).int()
        order = torch.argsort(temporal_bins, stable=True)
        self.sort(order)

    @torch.no_grad()
    def post_optimizer_step(self, inject_noise: bool, apply_temporal_filter: bool) -> None:
        """Applies modifications to the primitives after every optimizer step."""
        if self._filter_3d is not None:
            self._spatial_scales.clamp_min_(self._filter_3d)
        if apply_temporal_filter:
            self._temporal_scales.clamp_min_(math.log(self.frame_duration))
        self._opacities.clamp_max_(math.log(-math.log1p(-self.max_opacity)))
        if inject_noise:
            # perturb low-opacity primitives within their conditional spatial covariance (t-independent);
            # temporal means stay fixed so primitives cannot drift outside the observed time range
            RS = build_4d_rotation(self.left_isoclinic_rotations, self.right_isoclinic_rotations) * self.scales[:, None, :]  # cov4d = RS @ RS^T
            RS_spatial, rs_temporal = RS[:, :3, :], RS[:, 3:, :]
            b = RS_spatial @ rs_temporal.transpose(-2, -1)  # spatio-temporal covariance (N, 3, 1)
            d = rs_temporal.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)  # temporal variance (N, 1, 1)
            conditional_covariances = RS_spatial @ RS_spatial.transpose(-2, -1) - b @ b.transpose(-2, -1) / d
            noise = (conditional_covariances @ torch.randn_like(self._spatial_means)[..., None]).squeeze(-1)
            noise.mul_(5e5 * self.lr_spatial_means / TRUNCATION_VARIANCE_3DGS * torch.sigmoid(torch.add(0.5, self.opacities, alpha=-100.0)))
            self._spatial_means.add_(noise)

    @torch.no_grad()
    def training_cleanup(self, camera_centers: torch.Tensor, min_camera_distance: float) -> int:
        """Cleans the model after training."""
        # densification info, confidence-aware densification state, and 3d filter no longer needed
        self._densification_info = None
        self._relocation_scores = None
        self._structural_errors = None
        self._color_init_iterations = None
        self._color_init_candidates = None
        self._filter_3d = None

        # prune degenerate and (under the observation clock) unobserved primitives
        dead_mask = compute_dead_mask(
            self._spatial_means, self._spatial_scales, self._left_isoclinic_rotations, self._right_isoclinic_rotations, self._opacities,
            camera_centers, -math.inf, min_camera_distance,
        )
        if self.unobserved_relocation_iterations > 0 and self.observation_clock is not None:
            dead_mask |= self.observation_clock.unobserved(self.unobserved_relocation_iterations)
        self.observation_clock = None
        self.prune(dead_mask)

        # sort by morton code
        self.apply_morton_ordering()

        # clear any leftover gradients and delete the optimizers
        self.optimizer.zero_grad()
        self.optimizer = None
        self.appearance.teardown_optimizer()

        return self.spatial_means.shape[0]

    @torch.no_grad()
    def as_ply_dict(self) -> dict[str, np.ndarray]:
        """Returns the model as a ply-compatible dictionary using structured numpy arrays."""
        if self.spatial_means.shape[0] == 0:
            return {}

        # construct attributes
        means = self.means.detach().contiguous().cpu().numpy()
        appearance_attributes, appearance_attribute_names = self.appearance.ply_attributes()
        opacities = self.opacities.logit(eps=1e-6).detach().contiguous().cpu().numpy()  # most viewers expect logit opacities
        scales = self.raw_scales.detach().contiguous().cpu().numpy()  # most viewers expect unactivated scales
        rotations = self.rotations.detach().contiguous().cpu().numpy()
        attributes = np.concatenate((means, appearance_attributes, opacities, scales, rotations), axis=1)

        # construct structured array
        attribute_names = (
              ['x', 'y', 'z', 't']                          # 4d mean
            + appearance_attribute_names                    # appearance model parameters
            + ['opacity']                                   # opacity (pre-activation)
            + ['scale_0', 'scale_1', 'scale_2', 'scale_3']  # 4d scale (pre-activation)
            + ['rot_0', 'rot_1', 'rot_2', 'rot_3']          # left isoclinic rotation quaternion
            + ['rot_4', 'rot_5', 'rot_6', 'rot_7']          # right isoclinic rotation quaternion
        )
        dtype = 'f4'  # store all attributes as float32 for compatibility
        full_dtype = [(attribute_name, dtype) for attribute_name in attribute_names]
        vertices = np.empty(means.shape[0], dtype=full_dtype)

        # insert attributes into structured array
        vertices[:] = list(map(tuple, attributes))

        return {'vertex': vertices}


# TODO: switch to the implementation from INPC
class NeuralEnvironmentMap(torch.nn.Module):
    """Environment map using spherical harmonics encoding and an MLP."""

    def __init__(self) -> None:
        """Initialize submodules."""
        super().__init__()
        self.net_with_encoding = tcnn.NetworkWithInputEncoding(
            n_input_dims=3,
            n_output_dims=3,
            encoding_config={
                'otype': 'SphericalHarmonics',
                'degree': 4
            },
            network_config={
                'otype': 'FullyFusedMLP',
                'activation': 'ReLU',
                'output_activation': 'ReLU',
                'n_neurons': 128,
                'n_hidden_layers': 2,
            },
            seed=Framework.config.GLOBAL.RANDOM_SEED
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3, eps=1e-15, betas=(0.9, 0.99), fused=True)

    def step(self) -> None:
        """Perform one optimization step."""
        self.optimizer.step()
        self.optimizer.zero_grad()

    def forward(self, view: View, to_chw: bool) -> torch.Tensor:
        """Returns environment map values for the given view."""
        view_dirs_all = view.cam_to_world(view.camera.compute_local_ray_directions(), is_point=False)
        view_dirs_all = torch.nn.functional.normalize(view_dirs_all, p=2, dim=-1)
        view_dirs_all.mul_(0.5).add_(0.5)  # for compatibility with the SH encoding in tiny-cuda-nn
        image = self.net_with_encoding(view_dirs_all).reshape(view.camera.height, view.camera.width, 3)
        return image.permute(2, 0, 1) if to_chw else image


@Framework.Configurable.configure(
    DENSITY_FALLOFF='epanechnikov',  # 'constant' or 'epanechnikov' (1 - r^2)
    APPEARANCE=Framework.ConfigParameterList(
        TYPE='SH',  # class name of an appearance model from Methods/FEVER4D/Appearance ('SH', 'SV', 'NASG', 'NASGabor', 'Neural', 'SB')
        BASE_ACTIVATION='none',  # 'none' or 'exp' (exp(3x))
        RESIDUAL_ACTIVATION='none',  # 'none', 'tanh', or 'softplus' (beta=10)
        COLOR_ACTIVATION='relu',  # 'none', 'relu', 'softplus' (beta=10), 'sigmoid' (sigmoid(4x)), 'hardsigmoid' (clamp(x + 0.5, 0, 1)), or 'satexp' (1 - exp(-x))
        DIRECTION_GRADIENT=True,  # backpropagate the color gradient through the view direction onto the spatial mean (jit-compiled constant); the SV reference does with Gaussian kernels, but not with beta kernels
        SH=Framework.ConfigParameterList(
            SH_DEGREE=3,
        ),
        SV=Framework.ConfigParameterList(
            N_SITES=7,  # reference default with Gaussian kernels (the beta-kernel variant uses 8)
        ),
        NASG=Framework.ConfigParameterList(
            N_LOBES=1,
        ),
        NASGABOR=Framework.ConfigParameterList(
            N_LOBES=1,
        ),
        NEURAL=Framework.ConfigParameterList(
            FEATURE_DIM=8,
            BASE_INPUT=False,  # if True, base colors replace 3 of the FEATURE_DIM mlp inputs, leaving FEATURE_DIM - 3 learned features
            FEATURE_N_FREQUENCIES=1,  # 0: raw features; k>0: NeRF-style frequency encoding (encoded dims = FEATURE_DIM * 2 * k)
            SH_DEGREES=[0, 1, 2, 3],  # degrees of the SH bands used to encode the view direction; enabled one by one every 1000 training steps
            N_NEURONS=16,
            N_HIDDEN_LAYERS=2,
            HIDDEN_ACTIVATION='ReLU',
            TIME_INPUT=False,  # if True, the timestamp replaces the constant degree-0 SH input
        ),
        SB=Framework.ConfigParameterList(
            N_LOBES=2,
        ),
    ),
    USE_ENVMAP=False,  # neural environment map as background model
    PPISP=Framework.ConfigParameterList(
        USE=False,
        CONTROLLER_TRAINING_STEPS=0,  # input from static multi-view video rigs, where per-camera controllers do not make sense
        CONTROLLER_DISTILLATION=True,
    ),
)
class FEVER4DModel(BaseModel):
    """Defines the FEVER4D model."""

    def __init__(self, name: str = None) -> None:
        super().__init__(name)
        self.primitives: Ellipsoids | None = None
        self.ppisp: PPISPWrapper | None = None
        self.background_model: NeuralEnvironmentMap | None = None

    def build(self) -> 'FEVER4DModel':
        """Builds the model."""
        initialize_density_falloff(self.DENSITY_FALLOFF)
        self.primitives = Ellipsoids(self.APPEARANCE)
        if self.USE_ENVMAP:
            self.background_model = NeuralEnvironmentMap()
        if self.PPISP.USE:
            self.ppisp = PPISPWrapper(self.PPISP)
        return self

    def get_ply_dict(self) -> dict[str, np.ndarray | list[str]]:
        """Returns the model as a ply-compatible dictionary using structured numpy arrays."""
        data: dict[str, np.ndarray | list[str]] = {}
        if self.primitives is None or not (data := self.primitives.as_ply_dict()):
            return data

        # add method-specific comments
        splat_render_mode = 'mip-0.1' if Framework.config.RENDERER.PROPER_ANTIALIASING else 'default'
        data['comments'] = [f'SplatRenderMode: {splat_render_mode}', 'Generated with NeRFICG/FEVER4D']

        return data
