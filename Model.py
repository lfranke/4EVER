"""FEVER/Model.py"""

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
from Cameras.utils import quaternion_to_rotation_matrix
from Methods.FEVER.Appearance import create_appearance_model
from Methods.FEVER.utils import EllipsoidalPointCloud
from Methods.FEVER.FEVERCudaBackend import FusedAdam, initialize_density_falloff, update_3d_filter, add_noise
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
    """Stores a set of 3D ellipsoids."""

    def __init__(self, appearance_config: Framework.ConfigParameterList) -> None:
        super().__init__()
        self.appearance = create_appearance_model(appearance_config)
        self.register_parameter('_means', None)
        self.register_parameter('_scales', None)
        self.register_parameter('_rotations', None)
        self.register_parameter('_opacities', None)
        self.register_parameter('_confidences', None)
        self._densification_info = None
        self._relocation_scores = None
        self._structural_errors = None
        self._color_init_iterations = None
        self._color_init_candidates = None
        self.optimizer = None
        self.percent_dense = 0.0
        self.training_cameras_extent = 1.0
        self._filter_3d = None
        self.distance2filter = 0
        self.lr_means = 0.0
        self.lr_means_scheduler = None
        self.distortion_s_scale = 0.0  # > 0 enables the per-pixel distortion output (render mode 3 or 4); set by the trainer from LOSS config
        self.distortion_normalize = True  # normalize core weights inside the distortion loss; set by the trainer from LOSS config
        self.max_opacity = 0.99  # transmittance floor (matches EVER)
        # activations (the raw opacity is the log optical depth along the maximum diameter)
        self.opacity_activation = lambda x: -torch.expm1(-x.exp())
        self.inverse_opacity_activation = lambda y: (-torch.log1p(-y.clamp_max(self.max_opacity))).log()

    @property
    def means(self) -> torch.Tensor:
        """Returns the primitives' means (N, 3)."""
        return self._means

    @property
    def scales(self) -> torch.Tensor:
        """Returns the primitives' scales (N, 3)."""
        return self._scales.exp()

    @property
    def raw_scales(self) -> torch.Tensor:
        """Returns the primitives' scales in logspace (N, 3)."""
        return self._scales

    @property
    def rotations(self) -> torch.Tensor:
        """Returns the primitives' rotations as quaternions (N, 4)."""
        return torch.nn.functional.normalize(self._rotations)

    @property
    def raw_rotations(self) -> torch.Tensor:
        """Returns the primitives' rotations as unnormalized quaternions (N, 4)."""
        return self._rotations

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
        """Computes the primitive colors outside the rasterizer (reference/debug path)."""
        return self.appearance.precomputed_colors(self._means, view, render_base, render_residual)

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
        """Returns the primitives' covariance matrices (N, 3, 3)."""
        R = quaternion_to_rotation_matrix(self.rotations, normalize=False)
        S = torch.diag_embed(self.scales)
        RS = R @ S
        return RS @ RS.transpose(-2, -1)

    def opacity_regularization_loss(self) -> torch.Tensor:
        """Encourages the primitives' opacities to be small."""
        return self.opacities.mean()

    def scale_regularization_loss(self) -> torch.Tensor:
        """Encourages the primitives' scales to be small."""
        return self.scales.mean()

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
        """Computes the 3D filter."""
        positions = self.means
        filter_3d = torch.full((positions.shape[0], 1), fill_value=torch.finfo(torch.float32).max, device=positions.device, dtype=torch.float32)
        visibility_mask = torch.zeros((positions.shape[0], 1), device=positions.device, dtype=torch.bool)
        for view in dataset:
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

    def initialize_from_point_cloud(self, point_cloud: EllipsoidalPointCloud) -> None:
        """Initializes the model from a point cloud."""
        # initial means
        means = point_cloud.positions.cuda()
        n_initial_primitives = means.shape[0]
        Logger.log_info(f'number of primitives at initialization: {n_initial_primitives:,}')
        # initial scales (the extent covers the 1/255 truncation of the equivalent Gaussian), rotations, and opacities
        scales = point_cloud.scales.cuda().mul(TRUNCATION_SIGMA_3DGS).log()
        rotations = point_cloud.rotations.cuda()
        opacities = self.inverse_opacity_activation(point_cloud.opacities.cuda())
        # initial appearance parameters
        self.appearance.initialize_parameters(n_initial_primitives, point_cloud.colors)
        # setup parameters
        self._means = torch.nn.Parameter(means.contiguous())
        self._scales = torch.nn.Parameter(scales.contiguous())
        self._rotations = torch.nn.Parameter(rotations.contiguous())
        self._opacities = torch.nn.Parameter(opacities.contiguous())

    def training_setup(self, training_wrapper, training_cameras_extent: float) -> None:
        """Sets up the optimizer."""
        self.percent_dense = training_wrapper.ADC.PERCENT_DENSE
        self.training_cameras_extent = training_cameras_extent

        param_groups = [
            {'params': [self._means], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_INIT * self.training_cameras_extent, 'name': 'means'},
            {'params': [self._scales], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_SCALES, 'name': 'scales'},
            {'params': [self._rotations], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_ROTATIONS, 'name': 'rotations'},
            {'params': [self._opacities], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_OPACITIES, 'name': 'opacities'},
        ]
        if training_wrapper.DENSIFICATION_MODE == 'confidence':
            # confidences in log space, placement iterations of the primitives awaiting color initialization (-1 otherwise)
            self._confidences = torch.nn.Parameter(torch.zeros_like(self._opacities))
            param_groups.append({'params': [self._confidences], 'lr': 0.00025, 'name': 'confidences'})
            self._color_init_iterations = torch.full((self._means.shape[0],), -1, dtype=torch.int32, device='cuda')

        self.optimizer = FusedAdam(param_groups, lr=0.0, eps=1e-15)
        self.lr_means_scheduler = LRDecayPolicy(
            lr_init=training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_INIT * self.training_cameras_extent,
            lr_final=training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_FINAL * self.training_cameras_extent,
            max_steps=training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_MAX_STEPS
        )
        self.appearance.setup_optimizer(training_wrapper.OPTIMIZER)

    def update_learning_rate(self, iteration: int) -> None:
        """Computes the current learning rates for the given iteration."""
        self.lr_means = self.lr_means_scheduler(iteration)
        for param_group in self.optimizer.param_groups:
            if param_group['name'] == 'means':
                param_group['lr'] = self.lr_means
        self.appearance.update_learning_rate(iteration)

    def optimizer_step(self) -> None:
        """Performs an optimizer step on all primitive parameters."""
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.appearance.optimizer_step()

    def reset_opacities(self) -> None:
        """Resets the opacities to a fixed value."""
        target_opacities = self.opacities.clamp_max(0.005)  # matches EVER
        scales = self.scales
        target_opacities_raw = self.inverse_opacity_activation(target_opacities) + (get_min_diameter(scales) / get_max_diameter(scales)).log()  # along the minimum diameter
        replace_param_group_data(self.optimizer, target_opacities_raw, 'opacities')

    def _assign_parameters(self, param_groups: dict[str, torch.nn.Parameter]) -> None:
        """Assign the given primitive parameters."""
        self._means = param_groups['means']
        self._scales = param_groups['scales']
        self._rotations = param_groups['rotations']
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

    def reset_relocation_scores(self) -> None:
        """Resets the relocation scores to zero."""
        self._relocation_scores = torch.zeros(self._means.shape[0], dtype=torch.float32, device='cuda')

    def reset_densification_info(self, use_abs_grad: bool = False) -> None:
        """Resets the densification info buffers to zero."""
        n_rows = 3 if use_abs_grad else 2
        self._densification_info = torch.zeros((n_rows, self._means.shape[0]), dtype=torch.float32, device='cuda')

    def reset_structural_errors(self) -> None:
        """Resets the structural errors to zero."""
        self._structural_errors = torch.zeros(self._means.shape[0], dtype=torch.float32, device='cuda')

    def adaptive_density_control(self, grad_threshold: float, min_opacity: float, prune_large_primitives: bool, long_axis_split: bool) -> None:
        """Densify primitives and prune those that are not visible or too large."""
        raw_opacity_threshold = math.log(-math.log1p(-min_opacity))
        densification_mask = self.densification_info[1] >= grad_threshold * self.densification_info[0].clamp_min(1.0)
        is_small = torch.max(self._scales, dim=1).values <= math.log(self.percent_dense * self.training_cameras_extent)

        # duplicate small primitives
        duplicate_mask = densification_mask & is_small
        n_new_primitives_duplicate = duplicate_mask.sum().item()
        duplicated_means = self._means[duplicate_mask]
        duplicated_scales = self._scales[duplicate_mask]
        duplicated_rotations = self._rotations[duplicate_mask]
        duplicated_opacities = self._opacities[duplicate_mask]
        duplicated_appearance = self.appearance.select_parameters(duplicate_mask)

        # split large primitives, elongated ones along their longest axis (the parent stays as one of the two children)
        split_mask = densification_mask & ~is_small
        tiled_indices = torch.where(split_mask)[0]
        tiled_indices = tiled_indices[self._is_elongated(tiled_indices)] if long_axis_split else tiled_indices[:0]
        split_mask[tiled_indices] = False
        n_new_primitives_split = 2 * split_mask.sum().item()
        split_scales = self._scales[split_mask].exp().expand(2, -1, -1).flatten(end_dim=1)
        split_rotations = self._rotations[split_mask].expand(2, -1, -1).flatten(end_dim=1)
        offsets = (quaternion_to_rotation_matrix(split_rotations) @ (split_scales * torch.randn_like(split_scales))[..., None])[..., 0]
        split_means = self._means[split_mask].expand(2, -1, -1).flatten(end_dim=1) + offsets
        split_scales = split_scales.mul(0.625).log()  # 1 / 1.6 = 0.625
        split_opacities = self._opacities[split_mask].expand(2, -1, -1).flatten(end_dim=1)
        split_appearance = self.appearance.select_parameters(split_mask, n_copies=2)
        n_new_primitives_tiled = tiled_indices.shape[0]
        tiled_opacities = (self._opacities[tiled_indices] - math.log(2.0)).clamp_min(raw_opacity_threshold)  # halves the optical depth
        self._opacities[tiled_indices] = tiled_opacities
        tiled_appearance = self.appearance.select_parameters(tiled_indices)

        # incorporate
        n_new_primitives = n_new_primitives_duplicate + n_new_primitives_split + n_new_primitives_tiled
        self._assign_parameters(extend_param_groups(self.optimizer, {
            'means': torch.cat([duplicated_means, split_means, self._means[tiled_indices]]),
            'scales': torch.cat([duplicated_scales, split_scales, self._scales[tiled_indices]]),
            'rotations': torch.cat([duplicated_rotations, split_rotations, self._rotations[tiled_indices]]),
            'opacities': torch.cat([duplicated_opacities, split_opacities, tiled_opacities]),
        }))
        self.appearance.extend_parameters(duplicated_appearance, split_appearance, tiled_appearance)
        if long_axis_split:
            self._long_axis_split(tiled_indices, torch.arange(self._means.shape[0] - n_new_primitives_tiled, self._means.shape[0], device='cuda'))

        # if they were set, densification info and 3d filter are now no longer valid
        self._densification_info = None
        self._filter_3d = None

        # prune
        prune_mask = torch.cat([split_mask, torch.zeros(n_new_primitives, dtype=torch.bool, device='cuda')])
        prune_mask |= self._opacities.flatten() < raw_opacity_threshold
        prune_mask |= self._rotations.mul(self._rotations).sum(dim=1) < 1e-8
        if prune_large_primitives:
            prune_mask |= self._scales.max(dim=1).values > math.log(0.1 * self.training_cameras_extent)
        self.prune(prune_mask)

    def _is_elongated(self, indices: torch.Tensor) -> torch.Tensor:
        """Whether the longest axis is at least 1.5 times the middle one."""
        sorted_scales = self._scales[indices].sort(dim=1, descending=True).values
        return sorted_scales[:, 0] >= sorted_scales[:, 1] + math.log(1.5)

    def _long_axis_split(self, sampled_indices: torch.Tensor, copy_indices: torch.Tensor) -> None:
        """Distributes elongated sampled primitives and their copies along their longest axis (see https://arxiv.org/abs/2508.12313)."""
        # rank of each copy among the copies of the same sampled primitive
        _, inverse, counts_per_unique = sampled_indices.unique(sorted=False, return_inverse=True, return_counts=True)
        order = torch.argsort(inverse, stable=True)
        group_start = torch.cumsum(counts_per_unique, dim=0) - counts_per_unique
        ranks = torch.empty_like(inverse)
        ranks[order] = torch.arange(sampled_indices.shape[0], device=sampled_indices.device) - group_start[inverse[order]]
        counts = counts_per_unique[inverse] + 1  # +1 for the original primitive
        tiled = self._is_elongated(sampled_indices)
        sampled_indices, copy_indices, ranks, counts = sampled_indices[tiled], copy_indices[tiled], ranks[tiled], counts[tiled].float()
        scales = self.scales[sampled_indices]
        axis = scales.argmax(dim=1)
        length = scales.amax(dim=1)
        directions = quaternion_to_rotation_matrix(self.rotations[sampled_indices], normalize=False).gather(2, axis[:, None, None].expand(-1, 3, 1))[..., 0]
        means = self._means[sampled_indices]
        # place the sampled primitive and its copies evenly along the longest axis, scale them down to the local cross-section
        for indices, members in ((sampled_indices, torch.zeros_like(counts)), (copy_indices, ranks + 1.0)):
            offsets = length * ((2.0 * members + 1.0) / counts - 1.0)
            member_scales = scales * torch.sqrt((1.0 - (offsets / length).square()).clamp_min(0.0)).clamp_min(0.05)[:, None]
            member_scales.scatter_(1, axis[:, None], (1.1 * length / counts)[:, None])
            self._means[indices] = means + offsets[:, None] * directions
            self._scales[indices] = member_scales.log()

    def mcmc_densification(self, min_opacity: float, cap_max: int, long_axis_split: bool) -> None:
        """Relocates low-opacity/degenerate primitives and adds new ones up to a cap."""
        # relocate
        raw_opacity_threshold = math.log(-math.log1p(-min_opacity))
        dead_mask = self._opacities.flatten() <= raw_opacity_threshold
        dead_mask |= self._rotations.mul(self._rotations).sum(dim=1) < 1e-8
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
            self._means[dead_indices] = self._means[sampled_indices]
            self._scales[dead_indices] = self._scales[sampled_indices]
            self._rotations[dead_indices] = self._rotations[sampled_indices]
            self._opacities[dead_indices] = adjusted_opacities
            self.appearance.copy_parameters(dead_indices, sampled_indices)

            # optionally distribute the copies along the longest axis
            if long_axis_split:
                self._long_axis_split(sampled_indices, dead_indices)

            # reset optimizer state for the sampled primitives
            reset_state(self.optimizer, indices=sampled_indices)
            self.appearance.reset_optimizer_state(sampled_indices)

            # if it was set, densification info is now no longer valid
            self._densification_info = None

        # add new primitives
        current_n_primitives = self._means.shape[0]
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
                'means': self._means[sampled_indices],
                'scales': self._scales[sampled_indices],
                'rotations': self._rotations[sampled_indices],
                'opacities': adjusted_opacities,
            }))
            self.appearance.extend_parameters(sampled_appearance)

            # optionally distribute the new primitives along the longest axis
            if long_axis_split:
                self._long_axis_split(sampled_indices, torch.arange(current_n_primitives, current_n_primitives + n_added_primitives, device='cuda'))

            # reset optimizer state for the sampled primitives
            reset_state(self.optimizer, indices=sampled_indices)
            self.appearance.reset_optimizer_state(sampled_indices)

            # if they were set, densification info and 3d filter are now no longer valid
            self._densification_info = None
            self._filter_3d = None

    def confidence_densification(self, min_opacity: float, cap_max: int, iteration: int, relocate: bool, long_axis_split: bool, relocate_huge_faint: bool) -> None:
        """Relocates the lowest-impact and the faint primitives and adds new ones up to a cap, copying mostly high-gradient, low-confidence primitives."""
        # relocate
        n_primitives = self._means.shape[0]
        raw_opacity_threshold = math.log(-math.log1p(-min_opacity))
        dead_mask = torch.zeros(n_primitives, dtype=torch.bool, device='cuda')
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
                optical_depths = optical_depths + (math.log(0.05 * self.training_cameras_extent) - self._scales.max(dim=1).values).clamp_max(0.0)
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

            # sample the positions of the copies within the equivalent Gaussians
            rotations = quaternion_to_rotation_matrix(self.rotations[sampled_indices], normalize=False)
            new_means = self._means[sampled_indices] + (rotations @ torch.normal(0.0, self.scales[sampled_indices] / TRUNCATION_SIGMA_3DGS)[..., None])[..., 0]

            # update existing sampled primitives
            self._opacities[sampled_indices] = adjusted_opacities

            # copy the first sampled primitives to the dead ones
            relocated_sources = sampled_indices[:n_dead_primitives]
            self._means[dead_indices] = new_means[:n_dead_primitives]
            self._scales[dead_indices] = self._scales[relocated_sources]
            self._rotations[dead_indices] = self._rotations[relocated_sources]
            self._opacities[dead_indices] = adjusted_opacities[:n_dead_primitives]
            self._confidences[dead_indices] = self._confidences[relocated_sources]
            self.appearance.copy_parameters(dead_indices, relocated_sources)

            # add new primitives by duplicating the remaining sampled ones
            added_sources = sampled_indices[n_dead_primitives:]
            added_appearance = self.appearance.select_parameters(added_sources)
            self._assign_parameters(extend_param_groups(self.optimizer, {
                'means': new_means[n_dead_primitives:],
                'scales': self._scales[added_sources],
                'rotations': self._rotations[added_sources],
                'opacities': adjusted_opacities[n_dead_primitives:],
                'confidences': self._confidences[added_sources],
            }))
            self.appearance.extend_parameters(added_appearance)

            # optionally distribute the copies along the longest axis
            if long_axis_split:
                self._long_axis_split(sampled_indices, torch.cat([dead_indices, torch.arange(n_primitives, n_primitives + n_added_primitives, device='cuda')]))

            # reset optimizer state for the sampled primitives
            reset_state(self.optimizer, indices=sampled_indices)
            self.appearance.reset_optimizer_state(sampled_indices)

            # exempt sampled primitives and their copies from the next relocation
            self._relocation_scores[dead_indices] = float('inf')
            self._relocation_scores[sampled_indices] = float('inf')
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
    def initialize_colors(self, view: View, rgb_gt: torch.Tensor, iteration: int, candidates: torch.Tensor, visibility_counts: torch.Tensor, n_iterations: int) -> None:
        """Sets the base colors of pending primitives seen small and in front of the camera to the ground truth colors at their projected centers."""
        if candidates.shape[0] == 0:
            return
        camera = view.camera
        placement_iterations = self._color_init_iterations[candidates]
        means = self._means[candidates]
        positions_view = means @ view.w2c[:3, :3].T + view.w2c[:3, 3]
        depths = positions_view[:, 2]
        x = positions_view[:, 0] / depths * camera.focal_x + camera.center_x
        y = positions_view[:, 1] / depths * camera.focal_y + camera.center_y
        radii = camera.focal_x * self._scales[candidates].amax(dim=1).exp() / TRUNCATION_SIGMA_3DGS / depths  # sigma of the equivalent Gaussian
        initialize = (placement_iterations >= 0) & (self._densification_info[0, candidates] > visibility_counts) & (depths > 0.2) \
            & (x >= 0.0) & (x <= camera.width) & (y >= 0.0) & (y <= camera.height) & (radii < 16.0)
        grid = torch.stack([x / camera.width * 2.0 - 1.0, y / camera.height * 2.0 - 1.0], dim=-1)
        rgbs = torch.nn.functional.grid_sample(rgb_gt[None], grid[None, None], mode='bilinear', align_corners=False)[0, :, 0].T
        self.appearance.initialize_colors(candidates, initialize, means, view.position, rgbs)
        expired = initialize | (iteration - placement_iterations >= n_iterations)
        self._color_init_iterations[candidates] = placement_iterations.masked_fill(expired, -1)

    def apply_morton_ordering(self) -> None:
        """Applies Morton ordering to the primitives."""
        morton_encoding = morton_encode(self._means.data)
        order = torch.argsort(morton_encoding)
        self.sort(order)

    @torch.no_grad()
    def post_optimizer_step(self, inject_noise: bool) -> None:
        """Applies modifications to the primitives after every optimizer step."""
        if self._filter_3d is not None:
            self._scales.clamp_min_(self._filter_3d)
        self._opacities.clamp_max_(math.log(-math.log1p(-self.max_opacity)))
        if inject_noise:
            add_noise(self.raw_scales, self.raw_rotations, self.raw_opacities, self._means, 5e5 * self.lr_means / TRUNCATION_VARIANCE_3DGS)

    @torch.no_grad()
    def training_cleanup(self) -> int:
        """Cleans the model after training."""
        # densification info, confidence-aware densification state, and 3d filter no longer needed
        self._densification_info = None
        self._relocation_scores = None
        self._structural_errors = None
        self._color_init_iterations = None
        self._color_init_candidates = None
        self._filter_3d = None

        # prune degenerate primitives
        prune_mask = self._rotations.mul(self._rotations).sum(dim=1) < 1e-8
        self.prune(prune_mask)

        # sort by morton code
        self.apply_morton_ordering()

        # clear any leftover gradients and delete the optimizers
        self.optimizer.zero_grad()
        self.optimizer = None
        self.appearance.teardown_optimizer()

        return self.means.shape[0]

    @torch.no_grad()
    def as_ply_dict(self) -> dict[str, np.ndarray]:
        """Returns the model as a ply-compatible dictionary using structured numpy arrays."""
        if self.means.shape[0] == 0:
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
              ['x', 'y', 'z']                         # 3d mean
            + appearance_attribute_names              # appearance model parameters
            + ['opacity']                             # opacity (pre-activation)
            + ['scale_0', 'scale_1', 'scale_2']       # 3d scale (pre-activation)
            + ['rot_0', 'rot_1', 'rot_2', 'rot_3']    # rotation quaternion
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
        TYPE='SH',  # class name of an appearance model from Methods/FEVER/Appearance ('SH', 'SV', 'NASG', 'NASGabor', 'Neural', 'SB')
        BASE_ACTIVATION='none',  # 'none' or 'exp' (exp(3x))
        RESIDUAL_ACTIVATION='none',  # 'none', 'tanh', or 'softplus' (beta=10)
        COLOR_ACTIVATION='relu',  # 'none', 'relu', 'softplus' (beta=10), 'sigmoid' (sigmoid(4x)), 'hardsigmoid' (clamp(x + 0.5, 0, 1)), or 'satexp' (1 - exp(-x))
        DIRECTION_GRADIENT=True,  # backpropagate the color gradient through the view direction onto the 3d mean (jit-compiled constant); the SV reference does with Gaussian kernels, but not with beta kernels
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
        ),
        SB=Framework.ConfigParameterList(
            N_LOBES=2,
        ),
    ),
    USE_ENVMAP=False,  # neural environment map as background model
    PPISP=Framework.ConfigParameterList(
        USE=False,
        CONTROLLER_TRAINING_STEPS=5_000,
        CONTROLLER_DISTILLATION=True,
    ),
)
class FEVERModel(BaseModel):
    """Defines the FEVER model."""

    def __init__(self, name: str = None) -> None:
        super().__init__(name)
        self.primitives: Ellipsoids | None = None
        self.ppisp: PPISPWrapper | None = None
        self.background_model: NeuralEnvironmentMap | None = None

    def build(self) -> 'FEVERModel':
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
        data['comments'] = [f'SplatRenderMode: {splat_render_mode}', 'Generated with NeRFICG/FEVER']

        return data
