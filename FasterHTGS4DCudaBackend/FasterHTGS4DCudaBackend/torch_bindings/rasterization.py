from typing import NamedTuple, Any
import torch
from torch.autograd.function import once_differentiable

from FasterHTGS4DCudaBackend import _C

# module-level rasterizer instance owning the jit-compiled kernels and tcnn modules
_rasterizer = _C.Rasterizer()


def initialize_appearance(
    appearance_model: str,
    max_degree: int,
    base_activation: str,
    residual_activation: str,
    color_activation: str,
    direction_gradient: bool,
) -> None:
    """Configures the rasterizer's jit-compiled kernels for the given appearance model."""
    # ids match the backend enums (see appearance.h)
    appearance_model_ids = {'sh': 1, 'sv': 2, 'nasg': 3, 'nasgabor': 4, 'neural': 5, 'sb': 6}  # 0 is the internal precomputed-colors variant
    base_activation_ids = {'none': 0, 'exp': 1}
    residual_activation_ids = {'none': 0, 'tanh': 1, 'softplus': 2}
    color_activation_ids = {'none': 0, 'relu': 1, 'softplus': 2, 'sigmoid': 3, 'hardsigmoid': 4, 'satexp': 5}
    _rasterizer.set_appearance(
        appearance_model_ids[appearance_model],
        max_degree,
        base_activation_ids[base_activation],
        residual_activation_ids[residual_activation],
        color_activation_ids[color_activation],
        direction_gradient
    )


def initialize_residual_mlp(
    n_input_dims: int,
    n_output_dims: int,
    encoding_config: dict[str, Any],
    network_config: dict[str, Any],
    base_input: bool,
    time_input: bool,
    n_frequencies: int,
    sh_degrees: list[int],
) -> None:
    """Creates the tcnn residual mlp from a tinycudann-style configuration (requires initialize_appearance('neural', ...) first)."""
    sh_degree_mask = sum(1 << degree for degree in sh_degrees)
    _rasterizer.set_residual_mlp(n_input_dims, n_output_dims, encoding_config, network_config, base_input, time_input, n_frequencies, sh_degree_mask)


class RasterizerSettings(NamedTuple):
    w2c: torch.Tensor  # affine transformation from model/world space to view space
    cam_position: torch.Tensor  # camera position in world space
    appearance_degree: int  # appearance degree used for rendering
    width: int  # width of the image plane in pixels
    height: int  # height of the image plane in pixels
    focal_x: float  # focal length in x direction in pixels
    focal_y: float  # focal length in y direction in pixels
    center_x: float  # x coordinate of the image center in pixels (positive -> right)
    center_y: float  # y coordinate of the image center in pixels (positive -> down)
    near_plane: float  # near clipping plane distance
    far_plane: float  # far clipping plane distance
    proper_antialiasing: bool  # whether to use proper antialiasing
    timestamp: float  # normalized [0, 1] sequence time the 4d primitives are conditioned on
    render_base: bool  # whether the view-independent base color contributes to the rendered color
    render_residual: bool  # whether the view-dependent appearance term contributes (if False, the appearance degree is treated as 0)
    render_mode: int  # see RenderMode in rasterization_config.h

    def as_tuple(self) -> tuple:
        return (
            self.w2c,
            self.cam_position,
            self.appearance_degree,
            self.width,
            self.height,
            self.focal_x,
            self.focal_y,
            self.center_x,
            self.center_y,
            self.near_plane,
            self.far_plane,
            self.proper_antialiasing,
            self.timestamp,
            self.render_base,
            self.render_residual,
            self.render_mode,
        )


class _Rasterize(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        spatial_means: torch.Tensor,
        temporal_means: torch.Tensor,
        spatial_scales: torch.Tensor,
        temporal_scales: torch.Tensor,
        left_isoclinic_rotations: torch.Tensor,
        right_isoclinic_rotations: torch.Tensor,
        opacities: torch.Tensor,
        precomputed_colors: torch.Tensor,
        base_colors: torch.Tensor,
        residual_params: torch.Tensor,
        mlp_weights: torch.Tensor,
        confidences: torch.Tensor,
        densification_info: torch.Tensor,
        relocation_scores: torch.Tensor,
        structural_errors: torch.Tensor,
        structural_error_map: torch.Tensor,
        rasterizer_settings: RasterizerSettings,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mlp_weights_half = mlp_weights.detach().half().contiguous() if mlp_weights.numel() > 0 else torch.empty(0, dtype=torch.float16, device='cuda')
        (
            image, alpha, confidence_map,
            primitive_buffers, tile_buffers, instance_buffers, blend_buffers, mlp_outputs, fwd_ctx,
            n_instances, n_buckets, instance_primitive_indices_selector
        ) = _C.forward(
            _rasterizer,
            spatial_means,
            temporal_means,
            spatial_scales,
            temporal_scales,
            left_isoclinic_rotations,
            right_isoclinic_rotations,
            opacities,
            precomputed_colors,
            base_colors,
            residual_params,
            mlp_weights_half,
            confidences,
            *rasterizer_settings.as_tuple(),
        )
        ctx.rasterizer_settings = rasterizer_settings
        ctx.buffer_state = (n_instances, n_buckets, instance_primitive_indices_selector)
        ctx.save_for_backward(
            image,
            alpha,
            spatial_means,
            temporal_means,
            spatial_scales,
            temporal_scales,
            left_isoclinic_rotations,
            right_isoclinic_rotations,
            opacities,
            precomputed_colors,
            base_colors,
            residual_params,
            mlp_weights_half,
            confidences,
            mlp_outputs,
            fwd_ctx,
            primitive_buffers,
            tile_buffers,
            instance_buffers,
            blend_buffers,
        )
        ctx.densification_info = densification_info
        ctx.relocation_scores = relocation_scores
        ctx.structural_errors = structural_errors
        ctx.structural_error_map = structural_error_map  # filled in place by the caller between forward and backward
        ctx.mark_non_differentiable(densification_info, relocation_scores, structural_errors)
        return image, alpha, confidence_map

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        grad_image: torch.Tensor,
        grad_alpha: torch.Tensor,
        grad_confidence_map: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None, None, None]:
        (
            grad_spatial_means, grad_temporal_means, grad_spatial_scales, grad_temporal_scales,
            grad_left_isoclinic_rotations, grad_right_isoclinic_rotations, grad_opacities,
            grad_precomputed_colors, grad_base_colors, grad_residual_params, grad_mlp_weights, grad_confidences
        ) = _C.backward(
            _rasterizer,
            ctx.densification_info,
            ctx.relocation_scores,
            ctx.structural_errors,
            ctx.structural_error_map,
            grad_image,
            grad_alpha,
            grad_confidence_map,
            *ctx.saved_tensors,
            *ctx.rasterizer_settings.as_tuple(),
            *ctx.buffer_state,
        )
        return (
            grad_spatial_means,
            grad_temporal_means,
            grad_spatial_scales,
            grad_temporal_scales,
            grad_left_isoclinic_rotations,
            grad_right_isoclinic_rotations,
            grad_opacities,
            grad_precomputed_colors if grad_precomputed_colors.numel() > 0 else None,
            grad_base_colors if grad_base_colors.numel() > 0 else None,
            grad_residual_params if grad_residual_params.numel() > 0 else None,
            grad_mlp_weights if grad_mlp_weights.numel() > 0 else None,
            grad_confidences if grad_confidences.numel() > 0 else None,
            None,  # densification_info
            None,  # relocation_scores
            None,  # structural_errors
            None,  # structural_error_map
            None,  # rasterizer_settings
        )


def diff_rasterize(
    spatial_means: torch.Tensor,
    temporal_means: torch.Tensor,
    spatial_scales: torch.Tensor,
    temporal_scales: torch.Tensor,
    left_isoclinic_rotations: torch.Tensor,
    right_isoclinic_rotations: torch.Tensor,
    opacities: torch.Tensor,
    densification_info: torch.Tensor,
    rasterizer_settings: RasterizerSettings,
    precomputed_colors: torch.Tensor | None = None,
    base_colors: torch.Tensor | None = None,
    residual_params: torch.Tensor | None = None,
    mlp_weights: torch.Tensor | None = None,
    confidences: torch.Tensor | None = None,
    relocation_scores: torch.Tensor | None = None,
    structural_errors: torch.Tensor | None = None,
    structural_error_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Differentiable rasterization returning the image (3, H, W) and alpha (1, H, W); given (N, 1) confidences, the (1, H, W) confidence map
    is returned as well; the remaining buffers are for confidence-aware densification."""
    image, alpha, confidence_map = _Rasterize.apply(
        spatial_means,
        temporal_means,
        spatial_scales,
        temporal_scales,
        left_isoclinic_rotations,
        right_isoclinic_rotations,
        opacities,
        precomputed_colors if precomputed_colors is not None else torch.empty(0, dtype=torch.float32, device='cuda'),
        base_colors if base_colors is not None else torch.empty(0, dtype=torch.float32, device='cuda'),
        residual_params if residual_params is not None else torch.empty(0, dtype=torch.float32, device='cuda'),
        mlp_weights if mlp_weights is not None else torch.empty(0, dtype=torch.float32, device='cuda'),
        confidences if confidences is not None else torch.empty(0, dtype=torch.float32, device='cuda'),
        densification_info,
        relocation_scores if relocation_scores is not None else torch.empty(0, dtype=torch.float32, device='cuda'),
        structural_errors if structural_errors is not None else torch.empty(0, dtype=torch.float32, device='cuda'),
        structural_error_map if structural_error_map is not None else torch.empty(0, dtype=torch.float32, device='cuda'),
        rasterizer_settings,
    )
    return image, alpha, confidence_map if confidences is not None else None


def rasterize(
    spatial_means: torch.Tensor,
    temporal_means: torch.Tensor,
    spatial_scales: torch.Tensor,
    temporal_scales: torch.Tensor,
    left_isoclinic_rotations: torch.Tensor,
    right_isoclinic_rotations: torch.Tensor,
    opacities: torch.Tensor,
    rasterizer_settings: RasterizerSettings,
    bg_color: torch.Tensor,
    to_chw: bool,
    clamp_output: bool,
    precomputed_colors: torch.Tensor | None = None,
    base_colors: torch.Tensor | None = None,
    residual_params: torch.Tensor | None = None,
    mlp_weights: torch.Tensor | None = None,
    confidences: torch.Tensor | None = None,
    render_extras: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Rasterization for inference; returns (image, alpha, image_core, alpha_core, image_tail, alpha_tail, depth, speed, flow,
    confidence), the image includes the (3,) background color. The extras are None unless render_extras is set (the confidence
    map also without the (N, 1) confidences): core and tail colors without background (render mode 0: everything is core), and
    the expected view-space depth, speed (scene units per unit of normalized time), optical flow (pixels per unit of normalized
    time), and confidence map."""
    image, alpha, *extras = _C.inference(
        _rasterizer,
        spatial_means,
        temporal_means,
        spatial_scales,
        temporal_scales,
        left_isoclinic_rotations,
        right_isoclinic_rotations,
        opacities,
        precomputed_colors if precomputed_colors is not None else torch.empty(0, dtype=torch.float32, device='cuda'),
        base_colors if base_colors is not None else torch.empty(0, dtype=torch.float32, device='cuda'),
        residual_params if residual_params is not None else torch.empty(0, dtype=torch.float32, device='cuda'),
        mlp_weights.detach().half().contiguous() if mlp_weights is not None else torch.empty(0, dtype=torch.float16, device='cuda'),
        confidences if confidences is not None else torch.empty(0, dtype=torch.float32, device='cuda'),
        bg_color,
        *rasterizer_settings.as_tuple(),
        render_extras,
        to_chw,
        clamp_output,
    )
    return image, alpha, *(extra if extra.numel() > 0 else None for extra in extras)
