"""FasterHTGS/Renderer.py"""

import math

import torch

import Framework
from Cameras.Perspective import PerspectiveCamera
from Datasets.utils import View
from Logging import Logger
from Methods.Base.Renderer import BaseModel
from Methods.Base.Renderer import BaseRenderer
from Methods.FasterHTGS.Model import FasterHTGSModel
from Methods.FasterHTGS.FasterHTGSCudaBackend import diff_rasterize, rasterize, RasterizerSettings
from Visual.utils import apply_color_map


def extract_settings(
    view: View,
    appearance_degree: int,
    proper_antialiasing: bool,
    render_base: bool,
    render_residual: bool,
    render_mode: int,
) -> RasterizerSettings:
    if not isinstance(view.camera, PerspectiveCamera):
        raise Framework.RendererError('FasterHTGS renderer only supports perspective cameras')
    if view.camera.distortion is not None:
        Logger.log_warning('found distortion parameters that will be ignored by the rasterizer')
    return RasterizerSettings(
        view.w2c,
        view.position,
        appearance_degree,
        view.camera.width,
        view.camera.height,
        view.camera.focal_x,
        view.camera.focal_y,
        view.camera.center_x,
        view.camera.center_y,
        view.camera.near_plane,
        view.camera.far_plane,
        proper_antialiasing,
        render_base,
        render_residual,
        render_mode,
    )


@Framework.Configurable.configure(
    SCALE_MODIFIER=1.0,
    PROPER_ANTIALIASING=True,
    RENDER_MODE=2,  # 0: global sort, 1: hybrid transparency, 2: hybrid transparency w/ global sort for tail, 3: as 2 with the tail sorted per tile
    RENDER_BASE_COLOR=True,  # if False, the view-independent base color is omitted from the rendered color
    RENDER_RESIDUAL_COLOR=True,  # if False, the view-dependent residual is omitted from the rendered color
    USE_FUSED_APPEARANCE=True,  # if False, colors are precomputed outside the rasterizer
    FORCE_OPTIMIZED_INFERENCE=False,
    DISABLE_ENVMAP_INFERENCE=False,
    RENDER_EXTRAS=False,  # if True, inference also outputs the core/tail split, the depth, and the confidence map (if available)
)
class FasterHTGSRenderer(BaseRenderer):
    """Wrapper around the rendering backend."""

    def __init__(self, model: 'BaseModel') -> None:
        super().__init__(model, [FasterHTGSModel])
        if not Framework.config.GLOBAL.GPU_INDICES:
            raise Framework.RendererError('FasterHTGS renderer not implemented in CPU mode')
        if len(Framework.config.GLOBAL.GPU_INDICES) > 1:
            Logger.log_warning(f'FasterHTGS renderer not implemented in multi-GPU mode: using GPU {Framework.config.GLOBAL.GPU_INDICES[0]}')
        if self.RENDER_MODE not in [0, 1, 2, 3]:
            raise Framework.RendererError('invalid render mode')

    def render_image(self, view: View, to_chw: bool = False, benchmark: bool = False) -> dict[str, torch.Tensor]:
        """Renders an image for a given view."""
        if benchmark or self.FORCE_OPTIMIZED_INFERENCE:
            return self.render_image_benchmark(view, to_chw=to_chw or benchmark)
        elif self.model.training:
            raise Framework.RendererError('please directly call render_image_training() instead of render_image() during training')
        else:
            return self.render_image_inference(view, to_chw)

    def render_image_training(
        self,
        view: View,
        update_densification_info: bool,
        bg_color: torch.Tensor,
        structural_error_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Renders an image and the confidence map (if available) for a given view."""
        image, alpha, confidence = diff_rasterize(
            means=self.model.gaussians.means,
            scales=self.model.gaussians.raw_scales,
            rotations=self.model.gaussians.raw_rotations,
            opacities=self.model.gaussians.raw_opacities,
            **(self.model.gaussians.raw_appearance_parameters if self.USE_FUSED_APPEARANCE else self.model.gaussians.precomputed_colors(view)),
            densification_info=self.model.gaussians.densification_info if update_densification_info else torch.empty(0),
            rasterizer_settings=extract_settings(view, self.model.gaussians.appearance.active_degree, self.PROPER_ANTIALIASING, True, True, self.RENDER_MODE),
            confidences=self.model.gaussians.confidences,
            relocation_scores=self.model.gaussians.relocation_scores if structural_error_map is not None else None,
            structural_errors=self.model.gaussians.structural_errors if structural_error_map is not None else None,
            structural_error_map=structural_error_map,
        )
        if self.model.background_model is None:
            image = image + (1.0 - alpha) * bg_color[:, None, None]
        else:
            image = image + (1.0 - alpha) * self.model.background_model(view, to_chw=True)
        if self.model.ppisp is not None:
            image = self.model.ppisp(image, view)
        return image, alpha, confidence

    @torch.no_grad()
    def render_image_inference(self, view: View, to_chw: bool = False) -> dict[str, torch.Tensor]:
        """Renders an image for a given view."""
        apply_ppisp = self.model.ppisp is not None and self.RENDER_BASE_COLOR  # PPISP does not make sense for the residual-only visualization
        background_model = None if self.DISABLE_ENVMAP_INFERENCE else self.model.background_model
        postprocess = apply_ppisp or background_model is not None
        image, alpha, image_core, alpha_core, image_tail, alpha_tail, depth, confidence = rasterize(
            means=self.model.gaussians.means,
            scales=self.model.gaussians.raw_scales + math.log(max(self.SCALE_MODIFIER, 1e-6)),
            rotations=self.model.gaussians.raw_rotations,
            opacities=self.model.gaussians.raw_opacities,
            **(self.model.gaussians.raw_appearance_parameters if self.USE_FUSED_APPEARANCE else
               self.model.gaussians.precomputed_colors(view, render_base=self.RENDER_BASE_COLOR, render_residual=self.RENDER_RESIDUAL_COLOR)),
            rasterizer_settings=extract_settings(
                view, self.model.gaussians.appearance.active_degree, self.PROPER_ANTIALIASING,
                self.RENDER_BASE_COLOR, self.RENDER_RESIDUAL_COLOR, self.RENDER_MODE,
            ),
            bg_color=view.camera.background_color if background_model is None else torch.zeros_like(view.camera.background_color),
            to_chw=to_chw or postprocess,
            clamp_output=not postprocess,
            confidences=self.model.gaussians.confidences,
            render_extras=self.RENDER_EXTRAS,
        )
        if background_model is not None:
            image = image + (1.0 - alpha) * background_model(view, to_chw=True)
        if apply_ppisp:
            image = self.model.ppisp(image, view)
        elif background_model is not None:
            image = image.clamp(0.0, 1.0)
        outputs = {'rgb': image, 'alpha': alpha}
        if self.RENDER_EXTRAS:
            outputs |= {'rgb_core': image_core, 'alpha_core': alpha_core, 'rgb_tail': image_tail, 'alpha_tail': alpha_tail, 'depth': depth}
            if confidence is not None:
                outputs['confidence'] = confidence
        return outputs if to_chw or not postprocess else {key: value.permute(1, 2, 0) for key, value in outputs.items()}

    @torch.inference_mode()
    def render_image_benchmark(self, view: View, to_chw: bool = False) -> dict[str, torch.Tensor]:
        """Renders an image for a given view."""
        apply_ppisp = self.model.ppisp is not None
        background_model = None if self.DISABLE_ENVMAP_INFERENCE else self.model.background_model
        postprocess = apply_ppisp or background_model is not None
        image, alpha, *_ = rasterize(
            means=self.model.gaussians.means,
            scales=self.model.gaussians.raw_scales,
            rotations=self.model.gaussians.raw_rotations,
            opacities=self.model.gaussians.raw_opacities,
            **(self.model.gaussians.raw_appearance_parameters if self.USE_FUSED_APPEARANCE else self.model.gaussians.precomputed_colors(view)),
            rasterizer_settings=extract_settings(view, self.model.gaussians.appearance.active_degree, self.PROPER_ANTIALIASING, True, True, self.RENDER_MODE),
            bg_color=view.camera.background_color if background_model is None else torch.zeros_like(view.camera.background_color),
            to_chw=to_chw or postprocess,
            clamp_output=not postprocess,
        )
        if background_model is not None:
            image = image + (1.0 - alpha) * background_model(view, to_chw=True)
        if apply_ppisp:
            image = self.model.ppisp(image, view)
        elif background_model is not None:
            image = image.clamp(0.0, 1.0)
        outputs = {'rgb': image, 'alpha': alpha}
        return outputs if to_chw or not postprocess else {key: value.permute(1, 2, 0) for key, value in outputs.items()}

    def ppisp_controller_distillation(self, view: View) -> torch.Tensor:
        """Renders an image for a given view where only the PPISP module will receive gradients."""
        with torch.no_grad():
            image, alpha, *_ = rasterize(
                means=self.model.gaussians.means,
                scales=self.model.gaussians.raw_scales,
                rotations=self.model.gaussians.raw_rotations,
                opacities=self.model.gaussians.raw_opacities,
                **(self.model.gaussians.raw_appearance_parameters if self.USE_FUSED_APPEARANCE else self.model.gaussians.precomputed_colors(view)),
                rasterizer_settings=extract_settings(view, self.model.gaussians.appearance.active_degree, self.PROPER_ANTIALIASING, True, True, self.RENDER_MODE),
                bg_color=view.camera.background_color if self.model.background_model is None else torch.zeros_like(view.camera.background_color),
                to_chw=True,
                clamp_output=False,
            )
            if self.model.background_model is not None:
                image = image + (1.0 - alpha) * self.model.background_model(view, to_chw=True)
        image = self.model.ppisp(image, view)
        return image

    def postprocess_outputs(self, outputs: dict[str, torch.Tensor], *_) -> dict[str, torch.Tensor]:
        """Postprocesses the model outputs, returning tensors of shape 3xHxW."""
        outputs_color = {
            'rgb': outputs['rgb'],
            'alpha': outputs['alpha'].expand(outputs['rgb'].shape),
        }
        if 'depth' in outputs:
            outputs_color |= {
                'rgb_core': outputs['rgb_core'],
                'alpha_core': outputs['alpha_core'].expand(outputs['rgb'].shape),
                'rgb_tail': outputs['rgb_tail'],
                'alpha_tail': outputs['alpha_tail'].expand(outputs['rgb'].shape),
                'depth': apply_color_map(color_map='SPECTRAL', image=outputs['depth'], mask=outputs['alpha']),
            }
        if 'confidence' in outputs:
            outputs_color['confidence'] = apply_color_map(color_map='SPECTRAL', image=outputs['confidence'], mask=outputs['alpha'])
        return outputs_color
