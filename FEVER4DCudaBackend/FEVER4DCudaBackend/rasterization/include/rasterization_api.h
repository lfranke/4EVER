#pragma once

#include "appearance.h"
#include <torch/extension.h>
#include <tuple>

namespace fever4d::rasterization {

    // render_mode: see RenderMode in rasterization_config.h
    std::tuple<
        torch::Tensor,
        torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
        torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
        int, int, int>
    forward_wrapper(
        Rasterizer& rasterizer,
        const torch::Tensor& spatial_means,
        const torch::Tensor& temporal_means,
        const torch::Tensor& spatial_scales,
        const torch::Tensor& temporal_scales,
        const torch::Tensor& left_isoclinic_rotations,
        const torch::Tensor& right_isoclinic_rotations,
        const torch::Tensor& opacities,
        const torch::Tensor& precomputed_colors,
        const torch::Tensor& base_colors,
        const torch::Tensor& residual_params,
        const torch::Tensor& mlp_weights,
        const torch::Tensor& confidences,                      // activated per-primitive confidences (empty -> no confidence map)
        const torch::Tensor& w2c,
        const torch::Tensor& cam_position,
        const int appearance_degree,
        const int width,
        const int height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane,
        const bool proper_antialiasing,
        const float timestamp,
        const bool render_base,
        const bool render_residual,
        const int render_mode,
        const float distortion_s_scale,               // > 0 enables the per-pixel distortion output (render mode 3 or 4)
        const bool distortion_normalize,              // normalize weights inside the loss (L / max(W, eps)^2)
        const bool color_variance);                   // enables the per-pixel color variance output (render modes 0, 3, and 4)

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
    backward_wrapper(
        Rasterizer& rasterizer,
        torch::Tensor& densification_info,                     // (0, 2 or 3, N): visibility count, gradient, (absolute gradient)
        torch::Tensor& relocation_scores,                      // (N,) per-primitive maximum impact (empty -> disabled)
        torch::Tensor& structural_errors,                      // (N,) per-primitive blended structural error (empty -> disabled)
        const torch::Tensor& structural_error_map,             // (H, W) per-pixel structural error; enables the two buffers above (empty -> disabled)
        const torch::Tensor& grad_image,
        const torch::Tensor& grad_alpha,
        const torch::Tensor& grad_distortion,                  // per-pixel distortion gradient (empty -> distortion disabled)
        const torch::Tensor& grad_confidence_map,              // per-pixel confidence map gradient (empty -> no confidence gradient)
        const torch::Tensor& grad_color_variance,              // per-pixel color variance gradient (empty -> none)
        const torch::Tensor& image,
        const torch::Tensor& alpha,
        const torch::Tensor& spatial_means,
        const torch::Tensor& temporal_means,
        const torch::Tensor& spatial_scales,
        const torch::Tensor& temporal_scales,
        const torch::Tensor& left_isoclinic_rotations,
        const torch::Tensor& right_isoclinic_rotations,
        const torch::Tensor& opacities,
        const torch::Tensor& precomputed_colors,
        const torch::Tensor& base_colors,
        const torch::Tensor& residual_params,
        const torch::Tensor& mlp_weights,
        const torch::Tensor& mlp_outputs,
        const torch::Tensor& fwd_ctx,
        const torch::Tensor& primitive_buffers,
        const torch::Tensor& tile_buffers,
        const torch::Tensor& instance_buffers,
        const torch::Tensor& blend_buffers,
        const torch::Tensor& w2c,
        const torch::Tensor& cam_position,
        const int appearance_degree,
        const int width,
        const int height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane,
        const bool proper_antialiasing,
        const float timestamp,
        const bool render_base,
        const bool render_residual,
        const int render_mode,
        const float distortion_s_scale,
        const bool distortion_normalize,
        const bool color_variance,
        const int n_instances,
        const int n_buckets,
        const int instance_primitive_indices_selector);

    // returns (image, alpha, image_core, alpha_core, image_tail, alpha_tail, depth, speed, flow, confidence_map) as (C, H, W) or
    // (H, W, C); the image includes the background, the extras are empty unless render_extras is set (the confidence map also
    // without confidences)
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
    inference_wrapper(
        Rasterizer& rasterizer,
        const torch::Tensor& spatial_means,
        const torch::Tensor& temporal_means,
        const torch::Tensor& spatial_scales,
        const torch::Tensor& temporal_scales,
        const torch::Tensor& left_isoclinic_rotations,
        const torch::Tensor& right_isoclinic_rotations,
        const torch::Tensor& opacities,
        const torch::Tensor& precomputed_colors,
        const torch::Tensor& base_colors,
        const torch::Tensor& residual_params,
        const torch::Tensor& mlp_weights,
        const torch::Tensor& confidences,                      // activated per-primitive confidences (empty -> no confidence map)
        const torch::Tensor& bg_color,
        const torch::Tensor& w2c,
        const torch::Tensor& cam_position,
        const int appearance_degree,
        const int width,
        const int height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane,
        const bool proper_antialiasing,
        const float timestamp,
        const bool render_base,
        const bool render_residual,
        const int render_mode,
        const bool render_extras,
        const bool to_chw,
        const bool clamp_output);

}
