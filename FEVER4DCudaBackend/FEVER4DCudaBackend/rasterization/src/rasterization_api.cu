#include "rasterization_api.h"
#include "appearance_params.h"
#include "forward.h"
#include "backward.h"
#include "inference.h"
#include "torch_utils.h"
#include "rasterization_config.h"
#include "utils.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "helper_math.h"
#include <stdexcept>
#include <functional>
#include <tuple>

namespace {

    fever4d::rasterization::RenderMode to_render_mode(const int render_mode) {
        TORCH_CHECK(render_mode >= 0 && render_mode <= 4, "invalid render mode ", render_mode, " (see RenderMode in rasterization_config.h)");
        return static_cast<fever4d::rasterization::RenderMode>(render_mode);
    }

}

std::tuple<
    torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    int, int, int>
fever4d::rasterization::forward_wrapper(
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
    const torch::Tensor& confidences,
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
    const bool color_variance)
{
    const at::cuda::CUDAGuard device_guard(spatial_means.device());

    // all optimizable tensors must be passed as contiguous CUDA floating point tensors
    CHECK_INPUT(config::debug, spatial_means, "spatial_means");
    CHECK_INPUT(config::debug, temporal_means, "temporal_means");
    CHECK_INPUT(config::debug, spatial_scales, "spatial_scales");
    CHECK_INPUT(config::debug, temporal_scales, "temporal_scales");
    CHECK_INPUT(config::debug, left_isoclinic_rotations, "left_isoclinic_rotations");
    CHECK_INPUT(config::debug, right_isoclinic_rotations, "right_isoclinic_rotations");
    CHECK_INPUT(config::debug, opacities, "opacities");
    if (precomputed_colors.numel() > 0) CHECK_INPUT(config::debug, precomputed_colors, "precomputed_colors");
    if (base_colors.numel() > 0) CHECK_INPUT(config::debug, base_colors, "base_colors");
    if (residual_params.numel() > 0) CHECK_INPUT(config::debug, residual_params, "residual_params");
    if (mlp_weights.numel() > 0) CHECK_INPUT(config::debug, mlp_weights, "mlp_weights");
    if (confidences.numel() > 0) CHECK_INPUT(config::debug, confidences, "confidences");

    const RenderMode mode = to_render_mode(render_mode);
    TORCH_CHECK(!uses_tile_depth_key(mode) || div_round_up(width, tile_width_of(mode)) * div_round_up(height, tile_height_of(mode)) <= 65536,
        "render mode 4 supports at most 65536 tiles");
    TORCH_CHECK(distortion_s_scale <= 0.0f || supports_distortion(mode), "the distortion loss requires render mode 3 or 4");
    TORCH_CHECK(!color_variance || uses_global_sort(mode), "the color variance loss requires render mode 0, 3, or 4");
    const int n_primitives = spatial_means.size(0);
    const torch::TensorOptions float_options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
    const torch::TensorOptions half_options = torch::TensorOptions().dtype(torch::kHalf).device(torch::kCUDA);
    const torch::TensorOptions byte_options = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA);
    torch::Tensor image = torch::empty({3, height, width}, float_options);
    torch::Tensor alpha = torch::empty({1, height, width}, float_options);
    torch::Tensor mlp_outputs = torch::empty({0}, half_options);
    torch::Tensor fwd_ctx = torch::empty({0}, byte_options);
    torch::Tensor primitive_buffers = torch::empty({0}, byte_options);
    torch::Tensor tile_buffers = torch::empty({0}, byte_options);
    torch::Tensor instance_buffers = torch::empty({0}, byte_options);
    torch::Tensor blend_buffers = torch::empty({0}, byte_options); // bucket checkpoints (render modes 0, 3, 4) or per-pixel gradient info (render modes 1, 2)
    const std::function<char*(size_t)> resize_primitive_buffers = resize_function_wrapper(primitive_buffers);
    const std::function<char*(size_t)> resize_tile_buffers = resize_function_wrapper(tile_buffers);
    const std::function<char*(size_t)> resize_instance_buffers = resize_function_wrapper(instance_buffers);
    const std::function<char*(size_t)> resize_blend_buffers = resize_function_wrapper(blend_buffers);

    // per-pixel mip-NeRF 360 distortion over the core
    const bool with_distortion = distortion_s_scale > 0.0f;
    torch::Tensor distortion = with_distortion ? torch::empty({1, height, width}, float_options) : torch::empty({0}, float_options);
    torch::Tensor color_variance_map = color_variance ? torch::empty({1, height, width}, float_options) : torch::empty({0}, float_options);

    const bool render_confidence = confidences.numel() > 0;
    torch::Tensor confidence_map = render_confidence ? torch::empty({1, height, width}, float_options) : torch::empty({0}, float_options);

    const bool precomputed = precomputed_colors.numel() > 0;
    const bool fused_mlp = !precomputed && rasterizer.is_neural();
    if (fused_mlp) {
        rasterizer.upload_params(mlp_weights);
        if (rasterizer.needs_mlp_outputs()) mlp_outputs = torch::empty({3, n_primitives}, half_options);
        const int64_t n_ctx_threads = div_round_up(n_primitives, config::block_size_preprocess) * config::block_size_preprocess;
        fwd_ctx = torch::empty({n_ctx_threads * rasterizer.fwd_ctx_bytes()}, byte_options);
    }
    const AppearanceInputs appearance {
        precomputed ? reinterpret_cast<const float3*>(precomputed_colors.data_ptr<float>()) : nullptr,
        base_colors.numel() > 0 ? reinterpret_cast<const float3*>(base_colors.data_ptr<float>()) : nullptr,
        residual_params.numel() > 0 ? residual_params.data_ptr<float>() : nullptr,
        fused_mlp ? rasterizer.params_jit() : nullptr,
        mlp_outputs.numel() > 0 ? reinterpret_cast<__half*>(mlp_outputs.data_ptr<torch::Half>()) : nullptr,
        fused_mlp ? fwd_ctx.data_ptr<uint8_t>() : nullptr,
    };

    auto [n_instances, n_buckets, instance_primitive_indices_selector] = forward(
        resize_primitive_buffers,
        resize_tile_buffers,
        resize_instance_buffers,
        resize_blend_buffers,
        precomputed ? rasterizer.precomputed_forward_kernel(mode) : rasterizer.preprocess_forward_kernel(mode),
        reinterpret_cast<float3*>(spatial_means.data_ptr<float>()),
        temporal_means.data_ptr<float>(),
        reinterpret_cast<float3*>(spatial_scales.data_ptr<float>()),
        temporal_scales.data_ptr<float>(),
        reinterpret_cast<float4*>(left_isoclinic_rotations.data_ptr<float>()),
        reinterpret_cast<float4*>(right_isoclinic_rotations.data_ptr<float>()),
        opacities.data_ptr<float>(),
        appearance,
        render_confidence ? confidences.data_ptr<float>() : nullptr,
        reinterpret_cast<float4*>(w2c.contiguous().data_ptr<float>()),
        reinterpret_cast<float3*>(cam_position.contiguous().data_ptr<float>()),
        image.data_ptr<float>(),
        alpha.data_ptr<float>(),
        with_distortion ? distortion.data_ptr<float>() : nullptr,
        color_variance ? color_variance_map.data_ptr<float>() : nullptr,
        render_confidence ? confidence_map.data_ptr<float>() : nullptr,
        n_primitives,
        render_residual ? appearance_degree : 0,  // residual-off renders at degree 0 (base only)
        width,
        height,
        focal_x,
        focal_y,
        center_x,
        center_y,
        near_plane,
        far_plane,
        proper_antialiasing,
        timestamp,
        distortion_s_scale,
        distortion_normalize,
        mode,
        rasterizer.density_falloff(),
        render_base,
        at::cuda::getCurrentCUDAStream()
    );

    return {
        image, alpha, distortion, confidence_map, color_variance_map,
        primitive_buffers, tile_buffers, instance_buffers, blend_buffers, mlp_outputs, fwd_ctx,
        n_instances, n_buckets, instance_primitive_indices_selector
    };
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fever4d::rasterization::backward_wrapper(
    Rasterizer& rasterizer,
    torch::Tensor& densification_info,
    torch::Tensor& relocation_scores,
    torch::Tensor& structural_errors,
    const torch::Tensor& structural_error_map,
    const torch::Tensor& grad_image,
    const torch::Tensor& grad_alpha,
    const torch::Tensor& grad_distortion,
    const torch::Tensor& grad_confidence_map,
    const torch::Tensor& grad_color_variance,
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
    const int instance_primitive_indices_selector)
{
    const at::cuda::CUDAGuard device_guard(spatial_means.device());

    const RenderMode mode = to_render_mode(render_mode);
    const int n_primitives = spatial_means.size(0);
    const torch::TensorOptions float_options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
    torch::Tensor grad_spatial_means = torch::empty_like(spatial_means);
    torch::Tensor grad_temporal_means = torch::empty_like(temporal_means);
    torch::Tensor grad_spatial_scales = torch::empty_like(spatial_scales);
    torch::Tensor grad_temporal_scales = torch::empty_like(temporal_scales);
    torch::Tensor grad_left_isoclinic_rotations = torch::empty_like(left_isoclinic_rotations);
    torch::Tensor grad_right_isoclinic_rotations = torch::empty_like(right_isoclinic_rotations);
    torch::Tensor grad_opacities = torch::zeros_like(opacities);
    torch::Tensor grad_precomputed_colors = torch::empty_like(precomputed_colors);
    torch::Tensor grad_base_colors = torch::empty_like(base_colors);
    torch::Tensor grad_residual_params = torch::empty_like(residual_params);
    torch::Tensor grad_mlp_weights = torch::zeros_like(mlp_weights);
    torch::Tensor grad_MT1 = torch::zeros({n_primitives, 4}, float_options);
    torch::Tensor grad_MT2 = torch::zeros({n_primitives, 4}, float_options);
    torch::Tensor grad_MT3 = torch::zeros({n_primitives, 4}, float_options);
    torch::Tensor grad_color_helper = torch::zeros({3, n_primitives}, float_options);
    // densification info rows: visibility count, gradient, (absolute gradient)
    const bool abs_grad = densification_info.size(0) >= 3;
    torch::Tensor grad_position_view_abs;
    if (abs_grad) grad_position_view_abs = torch::zeros({n_primitives, 3}, float_options);
    const bool confidence = grad_confidence_map.numel() > 0;
    torch::Tensor grad_confidences = confidence ? torch::zeros({n_primitives, 1}, float_options) : torch::empty({0}, float_options);
    // relocation scores and structural errors (both (N,), written in place) are computed from the structural error map
    const bool impact = structural_error_map.numel() > 0;

    const bool precomputed = precomputed_colors.numel() > 0;
    const bool fused_mlp = !precomputed && rasterizer.is_neural();
    if (fused_mlp) rasterizer.upload_params(mlp_weights);
    const AppearanceInputs appearance {
        precomputed ? reinterpret_cast<const float3*>(precomputed_colors.data_ptr<float>()) : nullptr,
        base_colors.numel() > 0 ? reinterpret_cast<const float3*>(base_colors.data_ptr<float>()) : nullptr,
        residual_params.numel() > 0 ? residual_params.data_ptr<float>() : nullptr,
        fused_mlp ? rasterizer.params_jit() : nullptr,
        mlp_outputs.numel() > 0 ? reinterpret_cast<__half*>(mlp_outputs.data_ptr<torch::Half>()) : nullptr,
        fused_mlp ? fwd_ctx.data_ptr<uint8_t>() : nullptr,
    };
    const AppearanceGradients grad_appearance {
        precomputed ? reinterpret_cast<float3*>(grad_precomputed_colors.data_ptr<float>()) : nullptr,
        precomputed ? nullptr : reinterpret_cast<float3*>(grad_base_colors.data_ptr<float>()),
        precomputed ? nullptr : grad_residual_params.data_ptr<float>(),
        fused_mlp ? reinterpret_cast<__half*>(grad_mlp_weights.data_ptr<torch::Half>()) : nullptr,
    };

    const bool tile_buffers_with_distortion = distortion_s_scale > 0.0f;  // the forward allocated the distortion precompute buffer
    const bool with_grad_distortion = grad_distortion.numel() > 0;
    const bool with_grad_variance = grad_color_variance.numel() > 0;
    torch::Tensor grad_density_shielded = with_grad_variance ? torch::zeros({n_primitives}, float_options) : torch::empty({0}, float_options);

    backward(
        precomputed ? rasterizer.precomputed_backward_kernel(mode) : rasterizer.preprocess_backward_kernel(mode),
        grad_image.contiguous().data_ptr<float>(),
        grad_alpha.contiguous().data_ptr<float>(),
        with_grad_distortion ? grad_distortion.contiguous().data_ptr<float>() : nullptr,
        confidence ? grad_confidence_map.contiguous().data_ptr<float>() : nullptr,
        with_grad_variance ? grad_color_variance.contiguous().data_ptr<float>() : nullptr,
        tile_buffers_with_distortion,
        color_variance,
        image.data_ptr<float>(),
        alpha.data_ptr<float>(),
        impact ? structural_error_map.contiguous().data_ptr<float>() : nullptr,
        reinterpret_cast<float3*>(spatial_means.data_ptr<float>()),
        temporal_means.data_ptr<float>(),
        reinterpret_cast<float3*>(spatial_scales.data_ptr<float>()),
        temporal_scales.data_ptr<float>(),
        reinterpret_cast<float4*>(left_isoclinic_rotations.data_ptr<float>()),
        reinterpret_cast<float4*>(right_isoclinic_rotations.data_ptr<float>()),
        opacities.data_ptr<float>(),
        appearance,
        reinterpret_cast<float4*>(w2c.contiguous().data_ptr<float>()),
        reinterpret_cast<float3*>(cam_position.contiguous().data_ptr<float>()),
        reinterpret_cast<char*>(primitive_buffers.data_ptr()),
        reinterpret_cast<char*>(tile_buffers.data_ptr()),
        reinterpret_cast<char*>(instance_buffers.data_ptr()),
        reinterpret_cast<char*>(blend_buffers.data_ptr()),
        reinterpret_cast<float4*>(grad_MT1.data_ptr<float>()),
        reinterpret_cast<float4*>(grad_MT2.data_ptr<float>()),
        reinterpret_cast<float4*>(grad_MT3.data_ptr<float>()),
        grad_color_helper.data_ptr<float>(),
        reinterpret_cast<float3*>(grad_spatial_means.data_ptr<float>()),
        grad_temporal_means.data_ptr<float>(),
        reinterpret_cast<float3*>(grad_spatial_scales.data_ptr<float>()),
        grad_temporal_scales.data_ptr<float>(),
        reinterpret_cast<float4*>(grad_left_isoclinic_rotations.data_ptr<float>()),
        reinterpret_cast<float4*>(grad_right_isoclinic_rotations.data_ptr<float>()),
        grad_opacities.data_ptr<float>(),
        with_grad_variance ? grad_density_shielded.data_ptr<float>() : nullptr,
        grad_appearance,
        confidence ? grad_confidences.data_ptr<float>() : nullptr,
        densification_info.size(0) > 0 ? densification_info.data_ptr<float>() : nullptr,
        abs_grad ? reinterpret_cast<float3*>(grad_position_view_abs.data_ptr<float>()) : nullptr,
        impact ? relocation_scores.data_ptr<float>() : nullptr,
        impact ? structural_errors.data_ptr<float>() : nullptr,
        n_primitives,
        n_instances,
        n_buckets,
        instance_primitive_indices_selector,
        fused_mlp ? rasterizer.backward_shmem_bytes() : 0,
        render_residual ? appearance_degree : 0,  // residual-off renders at degree 0 (base only)
        width,
        height,
        focal_x,
        focal_y,
        center_x,
        center_y,
        near_plane,
        far_plane,
        proper_antialiasing,
        timestamp,
        mode,
        rasterizer.density_falloff(),
        render_base,
        at::cuda::getCurrentCUDAStream()
    );

    if (fused_mlp) grad_mlp_weights = grad_mlp_weights.to(torch::kFloat).mul_(1.0f / config::mlp_grad_loss_scale);

    return {grad_spatial_means, grad_temporal_means, grad_spatial_scales, grad_temporal_scales, grad_left_isoclinic_rotations, grad_right_isoclinic_rotations, grad_opacities, grad_precomputed_colors, grad_base_colors, grad_residual_params, grad_mlp_weights, grad_confidences};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fever4d::rasterization::inference_wrapper(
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
    const torch::Tensor& confidences,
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
    const bool clamp_output)
{
    const at::cuda::CUDAGuard device_guard(spatial_means.device());

    const RenderMode mode = to_render_mode(render_mode);
    TORCH_CHECK(!uses_tile_depth_key(mode) || div_round_up(width, tile_width_of(mode)) * div_round_up(height, tile_height_of(mode)) <= 65536,
        "render mode 4 supports at most 65536 tiles");
    const int n_primitives = spatial_means.size(0);
    const torch::TensorOptions float_options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
    const torch::TensorOptions byte_options = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA);
    torch::Tensor image = to_chw ? torch::empty({3, height, width}, float_options) : torch::empty({height, width, 3}, float_options);
    torch::Tensor alpha = to_chw ? torch::empty({1, height, width}, float_options) : torch::empty({height, width, 1}, float_options);
    const auto allocate_extra = [&](const int n_channels) {
        if (!render_extras) return torch::empty({0}, float_options);
        return to_chw ? torch::empty({n_channels, height, width}, float_options) : torch::empty({height, width, n_channels}, float_options);
    };
    torch::Tensor image_core = allocate_extra(3);
    torch::Tensor alpha_core = allocate_extra(1);
    torch::Tensor image_tail = allocate_extra(3);
    torch::Tensor alpha_tail = allocate_extra(1);
    torch::Tensor depth = allocate_extra(1);
    torch::Tensor speed = allocate_extra(1);
    torch::Tensor flow = allocate_extra(2);
    torch::Tensor primitive_motion = render_extras ? torch::empty({n_primitives, 3}, float_options) : torch::empty({0}, float_options);
    const bool render_confidence = render_extras && confidences.numel() > 0;
    torch::Tensor confidence_map = render_confidence ? allocate_extra(1) : torch::empty({0}, float_options);
    torch::Tensor primitive_buffers = torch::empty({0}, byte_options);
    torch::Tensor tile_buffers = torch::empty({0}, byte_options);
    torch::Tensor instance_buffers = torch::empty({0}, byte_options);
    const std::function<char*(size_t)> resize_primitive_buffers = resize_function_wrapper(primitive_buffers);
    const std::function<char*(size_t)> resize_tile_buffers = resize_function_wrapper(tile_buffers);
    const std::function<char*(size_t)> resize_instance_buffers = resize_function_wrapper(instance_buffers);

    const bool precomputed = precomputed_colors.numel() > 0;
    const bool fused_mlp = !precomputed && rasterizer.is_neural();
    if (fused_mlp) rasterizer.upload_params(mlp_weights);
    const AppearanceInputs appearance {
        precomputed ? reinterpret_cast<const float3*>(precomputed_colors.data_ptr<float>()) : nullptr,
        base_colors.numel() > 0 ? reinterpret_cast<const float3*>(base_colors.data_ptr<float>()) : nullptr,
        residual_params.numel() > 0 ? residual_params.data_ptr<float>() : nullptr,
        fused_mlp ? rasterizer.params_jit() : nullptr,
        nullptr,
        nullptr,
    };

    inference(
        resize_primitive_buffers,
        resize_tile_buffers,
        resize_instance_buffers,
        precomputed ? rasterizer.precomputed_forward_kernel(mode) : rasterizer.preprocess_forward_kernel(mode),
        reinterpret_cast<float3*>(spatial_means.data_ptr<float>()),
        temporal_means.data_ptr<float>(),
        reinterpret_cast<float3*>(spatial_scales.data_ptr<float>()),
        temporal_scales.data_ptr<float>(),
        reinterpret_cast<float4*>(left_isoclinic_rotations.data_ptr<float>()),
        reinterpret_cast<float4*>(right_isoclinic_rotations.data_ptr<float>()),
        opacities.data_ptr<float>(),
        appearance,
        reinterpret_cast<float4*>(w2c.contiguous().data_ptr<float>()),
        reinterpret_cast<float3*>(cam_position.contiguous().data_ptr<float>()),
        render_confidence ? confidences.data_ptr<float>() : nullptr,
        render_extras ? reinterpret_cast<float3*>(primitive_motion.data_ptr<float>()) : nullptr,
        reinterpret_cast<float3*>(bg_color.contiguous().data_ptr<float>()),
        image.data_ptr<float>(),
        alpha.data_ptr<float>(),
        render_extras ? image_core.data_ptr<float>() : nullptr,
        render_extras ? alpha_core.data_ptr<float>() : nullptr,
        render_extras ? image_tail.data_ptr<float>() : nullptr,
        render_extras ? alpha_tail.data_ptr<float>() : nullptr,
        render_extras ? depth.data_ptr<float>() : nullptr,
        render_extras ? speed.data_ptr<float>() : nullptr,
        render_extras ? flow.data_ptr<float>() : nullptr,
        render_confidence ? confidence_map.data_ptr<float>() : nullptr,
        n_primitives,
        render_residual ? appearance_degree : 0,  // residual-off renders at degree 0 (base only)
        width,
        height,
        focal_x,
        focal_y,
        center_x,
        center_y,
        near_plane,
        far_plane,
        proper_antialiasing,
        timestamp,
        mode,
        rasterizer.density_falloff(),
        render_base,
        render_extras,
        to_chw,
        clamp_output,
        at::cuda::getCurrentCUDAStream()
    );

    return {image, alpha, image_core, alpha_core, image_tail, alpha_tail, depth, speed, flow, confidence_map};
}
