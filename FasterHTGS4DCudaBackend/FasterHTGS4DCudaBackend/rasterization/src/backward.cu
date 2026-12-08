#include "backward.h"
#include "kernels_blend_sorted.cuh"
#include "kernels_blend_hybrid.cuh"
#include "buffer_utils.h"
#include "rasterization_config.h"
#include "utils.h"
#include "helper_math.h"
#include <tiny-cuda-nn/rtc_kernel.h>
#include <algorithm>
#include <type_traits>

namespace {

    using namespace faster_htgs4d::rasterization;

    // calls select(abs_grad, confidence, impact) with std::bool_constant arguments
    template <typename F>
    auto select_blend_backward_variant(const bool abs_grad, const bool confidence, const bool impact, F&& select) {
        const auto with_confidence = [&](auto abs_grad, auto confidence) {
            return impact ? select(abs_grad, confidence, std::true_type{}) : select(abs_grad, confidence, std::false_type{});
        };
        const auto with_abs_grad = [&](auto abs_grad) {
            return confidence ? with_confidence(abs_grad, std::true_type{}) : with_confidence(abs_grad, std::false_type{});
        };
        return abs_grad ? with_abs_grad(std::true_type{}) : with_abs_grad(std::false_type{});
    }

    // render modes 0, 2, 3: replay the sorted blending per bucket (render modes 2 and 3: including the core fragments)
    template <RenderMode render_mode>
    void blend_backward_sorted(
        PrimitiveBuffers& primitive_buffers,
        TileBuffers& tile_buffers,
        char* bucket_buffers_blob,
        const uint* instance_primitive_indices,
        const float* grad_image,
        const float* grad_alpha,
        const float* grad_confidence_map,
        const float* image,
        const float* alpha,
        const float* structural_error_map,
        float4* grad_MT1,
        float4* grad_MT2,
        float4* grad_MT3,
        float* grad_opacities,
        float* grad_color,
        float* grad_confidences,
        float3* grad_position_view_abs,
        float* relocation_scores,
        float* structural_errors,
        const int n_primitives,
        const int n_buckets,
        const int width,
        const int height,
        const int grid_width,
        const int n_tiles,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane,
        const cudaStream_t stream)
    {
        BucketBuffers bucket_buffers = BucketBuffers::from_blob(bucket_buffers_blob, n_buckets, render_mode);

        auto blend_backward_kernel = select_blend_backward_variant(
            grad_position_view_abs != nullptr, grad_confidences != nullptr, structural_errors != nullptr,
            [](auto abs_grad, auto confidence, auto impact) {
                return kernels::sorted::blend_backward_cu<render_mode, decltype(abs_grad)::value, decltype(confidence)::value, decltype(impact)::value>;
            }
        );
        blend_backward_kernel<<<n_buckets, 32, 0, stream>>>(
            tile_buffers.instance_ranges,
            tile_buffers.buckets_offset,
            instance_primitive_indices,
            primitive_buffers.MT1,
            primitive_buffers.MT2,
            primitive_buffers.MT3,
            primitive_buffers.color_opacity,
            grad_image,
            grad_alpha,
            grad_confidence_map,
            image,
            alpha,
            structural_error_map,
            tile_buffers.max_n_processed,
            tile_buffers.n_processed,
            tile_buffers.n_covered,
            tile_buffers.grad_info_core,
            bucket_buffers.tile_index,
            bucket_buffers.color_transmittance,
            bucket_buffers.core_mask,
            bucket_buffers.core_slots,
            grad_MT1,
            grad_MT2,
            grad_MT3,
            grad_opacities,
            grad_color,
            grad_confidences,
            grad_position_view_abs,
            relocation_scores,
            structural_errors,
            n_primitives,
            width,
            height,
            grid_width,
            n_tiles,
            1.0f / focal_x,
            1.0f / focal_y,
            (0.5f - center_x) / focal_x,
            (0.5f - center_y) / focal_y,
            near_plane,
            far_plane
        );
        CHECK_CUDA(config::debug, "blend_backward")
    }

    // render mode 1: per-tile backward pass from the per-pixel gradient info stored by the forward pass
    void blend_backward_hybrid(
        PrimitiveBuffers& primitive_buffers,
        TileBuffers& tile_buffers,
        char* pixel_buffers_blob,
        const uint* instance_primitive_indices,
        const dim3& grid,
        const dim3& block,
        const float* grad_image,
        const float* grad_alpha,
        const float* grad_confidence_map,
        const float* image,
        const float* alpha,
        const float* structural_error_map,
        float4* grad_MT1,
        float4* grad_MT2,
        float4* grad_MT3,
        float* grad_opacities,
        float* grad_color,
        float* grad_confidences,
        float3* grad_position_view_abs,
        float* relocation_scores,
        float* structural_errors,
        const int n_primitives,
        const int width,
        const int height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane,
        const cudaStream_t stream)
    {
        const int n_pixels = width * height;
        PixelBuffers pixel_buffers = PixelBuffers::from_blob(pixel_buffers_blob, n_pixels);

        auto blend_backward_kernel = select_blend_backward_variant(
            grad_position_view_abs != nullptr, grad_confidences != nullptr, structural_errors != nullptr,
            [](auto abs_grad, auto confidence, auto impact) {
                return kernels::hybrid::blend_backward_cu<RenderMode::HybridTransparency, decltype(abs_grad)::value, decltype(confidence)::value, decltype(impact)::value>;
            }
        );
        blend_backward_kernel<<<grid, block, 0, stream>>>(
            tile_buffers.instance_ranges,
            instance_primitive_indices,
            primitive_buffers.MT1,
            primitive_buffers.MT2,
            primitive_buffers.MT3,
            primitive_buffers.color_opacity,
            grad_image,
            grad_alpha,
            grad_confidence_map,
            alpha,
            structural_error_map,
            pixel_buffers.primitive_indices_core,
            pixel_buffers.grad_info_core,
            pixel_buffers.grad_info_tail,
            grad_MT1,
            grad_MT2,
            grad_MT3,
            grad_opacities,
            grad_color,
            grad_confidences,
            grad_position_view_abs,
            relocation_scores,
            structural_errors,
            n_primitives,
            width,
            height,
            grid.x,
            1.0f / focal_x,
            1.0f / focal_y,
            (0.5f - center_x) / focal_x,
            (0.5f - center_y) / focal_y,
            near_plane,
            far_plane
        );
        CHECK_CUDA(config::debug, "blend_backward")
    }

}

void faster_htgs4d::rasterization::backward(
    tcnn::CudaRtcKernel* rtc_preprocess_backward,
    const float* grad_image,
    const float* grad_alpha,
    const float* grad_confidence_map,
    const float* image,
    const float* alpha,
    const float* structural_error_map,
    const float3* spatial_means,
    const float* temporal_means,
    const float3* spatial_scales,
    const float* temporal_scales,
    const float4* left_isoclinic_rotations,
    const float4* right_isoclinic_rotations,
    const float* opacities,
    const AppearanceInputs& appearance,
    const float4* w2c,
    const float3* cam_position,
    char* primitive_buffers_blob,
    char* tile_buffers_blob,
    char* instance_buffers_blob,
    char* blend_buffers_blob,
    float4* grad_MT1,
    float4* grad_MT2,
    float4* grad_MT3,
    float* grad_color_helper,
    float3* grad_spatial_means,
    float* grad_temporal_means,
    float3* grad_spatial_scales,
    float* grad_temporal_scales,
    float4* grad_left_isoclinic_rotations,
    float4* grad_right_isoclinic_rotations,
    float* grad_opacities,
    const AppearanceGradients& grad_appearance,
    float* grad_confidences,
    float* densification_info,
    float3* grad_position_view_abs,
    float* relocation_scores,
    float* structural_errors,
    const int n_primitives,
    const int n_instances,
    const int n_buckets,
    const int instance_primitive_indices_selector,
    const int backward_shmem_bytes,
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
    const RenderMode render_mode,
    const bool render_base,
    const cudaStream_t stream)
{
    const int tile_width = tile_width_of(render_mode);
    const int tile_height = tile_height_of(render_mode);
    const dim3 grid(div_round_up(width, tile_width), div_round_up(height, tile_height), 1);
    const dim3 block(tile_width, tile_height, 1);
    const int n_tiles = grid.x * grid.y;
    const int end_bit = extract_end_bit(n_tiles - 1) + (uses_tile_depth_key(render_mode) ? 16 : 0);
    const bool global_sort = uses_global_sort(render_mode);

    PrimitiveBuffers primitive_buffers = PrimitiveBuffers::from_blob(primitive_buffers_blob, n_primitives, global_sort);
    TileBuffers tile_buffers = TileBuffers::from_blob(tile_buffers_blob, n_tiles, render_mode);

    // note that with c++20 one could use a templated lambda to improve readability here
    #define BLEND_BACKWARD_SORTED_ARGS \
        primitive_buffers, tile_buffers, blend_buffers_blob, instance_primitive_indices, \
        grad_image, grad_alpha, grad_confidence_map, image, alpha, structural_error_map, \
        grad_MT1, grad_MT2, grad_MT3, grad_opacities, grad_color_helper, grad_confidences, grad_position_view_abs, relocation_scores, structural_errors, \
        n_primitives, n_buckets, width, height, grid.x, n_tiles, focal_x, focal_y, center_x, center_y, near_plane, far_plane, stream
    #define BLEND_BACKWARD_HYBRID_ARGS \
        primitive_buffers, tile_buffers, blend_buffers_blob, instance_primitive_indices, grid, block, \
        grad_image, grad_alpha, grad_confidence_map, image, alpha, structural_error_map, \
        grad_MT1, grad_MT2, grad_MT3, grad_opacities, grad_color_helper, grad_confidences, grad_position_view_abs, relocation_scores, structural_errors, \
        n_primitives, width, height, focal_x, focal_y, center_x, center_y, near_plane, far_plane, stream
    auto dispatch_rasterize_backward = [&](const uint* instance_primitive_indices) {
        switch (render_mode) {
            case RenderMode::GlobalSort:
                blend_backward_sorted<RenderMode::GlobalSort>(BLEND_BACKWARD_SORTED_ARGS);
                break;
            case RenderMode::HybridTransparencyTileSortTail:  // differs from render mode 2 only in the instance order
            case RenderMode::HybridTransparencyGlobalSortTail:
                blend_backward_sorted<RenderMode::HybridTransparencyGlobalSortTail>(BLEND_BACKWARD_SORTED_ARGS);
                break;
            case RenderMode::HybridTransparency:
                blend_backward_hybrid(BLEND_BACKWARD_HYBRID_ARGS);
                break;
        }
    };
    #undef BLEND_BACKWARD_SORTED_ARGS
    #undef BLEND_BACKWARD_HYBRID_ARGS
    if (end_bit <= 16) {
        auto instance_buffers = InstanceBuffers<ushort>::from_blob(instance_buffers_blob, n_instances, end_bit);
        instance_buffers.primitive_indices.selector = instance_primitive_indices_selector;
        dispatch_rasterize_backward(instance_buffers.primitive_indices.Current());
    }
    else {
        auto instance_buffers = InstanceBuffers<uint>::from_blob(instance_buffers_blob, n_instances, end_bit);
        instance_buffers.primitive_indices.selector = instance_primitive_indices_selector;
        dispatch_rasterize_backward(instance_buffers.primitive_indices.Current());
    }

    // jit-compiled preprocess backward (the neural appearance passes its dynamic shared memory requirement)
    rtc_preprocess_backward->launch(
        div_round_up(n_primitives, config::block_size_preprocess), config::block_size_preprocess, backward_shmem_bytes, stream,
        spatial_means,
        temporal_means,
        spatial_scales,
        temporal_scales,
        left_isoclinic_rotations,
        right_isoclinic_rotations,
        opacities,
        appearance,
        w2c,
        cam_position,
        primitive_buffers.n_touched_tiles,
        primitive_buffers.cov3d,
        primitive_buffers.mean3d,
        primitive_buffers.color_opacity,
        grad_MT1,
        grad_MT2,
        grad_MT3,
        grad_color_helper,
        grad_spatial_means,
        grad_temporal_means,
        grad_spatial_scales,
        grad_temporal_scales,
        grad_left_isoclinic_rotations,
        grad_right_isoclinic_rotations,
        grad_opacities,
        grad_appearance,
        densification_info,
        grad_position_view_abs,
        n_primitives,
        appearance_degree,
        std::max(focal_x, focal_y),
        proper_antialiasing,
        timestamp,
        render_base
    );
    CHECK_CUDA(config::debug, "preprocess_backward")
}
