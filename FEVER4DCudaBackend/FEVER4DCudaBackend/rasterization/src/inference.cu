#include "inference.h"
#include "kernels_forward.cuh"
#include "kernels_inference.cuh"
#include "buffer_utils.h"
#include "rasterization_config.h"
#include "rtc_preprocess.h"
#include "utils.h"
#include "helper_math.h"
#include <cub/cub.cuh>
#include <functional>
#include <type_traits>

// sorting is done separately for depth and tile as proposed in https://github.com/m-schuetz/Splatshop
void fever4d::rasterization::inference(
    std::function<char* (size_t)> resize_primitive_buffers,
    std::function<char* (size_t)> resize_tile_buffers,
    std::function<char* (size_t)> resize_instance_buffers,
    tcnn::CudaRtcKernel* rtc_preprocess,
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
    const float* confidences,
    float3* primitive_motion,
    const float3* bg_color,
    float* image,
    float* alpha,
    float* image_core,
    float* alpha_core,
    float* image_tail,
    float* alpha_tail,
    float* depth,
    float* speed,
    float* flow,
    float* confidence_map,
    const int n_primitives,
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
    const DensityFalloff density_falloff,
    const bool render_base,
    const bool render_extras,
    const bool to_chw,
    const bool clamp_output,
    const cudaStream_t stream)
{
    const dim3 grid(div_round_up(width, tile_width_of(render_mode)), div_round_up(height, tile_height_of(render_mode)), 1);
    const dim3 block(tile_width_of(render_mode), tile_height_of(render_mode), 1);
    const int n_tiles = grid.x * grid.y;
    const int end_bit = extract_end_bit(n_tiles - 1) + (uses_tile_depth_key(render_mode) ? 16 : 0);
    const bool global_sort = uses_global_sort(render_mode);

    uint2* tile_instance_ranges = reinterpret_cast<uint2*>(resize_tile_buffers(sizeof(uint2) * n_tiles));

    cudaMemsetAsync(tile_instance_ranges, 0, sizeof(uint2) * n_tiles, stream);

    char* primitive_buffers_blob = resize_primitive_buffers(required<PrimitiveBuffers>(n_primitives, global_sort));
    PrimitiveBuffers primitive_buffers = PrimitiveBuffers::from_blob(primitive_buffers_blob, n_primitives, global_sort);

    cudaMemsetAsync(primitive_buffers.counters, 0, sizeof(uint2), stream);

    launch_rtc_preprocess(
        rtc_preprocess,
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
        primitive_buffers,
        primitive_motion,
        n_primitives,
        appearance_degree,
        grid,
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
        render_base,
        stream
    );
    CHECK_CUDA(config::debug, "preprocess")

    uint2 counters;
    cudaMemcpyAsync(&counters, primitive_buffers.counters, sizeof(uint2), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    const int n_instances = counters.y;

    // instance creation processes the visible primitives in depth order (global sort) or all primitives in storage order
    int n_primitives_to_process;
    if (global_sort) {
        n_primitives_to_process = counters.x;

        cub::DeviceRadixSort::SortPairs(
            primitive_buffers.cub_workspace,
            primitive_buffers.cub_workspace_size,
            primitive_buffers.depth_keys,
            primitive_buffers.primitive_indices,
            n_primitives_to_process,
            0, sizeof(float) * 8,
            stream
        );
        CHECK_CUDA(config::debug, "cub::DeviceRadixSort::SortPairs (depth)")

        kernels::forward::apply_depth_ordering_cu<<<div_round_up(n_primitives_to_process, config::block_size_apply_depth_ordering), config::block_size_apply_depth_ordering, 0, stream>>>(
            primitive_buffers.primitive_indices.Current(),
            primitive_buffers.n_touched_tiles,
            primitive_buffers.offset,
            n_primitives_to_process
        );
        CHECK_CUDA(config::debug, "apply_depth_ordering")

        cub::DeviceScan::ExclusiveSum(
            primitive_buffers.cub_workspace,
            primitive_buffers.cub_workspace_size,
            primitive_buffers.offset,
            primitive_buffers.offset,
            n_primitives_to_process,
            stream
        );
        CHECK_CUDA(config::debug, "cub::DeviceScan::ExclusiveSum (primitive_buffers.offset)")
    }
    else {
        cub::DeviceScan::ExclusiveSum(
            primitive_buffers.cub_workspace,
            primitive_buffers.cub_workspace_size,
            primitive_buffers.n_touched_tiles,
            primitive_buffers.offset,
            n_primitives,
            stream
        );
        CHECK_CUDA(config::debug, "cub::DeviceScan::ExclusiveSum (primitive_buffers.n_touched_tiles)")

        n_primitives_to_process = n_primitives;
    }

    // with 16x16 tiles, 16 bit keys are sufficient for up to 16M pixels, i.e., 4Kx4K images (8x8 tiles: 2Kx2K)
    // beyond that, 32 bit keys are needed and for best performance, we template the remaining rasterization steps
    // note that with c++20 one could use a templated lambda to improve readability here
    #define RASTERIZE_ARGS \
        resize_instance_buffers, \
        primitive_buffers, \
        tile_instance_ranges, \
        grid, \
        block, \
        confidences, \
        primitive_motion, \
        bg_color, \
        image, \
        alpha, \
        image_core, \
        alpha_core, \
        image_tail, \
        alpha_tail, \
        depth, \
        speed, \
        flow, \
        confidence_map, \
        stream, \
        n_primitives_to_process, \
        n_instances, \
        end_bit, \
        width, \
        height, \
        focal_x, \
        focal_y, \
        center_x, \
        center_y, \
        near_plane, \
        far_plane, \
        render_mode, \
        density_falloff, \
        render_extras, \
        to_chw, \
        clamp_output
    if (end_bit <= 16) rasterize<ushort>(RASTERIZE_ARGS);
    else rasterize<uint>(RASTERIZE_ARGS);
    #undef RASTERIZE_ARGS
}

template <typename KeyT>
void fever4d::rasterization::rasterize(
    std::function<char* (size_t)>& resize_instance_buffers,
    PrimitiveBuffers& primitive_buffers,
    uint2* tile_instance_ranges,
    const dim3& grid,
    const dim3& block,
    const float* confidences,
    const float3* primitive_motion,
    const float3* bg_color,
    float* image,
    float* alpha,
    float* image_core,
    float* alpha_core,
    float* image_tail,
    float* alpha_tail,
    float* depth,
    float* speed,
    float* flow,
    float* confidence_map,
    const cudaStream_t stream,
    const int n_primitives_to_process,
    const int n_instances,
    const int end_bit,
    const int width,
    const int height,
    const float focal_x,
    const float focal_y,
    const float center_x,
    const float center_y,
    const float near_plane,
    const float far_plane,
    const RenderMode render_mode,
    const DensityFalloff density_falloff,
    const bool render_extras,
    const bool to_chw,
    const bool clamp_output)
{
    char* instance_buffers_blob = resize_instance_buffers(required<InstanceBuffers<KeyT>>(n_instances, end_bit));
    InstanceBuffers<KeyT> instance_buffers = InstanceBuffers<KeyT>::from_blob(instance_buffers_blob, n_instances, end_bit);

    with_mode_traits(render_mode, [&](auto traits) {
        constexpr RenderMode mode = decltype(traits)::mode;
        kernels::forward::create_instances_cu<KeyT, mode><<<div_round_up(n_primitives_to_process, config::block_size_create_instances), config::block_size_create_instances, 0, stream>>>(
            primitive_buffers.primitive_indices.Current(),
            primitive_buffers.n_touched_tiles,
            primitive_buffers.offset,
            primitive_buffers.screen_bounds,
            primitive_buffers.center_shifted,
            primitive_buffers.conic,
            primitive_buffers.MT1,
            primitive_buffers.MT2,
            primitive_buffers.MT3,
            instance_buffers.keys.Current(),
            instance_buffers.primitive_indices.Current(),
            grid.x,
            1.0f / focal_x,
            1.0f / focal_y,
            (0.5f - center_x) / focal_x,
            (0.5f - center_y) / focal_y,
            1.0f / near_plane,
            65535.0f / logf(far_plane / near_plane),
            n_primitives_to_process
        );
    });
    CHECK_CUDA(config::debug, "create_instances")

    cub::DeviceRadixSort::SortPairs(
        instance_buffers.cub_workspace,
        instance_buffers.cub_workspace_size,
        instance_buffers.keys,
        instance_buffers.primitive_indices,
        n_instances,
        0, end_bit,
        stream
    );
    CHECK_CUDA(config::debug, "cub::DeviceRadixSort::SortPairs (tile)")

    if (n_instances > 0) {
        kernels::forward::extract_instance_ranges_cu<KeyT><<<div_round_up(n_instances, config::block_size_extract_instance_ranges), config::block_size_extract_instance_ranges, 0, stream>>>(
            instance_buffers.keys.Current(),
            tile_instance_ranges,
            n_instances,
            uses_tile_depth_key(render_mode) ? 16 : 0
        );
        CHECK_CUDA(config::debug, "extract_instance_ranges")
    }

    #define BLEND_ARGS \
        tile_instance_ranges, instance_buffers.primitive_indices.Current(), \
        primitive_buffers.MT1, primitive_buffers.MT2, primitive_buffers.MT3, primitive_buffers.color_density, confidences, primitive_motion, \
        bg_color, image, alpha, image_core, alpha_core, image_tail, alpha_tail, depth, speed, flow, confidence_map, width, height, grid.x, \
        1.0f / focal_x, 1.0f / focal_y, (0.5f - center_x) / focal_x, (0.5f - center_y) / focal_y, near_plane, far_plane, \
        to_chw, clamp_output
    const auto blend = [&](auto falloff, auto extras) {
        constexpr DensityFalloff f = decltype(falloff)::value;
        constexpr bool with_extras = decltype(extras)::value;
        switch (render_mode) {
            case RenderMode::GlobalSort:
                kernels::inference::blend_sorted_cu<RenderMode::GlobalSort, f, with_extras><<<grid, block, 0, stream>>>(BLEND_ARGS);
                break;
            case RenderMode::HybridTransparencyTileSortTail:  // differs from render mode 3 only in the instance order
            case RenderMode::HybridTransparencyGlobalSortTail:
                kernels::inference::blend_sorted_cu<RenderMode::HybridTransparencyGlobalSortTail, f, with_extras><<<grid, block, 0, stream>>>(BLEND_ARGS);
                break;
            case RenderMode::HybridTransparency:
                kernels::inference::blend_hybrid_cu<RenderMode::HybridTransparency, f, with_extras><<<grid, block, 0, stream>>>(BLEND_ARGS);
                break;
            case RenderMode::HybridTransparencyOverlap:
                kernels::inference::blend_hybrid_cu<RenderMode::HybridTransparencyOverlap, f, with_extras><<<grid, block, 0, stream>>>(BLEND_ARGS);
                break;
        }
    };
    with_density_falloff(density_falloff, [&](auto falloff) {
        if (render_extras) blend(falloff, std::true_type{});
        else blend(falloff, std::false_type{});
    });
    #undef BLEND_ARGS
    CHECK_CUDA(config::debug, "blend")
}
