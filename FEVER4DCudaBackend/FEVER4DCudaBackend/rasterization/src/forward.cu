#include "forward.h"
#include "kernels_forward.cuh"
#include "kernels_blend_sorted.cuh"
#include "kernels_blend_hybrid.cuh"
#include "buffer_utils.h"
#include "rasterization_config.h"
#include "rtc_preprocess.h"
#include "utils.h"
#include "helper_math.h"
#include <cub/cub.cuh>
#include <functional>

namespace {

    using namespace fever4d::rasterization;

    // render modes 0, 3, 4: bucket-based blending over the globally depth-sorted instances
    template <RenderMode render_mode, DensityFalloff density_falloff>
    void blend_sorted(
        std::function<char* (size_t)>& resize_blend_buffers,
        PrimitiveBuffers& primitive_buffers,
        TileBuffers& tile_buffers,
        const uint* instance_primitive_indices,
        const dim3& grid,
        const dim3& block,
        float* image,
        float* alpha,
        float* distortion,
        float* color_variance,
        const float* confidences,
        float* confidence_map,
        const int n_tiles,
        const int n_instances,
        const int width,
        const int height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane,
        const float distortion_s_scale,
        const bool distortion_normalize,
        int& n_buckets,
        const cudaStream_t stream)
    {
        const bool variance = color_variance != nullptr;
        kernels::forward::extract_bucket_counts<<<div_round_up(n_tiles, config::block_size_extract_bucket_counts), config::block_size_extract_bucket_counts, 0, stream>>>(
            tile_buffers.instance_ranges,
            tile_buffers.n_buckets,
            n_tiles
        );
        CHECK_CUDA(config::debug, "extract_bucket_counts")

        cub::DeviceScan::InclusiveSum(
            tile_buffers.cub_workspace,
            tile_buffers.cub_workspace_size,
            tile_buffers.n_buckets,
            tile_buffers.buckets_offset,
            n_tiles,
            stream
        );
        CHECK_CUDA(config::debug, "cub::DeviceScan::InclusiveSum (tile_buffers.n_buckets)")

        n_buckets = n_instances / 32 + n_tiles;

        char* bucket_buffers_blob = resize_blend_buffers(required<BucketBuffers>(n_buckets, render_mode, variance));
        BucketBuffers bucket_buffers = BucketBuffers::from_blob(bucket_buffers_blob, n_buckets, render_mode, variance);

        auto blend_kernel = confidences != nullptr
            ? (variance ? kernels::sorted::blend_cu<render_mode, density_falloff, true, true> : kernels::sorted::blend_cu<render_mode, density_falloff, true, false>)
            : (variance ? kernels::sorted::blend_cu<render_mode, density_falloff, false, true> : kernels::sorted::blend_cu<render_mode, density_falloff, false, false>);
        blend_kernel<<<grid, block, 0, stream>>>(
            tile_buffers.instance_ranges,
            tile_buffers.buckets_offset,
            instance_primitive_indices,
            primitive_buffers.MT1,
            primitive_buffers.MT2,
            primitive_buffers.MT3,
            primitive_buffers.color_density,
            confidences,
            image,
            alpha,
            distortion,
            color_variance,
            confidence_map,
            tile_buffers.max_n_processed,
            tile_buffers.n_processed,
            tile_buffers.n_covered,
            tile_buffers.instance_indices_core,
            tile_buffers.grad_info_core_density_color,
            tile_buffers.grad_info_core_t0,
            tile_buffers.grad_info_core_t1,
            tile_buffers.grad_info_core_distortion,
            tile_buffers.grad_info_core_second_moment,
            tile_buffers.core_mean_color,
            tile_buffers.second_moment,
            bucket_buffers.tile_index,
            bucket_buffers.color_transmittance,
            bucket_buffers.second_moment,
            bucket_buffers.core_mask,
            bucket_buffers.core_slots,
            width,
            height,
            grid.x,
            1.0f / focal_x,
            1.0f / focal_y,
            (0.5f - center_x) / focal_x,
            (0.5f - center_y) / focal_y,
            near_plane,
            far_plane,
            distortion_s_scale,
            distortion_normalize
        );
        CHECK_CUDA(config::debug, "blend")
    }

    // render modes 1 and 2: order-independent hybrid transparency over the unsorted instances
    template <RenderMode render_mode, DensityFalloff density_falloff>
    void blend_hybrid(
        std::function<char* (size_t)>& resize_blend_buffers,
        PrimitiveBuffers& primitive_buffers,
        TileBuffers& tile_buffers,
        const uint* instance_primitive_indices,
        const dim3& grid,
        const dim3& block,
        float* image,
        float* alpha,
        const float* confidences,
        float* confidence_map,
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
        using traits = ModeTraits<render_mode>;
        const int n_pixels = width * height;
        char* pixel_buffers_blob = resize_blend_buffers(required<PixelBuffers>(n_pixels, traits::overlap));
        PixelBuffers pixel_buffers = PixelBuffers::from_blob(pixel_buffers_blob, n_pixels, traits::overlap);

        auto blend_kernel = confidences != nullptr ? kernels::hybrid::blend_cu<render_mode, density_falloff, true> : kernels::hybrid::blend_cu<render_mode, density_falloff, false>;
        blend_kernel<<<grid, block, 0, stream>>>(
            tile_buffers.instance_ranges,
            instance_primitive_indices,
            primitive_buffers.MT1,
            primitive_buffers.MT2,
            primitive_buffers.MT3,
            primitive_buffers.color_density,
            confidences,
            image,
            alpha,
            confidence_map,
            pixel_buffers.primitive_indices_core,
            pixel_buffers.grad_info_core,
            pixel_buffers.grad_info_core_density_color,
            pixel_buffers.grad_info_core_t0,
            pixel_buffers.grad_info_core_t1,
            pixel_buffers.grad_info_tail,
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
        CHECK_CUDA(config::debug, "blend")
    }

}

// sorting is done separately for depth and tile as proposed in https://github.com/m-schuetz/Splatshop
std::tuple<int, int, int> fever4d::rasterization::forward(
    std::function<char* (size_t)> resize_primitive_buffers,
    std::function<char* (size_t)> resize_tile_buffers,
    std::function<char* (size_t)> resize_instance_buffers,
    std::function<char* (size_t)> resize_blend_buffers,
    tcnn::CudaRtcKernel* rtc_preprocess,
    const float3* spatial_means,
    const float* temporal_means,
    const float3* spatial_scales,
    const float* temporal_scales,
    const float4* left_isoclinic_rotations,
    const float4* right_isoclinic_rotations,
    const float* opacities,
    const AppearanceInputs& appearance,
    const float* confidences,
    const float4* w2c,
    const float3* cam_position,
    float* image,
    float* alpha,
    float* distortion,
    float* color_variance,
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
    const float distortion_s_scale,
    const bool distortion_normalize,
    const RenderMode render_mode,
    const DensityFalloff density_falloff,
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
    const bool with_distortion = distortion != nullptr;
    const bool with_variance = color_variance != nullptr;

    char* tile_buffers_blob = resize_tile_buffers(required<TileBuffers>(n_tiles, render_mode, with_distortion, with_variance));
    TileBuffers tile_buffers = TileBuffers::from_blob(tile_buffers_blob, n_tiles, render_mode, with_distortion, with_variance);

    cudaMemsetAsync(tile_buffers.instance_ranges, 0, sizeof(uint2) * n_tiles, stream);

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
        nullptr,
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
        const int n_visible_primitives = counters.x;

        cub::DeviceRadixSort::SortPairs(
            primitive_buffers.cub_workspace,
            primitive_buffers.cub_workspace_size,
            primitive_buffers.depth_keys,
            primitive_buffers.primitive_indices,
            n_visible_primitives,
            0, sizeof(float) * 8,
            stream
        );
        CHECK_CUDA(config::debug, "cub::DeviceRadixSort::SortPairs (depth)")

        kernels::forward::apply_depth_ordering_cu<<<div_round_up(n_visible_primitives, config::block_size_apply_depth_ordering), config::block_size_apply_depth_ordering, 0, stream>>>(
            primitive_buffers.primitive_indices.Current(),
            primitive_buffers.n_touched_tiles,
            primitive_buffers.offset,
            n_visible_primitives
        );
        CHECK_CUDA(config::debug, "apply_depth_ordering")

        cub::DeviceScan::ExclusiveSum(
            primitive_buffers.cub_workspace,
            primitive_buffers.cub_workspace_size,
            primitive_buffers.offset,
            primitive_buffers.offset,
            n_visible_primitives,
            stream
        );
        CHECK_CUDA(config::debug, "cub::DeviceScan::ExclusiveSum (primitive_buffers.offset)")

        n_primitives_to_process = n_visible_primitives;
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
    int n_buckets, instance_primitive_indices_selector;
    #define DIFF_RASTERIZE_ARGS \
        resize_instance_buffers, \
        resize_blend_buffers, \
        primitive_buffers, \
        tile_buffers, \
        grid, \
        block, \
        image, \
        alpha, \
        distortion, \
        color_variance, \
        confidences, \
        confidence_map, \
        stream, \
        n_primitives_to_process, \
        n_instances, \
        n_tiles, \
        end_bit, \
        width, \
        height, \
        focal_x, \
        focal_y, \
        center_x, \
        center_y, \
        near_plane, \
        far_plane, \
        distortion_s_scale, \
        distortion_normalize, \
        render_mode, \
        density_falloff, \
        n_buckets, \
        instance_primitive_indices_selector
    if (end_bit <= 16) diff_rasterize<ushort>(DIFF_RASTERIZE_ARGS);
    else diff_rasterize<uint>(DIFF_RASTERIZE_ARGS);
    #undef DIFF_RASTERIZE_ARGS

    return {n_instances, n_buckets, instance_primitive_indices_selector};
}

template <typename KeyT>
void fever4d::rasterization::diff_rasterize(
    std::function<char* (size_t)>& resize_instance_buffers,
    std::function<char* (size_t)>& resize_blend_buffers,
    PrimitiveBuffers& primitive_buffers,
    TileBuffers& tile_buffers,
    const dim3& grid,
    const dim3& block,
    float* image,
    float* alpha,
    float* distortion,
    float* color_variance,
    const float* confidences,
    float* confidence_map,
    const cudaStream_t stream,
    const int n_primitives_to_process,
    const int n_instances,
    const int n_tiles,
    const int end_bit,
    const int width,
    const int height,
    const float focal_x,
    const float focal_y,
    const float center_x,
    const float center_y,
    const float near_plane,
    const float far_plane,
    const float distortion_s_scale,
    const bool distortion_normalize,
    const RenderMode render_mode,
    const DensityFalloff density_falloff,
    int& n_buckets,
    int& instance_primitive_indices_selector)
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

    instance_primitive_indices_selector = instance_buffers.primitive_indices.selector;

    if (n_instances > 0) {
        kernels::forward::extract_instance_ranges_cu<KeyT><<<div_round_up(n_instances, config::block_size_extract_instance_ranges), config::block_size_extract_instance_ranges, 0, stream>>>(
            instance_buffers.keys.Current(),
            tile_buffers.instance_ranges,
            n_instances,
            uses_tile_depth_key(render_mode) ? 16 : 0
        );
        CHECK_CUDA(config::debug, "extract_instance_ranges")
    }

    const uint* instance_primitive_indices = instance_buffers.primitive_indices.Current();
    #define BLEND_SORTED_ARGS \
        resize_blend_buffers, primitive_buffers, tile_buffers, instance_primitive_indices, grid, block, \
        image, alpha, distortion, color_variance, confidences, confidence_map, \
        n_tiles, n_instances, width, height, focal_x, focal_y, center_x, center_y, near_plane, far_plane, \
        distortion_s_scale, distortion_normalize, n_buckets, stream
    #define BLEND_HYBRID_ARGS \
        resize_blend_buffers, primitive_buffers, tile_buffers, instance_primitive_indices, grid, block, \
        image, alpha, confidences, confidence_map, \
        width, height, focal_x, focal_y, center_x, center_y, near_plane, far_plane, stream
    with_density_falloff(density_falloff, [&](auto falloff) {
        constexpr DensityFalloff f = decltype(falloff)::value;
        switch (render_mode) {
            case RenderMode::GlobalSort:
                blend_sorted<RenderMode::GlobalSort, f>(BLEND_SORTED_ARGS);
                break;
            case RenderMode::HybridTransparencyTileSortTail:  // differs from render mode 3 only in the instance order
            case RenderMode::HybridTransparencyGlobalSortTail:
                blend_sorted<RenderMode::HybridTransparencyGlobalSortTail, f>(BLEND_SORTED_ARGS);
                break;
            case RenderMode::HybridTransparency:
                n_buckets = 0;
                blend_hybrid<RenderMode::HybridTransparency, f>(BLEND_HYBRID_ARGS);
                break;
            case RenderMode::HybridTransparencyOverlap:
                n_buckets = 0;
                blend_hybrid<RenderMode::HybridTransparencyOverlap, f>(BLEND_HYBRID_ARGS);
                break;
        }
    });
    #undef BLEND_SORTED_ARGS
    #undef BLEND_HYBRID_ARGS
}
