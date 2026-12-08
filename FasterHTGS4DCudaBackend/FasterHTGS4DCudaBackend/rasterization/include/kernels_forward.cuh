#pragma once

#include "rasterization_config.h"
#include "kernel_utils.cuh"
#include "tile_culling.cuh"
#include "buffer_utils.h"
#include "helper_math.h"
#include "utils.h"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// kernels shared by all render modes: depth ordering and tile instance creation (the per-Gaussian preprocessing is
// jit-compiled per appearance model and render mode, see rasterization/rtc/preprocess_forward.cu)
namespace faster_htgs4d::rasterization::kernels::forward {

    // internal linkage: a non-template __global__ definition in a header would collide at link time
    static __global__ void apply_depth_ordering_cu(
        const uint* __restrict__ primitive_indices_sorted,
        const uint* __restrict__ primitive_n_touched_tiles,
        uint* __restrict__ primitive_offset,
        const uint n_visible_primitives)
    {
        const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= n_visible_primitives) return;
        const uint primitive_idx = primitive_indices_sorted[idx];
        primitive_offset[idx] = primitive_n_touched_tiles[primitive_idx];
    }

    // 16-bit log depth of the point of the ray (u, v) closest to the primitive in its local unit-ball coordinates
    __device__ inline uint tile_depth(
        const float4& MT1,
        const float4& MT2,
        const float4& MT3,
        const float u,
        const float v,
        const float near_plane_rcp,
        const float depth_key_scale)
    {
        const float4 plane_x_local = MT1 - u * MT3;
        const float4 plane_y_local = MT2 - v * MT3;
        const float3 plane_x_local_normal = make_float3(plane_x_local);
        const float3 plane_y_local_normal = make_float3(plane_y_local);
        const float3 m = plane_x_local.w * plane_y_local_normal - plane_x_local_normal * plane_y_local.w;
        const float3 d = cross(plane_x_local_normal, plane_y_local_normal);
        const float depth = dot(make_float3(MT3), cross(d, m) / dot(d, d)) + MT3.w;
        return static_cast<uint>(fminf(logf(fmaxf(depth * near_plane_rcp, 1.0f)) * depth_key_scale, 65535.0f));
    }

    // based on https://github.com/r4dl/StopThePop-Rasterization/blob/d8cad09919ff49b11be3d693d1e71fa792f559bb/cuda_rasterizer/stopthepop/stopthepop_common.cuh#L325
    // the globally sorted render modes process the compacted, depth-sorted visible Gaussians (n_primitives_to_process = number
    // of visible Gaussians); otherwise all Gaussians are processed in storage order, skipping the ones that touch no tile
    template <typename KeyT, RenderMode render_mode>
    __global__ void create_instances_cu(
        const uint* __restrict__ primitive_indices_sorted,
        const uint* __restrict__ primitive_n_touched_tiles,
        const uint* __restrict__ primitive_offsets,
        const ushort4* __restrict__ primitive_screen_bounds,
        const float2* __restrict__ primitive_center_shifted,
        const float4* __restrict__ primitive_conic_rho_cutoff,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        KeyT* __restrict__ instance_keys,
        uint* __restrict__ instance_primitive_indices,
        const uint grid_width,
        const float focal_x_rcp,
        const float focal_y_rcp,
        const float offset_x,
        const float offset_y,
        const float near_plane_rcp,
        const float depth_key_scale,  // 65535 / log(far / near)
        const uint n_primitives_to_process)
    {
        using traits = ModeTraits<render_mode>;
        // sort key: the tile index, followed by the depth along the ray through the tile pixel closest to the footprint center (tile depth key)
        auto instance_key = [&](const uint primitive_idx, const float2& center, const uint tile_x, const uint tile_y) {
            const uint tile_idx = tile_y * grid_width + tile_x;
            if constexpr (traits::tile_depth_key) {
                const float u = clamp(center.x, __uint2float_rn(tile_x * traits::tile_width), __uint2float_rn((tile_x + 1) * traits::tile_width - 1)) * focal_x_rcp + offset_x;
                const float v = clamp(center.y, __uint2float_rn(tile_y * traits::tile_height), __uint2float_rn((tile_y + 1) * traits::tile_height - 1)) * focal_y_rcp + offset_y;
                const uint depth = tile_depth(primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx], u, v, near_plane_rcp, depth_key_scale);
                return static_cast<KeyT>((tile_idx << 16) | depth);
            }
            else return static_cast<KeyT>(tile_idx);
        };
        constexpr uint warp_size = 32;
        auto block = cg::this_thread_block();
        auto warp = cg::tiled_partition<warp_size>(block);
        const uint thread_idx = cg::this_grid().thread_rank();
        const uint thread_rank = block.thread_rank();
        const uint warp_idx = warp.meta_group_rank();
        const uint warp_start = warp_idx * warp_size;
        const uint lane_idx = warp.thread_rank();
        const uint previous_lanes_mask = (1 << lane_idx) - 1;

        uint original_idx = thread_idx;
        bool active = true;
        if (original_idx >= n_primitives_to_process) {
            active = false;
            original_idx = n_primitives_to_process - 1;
        }

        uint primitive_idx;
        if constexpr (traits::global_sort) {
            primitive_idx = primitive_indices_sorted[original_idx];
        }
        else {
            primitive_idx = original_idx;
            if (primitive_n_touched_tiles[primitive_idx] == 0) active = false;
        }

        if (warp.ballot(active) == 0) return;

        const ushort4 screen_bounds = primitive_screen_bounds[primitive_idx];
        const uint screen_bounds_width = static_cast<uint>(screen_bounds.y - screen_bounds.x);
        const uint instance_count = static_cast<uint>(screen_bounds.w - screen_bounds.z) * screen_bounds_width;
        const float2 center_shifted = primitive_center_shifted[primitive_idx];
        const float4 conic_rho_cutoff = primitive_conic_rho_cutoff[primitive_idx];
        const float3 conic = make_float3(conic_rho_cutoff);
        const float rho_cutoff = conic_rho_cutoff.w;

        uint current_write_offset = primitive_offsets[original_idx];

        for (uint instance_idx = 0; active && instance_idx < instance_count && instance_idx < config::n_sequential_threshold; instance_idx++) {
            const uint tile_x = screen_bounds.x + (instance_idx % screen_bounds_width);
            const uint tile_y = screen_bounds.z + (instance_idx / screen_bounds_width);
            if (will_primitive_contribute<traits::tile_width, traits::tile_height>(center_shifted, conic, tile_x, tile_y, rho_cutoff)) {
                instance_keys[current_write_offset] = instance_key(primitive_idx, center_shifted, tile_x, tile_y);
                instance_primitive_indices[current_write_offset] = primitive_idx;
                current_write_offset++;
            }
        }

        const bool compute_cooperatively = active && instance_count > config::n_sequential_threshold;
        const uint remaining_threads = warp.ballot(compute_cooperatively);
        if (remaining_threads == 0) return;

        __shared__ ushort4 collected_screen_bounds[config::block_size_create_instances];
        __shared__ float2 collected_center_shifted[config::block_size_create_instances];
        __shared__ float4 collected_conic_rho_cutoff[config::block_size_create_instances];
        collected_screen_bounds[thread_rank] = screen_bounds;
        collected_center_shifted[thread_rank] = center_shifted;
        collected_conic_rho_cutoff[thread_rank] = conic_rho_cutoff;

        const uint n_remaining_threads = __popc(remaining_threads);
        for (uint n = 0; n < n_remaining_threads && n < warp_size; n++) {
            const uint current_lane = __fns(remaining_threads, 0, n + 1);
            const uint primitive_idx_coop = warp.shfl(primitive_idx, current_lane);
            uint current_write_offset_coop = warp.shfl(current_write_offset, current_lane);

            const uint read_offset_shared = warp_start + current_lane;
            const ushort4 screen_bounds_coop = collected_screen_bounds[read_offset_shared];
            const float2 center_shifted_coop = collected_center_shifted[read_offset_shared];
            const float4 conic_rho_cutoff_coop = collected_conic_rho_cutoff[read_offset_shared];

            const uint screen_bounds_width_coop = static_cast<uint>(screen_bounds_coop.y - screen_bounds_coop.x);
            const uint instance_count_coop = screen_bounds_width_coop * static_cast<uint>(screen_bounds_coop.w - screen_bounds_coop.z);
            const float3 conic_coop = make_float3(conic_rho_cutoff_coop);
            const float rho_cutoff_coop = conic_rho_cutoff_coop.w;

            const uint remaining_instance_count = instance_count_coop - config::n_sequential_threshold;
            const uint n_iterations = div_round_up(remaining_instance_count, warp_size);
            for (uint i = 0; i < n_iterations; i++) {
                const uint instance_idx = i * warp_size + lane_idx + config::n_sequential_threshold;
                const uint tile_x = screen_bounds_coop.x + (instance_idx % screen_bounds_width_coop);
                const uint tile_y = screen_bounds_coop.z + (instance_idx / screen_bounds_width_coop);
                const bool write = instance_idx < instance_count_coop && will_primitive_contribute<traits::tile_width, traits::tile_height>(center_shifted_coop, conic_coop, tile_x, tile_y, rho_cutoff_coop);
                const uint write_ballot = warp.ballot(write);
                if (write) {
                    const uint write_offset = current_write_offset_coop + __popc(write_ballot & previous_lanes_mask);
                    instance_keys[write_offset] = instance_key(primitive_idx_coop, center_shifted_coop, tile_x, tile_y);
                    instance_primitive_indices[write_offset] = primitive_idx_coop;
                }
                const uint n_written = __popc(write_ballot);
                current_write_offset_coop += n_written;
            }
            warp.sync();
        }
    }

    template <typename KeyT>
    __global__ void extract_instance_ranges_cu(
        const KeyT* __restrict__ instance_keys,
        uint2* __restrict__ tile_instance_ranges,
        const uint n_instances,
        const uint tile_key_shift)  // 16 for the tile depth key, 0 otherwise
    {
        const uint instance_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (instance_idx >= n_instances) return;
        const uint instance_tile_idx = instance_keys[instance_idx] >> tile_key_shift;
        if (instance_idx == 0) tile_instance_ranges[instance_tile_idx].x = 0;
        else {
            const uint previous_instance_tile_idx = instance_keys[instance_idx - 1] >> tile_key_shift;
            if (instance_tile_idx != previous_instance_tile_idx) {
                tile_instance_ranges[previous_instance_tile_idx].y = instance_idx;
                tile_instance_ranges[instance_tile_idx].x = instance_idx;
            }
        }
        if (instance_idx == n_instances - 1) tile_instance_ranges[instance_tile_idx].y = n_instances;
    }

    static __global__ void extract_bucket_counts(
        const uint2* __restrict__ tile_instance_ranges,
        uint* __restrict__ tile_n_buckets,
        const uint n_tiles)
    {
        const uint tile_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (tile_idx >= n_tiles) return;
        const uint2 instance_range = tile_instance_ranges[tile_idx];
        const uint n_buckets = div_round_up(instance_range.y - instance_range.x, 32u);
        tile_n_buckets[tile_idx] = n_buckets;
    }

}
