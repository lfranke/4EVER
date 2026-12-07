#pragma once

#include "rasterization_config.h"
#include "helper_math.h"
#include <cub/cub.cuh>
#include <cstdint>

namespace fever4d::rasterization {

    inline __host__ int extract_end_bit(uint n) {
        int leading_zeros = 0;
        if ((n & 0xffff0000) == 0) { leading_zeros += 16; n <<= 16; }
        if ((n & 0xff000000) == 0) { leading_zeros += 8; n <<= 8; }
        if ((n & 0xf0000000) == 0) { leading_zeros += 4; n <<= 4; }
        if ((n & 0xc0000000) == 0) { leading_zeros += 2; n <<= 2; }
        if ((n & 0x80000000) == 0) { leading_zeros += 1; }
        return 32 - leading_zeros;
    }

    template <typename T>
    static void obtain(char*& blob, T*& ptr, size_t count) {
        constexpr size_t alignment = 128;
        size_t offset = (reinterpret_cast<size_t>(blob) + alignment - 1) & ~(alignment - 1);
        ptr = reinterpret_cast<T*>(offset);
        blob = reinterpret_cast<char*>(ptr + count);
    }

    template <typename T, typename... Args>
    size_t required(size_t P, Args... args) {
        char* size = nullptr;
        T::from_blob(size, P, args...);
        return ((size_t)size);
    }

    // per-primitive buffers; the depth sort buffers and the visible primitive counter only exist for the globally sorted render modes
    struct PrimitiveBuffers {
        size_t cub_workspace_size = 0;
        char* cub_workspace = nullptr;
        cub::DoubleBuffer<float> depth_keys; // global sort only
        cub::DoubleBuffer<uint> primitive_indices; // global sort only
        uint* n_touched_tiles = nullptr;
        uint* offset = nullptr;
        ushort4* screen_bounds = nullptr;
        float2* center_shifted = nullptr;
        float3* conic = nullptr;
        float* cov3d = nullptr; // conditional 3d covariance before the anti-aliasing filter (6 rows, for the backward pass)
        float* mean3d = nullptr; // conditional 3d mean (3 rows, for the backward pass)
        float4* MT1 = nullptr;
        float4* MT2 = nullptr;
        float4* MT3 = nullptr;
        float4* color_density = nullptr; // activated color and (log-)density
        uint2* counters;

        static PrimitiveBuffers from_blob(char*& blob, int n_primitives, bool global_sort) {
            PrimitiveBuffers buffers;
            if (global_sort) {
                float* depth_keys_current;
                obtain(blob, depth_keys_current, n_primitives);
                float* depth_keys_alternate;
                obtain(blob, depth_keys_alternate, n_primitives);
                buffers.depth_keys = cub::DoubleBuffer<float>(depth_keys_current, depth_keys_alternate);
                uint* primitive_indices_current;
                obtain(blob, primitive_indices_current, n_primitives);
                uint* primitive_indices_alternate;
                obtain(blob, primitive_indices_alternate, n_primitives);
                buffers.primitive_indices = cub::DoubleBuffer<uint>(primitive_indices_current, primitive_indices_alternate);
            }
            obtain(blob, buffers.n_touched_tiles, n_primitives);
            obtain(blob, buffers.offset, n_primitives);
            obtain(blob, buffers.screen_bounds, n_primitives);
            obtain(blob, buffers.center_shifted, n_primitives);
            obtain(blob, buffers.conic, n_primitives);
            obtain(blob, buffers.cov3d, n_primitives * 6);
            obtain(blob, buffers.mean3d, n_primitives * 3);
            obtain(blob, buffers.MT1, n_primitives);
            obtain(blob, buffers.MT2, n_primitives);
            obtain(blob, buffers.MT3, n_primitives);
            obtain(blob, buffers.color_density, n_primitives);
            cub::DeviceScan::ExclusiveSum(
                nullptr, buffers.cub_workspace_size,
                buffers.offset, buffers.offset,
                n_primitives
            );
            if (global_sort) {
                size_t sorting_workspace_size;
                cub::DeviceRadixSort::SortPairs(
                    nullptr, sorting_workspace_size,
                    buffers.depth_keys, buffers.primitive_indices,
                    n_primitives
                );
                buffers.cub_workspace_size = max(buffers.cub_workspace_size, sorting_workspace_size);
            }
            obtain(blob, buffers.cub_workspace, buffers.cub_workspace_size);
            obtain(blob, buffers.counters, 1);
            return buffers;
        }
    };

    template <typename KeyT>
    struct InstanceBuffers {
        size_t cub_workspace_size;
        char* cub_workspace;
        cub::DoubleBuffer<KeyT> keys;
        cub::DoubleBuffer<uint> primitive_indices;

        static InstanceBuffers from_blob(char*& blob, int n_instances, int end_bit) {
            InstanceBuffers buffers;
            KeyT* keys_current;
            obtain(blob, keys_current, n_instances);
            KeyT* keys_alternate;
            obtain(blob, keys_alternate, n_instances);
            buffers.keys = cub::DoubleBuffer<KeyT>(keys_current, keys_alternate);
            uint* primitive_indices_current;
            obtain(blob, primitive_indices_current, n_instances);
            uint* primitive_indices_alternate;
            obtain(blob, primitive_indices_alternate, n_instances);
            buffers.primitive_indices = cub::DoubleBuffer<uint>(primitive_indices_current, primitive_indices_alternate);
            cub::DeviceRadixSort::SortPairs(
                nullptr, buffers.cub_workspace_size,
                buffers.keys, buffers.primitive_indices,
                n_instances,
                0, end_bit
            );
            obtain(blob, buffers.cub_workspace, buffers.cub_workspace_size);
            return buffers;
        }
    };

    // per-tile buffers; the bucket bookkeeping only exists for the globally sorted render modes and the per-pixel core
    // fragment info only for render modes 3 and 4 (the pure hybrid transparency modes keep their core info in the
    // PixelBuffers); the tile size is mode dependent and with_distortion/with_variance must match between the forward
    // (allocation) and backward (from_blob reconstruction) calls, otherwise the blob layout silently desyncs
    struct TileBuffers {
        size_t cub_workspace_size = 0;
        char* cub_workspace = nullptr;
        uint2* instance_ranges = nullptr;
        uint* n_buckets = nullptr; // global sort only
        uint* buckets_offset = nullptr; // global sort only
        uint* max_n_processed = nullptr; // global sort only
        uint* n_processed = nullptr; // global sort only
        uint* n_covered = nullptr; // instances visited per pixel (buckets with core info), render modes 3 and 4 only
        uint* instance_indices_core = nullptr; // render modes 3 and 4 only
        float4* grad_info_core_density_color = nullptr; // render modes 3 and 4 only
        float3* grad_info_core_t0 = nullptr; // render modes 3 and 4 only
        float3* grad_info_core_t1 = nullptr; // render modes 3 and 4 only
        float4* grad_info_core_distortion = nullptr; // d dist / d {(log-)density, t0, t1}, allocated only with_distortion
        float* second_moment = nullptr; // per-pixel second moment; allocated only with_variance
        float* grad_info_core_second_moment = nullptr; // d second moment / d (log-)density; allocated only with_variance
        float3* core_mean_color = nullptr; // C_core / A_core per pixel; allocated only with_variance

        static TileBuffers from_blob(char*& blob, int n_tiles, RenderMode render_mode, bool with_distortion, bool with_variance) {
            TileBuffers buffers;
            const int block_size_blend = block_size_blend_of(render_mode);
            const int n_core = n_core_of(render_mode);
            obtain(blob, buffers.instance_ranges, n_tiles);
            if (uses_global_sort(render_mode)) {
                obtain(blob, buffers.n_buckets, n_tiles);
                obtain(blob, buffers.buckets_offset, n_tiles);
                obtain(blob, buffers.max_n_processed, n_tiles);
                obtain(blob, buffers.n_processed, n_tiles * block_size_blend);
                if (with_variance) obtain(blob, buffers.second_moment, n_tiles * block_size_blend);
                if (n_core > 0) {
                    obtain(blob, buffers.n_covered, n_tiles * block_size_blend);
                    obtain(blob, buffers.instance_indices_core, n_tiles * block_size_blend * n_core);
                    obtain(blob, buffers.grad_info_core_density_color, n_tiles * block_size_blend * n_core);
                    obtain(blob, buffers.grad_info_core_t0, n_tiles * block_size_blend * n_core);
                    obtain(blob, buffers.grad_info_core_t1, n_tiles * block_size_blend * n_core);
                    if (with_distortion) obtain(blob, buffers.grad_info_core_distortion, n_tiles * block_size_blend * n_core);
                    if (with_variance) obtain(blob, buffers.grad_info_core_second_moment, n_tiles * block_size_blend * n_core);
                    if (with_variance) obtain(blob, buffers.core_mean_color, n_tiles * block_size_blend);
                }
                cub::DeviceScan::InclusiveSum(
                    nullptr, buffers.cub_workspace_size,
                    buffers.n_buckets, buffers.buckets_offset,
                    n_tiles
                );
                obtain(blob, buffers.cub_workspace, buffers.cub_workspace_size);
            }
            return buffers;
        }
    };

    // per-bucket checkpoints for the backward pass of the globally sorted render modes
    struct BucketBuffers {
        uint* tile_index;
        float4* color_transmittance;
        float* second_moment = nullptr; // allocated only with_variance
        uint* core_mask = nullptr; // per pixel: which of the 32 instances are core fragments, render modes 3 and 4 only
        uint4* core_slots = nullptr; // per pixel: core slot of each of the 32 instances (4 bits each), render modes 3 and 4 only

        static BucketBuffers from_blob(char*& blob, int n_buckets, RenderMode render_mode, bool with_variance) {
            BucketBuffers buffers;
            obtain(blob, buffers.tile_index, n_buckets);
            obtain(blob, buffers.color_transmittance, n_buckets * block_size_blend_of(render_mode));
            if (with_variance) obtain(blob, buffers.second_moment, n_buckets * block_size_blend_of(render_mode));
            if (n_core_of(render_mode) > 0) {
                obtain(blob, buffers.core_mask, n_buckets * block_size_blend_of(render_mode));
                obtain(blob, buffers.core_slots, n_buckets * block_size_blend_of(render_mode));
            }
            return buffers;
        }
    };

    // per-pixel gradient info for the backward pass of the pure hybrid transparency render modes (1 and 2); the core
    // gradient info is a single float4 per fragment without overlap resolution (render mode 1) and the density/color,
    // t0, and t1 triple with it (render mode 2)
    struct PixelBuffers {
        uint* primitive_indices_core;
        float4* grad_info_core = nullptr; // render mode 1 only
        float4* grad_info_core_density_color = nullptr; // render mode 2 only
        float3* grad_info_core_t0 = nullptr; // render mode 2 only
        float3* grad_info_core_t1 = nullptr; // render mode 2 only
        float* grad_info_tail; // color_tail, alpha_sum_rcp_tail, transmittance_tail, transmittance_core

        static PixelBuffers from_blob(char*& blob, int n_pixels, bool overlap) {
            PixelBuffers buffers;
            obtain(blob, buffers.primitive_indices_core, n_pixels * config::n_core_fragments);
            if (overlap) {
                obtain(blob, buffers.grad_info_core_density_color, n_pixels * config::n_core_fragments);
                obtain(blob, buffers.grad_info_core_t0, n_pixels * config::n_core_fragments);
                obtain(blob, buffers.grad_info_core_t1, n_pixels * config::n_core_fragments);
            }
            else {
                obtain(blob, buffers.grad_info_core, n_pixels * config::n_core_fragments);
            }
            obtain(blob, buffers.grad_info_tail, n_pixels * 6);
            return buffers;
        }
    };

}
