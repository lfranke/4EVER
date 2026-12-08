#pragma once

#include "rasterization_config.h"
#include "kernel_utils.cuh"
#include "buffer_utils.h"
#include "helper_math.h"
#include "utils.h"
#include <cub/cub.cuh>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// blending kernels for the globally depth-sorted render modes (0: global sort, 2: hybrid transparency w/ global sort for tail);
// the backward pass replays the forward pass from per-bucket checkpoints (https://github.com/humansensinglab/taming-3dgs)
namespace faster_htgs4d::rasterization::kernels::sorted {

    // n_core = 0: plain sorted blending (render mode 0); n_core > 0: the n_core nearest high-alpha fragments per pixel form an
    // exactly blended core and the remaining fragments are blended as sorted tail (render modes 2 and 3)
    // confidence: also blends the per-Gaussian confidences into a map normalized by the pixel alpha
    template <RenderMode render_mode, bool confidence>
    __global__ void __launch_bounds__(ModeTraits<render_mode>::block_size_blend) blend_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ tile_buckets_offset,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float4* __restrict__ primitive_color_opacity,
        float* __restrict__ image,
        float* __restrict__ alphas,
        const float* __restrict__ confidences,
        float* __restrict__ confidence_map,
        uint* __restrict__ tile_max_n_processed,
        uint* __restrict__ tile_n_processed,
        uint* __restrict__ tile_n_covered,
        float4* __restrict__ pixel_grad_info_core,
        uint* __restrict__ bucket_tile_index,
        float4* __restrict__ bucket_color_transmittance,
        uint* __restrict__ bucket_core_mask,
        uint4* __restrict__ bucket_core_slots,
        const uint width,
        const uint height,
        const uint grid_width,
        const float focal_x_rcp,
        const float focal_y_rcp,
        const float offset_x,
        const float offset_y,
        const float near_plane,
        const float far_plane)
    {
        using traits = ModeTraits<render_mode>;
        static_assert(traits::global_sort, "the bucket-based blending requires globally sorted instances");
        constexpr int n_core = traits::n_core;
        constexpr int n_core_storage = n_core > 0 ? n_core : 1;
        auto block = cg::this_thread_block();
        const dim3 group_index = block.group_index();
        const dim3 thread_index = block.thread_index();
        const uint thread_rank = block.thread_rank();
        const uint2 pixel_coords = make_uint2(group_index.x * traits::tile_width + thread_index.x, group_index.y * traits::tile_height + thread_index.y);
        const bool inside = pixel_coords.x < width && pixel_coords.y < height;
        const uint n_pixels = width * height;
        const uint pixel_idx = width * pixel_coords.y + pixel_coords.x;
        const float pixel_x = __uint2float_rn(pixel_coords.x);
        const float pixel_y = __uint2float_rn(pixel_coords.y);
        const float u = pixel_x * focal_x_rcp + offset_x;
        const float v = pixel_y * focal_y_rcp + offset_y;
        // pixel offset from the tile center
        const float dx = __uint2float_rn(thread_index.x) - 0.5f * (traits::tile_width - 1);
        const float dy = __uint2float_rn(thread_index.y) - 0.5f * (traits::tile_height - 1);
        const float u_center = (__uint2float_rn(group_index.x * traits::tile_width) + 0.5f * (traits::tile_width - 1)) * focal_x_rcp + offset_x;
        const float v_center = (__uint2float_rn(group_index.y * traits::tile_height) + 0.5f * (traits::tile_height - 1)) * focal_y_rcp + offset_y;

        // setup tile info
        const uint tile_idx = group_index.y * grid_width + group_index.x;
        const uint2 tile_range = tile_instance_ranges[tile_idx];
        const int n_points_total = tile_range.y - tile_range.x;

        // setup bucket to tile mapping
        const int n_buckets = div_round_up(n_points_total, 32);
        uint bucket_offset = (tile_idx == 0) ? 0 : tile_buckets_offset[tile_idx - 1];
        for (int n_buckets_remaining = n_buckets, current_bucket_idx = thread_rank; n_buckets_remaining > 0; n_buckets_remaining -= traits::block_size_blend, current_bucket_idx += traits::block_size_blend) {
            if (current_bucket_idx < n_buckets) bucket_tile_index[bucket_offset + current_bucket_idx] = tile_idx;
        }

        // setup shared memory
        __shared__ float4 collected_core0[n_core > 0 ? traits::block_size_blend : 1];
        __shared__ float4 collected_core1[n_core > 0 ? traits::block_size_blend : 1];
        __shared__ float4 collected_core2[n_core > 0 ? traits::block_size_blend : 1];
        __shared__ float4 collected_q0[traits::block_size_blend];
        __shared__ float4 collected_q1[traits::block_size_blend];
        __shared__ float4 collected_q2[traits::block_size_blend];
        __shared__ float4 collected_color_opacity[traits::block_size_blend];
        __shared__ float collected_confidence[confidence ? traits::block_size_blend : 1];

        // initialize local storage for core computation: only the depths are kept sorted, core_order holds the 4-bit index
        // of each list entry into the other values (stored_*)
        static_assert(n_core == 0 || n_core == 16, "core_order packs 16 storage indices of 4 bits each");
        float depths_core[n_core_storage];
        float stored_alphas[n_core_storage];
        uint stored_instance_indices[n_core_storage];
        uint instance_indices_core[n_core_storage];
        #pragma unroll
        for (int i = 0; i < n_core; ++i) {
            depths_core[i] = __FLT_MAX__;
            instance_indices_core[i] = __UINT32_MAX__;
        }
        uint64_t core_order = 0xFEDCBA9876543210ull;
        uint n_valid_core = 0;

        // core selection pass (compiled out for plain sorted blending)
        if constexpr (n_core > 0) {
            // collaborative loading and processing
            for (int n_points_remaining = n_points_total, current_fetch_idx = tile_range.x + thread_rank; n_points_remaining > 0; n_points_remaining -= traits::block_size_blend, current_fetch_idx += traits::block_size_blend) {
                block.sync();
                if (current_fetch_idx < tile_range.y) {
                    const uint primitive_idx = instance_primitive_indices[current_fetch_idx];
                    const float4 MT1 = primitive_MT1[primitive_idx];
                    const float4 MT2 = primitive_MT2[primitive_idx];
                    const float4 MT3 = primitive_MT3[primitive_idx];
                    const float opacity = __ldg(&primitive_color_opacity[primitive_idx].w); // only load opacity
                    float4 q0, q1, q2;
                    setup_fragment_quadratics(MT1, MT2, MT3, opacity, u_center, v_center, focal_x_rcp, focal_y_rcp, q0, q1, q2);
                    setup_fragment_core(
                        setup_fragment_depth(MT1, MT2, MT3, u_center, v_center, focal_x_rcp, focal_y_rcp, q1, q2), opacity, q0, q1, q2,
                        collected_core0[thread_rank], collected_core1[thread_rank], collected_core2[thread_rank]
                    );
                    collected_q2[thread_rank] = q2;
                }
                block.sync();
                if (inside) {
                    const int current_batch_size = min(traits::block_size_blend, n_points_remaining);
                    const uint batch_base = tile_range.x + static_cast<uint>(n_points_total - n_points_remaining);
                    for (int j = 0; j < current_batch_size; ++j) {
                        // evaluate Gaussian
                        const float4 core1 = collected_core1[j];
                        const float core = fragment_exponent(collected_core0[j], core1, dx, dy);
                        if (!(core >= 0.0f)) continue;
                        const float4 core2 = collected_core2[j];
                        const float denominator_rcp = 1.0f / fragment_denominator(core2, collected_q2[j], dx, dy);
                        const float depth = fmaf(dx, core1.w, fmaf(dy, core2.x, core1.z)) * denominator_rcp;
                        if (!(depth >= near_plane && depth <= far_plane && depth < depths_core[n_core - 1])) continue;
                        const float alpha = fminf(config::min_alpha_threshold_core * exp2f(core * denominator_rcp), core2.y);
                        if (!(alpha >= config::min_alpha_threshold_core)) continue;

                        // insert into sorted list of core fragments (behind entries of the same depth)
                        uint core_idx_new = 0;
                        float depth_moved = depth;
                        #pragma unroll
                        for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                            const float depth_core = depths_core[core_idx];
                            if (!(depth < depth_core)) core_idx_new++;
                            depths_core[core_idx] = fminf(depth_moved, depth_core);
                            depth_moved = fmaxf(depth_moved, depth_core);
                        }
                        // the new fragment takes over the storage of the entry that drops out of the list
                        const uint storage_idx = static_cast<uint>(core_order >> 60);
                        const uint64_t order_mask = (1ull << (4 * core_idx_new)) - 1ull;
                        core_order = (core_order & order_mask) | (static_cast<uint64_t>(storage_idx) << (4 * core_idx_new)) | ((core_order & ~order_mask) << 4);
                        stored_alphas[storage_idx] = alpha;
                        stored_instance_indices[storage_idx] = batch_base + j;
                        n_valid_core = min(n_valid_core + 1, static_cast<uint>(n_core));
                    }
                }
            }
        }

        // gather color and alpha of final core fragments in depth order and blend the core (not unrolled, which keeps
        // color_alphas_core out of the registers)
        float4 color_alphas_core[n_core_storage];
        float transmittance_core = 1.0f;
        float3 color_core = make_float3(0.0f);
        float confidence_pixel = 0.0f;
        #pragma unroll 1
        for (uint core_idx = 0; core_idx < n_valid_core; ++core_idx) {
            const uint storage_idx = static_cast<uint>(core_order >> (4 * core_idx)) & 0xFu;
            const uint instance_idx = stored_instance_indices[storage_idx];
            // the slot is packed into the low bits for the re-sorting by instance index
            instance_indices_core[core_idx] = (instance_idx << 4) | core_idx;
            const uint primitive_idx = instance_primitive_indices[instance_idx];
            const float3 color = make_float3(primitive_color_opacity[primitive_idx]);
            const float alpha = stored_alphas[storage_idx];
            color_alphas_core[core_idx] = make_float4(color, alpha);
            const float blending_weight = transmittance_core * alpha;
            color_core += blending_weight * color;
            if constexpr (confidence) confidence_pixel += blending_weight * confidences[primitive_idx];
            transmittance_core *= 1.0f - alpha;
        }

        // re-sort the core list by instance index so the tail pass can skip core fragments with a single comparison
        if constexpr (n_core > 0) sort_core_instance_indices<n_core>(instance_indices_core);

        // initialize local storage for tail computation (it runs until the last core fragment to record the core slots)
        float3 color_pixel = color_core;
        float transmittance_pixel = transmittance_core;
        bool done = !inside || transmittance_pixel < config::transmittance_threshold;
        bool core_done = n_valid_core == 0;
        uint n_processed = 0;
        uint n_processed_and_used = 0;
        uint next_core_idx = 0;
        uint next_core_instance = n_core > 0 ? instance_indices_core[0] : __UINT32_MAX__;
        uint core_mask_bucket = 0;
        uint4 core_slots_bucket = make_uint4(0, 0, 0, 0);

        // collaborative loading and processing
        for (int n_points_remaining = n_points_total, current_fetch_idx = tile_range.x + thread_rank; n_points_remaining > 0; n_points_remaining -= traits::block_size_blend, current_fetch_idx += traits::block_size_blend) {
            if (__syncthreads_count(done && core_done) == traits::block_size_blend) break;
            if (current_fetch_idx < tile_range.y) {
                const uint primitive_idx = instance_primitive_indices[current_fetch_idx];
                const float4 MT3 = primitive_MT3[primitive_idx];
                float4 color_opacity = primitive_color_opacity[primitive_idx];
                setup_fragment_quadratics(
                    primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], MT3, color_opacity.w,
                    u_center, v_center, focal_x_rcp, focal_y_rcp,
                    collected_q0[thread_rank], collected_q1[thread_rank], collected_q2[thread_rank]
                );
                // a negative opacity marks Gaussians whose fragments need the depth test
                if (fragment_needs_depth_test(MT3, near_plane, far_plane)) color_opacity.w = -color_opacity.w;
                collected_color_opacity[thread_rank] = color_opacity;
                if constexpr (confidence) collected_confidence[thread_rank] = confidences[primitive_idx];
            }
            block.sync();
            const int current_batch_size = min(traits::block_size_blend, n_points_remaining);
            const uint batch_base = tile_range.x + static_cast<uint>(n_points_total - n_points_remaining);
            for (int j = 0; !(done && core_done) && j < current_batch_size; ++j) {
                // store current color and transmittance (and the core info of the previous bucket) every 32 Gaussians
                if (j % 32 == 0) {
                    if constexpr (n_core > 0) {
                        if (n_processed > 0) {
                            bucket_core_mask[(bucket_offset - 1) * traits::block_size_blend + thread_rank] = core_mask_bucket;
                            bucket_core_slots[(bucket_offset - 1) * traits::block_size_blend + thread_rank] = core_slots_bucket;
                            core_mask_bucket = 0;
                            core_slots_bucket = make_uint4(0, 0, 0, 0);
                        }
                    }
                    const float4 current_color_transmittance = make_float4(color_pixel, transmittance_pixel);
                    bucket_color_transmittance[bucket_offset * traits::block_size_blend + thread_rank] = current_color_transmittance;
                    bucket_offset++;
                }

                // track the number of processed Gaussians
                n_processed++;

                // skip fragments already blended as part of the core, recording their slot
                if constexpr (n_core > 0) {
                    if (!core_done && (next_core_instance >> 4) == batch_base + j) {
                        core_mask_bucket |= 1u << (j % 32);
                        const uint slot_bits = (next_core_instance & 0xFu) << (4 * (j % 8));
                        switch ((j % 32) / 8) {
                            case 0: core_slots_bucket.x |= slot_bits; break;
                            case 1: core_slots_bucket.y |= slot_bits; break;
                            case 2: core_slots_bucket.z |= slot_bits; break;
                            default: core_slots_bucket.w |= slot_bits; break;
                        }
                        next_core_idx++;
                        core_done = next_core_idx >= n_valid_core;
                        if (!core_done) next_core_instance = instance_indices_core[next_core_idx];
                        continue;
                    }
                }
                if (done) continue;

                // evaluate Gaussian
                const float4 q1 = collected_q1[j];
                const float exponent = fragment_exponent(collected_q0[j], q1, dx, dy);
                if (!(exponent > 0.0f)) continue;
                const float4 color_opacity = collected_color_opacity[j];
                if (color_opacity.w < 0.0f) {
                    const uint primitive_idx = instance_primitive_indices[batch_base + j];
                    const float depth = fragment_depth(primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx], u, v);
                    if (depth < near_plane || depth > far_plane) continue;
                }
                const float denominator_rcp = 1.0f / fragment_denominator(q1, collected_q2[j], dx, dy);
                const float alpha = fminf(config::min_alpha_threshold * exp2f(exponent * denominator_rcp), fabsf(color_opacity.w));
                if (!(alpha >= config::min_alpha_threshold)) continue;

                // blend fragment into pixel color
                color_pixel += transmittance_pixel * alpha * make_float3(color_opacity);
                if constexpr (confidence) confidence_pixel += transmittance_pixel * alpha * collected_confidence[j];

                // update transmittance
                transmittance_pixel *= 1.0f - alpha;

                // update the number of used Gaussians
                n_processed_and_used = n_processed;

                // early stopping
                if (transmittance_pixel < config::transmittance_threshold) done = true;
            }
        }

        if (inside) {
            // re-run core blending for gradient computation
            float3 color_pixel_after = color_pixel;
            transmittance_core = 1.0f;
            #pragma unroll 1
            for (uint core_idx = 0; core_idx < n_valid_core; ++core_idx) {
                const float4 color_alpha = color_alphas_core[core_idx];
                const float blending_weight = transmittance_core * color_alpha.w;
                color_pixel_after -= blending_weight * make_float3(color_alpha);
                const float one_minus_alpha = 1.0f - color_alpha.w;
                const float one_minus_alpha_rcp = 1.0f / fmaxf(one_minus_alpha, config::one_minus_alpha_eps);
                pixel_grad_info_core[core_idx * n_pixels + pixel_idx] = make_float4(
                    color_alpha.x * transmittance_core - color_pixel_after.x * one_minus_alpha_rcp,
                    color_alpha.y * transmittance_core - color_pixel_after.y * one_minus_alpha_rcp,
                    color_alpha.z * transmittance_core - color_pixel_after.z * one_minus_alpha_rcp,
                    blending_weight
                );
                transmittance_core *= one_minus_alpha;
            }

            // store results
            image[pixel_idx] = color_pixel.x;
            image[n_pixels + pixel_idx] = color_pixel.y;
            image[2 * n_pixels + pixel_idx] = color_pixel.z;
            const float alpha_pixel = 1.0f - transmittance_pixel;
            alphas[pixel_idx] = alpha_pixel;
            if constexpr (confidence) confidence_map[pixel_idx] = alpha_pixel > 0.0f ? confidence_pixel / alpha_pixel : 0.0f;
            tile_n_processed[pixel_idx] = n_processed_and_used;
            if constexpr (n_core > 0) tile_n_covered[pixel_idx] = n_processed;
        }
        // store the core info of the last bucket; the backward replays up to the last tail contributor or core fragment
        if constexpr (n_core > 0) {
            if (inside && n_processed > 0) {
                bucket_core_mask[(bucket_offset - 1) * traits::block_size_blend + thread_rank] = core_mask_bucket;
                bucket_core_slots[(bucket_offset - 1) * traits::block_size_blend + thread_rank] = core_slots_bucket;
            }
            if (n_valid_core > 0) n_processed_and_used = max(n_processed_and_used, (instance_indices_core[n_valid_core - 1] >> 4) - tile_range.x + 1);
        }
        // max reduce the number of processed Gaussians per tile
        constexpr int n_warps = traits::block_size_blend / 32;
        __shared__ uint warp_max_n_processed[n_warps];
        const auto warp = cg::tiled_partition<32>(block);
        n_processed_and_used = cg::reduce(warp, n_processed_and_used, cg::greater<uint>());
        if (warp.thread_rank() == 0) warp_max_n_processed[warp.meta_group_rank()] = n_processed_and_used;
        block.sync();
        if (thread_rank == 0) {
            for (int i = 1; i < n_warps; ++i) n_processed_and_used = max(n_processed_and_used, warp_max_n_processed[i]);
            tile_max_n_processed[tile_idx] = n_processed_and_used;
        }
    }

    // based on https://github.com/humansensinglab/taming-3dgs/blob/fd0f7d9edfe135eb4eefd3be82ee56dada7f2a16/submodules/diff-gaussian-rasterization/cuda_rasterizer/backward.cu#L404
    // core fragments (render modes 2 and 3) take their gradients from the per-slot buffer precomputed by the forward pass
    // confidence: gradients of the confidence map w.r.t. the confidences (none w.r.t. the geometry)
    // impact: per-Gaussian max relocation score (impact on the pixel color) and blending weight-weighted structural error sum;
    // the score treats the background as black, i.e., it is exact for black backgrounds and approximate otherwise
    template <RenderMode render_mode, bool abs_grad, bool confidence, bool impact>
    __global__ void blend_backward_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ tile_bucket_offsets,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float4* __restrict__ primitive_color_opacity,
        const float* __restrict__ grad_image,
        const float* __restrict__ grad_alphas,
        const float* __restrict__ grad_confidence_map,
        const float* __restrict__ image,
        const float* __restrict__ alphas,
        const float* __restrict__ structural_error_map,
        const uint* __restrict__ tile_max_n_processed,
        const uint* __restrict__ tile_n_processed,
        const uint* __restrict__ tile_n_covered,
        const float4* __restrict__ pixel_grad_info_core,
        const uint* __restrict__ bucket_tile_index,
        const float4* __restrict__ bucket_color_transmittance,
        const uint* __restrict__ bucket_core_mask,
        const uint4* __restrict__ bucket_core_slots,
        float4* __restrict__ grad_MT1,
        float4* __restrict__ grad_MT2,
        float4* __restrict__ grad_MT3,
        float* __restrict__ grad_opacity,
        float* __restrict__ grad_color,
        float* __restrict__ grad_confidences,
        float3* __restrict__ grad_position_view_abs,
        float* __restrict__ relocation_scores,
        float* __restrict__ structural_errors,
        const uint n_primitives,
        const uint width,
        const uint height,
        const uint grid_width,
        const uint n_tiles,
        const float focal_x_rcp,
        const float focal_y_rcp,
        const float offset_x,
        const float offset_y,
        const float near_plane,
        const float far_plane)
    {
        using traits = ModeTraits<render_mode>;
        static_assert(traits::global_sort, "the bucket-based blending requires globally sorted instances");
        constexpr int n_core = traits::n_core;
        auto block = cg::this_thread_block();
        auto warp = cg::tiled_partition<32>(block);
        const uint bucket_idx = block.group_index().x;
        const uint lane_idx = warp.thread_rank();

        // launched with an upper bound of the bucket count
        if (bucket_idx >= tile_bucket_offsets[n_tiles - 1]) return;
        const uint tile_idx = bucket_tile_index[bucket_idx];
        const uint2 tile_instance_range = tile_instance_ranges[tile_idx];
        const int tile_n_primitives = tile_instance_range.y - tile_instance_range.x;
        const uint tile_first_bucket_offset = (tile_idx == 0) ? 0 : tile_bucket_offsets[tile_idx - 1];
        const int tile_bucket_idx = bucket_idx - tile_first_bucket_offset;
        if (tile_bucket_idx * 32 >= tile_max_n_processed[tile_idx]) return;

        const uint tile_primitive_idx = tile_bucket_idx * 32 + lane_idx;
        const uint instance_idx = tile_instance_range.x + tile_primitive_idx;
        const bool valid_primitive = tile_primitive_idx < tile_n_primitives;

        // tile metadata
        const uint2 tile_coords = {tile_idx % grid_width, tile_idx / grid_width};
        const uint2 start_pixel_coords = {tile_coords.x * traits::tile_width, tile_coords.y * traits::tile_height};
        const float u_center = (__uint2float_rn(start_pixel_coords.x) + 0.5f * (traits::tile_width - 1)) * focal_x_rcp + offset_x;
        const float v_center = (__uint2float_rn(start_pixel_coords.y) + 0.5f * (traits::tile_height - 1)) * focal_y_rcp + offset_y;

        // load Gaussian data
        uint primitive_idx = 0;
        float4 q0, q1, q2;
        float position_gradient_x[5], position_gradient_y[5];
        bool depth_test = false;
        float opacity = 0.0f;
        float3 color = {0.0f, 0.0f, 0.0f};
        if (valid_primitive) {
            primitive_idx = instance_primitive_indices[instance_idx];
            const float4 MT1 = primitive_MT1[primitive_idx];
            const float4 MT2 = primitive_MT2[primitive_idx];
            const float4 MT3 = primitive_MT3[primitive_idx];
            const float4 color_opacity = primitive_color_opacity[primitive_idx];
            color = make_float3(color_opacity);
            opacity = color_opacity.w;
            setup_fragment_quadratics(MT1, MT2, MT3, opacity, u_center, v_center, focal_x_rcp, focal_y_rcp, q0, q1, q2);
            if constexpr (abs_grad) setup_fragment_position_gradients(MT1, MT2, MT3, u_center, v_center, focal_x_rcp, focal_y_rcp, position_gradient_x, position_gradient_y);
            depth_test = fragment_needs_depth_test(MT3, near_plane, far_plane);
        }

        // helpers
        const uint n_pixels = width * height;

        // gradient accumulation
        float dL_dexponent_accum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float dL_ddenominator_accum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float dL_dopacity_accum = 0.0f;
        float3 dL_dcolor_accum = {0.0f, 0.0f, 0.0f};
        float3 dL_dposition_view_abs_accum = {0.0f, 0.0f, 0.0f};
        float dL_dconfidence_accum = 0.0f;
        float max_relocation_score = 0.0f;
        float structural_error_accum = 0.0f;

        uint last_contributor;
        uint n_covered;
        float3 color_pixel_after;
        float transmittance;
        float3 grad_color_pixel;
        float grad_alpha_common;
        float grad_confidence_pixel;
        float structural_error_pixel;

        bucket_color_transmittance += bucket_idx * traits::block_size_blend;
        __shared__ uint collected_last_contributor[32];
        __shared__ uint collected_n_covered[n_core > 0 ? 32 : 1];
        __shared__ float4 collected_color_pixel_after_transmittance[32];
        __shared__ float4 collected_grad_info_pixel[32];
        __shared__ float2 collected_extras_pixel[confidence || impact ? 32 : 1]; // normalized confidence gradient, structural error
        // core membership and slots of this bucket's instances for every pixel of the tile
        __shared__ uint collected_core_mask[n_core > 0 ? traits::block_size_blend : 1];
        __shared__ uint4 collected_core_slots[n_core > 0 ? traits::block_size_blend : 1];
        if constexpr (n_core > 0) {
            for (int i = lane_idx; i < traits::block_size_blend; i += 32) {
                collected_core_mask[i] = bucket_core_mask[bucket_idx * traits::block_size_blend + i];
                collected_core_slots[i] = bucket_core_slots[bucket_idx * traits::block_size_blend + i];
            }
        }

        // iterate over all pixels in the tile
        #pragma unroll
        for (int i = 0; i < traits::block_size_blend + 31; ++i) {
            if (i % 32 == 0) {
                const uint local_idx = i + lane_idx;
                if (local_idx < traits::block_size_blend) {
                    const float4 color_transmittance = bucket_color_transmittance[local_idx];
                    const uint2 pixel_coords = {start_pixel_coords.x + local_idx % traits::tile_width, start_pixel_coords.y + local_idx / traits::tile_width};
                    const uint pixel_idx = width * pixel_coords.y + pixel_coords.x;
                    // final values from forward pass and the respective gradients
                    float3 color_pixel, grad_color_pixel;
                    float alpha_pixel, grad_alpha_pixel;
                    float2 extras = {0.0f, 0.0f};
                    if (pixel_coords.x < width && pixel_coords.y < height) {
                        color_pixel = make_float3(
                            image[pixel_idx],
                            image[n_pixels + pixel_idx],
                            image[2 * n_pixels + pixel_idx]
                        );
                        grad_color_pixel = make_float3(
                            grad_image[pixel_idx],
                            grad_image[n_pixels + pixel_idx],
                            grad_image[2 * n_pixels + pixel_idx]
                        );
                        alpha_pixel = alphas[pixel_idx];
                        grad_alpha_pixel = grad_alphas[pixel_idx];
                        if constexpr (n_core > 0) collected_n_covered[lane_idx] = tile_n_covered[pixel_idx];
                        if constexpr (confidence) extras.x = alpha_pixel > 0.0f ? grad_confidence_map[pixel_idx] / alpha_pixel : 0.0f;
                        if constexpr (impact) extras.y = structural_error_map[pixel_idx];
                    }
                    if constexpr (confidence || impact) collected_extras_pixel[lane_idx] = extras;
                    collected_color_pixel_after_transmittance[lane_idx] = make_float4(
                        color_pixel - make_float3(color_transmittance),
                        color_transmittance.w
                    );
                    collected_grad_info_pixel[lane_idx] = make_float4(
                        grad_color_pixel,
                        grad_alpha_pixel * (1.0f - alpha_pixel)
                    );
                    collected_last_contributor[lane_idx] = tile_n_processed[pixel_idx];
                }
                warp.sync();
            }

            if (i > 0) {
                last_contributor = warp.shfl_up(last_contributor, 1);
                color_pixel_after.x = warp.shfl_up(color_pixel_after.x, 1);
                color_pixel_after.y = warp.shfl_up(color_pixel_after.y, 1);
                color_pixel_after.z = warp.shfl_up(color_pixel_after.z, 1);
                transmittance = warp.shfl_up(transmittance, 1);
                grad_color_pixel.x = warp.shfl_up(grad_color_pixel.x, 1);
                grad_color_pixel.y = warp.shfl_up(grad_color_pixel.y, 1);
                grad_color_pixel.z = warp.shfl_up(grad_color_pixel.z, 1);
                grad_alpha_common = warp.shfl_up(grad_alpha_common, 1);
                if constexpr (n_core > 0) n_covered = warp.shfl_up(n_covered, 1);
                if constexpr (confidence) grad_confidence_pixel = warp.shfl_up(grad_confidence_pixel, 1);
                if constexpr (impact) structural_error_pixel = warp.shfl_up(structural_error_pixel, 1);
            }

            // which pixel index should this thread deal with?
            const int idx = i - static_cast<int>(lane_idx);
            const uint2 pixel_coords = {start_pixel_coords.x + idx % traits::tile_width, start_pixel_coords.y + idx / traits::tile_width};
            const bool valid_pixel = pixel_coords.x < width && pixel_coords.y < height;

            // leader thread loads values from shared memory into registers
            if (valid_primitive && valid_pixel && lane_idx == 0 && idx < traits::block_size_blend) {
                const int current_shmem_index = i % 32;
                last_contributor = collected_last_contributor[current_shmem_index];
                const float4 color_pixel_after_transmittance = collected_color_pixel_after_transmittance[current_shmem_index];
                color_pixel_after = make_float3(color_pixel_after_transmittance);
                transmittance = color_pixel_after_transmittance.w;
                const float4 grad_info_pixel = collected_grad_info_pixel[current_shmem_index];
                grad_color_pixel = make_float3(grad_info_pixel);
                grad_alpha_common = grad_info_pixel.w;
                if constexpr (n_core > 0) n_covered = collected_n_covered[current_shmem_index];
                if constexpr (confidence) grad_confidence_pixel = collected_extras_pixel[current_shmem_index].x;
                if constexpr (impact) structural_error_pixel = collected_extras_pixel[current_shmem_index].y;
            }

            if (!valid_primitive || !valid_pixel || idx < 0 || idx >= traits::block_size_blend) continue;
            // replay core fragments up to the last instance the pixel visited, tail fragments up to the last contributor
            bool is_core = false;
            uint core_slot = 0;
            if constexpr (n_core > 0) {
                if (tile_primitive_idx >= n_covered) continue;
                is_core = (collected_core_mask[idx] >> lane_idx) & 1u;
                const uint4 slots = collected_core_slots[idx];
                const uint word = lane_idx < 8 ? slots.x : lane_idx < 16 ? slots.y : lane_idx < 24 ? slots.z : slots.w;
                core_slot = (word >> (4 * (lane_idx % 8))) & 0xFu;
            }
            if (!is_core && tile_primitive_idx >= last_contributor) continue;

            const float dx = __int2float_rn(idx % traits::tile_width) - 0.5f * (traits::tile_width - 1);
            const float dy = __int2float_rn(idx / traits::tile_width) - 0.5f * (traits::tile_height - 1);
            const float exponent = fragment_exponent(q0, q1, dx, dy);
            if (!(exponent > 0.0f)) continue;
            const float u = __uint2float_rn(pixel_coords.x) * focal_x_rcp + offset_x;
            const float v = __uint2float_rn(pixel_coords.y) * focal_y_rcp + offset_y;
            if (depth_test) {
                const float depth = fragment_depth(primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx], u, v);
                if (depth < near_plane || depth > far_plane) continue;
            }
            const float denominator_rcp = 1.0f / fragment_denominator(q1, q2, dx, dy);
            const float exponent_normalized = exponent * denominator_rcp;
            const float alpha = fminf(config::min_alpha_threshold * exp2f(exponent_normalized), opacity);
            if (!(alpha >= config::min_alpha_threshold)) continue;
            const float one_minus_alpha = 1.0f - alpha;
            const float one_minus_alpha_rcp = 1.0f / fmaxf(one_minus_alpha, config::one_minus_alpha_eps);

            // blending weight and derivative of the pixel color w.r.t. alpha: core fragments from the precomputed per-slot
            // buffer, tail fragments from the replayed blending
            float blending_weight;
            float3 dcolor_pixel_dalpha;
            if constexpr (n_core > 0) {
                if (is_core) {
                    const float4 grad_info_core = pixel_grad_info_core[core_slot * n_pixels + width * pixel_coords.y + pixel_coords.x];
                    blending_weight = grad_info_core.w;
                    dcolor_pixel_dalpha = make_float3(grad_info_core);
                }
            }
            if (!is_core) {
                blending_weight = transmittance * alpha;
                color_pixel_after -= blending_weight * color;
                dcolor_pixel_dalpha = transmittance * color - color_pixel_after * one_minus_alpha_rcp;
                transmittance *= one_minus_alpha;
            }

            // color gradient
            const float3 dL_dcolor = blending_weight * grad_color_pixel;
            dL_dcolor_accum += dL_dcolor;

            // confidence gradient (none for the geometry) and structural error
            if constexpr (confidence) dL_dconfidence_accum += blending_weight * grad_confidence_pixel;
            if constexpr (impact) structural_error_accum += blending_weight * structural_error_pixel;

            // alpha gradient
            if constexpr (impact) {
                // impact: color change of the pixel without this Gaussian plus 0.2 times its blending weight
                max_relocation_score = fmaxf(max_relocation_score, alpha * length(dcolor_pixel_dalpha) + 0.2f * blending_weight);
            }
            const float dL_dalpha_from_color = dot(dcolor_pixel_dalpha, grad_color_pixel);
            const float dL_dalpha_from_alpha = grad_alpha_common * one_minus_alpha_rcp;
            const float dL_dalpha = dL_dalpha_from_color + dL_dalpha_from_alpha;

            // opacity gradient (divided by the opacity after the loop)
            const float dL_dalpha_alpha = dL_dalpha * alpha;
            dL_dopacity_accum += dL_dalpha_alpha;

            // gradients of the fragment quadratics (up to factors of ln(2) and -ln(2))
            const float dL_dexponent = dL_dalpha_alpha * denominator_rcp;
            const float dL_ddenominator = dL_dexponent * exponent_normalized;
            const float monomials[5] = {dx, dy, dx * dx, dx * dy, dy * dy};
            dL_dexponent_accum[0] += dL_dexponent;
            dL_ddenominator_accum[0] += dL_ddenominator;
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                dL_dexponent_accum[k + 1] += dL_dexponent * monomials[k];
                dL_ddenominator_accum[k + 1] += dL_ddenominator * monomials[k];
            }

            // absolute position gradient: the view-space position only enters the last column of MT
            if constexpr (abs_grad) {
                const float px = fmaf(dx, fmaf(dy, position_gradient_x[3], position_gradient_x[1]), fmaf(dy, fmaf(dy, position_gradient_x[4], position_gradient_x[2]), position_gradient_x[0]));
                const float py = fmaf(dx, fmaf(dx, position_gradient_y[3], fmaf(dy, position_gradient_y[4], position_gradient_y[1])), fmaf(dy, position_gradient_y[2], position_gradient_y[0]));
                dL_dposition_view_abs_accum += fabsf(dL_dexponent) * fabsf(make_float3(px, py, u * px - v * py));
            }
        }

        // finally add the gradients using atomics
        if (valid_primitive) {
            float4 dL_dMT1_accum, dL_dMT2_accum, dL_dMT3_accum;
            fragment_quadratics_backward(
                primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx], opacity,
                u_center, v_center, focal_x_rcp, focal_y_rcp,
                dL_dexponent_accum, dL_ddenominator_accum,
                dL_dMT1_accum, dL_dMT2_accum, dL_dMT3_accum
            );
            atomicAdd(&grad_MT1[primitive_idx].x, dL_dMT1_accum.x);
            atomicAdd(&grad_MT1[primitive_idx].y, dL_dMT1_accum.y);
            atomicAdd(&grad_MT1[primitive_idx].z, dL_dMT1_accum.z);
            atomicAdd(&grad_MT1[primitive_idx].w, dL_dMT1_accum.w);
            atomicAdd(&grad_MT2[primitive_idx].x, dL_dMT2_accum.x);
            atomicAdd(&grad_MT2[primitive_idx].y, dL_dMT2_accum.y);
            atomicAdd(&grad_MT2[primitive_idx].z, dL_dMT2_accum.z);
            atomicAdd(&grad_MT2[primitive_idx].w, dL_dMT2_accum.w);
            atomicAdd(&grad_MT3[primitive_idx].x, dL_dMT3_accum.x);
            atomicAdd(&grad_MT3[primitive_idx].y, dL_dMT3_accum.y);
            atomicAdd(&grad_MT3[primitive_idx].z, dL_dMT3_accum.z);
            atomicAdd(&grad_MT3[primitive_idx].w, dL_dMT3_accum.w);
            atomicAdd(&grad_opacity[primitive_idx], dL_dopacity_accum / opacity);
            atomicAdd(&grad_color[primitive_idx], dL_dcolor_accum.x);
            atomicAdd(&grad_color[n_primitives + primitive_idx], dL_dcolor_accum.y);
            atomicAdd(&grad_color[2 * n_primitives + primitive_idx], dL_dcolor_accum.z);
            if constexpr (abs_grad) {
                atomicAdd(&grad_position_view_abs[primitive_idx].x, dL_dposition_view_abs_accum.x);
                atomicAdd(&grad_position_view_abs[primitive_idx].y, dL_dposition_view_abs_accum.y);
                atomicAdd(&grad_position_view_abs[primitive_idx].z, dL_dposition_view_abs_accum.z);
            }
            if constexpr (confidence) atomicAdd(&grad_confidences[primitive_idx], dL_dconfidence_accum);
            if constexpr (impact) {
                // relocation scores are non-negative, so their bit patterns order like signed integers
                if (max_relocation_score > 0.0f) atomicMax(reinterpret_cast<int*>(&relocation_scores[primitive_idx]), __float_as_int(max_relocation_score));
                atomicAdd(&structural_errors[primitive_idx], structural_error_accum);
            }
        }
    }

}
