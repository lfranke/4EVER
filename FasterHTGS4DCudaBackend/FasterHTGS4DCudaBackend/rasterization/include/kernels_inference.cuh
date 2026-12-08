#pragma once

#include "rasterization_config.h"
#include "kernel_utils.cuh"
#include "helper_math.h"
#include "utils.h"
#include <cooperative_groups.h>
#include <cuda_fp16.h>
namespace cg = cooperative_groups;

// blending kernels for inference: same images as the training forward pass, without the bookkeeping for the backward pass
namespace faster_htgs4d::rasterization::kernels::inference {

    __device__ inline void store_color(
        const float3 color,
        float* __restrict__ image,
        const uint pixel_idx,
        const uint n_pixels,
        const bool output_chw)
    {
        if (output_chw) {
            image[pixel_idx] = color.x;
            image[n_pixels + pixel_idx] = color.y;
            image[2 * n_pixels + pixel_idx] = color.z;
        }
        else {
            image[3 * pixel_idx] = color.x;
            image[3 * pixel_idx + 1] = color.y;
            image[3 * pixel_idx + 2] = color.z;
        }
    }

    __device__ inline void store_pixel(
        float3 color,
        const float transmittance,
        const float3* __restrict__ bg_color,
        float* __restrict__ image,
        float* __restrict__ alphas,
        const uint pixel_idx,
        const uint n_pixels,
        const bool output_chw,
        const bool clamp_output)
    {
        color += transmittance * bg_color[0];
        if (clamp_output) {
            color.x = __saturatef(color.x);
            color.y = __saturatef(color.y);
            color.z = __saturatef(color.z);
        }
        store_color(color, image, pixel_idx, n_pixels, output_chw);
        alphas[pixel_idx] = 1.0f - transmittance;
    }

    // core and tail colors (premultiplied, without background) and alphas, where the tail is seen behind the core, and the
    // blended confidence, view-space depth, speed, and flow normalized by the pixel alpha (confidence_map nullptr -> no confidences)
    __device__ inline void store_extras(
        const float3 color_core,
        const float alpha_core,
        const float3 color_tail,
        const float alpha_tail,
        const float2 extras,
        const float3 motion,
        const float alpha_pixel,
        float* __restrict__ image_core,
        float* __restrict__ alphas_core,
        float* __restrict__ image_tail,
        float* __restrict__ alphas_tail,
        float* __restrict__ depth_map,
        float* __restrict__ speed_map,
        float* __restrict__ flow_map,
        float* __restrict__ confidence_map,
        const uint pixel_idx,
        const uint n_pixels,
        const bool output_chw)
    {
        store_color(color_core, image_core, pixel_idx, n_pixels, output_chw);
        alphas_core[pixel_idx] = alpha_core;
        store_color(color_tail, image_tail, pixel_idx, n_pixels, output_chw);
        alphas_tail[pixel_idx] = alpha_tail;
        const float alpha_pixel_rcp = alpha_pixel > 0.0f ? 1.0f / alpha_pixel : 0.0f;
        if (confidence_map != nullptr) confidence_map[pixel_idx] = extras.x * alpha_pixel_rcp;
        depth_map[pixel_idx] = extras.y * alpha_pixel_rcp;
        speed_map[pixel_idx] = motion.x * alpha_pixel_rcp;
        if (output_chw) {
            flow_map[pixel_idx] = motion.y * alpha_pixel_rcp;
            flow_map[n_pixels + pixel_idx] = motion.z * alpha_pixel_rcp;
        }
        else {
            flow_map[2 * pixel_idx] = motion.y * alpha_pixel_rcp;
            flow_map[2 * pixel_idx + 1] = motion.z * alpha_pixel_rcp;
        }
    }

    // render modes 0, 2, and 3: the core (if any) is blended first, then the remaining fragments front-to-back in instance order;
    // with extras, the core/tail split (render mode 0: everything is core), the depth, the speed, the optical flow, and the
    // confidence map are rendered too
    template <RenderMode render_mode, bool extras>
    __global__ void __launch_bounds__(ModeTraits<render_mode>::block_size_blend) blend_sorted_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float4* __restrict__ primitive_color_opacity,
        const float* __restrict__ primitive_confidences,
        const float3* __restrict__ primitive_motion,
        const float3* __restrict__ bg_color,
        float* __restrict__ image,
        float* __restrict__ alphas,
        float* __restrict__ image_core,
        float* __restrict__ alphas_core,
        float* __restrict__ image_tail,
        float* __restrict__ alphas_tail,
        float* __restrict__ depth_map,
        float* __restrict__ speed_map,
        float* __restrict__ flow_map,
        float* __restrict__ confidence_map,
        const uint width,
        const uint height,
        const uint grid_width,
        const float focal_x_rcp,
        const float focal_y_rcp,
        const float offset_x,
        const float offset_y,
        const float near_plane,
        const float far_plane,
        const bool output_chw,
        const bool clamp_output)
    {
        using traits = ModeTraits<render_mode>;
        constexpr int n_core = traits::n_core;
        constexpr int n_core_storage = n_core > 0 ? n_core : 1;
        auto block = cg::this_thread_block();
        const dim3 group_index = block.group_index();
        const dim3 thread_index = block.thread_index();
        const uint thread_rank = block.thread_rank();
        const uint2 pixel_coords = make_uint2(group_index.x * traits::tile_width + thread_index.x, group_index.y * traits::tile_height + thread_index.y);
        const bool inside = pixel_coords.x < width && pixel_coords.y < height;
        const float u = __uint2float_rn(pixel_coords.x) * focal_x_rcp + offset_x;
        const float v = __uint2float_rn(pixel_coords.y) * focal_y_rcp + offset_y;
        // pixel offset from the tile center
        const float dx = __uint2float_rn(thread_index.x) - 0.5f * (traits::tile_width - 1);
        const float dy = __uint2float_rn(thread_index.y) - 0.5f * (traits::tile_height - 1);
        const float u_center = (__uint2float_rn(group_index.x * traits::tile_width) + 0.5f * (traits::tile_width - 1)) * focal_x_rcp + offset_x;
        const float v_center = (__uint2float_rn(group_index.y * traits::tile_height) + 0.5f * (traits::tile_height - 1)) * focal_y_rcp + offset_y;
        const uint2 tile_range = tile_instance_ranges[group_index.y * grid_width + group_index.x];
        const int n_points_total = tile_range.y - tile_range.x;

        // one struct per fragment so a single shared memory address serves all its loads
        struct CollectedCore { float4 c0, c1, c2, q2; };
        struct CollectedFragment { float4 q0, q1, q2, color_opacity; };
        __shared__ CollectedCore collected_core[n_core > 0 ? traits::block_size_blend : 1];
        __shared__ CollectedFragment collected_fragment[traits::block_size_blend];
        __shared__ float collected_confidence[extras ? traits::block_size_blend : 1];
        __shared__ float3 collected_motion[extras ? traits::block_size_blend : 1];

        // core selection: the n_core nearest high-alpha fragments; only the depths are kept sorted, core_order holds the
        // 4-bit index of each list entry into the other values (stored_*)
        static_assert(n_core == 0 || n_core == 16, "core_order packs 16 storage indices of 4 bits each");
        float depths_core[n_core_storage];
        float stored_alphas[n_core_storage];
        float stored_depths[extras ? n_core_storage : 1];
        uint stored_instance_indices[n_core_storage];
        uint instance_indices_core[n_core_storage];
        #pragma unroll
        for (int i = 0; i < n_core; ++i) {
            depths_core[i] = __FLT_MAX__;
            instance_indices_core[i] = __UINT32_MAX__;
        }
        uint64_t core_order = 0xFEDCBA9876543210ull;
        uint n_valid_core = 0;
        if constexpr (n_core > 0) {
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
                        collected_core[thread_rank].c0, collected_core[thread_rank].c1, collected_core[thread_rank].c2
                    );
                    collected_core[thread_rank].q2 = q2;
                }
                block.sync();
                if (!inside) continue;
                const int current_batch_size = min(traits::block_size_blend, n_points_remaining);
                const uint batch_base = tile_range.x + static_cast<uint>(n_points_total - n_points_remaining);
                for (int j = 0; j < current_batch_size; ++j) {
                    const float4 core1 = collected_core[j].c1;
                    const float core = fragment_exponent(collected_core[j].c0, core1, dx, dy);
                    if (!(core >= 0.0f)) continue;
                    const float4 core2 = collected_core[j].c2;
                    const float denominator_rcp = 1.0f / fragment_denominator(core2, collected_core[j].q2, dx, dy);
                    const float depth = fmaf(dx, core1.w, fmaf(dy, core2.x, core1.z)) * denominator_rcp;
                    if (!(depth >= near_plane && depth <= far_plane && depth < depths_core[n_core - 1])) continue;
                    const float alpha = fminf(config::min_alpha_threshold_core * exp2f(core * denominator_rcp), core2.y);
                    if (!(alpha >= config::min_alpha_threshold_core)) continue;
                    // insert into the sorted list of core fragments (behind entries of the same depth)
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
                    if constexpr (extras) stored_depths[storage_idx] = depth;
                    n_valid_core = min(n_valid_core + 1, static_cast<uint>(n_core));
                }
            }
        }

        // blend core
        float3 color_pixel = make_float3(0.0f);
        float transmittance_pixel = 1.0f;
        float2 extras_pixel = make_float2(0.0f); // extras only: confidence and depth
        float3 motion_pixel = make_float3(0.0f); // extras only: speed and flow
        #pragma unroll 1
        for (uint core_idx = 0; core_idx < n_valid_core; ++core_idx) {
            const uint storage_idx = static_cast<uint>(core_order >> (4 * core_idx)) & 0xFu;
            const uint instance_idx = stored_instance_indices[storage_idx];
            instance_indices_core[core_idx] = instance_idx;
            const uint primitive_idx = instance_primitive_indices[instance_idx];
            const float4 color_opacity = primitive_color_opacity[primitive_idx];
            const float alpha = stored_alphas[storage_idx];
            color_pixel += transmittance_pixel * alpha * make_float3(color_opacity);
            if constexpr (extras) {
                extras_pixel += transmittance_pixel * alpha * make_float2(primitive_confidences != nullptr ? primitive_confidences[primitive_idx] : 0.0f, stored_depths[storage_idx]);
                motion_pixel += transmittance_pixel * alpha * primitive_motion[primitive_idx];
            }
            transmittance_pixel *= 1.0f - alpha;
        }
        // sorted by instance index, the tail pass skips the core fragments with a single comparison
        if constexpr (n_core > 0) sort_core_instance_indices<n_core>(instance_indices_core);
        const float3 color_core = color_pixel;
        const float transmittance_core = transmittance_pixel;

        // blend the remaining fragments front-to-back
        bool done = !inside || transmittance_pixel < config::transmittance_threshold;
        int next_core_idx = 0;
        uint next_core_instance = n_core > 0 ? instance_indices_core[0] : __UINT32_MAX__;
        for (int n_points_remaining = n_points_total, current_fetch_idx = tile_range.x + thread_rank; n_points_remaining > 0; n_points_remaining -= traits::block_size_blend, current_fetch_idx += traits::block_size_blend) {
            if (__syncthreads_and(done)) break;
            if (current_fetch_idx < tile_range.y) {
                const uint primitive_idx = instance_primitive_indices[current_fetch_idx];
                const float4 MT3 = primitive_MT3[primitive_idx];
                float4 color_opacity = primitive_color_opacity[primitive_idx];
                setup_fragment_quadratics(
                    primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], MT3, color_opacity.w,
                    u_center, v_center, focal_x_rcp, focal_y_rcp,
                    collected_fragment[thread_rank].q0, collected_fragment[thread_rank].q1, collected_fragment[thread_rank].q2
                );
                // a negative opacity marks Gaussians whose fragments need their depth
                if (extras || fragment_needs_depth_test(MT3, near_plane, far_plane)) color_opacity.w = -color_opacity.w;
                collected_fragment[thread_rank].color_opacity = color_opacity;
                if constexpr (extras) {
                    collected_confidence[thread_rank] = primitive_confidences != nullptr ? primitive_confidences[primitive_idx] : 0.0f;
                    collected_motion[thread_rank] = primitive_motion[primitive_idx];
                }
            }
            block.sync();
            const int current_batch_size = min(traits::block_size_blend, n_points_remaining);
            const uint batch_base = tile_range.x + static_cast<uint>(n_points_total - n_points_remaining);
            for (int j = 0; !done && j < current_batch_size; ++j) {
                if constexpr (n_core > 0) {
                    if (next_core_instance == batch_base + j) {
                        next_core_instance = ++next_core_idx < n_core ? instance_indices_core[next_core_idx] : __UINT32_MAX__;
                        continue;
                    }
                }
                const float4 q1 = collected_fragment[j].q1;
                const float exponent = fragment_exponent(collected_fragment[j].q0, q1, dx, dy);
                if (!(exponent > 0.0f)) continue;
                const float denominator_rcp = 1.0f / fragment_denominator(q1, collected_fragment[j].q2, dx, dy);
                const float4 color_opacity = collected_fragment[j].color_opacity;
                float depth = 0.0f;
                if (color_opacity.w < 0.0f) {
                    const uint primitive_idx = instance_primitive_indices[batch_base + j];
                    depth = fragment_depth(primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx], u, v);
                    if (depth < near_plane || depth > far_plane) continue;
                }
                const float alpha = fminf(config::min_alpha_threshold * exp2f(exponent * denominator_rcp), fabsf(color_opacity.w));
                if (!(alpha >= config::min_alpha_threshold)) continue;
                color_pixel += transmittance_pixel * alpha * make_float3(color_opacity);
                if constexpr (extras) {
                    extras_pixel += transmittance_pixel * alpha * make_float2(collected_confidence[j], depth);
                    motion_pixel += transmittance_pixel * alpha * collected_motion[j];
                }
                transmittance_pixel *= 1.0f - alpha;
                if (transmittance_pixel < config::transmittance_threshold) done = true;
            }
        }

        if (!inside) return;
        const uint pixel_idx = width * pixel_coords.y + pixel_coords.x;
        const uint n_pixels = width * height;
        store_pixel(color_pixel, transmittance_pixel, bg_color, image, alphas, pixel_idx, n_pixels, output_chw, clamp_output);
        if constexpr (extras) {
            if constexpr (n_core > 0) {
                // reconstructed from color_pixel = color_core + transmittance_core * color_tail
                const bool tail_visible = transmittance_core > 0.0f;
                const float transmittance_core_rcp = tail_visible ? 1.0f / transmittance_core : 0.0f;
                store_extras(
                    color_core, 1.0f - transmittance_core,
                    (color_pixel - color_core) * transmittance_core_rcp, tail_visible ? 1.0f - transmittance_pixel / transmittance_core : 0.0f,
                    extras_pixel, motion_pixel, 1.0f - transmittance_pixel,
                    image_core, alphas_core, image_tail, alphas_tail, depth_map, speed_map, flow_map, confidence_map, pixel_idx, n_pixels, output_chw
                );
            }
            else {
                store_extras(
                    color_pixel, 1.0f - transmittance_pixel, make_float3(0.0f), 0.0f, extras_pixel, motion_pixel, 1.0f - transmittance_pixel,
                    image_core, alphas_core, image_tail, alphas_tail, depth_map, speed_map, flow_map, confidence_map, pixel_idx, n_pixels, output_chw
                );
            }
        }
    }

    // render mode 1: the core is blended sequentially by depth, the tail order-independently behind it; with extras, the core/tail
    // split, the depth, the speed, the optical flow, and the confidence map are rendered too
    template <RenderMode render_mode, bool extras>
    __global__ void __launch_bounds__(ModeTraits<render_mode>::block_size_blend) blend_hybrid_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float4* __restrict__ primitive_color_opacity,
        const float* __restrict__ primitive_confidences,
        const float3* __restrict__ primitive_motion,
        const float3* __restrict__ bg_color,
        float* __restrict__ image,
        float* __restrict__ alphas,
        float* __restrict__ image_core,
        float* __restrict__ alphas_core,
        float* __restrict__ image_tail,
        float* __restrict__ alphas_tail,
        float* __restrict__ depth_map,
        float* __restrict__ speed_map,
        float* __restrict__ flow_map,
        float* __restrict__ confidence_map,
        const uint width,
        const uint height,
        const uint grid_width,
        const float focal_x_rcp,
        const float focal_y_rcp,
        const float offset_x,
        const float offset_y,
        const float near_plane,
        const float far_plane,
        const bool output_chw,
        const bool clamp_output)
    {
        using traits = ModeTraits<render_mode>;
        constexpr int n_core = traits::n_core;
        auto block = cg::this_thread_block();
        const dim3 group_index = block.group_index();
        const dim3 thread_index = block.thread_index();
        const uint thread_rank = block.thread_rank();
        const uint2 pixel_coords = make_uint2(group_index.x * traits::tile_width + thread_index.x, group_index.y * traits::tile_height + thread_index.y);
        const bool inside = pixel_coords.x < width && pixel_coords.y < height;
        // pixel offset from the tile center
        const float dx = __uint2float_rn(thread_index.x) - 0.5f * (traits::tile_width - 1);
        const float dy = __uint2float_rn(thread_index.y) - 0.5f * (traits::tile_height - 1);
        const float u_center = (__uint2float_rn(group_index.x * traits::tile_width) + 0.5f * (traits::tile_width - 1)) * focal_x_rcp + offset_x;
        const float v_center = (__uint2float_rn(group_index.y * traits::tile_height) + 0.5f * (traits::tile_height - 1)) * focal_y_rcp + offset_y;

        __shared__ float4 collected_q0[traits::block_size_blend];
        __shared__ float4 collected_q1[traits::block_size_blend];
        __shared__ float4 collected_q2[traits::block_size_blend];
        __shared__ float3 collected_depth[traits::block_size_blend];
        __shared__ float4 collected_color_opacity[traits::block_size_blend];
        __shared__ float collected_confidence[extras ? traits::block_size_blend : 1];
        __shared__ float3 collected_motion[extras ? traits::block_size_blend : 1];

        float transmittance_tail = 1.0f;
        float4 premultiplied_color_alpha_tail = make_float4(0.0f);
        float2 premultiplied_extras_tail = make_float2(0.0f); // extras only: confidence and depth
        float3 premultiplied_motion_tail = make_float3(0.0f); // extras only: speed and flow
        __half2 premultiplied_rgs_core[n_core]; // premultiplied red and green in half precision (fewer registers)
        __half2 premultiplied_bas_core[n_core]; // premultiplied blue and alpha in half precision
        __half2 confidence_speeds_core[extras ? n_core : 1]; // extras only: confidence and speed in half precision
        __half2 flows_core[extras ? n_core : 1]; // extras only: flow in half precision
        float depths_core[n_core];
        #pragma unroll
        for (int i = 0; i < n_core; ++i) {
            premultiplied_rgs_core[i] = premultiplied_bas_core[i] = __float2half2_rn(0.0f);
            if constexpr (extras) confidence_speeds_core[i] = flows_core[i] = __float2half2_rn(0.0f);
            depths_core[i] = __FLT_MAX__;
        }

        const uint2 tile_range = tile_instance_ranges[group_index.y * grid_width + group_index.x];
        for (int n_points_remaining = tile_range.y - tile_range.x, current_fetch_idx = tile_range.x + thread_rank; n_points_remaining > 0; n_points_remaining -= traits::block_size_blend, current_fetch_idx += traits::block_size_blend) {
            block.sync();
            if (current_fetch_idx < tile_range.y) {
                const uint primitive_idx = instance_primitive_indices[current_fetch_idx];
                const float4 MT1 = primitive_MT1[primitive_idx];
                const float4 MT2 = primitive_MT2[primitive_idx];
                const float4 MT3 = primitive_MT3[primitive_idx];
                const float4 color_opacity = primitive_color_opacity[primitive_idx];
                float4 q0, q1, q2;
                setup_fragment_quadratics(MT1, MT2, MT3, color_opacity.w, u_center, v_center, focal_x_rcp, focal_y_rcp, q0, q1, q2);
                collected_q0[thread_rank] = q0;
                collected_q1[thread_rank] = q1;
                collected_q2[thread_rank] = q2;
                collected_depth[thread_rank] = setup_fragment_depth(MT1, MT2, MT3, u_center, v_center, focal_x_rcp, focal_y_rcp, q1, q2);
                collected_color_opacity[thread_rank] = color_opacity;
                if constexpr (extras) {
                    collected_confidence[thread_rank] = primitive_confidences != nullptr ? primitive_confidences[primitive_idx] : 0.0f;
                    collected_motion[thread_rank] = primitive_motion[primitive_idx];
                }
            }
            block.sync();
            if (!inside) continue;
            const int current_batch_size = min(traits::block_size_blend, n_points_remaining);
            for (int j = 0; j < current_batch_size; ++j) {
                const float4 q1 = collected_q1[j];
                const float exponent = fragment_exponent(collected_q0[j], q1, dx, dy);
                if (!(exponent > 0.0f)) continue;
                const float denominator_rcp = 1.0f / fragment_denominator(q1, collected_q2[j], dx, dy);
                const float3 depth_coefficients = collected_depth[j];
                float depth = fmaf(dx, depth_coefficients.y, fmaf(dy, depth_coefficients.z, depth_coefficients.x)) * denominator_rcp;
                if (!(depth >= near_plane && depth <= far_plane)) continue;
                const float4 color_opacity = collected_color_opacity[j];
                const float alpha = fminf(config::min_alpha_threshold * exp2f(exponent * denominator_rcp), color_opacity.w);
                if (!(alpha >= config::min_alpha_threshold)) continue;

                // insert into the sorted list of core fragments
                __half2 premultiplied_rg = __floats2half2_rn(color_opacity.x * alpha, color_opacity.y * alpha);
                __half2 premultiplied_ba = __floats2half2_rn(color_opacity.z * alpha, alpha);
                __half2 fragment_confidence_speed = __float2half2_rn(0.0f);
                __half2 fragment_flow = __float2half2_rn(0.0f);
                if constexpr (extras) {
                    const float3 motion = collected_motion[j];
                    fragment_confidence_speed = __floats2half2_rn(collected_confidence[j], motion.x);
                    fragment_flow = __floats2half2_rn(motion.y, motion.z);
                }
                if (depth < depths_core[n_core - 1] && alpha >= config::min_alpha_threshold_core) {
                    #pragma unroll
                    for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                        if (depth < depths_core[core_idx]) {
                            swap(depth, depths_core[core_idx]);
                            swap(premultiplied_rg, premultiplied_rgs_core[core_idx]);
                            swap(premultiplied_ba, premultiplied_bas_core[core_idx]);
                            if constexpr (extras) {
                                swap(fragment_confidence_speed, confidence_speeds_core[core_idx]);
                                swap(fragment_flow, flows_core[core_idx]);
                            }
                        }
                    }
                }

                // blend the leftover fragment into the tail if it is valid
                if (depth == __FLT_MAX__) continue;
                const float2 rg = __half22float2(premultiplied_rg);
                const float2 ba = __half22float2(premultiplied_ba);
                premultiplied_color_alpha_tail += make_float4(rg.x, rg.y, ba.x, ba.y);
                if constexpr (extras) {
                    const float2 confidence_speed = __half22float2(fragment_confidence_speed);
                    const float2 flow = __half22float2(fragment_flow);
                    premultiplied_extras_tail += ba.y * make_float2(confidence_speed.x, depth);
                    premultiplied_motion_tail += ba.y * make_float3(confidence_speed.y, flow.x, flow.y);
                }
                transmittance_tail *= 1.0f - ba.y;
            }
        }
        if (!inside) return;

        // blend core
        float3 color_pixel = make_float3(0.0f);
        float transmittance_pixel = 1.0f;
        float2 extras_pixel = make_float2(0.0f); // extras only: confidence and depth
        float3 motion_pixel = make_float3(0.0f); // extras only: speed and flow
        #pragma unroll
        for (int core_idx = 0; core_idx < n_core; ++core_idx) {
            const float2 rg = __half22float2(premultiplied_rgs_core[core_idx]);
            const float2 ba = __half22float2(premultiplied_bas_core[core_idx]);
            color_pixel += transmittance_pixel * make_float3(rg.x, rg.y, ba.x);
            if constexpr (extras) {
                const float2 confidence_speed = __half22float2(confidence_speeds_core[core_idx]);
                const float2 flow = __half22float2(flows_core[core_idx]);
                extras_pixel += transmittance_pixel * ba.y * make_float2(confidence_speed.x, depths_core[core_idx]);
                motion_pixel += transmittance_pixel * ba.y * make_float3(confidence_speed.y, flow.x, flow.y);
            }
            transmittance_pixel *= 1.0f - ba.y;
        }
        const float3 color_core = color_pixel;
        const float transmittance_core = transmittance_pixel;

        // add tail
        float3 color_tail = make_float3(0.0f);
        if (premultiplied_color_alpha_tail.w > 0.0f) {
            const float alpha_sum_tail_rcp = 1.0f / premultiplied_color_alpha_tail.w;
            color_tail = (1.0f - transmittance_tail) * alpha_sum_tail_rcp * make_float3(premultiplied_color_alpha_tail);
            color_pixel += transmittance_pixel * color_tail;
            if constexpr (extras) {
                extras_pixel += transmittance_pixel * (1.0f - transmittance_tail) * alpha_sum_tail_rcp * premultiplied_extras_tail;
                motion_pixel += transmittance_pixel * (1.0f - transmittance_tail) * alpha_sum_tail_rcp * premultiplied_motion_tail;
            }
            transmittance_pixel *= transmittance_tail;
        }

        const uint pixel_idx = width * pixel_coords.y + pixel_coords.x;
        const uint n_pixels = width * height;
        store_pixel(color_pixel, transmittance_pixel, bg_color, image, alphas, pixel_idx, n_pixels, output_chw, clamp_output);
        if constexpr (extras) {
            store_extras(
                color_core, 1.0f - transmittance_core, color_tail, 1.0f - transmittance_tail, extras_pixel, motion_pixel, 1.0f - transmittance_pixel,
                image_core, alphas_core, image_tail, alphas_tail, depth_map, speed_map, flow_map, confidence_map, pixel_idx, n_pixels, output_chw
            );
        }
    }

}
