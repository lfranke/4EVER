#pragma once

#include "rasterization_config.h"
#include "kernel_utils.cuh"
#include "core_utils.cuh"
#include "helper_math.h"
#include "utils.h"
#include <cooperative_groups.h>
#include <cuda_fp16.h>
namespace cg = cooperative_groups;

// blending kernels for inference: same images as the training forward pass, without the bookkeeping for the backward pass
namespace fever4d::rasterization::kernels::inference {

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

    // render modes 0, 3, and 4: the core (if any) is blended exactly, then the remaining fragments front-to-back in instance order;
    // with extras, the core/tail split (render mode 0: everything is core), the depth, the speed, the optical flow, and the
    // confidence map are rendered too
    template <RenderMode render_mode, DensityFalloff density_falloff, bool extras>
    __global__ void __launch_bounds__(ModeTraits<render_mode>::block_size_blend) blend_sorted_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float4* __restrict__ primitive_color_density,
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
        const float pixel_x = __uint2float_rn(pixel_coords.x);
        const float pixel_y = __uint2float_rn(pixel_coords.y);
        const float u = pixel_x * focal_x_rcp + offset_x;
        const float v = pixel_y * focal_y_rcp + offset_y;
        const float ray_direction_view_z_rcp = sqrtf(u * u + v * v + 1.0f);
        const float tile_center_x = __uint2float_rn(group_index.x * traits::tile_width) + 0.5f * (traits::tile_width - 1);
        const float tile_center_y = __uint2float_rn(group_index.y * traits::tile_height) + 0.5f * (traits::tile_height - 1);
        const float u_center = tile_center_x * focal_x_rcp + offset_x;
        const float v_center = tile_center_y * focal_y_rcp + offset_y;
        const float dx = pixel_x - tile_center_x;
        const float dy = pixel_y - tile_center_y;
        const uint2 tile_range = tile_instance_ranges[group_index.y * grid_width + group_index.x];
        const int n_points_total = tile_range.y - tile_range.x;

        __shared__ FragmentPolynomials collected_polynomials[traits::block_size_blend];
        __shared__ float4 collected_color_density[traits::block_size_blend];
        __shared__ float collected_confidence[extras ? traits::block_size_blend : 1];
        __shared__ float3 collected_motion[extras ? traits::block_size_blend : 1];

        // core selection: the n_core fragments with the smallest entry depth
        float t0s_core[n_core_storage];
        uint instance_indices_core[n_core_storage];
        int n_valid_core = 0;
        #pragma unroll
        for (int i = 0; i < n_core; ++i) {
            t0s_core[i] = __FLT_MAX__;
            instance_indices_core[i] = __UINT32_MAX__;
        }
        if constexpr (n_core > 0) {
            for (int n_points_remaining = n_points_total, current_fetch_idx = tile_range.x + thread_rank; n_points_remaining > 0; n_points_remaining -= traits::block_size_blend, current_fetch_idx += traits::block_size_blend) {
                block.sync();
                if (current_fetch_idx < tile_range.y) {
                    const uint primitive_idx = instance_primitive_indices[current_fetch_idx];
                    collected_polynomials[thread_rank] = setup_fragment_polynomials(
                        primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx],
                        u_center, v_center, focal_x_rcp, focal_y_rcp
                    );
                }
                block.sync();
                if (!inside) continue;
                const int current_batch_size = min(traits::block_size_blend, n_points_remaining);
                const uint batch_base = tile_range.x + static_cast<uint>(n_points_total - n_points_remaining);
                for (int j = 0; j < current_batch_size; ++j) {
                    float z_min, z_max, q;
                    if (!intersect_primitive(collected_polynomials[j], dx, dy, z_min, z_max, q)) continue;
                    if (z_max <= near_plane || z_min >= far_plane) continue;
                    float t0 = fmaxf(z_min, near_plane) * ray_direction_view_z_rcp;
                    if (fminf(z_max, far_plane) * ray_direction_view_z_rcp - t0 < 0.0f || t0 >= t0s_core[n_core - 1]) continue;
                    uint instance_idx = batch_base + j;
                    n_valid_core++;
                    #pragma unroll
                    for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                        if (t0 < t0s_core[core_idx]) {
                            swap(t0, t0s_core[core_idx]);
                            swap(instance_idx, instance_indices_core[core_idx]);
                        }
                    }
                }
            }
        }

        // blend core
        float3 color_pixel = make_float3(0.0f);
        float transmittance_pixel = 1.0f;
        float2 extras_pixel = make_float2(0.0f); // extras only: confidence and depth
        float3 motion_pixel = make_float3(0.0f); // extras only: speed and flow
        if constexpr (n_core > 0) {
            if (inside) {
                float3 colors_core[n_core];
                float3 extras_core[n_core]; // extras only: confidence and midpoint depth as colors
                float3 motion_core[n_core]; // extras only: speed and flow
                float t1s_core[n_core];
                float densities_core[n_core];
                float centers_core[n_core]; // epanechnikov only
                float half_length_rcps_core[n_core]; // epanechnikov only
                #pragma unroll
                for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                    colors_core[core_idx] = make_float3(0.0f);
                    extras_core[core_idx] = make_float3(0.0f);
                    motion_core[core_idx] = make_float3(0.0f);
                    t1s_core[core_idx] = __FLT_MAX__;
                    densities_core[core_idx] = 0.0f;
                    centers_core[core_idx] = 0.0f;
                    half_length_rcps_core[core_idx] = 1.0f;
                    if (instance_indices_core[core_idx] == __UINT32_MAX__) continue;
                    const uint primitive_idx = instance_primitive_indices[instance_indices_core[core_idx]];
                    // all values of a core fragment come from the same evaluation (including t0)
                    float z_min, z_max, q;
                    intersect_core_primitive(primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx], u, v, z_min, z_max, q);
                    t0s_core[core_idx] = fmaxf(z_min, near_plane) * ray_direction_view_z_rcp;
                    t1s_core[core_idx] = fmaxf(fminf(z_max, far_plane) * ray_direction_view_z_rcp, t0s_core[core_idx]);
                    const float4 color_density = primitive_color_density[primitive_idx];
                    colors_core[core_idx] = make_float3(color_density);
                    densities_core[core_idx] = color_density.w;
                    if constexpr (density_falloff == DensityFalloff::Epanechnikov) {
                        densities_core[core_idx] *= 1.0f - q;
                        centers_core[core_idx] = 0.5f * (z_min + z_max) * ray_direction_view_z_rcp;
                        half_length_rcps_core[core_idx] = 2.0f / ((z_max - z_min) * ray_direction_view_z_rcp);
                    }
                    if constexpr (extras) {
                        extras_core[core_idx] = make_float3(
                            primitive_confidences != nullptr ? primitive_confidences[primitive_idx] : 0.0f,
                            0.5f * (t0s_core[core_idx] + t1s_core[core_idx]) / ray_direction_view_z_rcp,
                            0.0f
                        );
                        motion_core[core_idx] = primitive_motion[primitive_idx];
                    }
                }
                n_valid_core = min(n_core, n_valid_core);
                float intersections[2 * n_core];
                unsigned char intersection_core_indices[2 * n_core];
                core::sort_intersections(t0s_core, t1s_core, intersections, intersection_core_indices);
                // the epanechnikov blend never clamps, so is_signed only matters for the constant falloff
                const auto blend_core = [&](const float3 (&values_core)[n_core], float& transmittance, const bool is_signed) {
                    float dist_accum = 0.0f, dist_W = 0.0f, dist_WC = 0.0f;
                    if constexpr (density_falloff == DensityFalloff::Constant) {
                        return is_signed
                            ? core::blend<true>(intersections, intersection_core_indices, n_valid_core, values_core, densities_core, transmittance, false, 0.0f, dist_accum, dist_W, dist_WC)
                            : core::blend<false>(intersections, intersection_core_indices, n_valid_core, values_core, densities_core, transmittance, false, 0.0f, dist_accum, dist_W, dist_WC);
                    }
                    else {
                        return core::blend_epanechnikov(intersections, intersection_core_indices, n_valid_core, values_core, densities_core, centers_core, half_length_rcps_core, transmittance, false, 0.0f, dist_accum, dist_W, dist_WC);
                    }
                };
                color_pixel = blend_core(colors_core, transmittance_pixel, false);
                // the core color is linear in the fragment colors, so confidence, depth, speed, and flow are blended as colors
                if constexpr (extras) {
                    float transmittance_unused = 1.0f;
                    extras_pixel = make_float2(blend_core(extras_core, transmittance_unused, false));
                    transmittance_unused = 1.0f;
                    motion_pixel = blend_core(motion_core, transmittance_unused, true);
                }
            }
            // sorted by instance index, the tail pass skips the core fragments with a single comparison
            sort_core_instance_indices<n_core>(instance_indices_core);
        }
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
                collected_polynomials[thread_rank] = setup_fragment_polynomials(
                    primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx],
                    u_center, v_center, focal_x_rcp, focal_y_rcp
                );
                collected_color_density[thread_rank] = primitive_color_density[primitive_idx];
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
                float z_min, z_max, q;
                if (!intersect_primitive(collected_polynomials[j], dx, dy, z_min, z_max, q)) continue;
                if (z_max <= near_plane || z_min >= far_plane) continue;
                const float t0 = fmaxf(z_min, near_plane) * ray_direction_view_z_rcp;
                const float t1 = fminf(z_max, far_plane) * ray_direction_view_z_rcp;
                if (t1 - t0 < 0.0f) continue; // should never happen in practice
                const float4 color_density = collected_color_density[j];
                const float alpha = one_minus_exp(effective_density<density_falloff>(color_density.w, t0, t1, q, z_min, z_max, ray_direction_view_z_rcp) * (t1 - t0));
                color_pixel += transmittance_pixel * alpha * make_float3(color_density);
                if constexpr (extras) {
                    extras_pixel += transmittance_pixel * alpha * make_float2(collected_confidence[j], 0.5f * (t0 + t1) / ray_direction_view_z_rcp);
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

    // render modes 1 and 2: the core is blended exactly (sequentially by midpoint depth, or overlap-exact), the tail
    // order-independently behind it; with extras, the core/tail split, the depth, the speed, the optical flow, and the
    // confidence map are rendered too
    template <RenderMode render_mode, DensityFalloff density_falloff, bool extras>
    __global__ void __launch_bounds__(ModeTraits<render_mode>::block_size_blend) blend_hybrid_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float4* __restrict__ primitive_color_density,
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
        constexpr bool overlap = traits::overlap;
        auto block = cg::this_thread_block();
        const dim3 group_index = block.group_index();
        const dim3 thread_index = block.thread_index();
        const uint thread_rank = block.thread_rank();
        const uint2 pixel_coords = make_uint2(group_index.x * traits::tile_width + thread_index.x, group_index.y * traits::tile_height + thread_index.y);
        const bool inside = pixel_coords.x < width && pixel_coords.y < height;
        const float u = __uint2float_rn(pixel_coords.x) * focal_x_rcp + offset_x;
        const float v = __uint2float_rn(pixel_coords.y) * focal_y_rcp + offset_y;
        const float ray_direction_view_z_rcp = sqrtf(u * u + v * v + 1.0f);

        __shared__ uint collected_primitive_indices[traits::block_size_blend];
        __shared__ float4 collected_MT1[traits::block_size_blend];
        __shared__ float4 collected_MT2[traits::block_size_blend];
        __shared__ float4 collected_MT3[traits::block_size_blend];
        __shared__ float4 collected_color_density[traits::block_size_blend];

        float transmittance_tail = 1.0f;
        float4 premultiplied_color_alpha_tail = make_float4(0.0f);
        float2 premultiplied_extras_tail = make_float2(0.0f); // extras only: confidence and midpoint depth
        float3 premultiplied_motion_tail = make_float3(0.0f); // extras only: speed and flow
        uint primitive_indices_core[n_core];
        __half2 premultiplied_rgs_core[overlap ? 1 : n_core]; // render mode 1: premultiplied red and green in half precision (fewer registers)
        __half2 premultiplied_bas_core[overlap ? 1 : n_core]; // render mode 1: premultiplied blue and alpha in half precision
        __half2 confidence_speeds_core[extras && !overlap ? n_core : 1]; // render mode 1 with extras: confidence and speed in half precision
        __half2 flows_core[extras && !overlap ? n_core : 1]; // render mode 1 with extras: flow in half precision
        float depths_core[n_core]; // render mode 1: midpoint depth, render mode 2: entry depth
        int n_valid_core = 0;
        #pragma unroll
        for (int i = 0; i < n_core; ++i) {
            primitive_indices_core[i] = __UINT32_MAX__;
            if constexpr (!overlap) premultiplied_rgs_core[i] = premultiplied_bas_core[i] = __float2half2_rn(0.0f);
            if constexpr (extras && !overlap) confidence_speeds_core[i] = flows_core[i] = __float2half2_rn(0.0f);
            depths_core[i] = __FLT_MAX__;
        }

        const uint2 tile_range = tile_instance_ranges[group_index.y * grid_width + group_index.x];
        for (int n_points_remaining = tile_range.y - tile_range.x, current_fetch_idx = tile_range.x + thread_rank; n_points_remaining > 0; n_points_remaining -= traits::block_size_blend, current_fetch_idx += traits::block_size_blend) {
            block.sync();
            if (current_fetch_idx < tile_range.y) {
                const uint primitive_idx = instance_primitive_indices[current_fetch_idx];
                collected_primitive_indices[thread_rank] = primitive_idx;
                collected_MT1[thread_rank] = primitive_MT1[primitive_idx];
                collected_MT2[thread_rank] = primitive_MT2[primitive_idx];
                collected_MT3[thread_rank] = primitive_MT3[primitive_idx];
                collected_color_density[thread_rank] = primitive_color_density[primitive_idx];
            }
            block.sync();
            if (!inside) continue;
            const int current_batch_size = min(traits::block_size_blend, n_points_remaining);
            for (int j = 0; j < current_batch_size; ++j) {
                float z_min, z_max, q;
                if (!intersect_primitive(collected_MT1[j], collected_MT2[j], collected_MT3[j], u, v, z_min, z_max, q)) continue;
                if (z_max <= near_plane || z_min >= far_plane) continue;
                float t0 = fmaxf(z_min, near_plane) * ray_direction_view_z_rcp;
                float t1 = fminf(z_max, far_plane) * ray_direction_view_z_rcp;
                if (t1 - t0 < 0.0f) continue; // should never happen in practice
                float4 color_density = collected_color_density[j];
                if constexpr (overlap) {
                    uint primitive_idx = collected_primitive_indices[j];
                    // insert into the sorted list of core fragments (entry depth and primitive index only)
                    if (t0 < depths_core[n_core - 1]) {
                        n_valid_core++;
                        #pragma unroll
                        for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                            if (t0 < depths_core[core_idx]) {
                                swap(t0, depths_core[core_idx]);
                                swap(primitive_idx, primitive_indices_core[core_idx]);
                            }
                        }
                    }
                    // blend the leftover fragment into the tail if it is valid; an evicted core fragment is re-fetched
                    if (t0 == __FLT_MAX__) continue;
                    if (primitive_idx != collected_primitive_indices[j]) {
                        if (!intersect_primitive(primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx], u, v, z_min, z_max, q)) continue;
                        t1 = fminf(z_max, far_plane) * ray_direction_view_z_rcp;
                        color_density = primitive_color_density[primitive_idx];
                    }
                    const float alpha = one_minus_exp(effective_density<density_falloff>(color_density.w, t0, t1, q, z_min, z_max, ray_direction_view_z_rcp) * (t1 - t0));
                    premultiplied_color_alpha_tail += make_float4(make_float3(color_density) * alpha, alpha);
                    if constexpr (extras) {
                        premultiplied_extras_tail += alpha * make_float2(
                            primitive_confidences != nullptr ? primitive_confidences[primitive_idx] : 0.0f,
                            0.5f * (t0 + t1) / ray_direction_view_z_rcp
                        );
                        premultiplied_motion_tail += alpha * primitive_motion[primitive_idx];
                    }
                    transmittance_tail *= 1.0f - alpha;
                }
                else {
                    // insert into the sorted list of core fragments
                    const float alpha = one_minus_exp(effective_density<density_falloff>(color_density.w, t0, t1, q, z_min, z_max, ray_direction_view_z_rcp) * (t1 - t0));
                    __half2 premultiplied_rg = __floats2half2_rn(color_density.x * alpha, color_density.y * alpha);
                    __half2 premultiplied_ba = __floats2half2_rn(color_density.z * alpha, alpha);
                    __half2 fragment_confidence_speed = __float2half2_rn(0.0f);
                    __half2 fragment_flow = __float2half2_rn(0.0f);
                    if constexpr (extras) {
                        const float3 motion = primitive_motion[collected_primitive_indices[j]];
                        const float confidence = primitive_confidences != nullptr ? primitive_confidences[collected_primitive_indices[j]] : 0.0f;
                        fragment_confidence_speed = __floats2half2_rn(confidence, motion.x);
                        fragment_flow = __floats2half2_rn(motion.y, motion.z);
                    }
                    float depth = 0.5f * (z_min + z_max);
                    if (depth < depths_core[n_core - 1]) {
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
                        premultiplied_extras_tail += ba.y * make_float2(confidence_speed.x, fminf(fmaxf(depth, near_plane), far_plane));
                        premultiplied_motion_tail += ba.y * make_float3(confidence_speed.y, flow.x, flow.y);
                    }
                    transmittance_tail *= 1.0f - ba.y;
                }
            }
        }
        if (!inside) return;

        // blend core
        float3 color_pixel = make_float3(0.0f);
        float transmittance_pixel = 1.0f;
        float2 extras_pixel = make_float2(0.0f); // extras only: confidence and depth
        float3 motion_pixel = make_float3(0.0f); // extras only: speed and flow
        if constexpr (overlap) {
            float3 colors_core[n_core];
            float3 extras_core_overlap[n_core]; // extras only: confidence and midpoint depth as colors
            float3 motion_core_overlap[n_core]; // extras only: speed and flow
            float t1s_core[n_core];
            float densities_core[n_core];
            float centers_core[n_core]; // epanechnikov only
            float half_length_rcps_core[n_core]; // epanechnikov only
            #pragma unroll
            for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                colors_core[core_idx] = make_float3(0.0f);
                extras_core_overlap[core_idx] = make_float3(0.0f);
                motion_core_overlap[core_idx] = make_float3(0.0f);
                t1s_core[core_idx] = __FLT_MAX__;
                densities_core[core_idx] = 0.0f;
                centers_core[core_idx] = 0.0f;
                half_length_rcps_core[core_idx] = 1.0f;
                const uint primitive_idx = primitive_indices_core[core_idx];
                if (primitive_idx == __UINT32_MAX__) continue;
                float z_min, z_max, q;
                intersect_primitive(primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx], u, v, z_min, z_max, q);
                t1s_core[core_idx] = fminf(z_max, far_plane) * ray_direction_view_z_rcp;
                const float4 color_density = primitive_color_density[primitive_idx];
                colors_core[core_idx] = make_float3(color_density);
                densities_core[core_idx] = color_density.w;
                if constexpr (density_falloff == DensityFalloff::Epanechnikov) {
                    densities_core[core_idx] *= 1.0f - q;
                    centers_core[core_idx] = 0.5f * (z_min + z_max) * ray_direction_view_z_rcp;
                    half_length_rcps_core[core_idx] = 2.0f / ((z_max - z_min) * ray_direction_view_z_rcp);
                }
                if constexpr (extras) {
                    extras_core_overlap[core_idx] = make_float3(
                        primitive_confidences != nullptr ? primitive_confidences[primitive_idx] : 0.0f,
                        0.5f * (depths_core[core_idx] + t1s_core[core_idx]) / ray_direction_view_z_rcp,
                        0.0f
                    );
                    motion_core_overlap[core_idx] = primitive_motion[primitive_idx];
                }
            }
            float intersections[2 * n_core];
            unsigned char intersection_core_indices[2 * n_core];
            core::sort_intersections(depths_core, t1s_core, intersections, intersection_core_indices);
            // the epanechnikov blend never clamps, so is_signed only matters for the constant falloff
            const auto blend_core = [&](const float3 (&values_core)[n_core], float& transmittance, const bool is_signed) {
                float dist_accum = 0.0f, dist_W = 0.0f, dist_WC = 0.0f;
                if constexpr (density_falloff == DensityFalloff::Constant) {
                    return is_signed
                        ? core::blend<true>(intersections, intersection_core_indices, min(n_core, n_valid_core), values_core, densities_core, transmittance, false, 0.0f, dist_accum, dist_W, dist_WC)
                        : core::blend<false>(intersections, intersection_core_indices, min(n_core, n_valid_core), values_core, densities_core, transmittance, false, 0.0f, dist_accum, dist_W, dist_WC);
                }
                else {
                    return core::blend_epanechnikov(intersections, intersection_core_indices, min(n_core, n_valid_core), values_core, densities_core, centers_core, half_length_rcps_core, transmittance, false, 0.0f, dist_accum, dist_W, dist_WC);
                }
            };
            color_pixel = blend_core(colors_core, transmittance_pixel, false);
            // the core color is linear in the fragment colors, so confidence, depth, speed, and flow are blended as colors
            if constexpr (extras) {
                float transmittance_unused = 1.0f;
                extras_pixel = make_float2(blend_core(extras_core_overlap, transmittance_unused, false));
                transmittance_unused = 1.0f;
                motion_pixel = blend_core(motion_core_overlap, transmittance_unused, true);
            }
        }
        else {
            #pragma unroll
            for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                const float2 rg = __half22float2(premultiplied_rgs_core[core_idx]);
                const float2 ba = __half22float2(premultiplied_bas_core[core_idx]);
                color_pixel += transmittance_pixel * make_float3(rg.x, rg.y, ba.x);
                if constexpr (extras) {
                    const float2 confidence_speed = __half22float2(confidence_speeds_core[core_idx]);
                    const float2 flow = __half22float2(flows_core[core_idx]);
                    extras_pixel += transmittance_pixel * ba.y * make_float2(confidence_speed.x, fminf(fmaxf(depths_core[core_idx], near_plane), far_plane));
                    motion_pixel += transmittance_pixel * ba.y * make_float3(confidence_speed.y, flow.x, flow.y);
                }
                transmittance_pixel *= 1.0f - ba.y;
            }
        }
        const float3 color_core = color_pixel;
        const float transmittance_core = transmittance_pixel;

        // add tail
        float3 color_tail = make_float3(0.0f);
        if (premultiplied_color_alpha_tail.w > 0.0f) {
            const float alpha_sum_tail_rcp = 1.0f / fmaxf(premultiplied_color_alpha_tail.w, config::epsilon);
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
