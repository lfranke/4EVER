#pragma once

#include "rasterization_config.h"
#include "kernel_utils.cuh"
#include "core_utils.cuh"
#include "buffer_utils.h"
#include "helper_math.h"
#include "utils.h"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// blending kernels for the pure hybrid transparency render modes (1: w/o overlap, 2: w/ overlap): instances are
// processed in storage order without any sorting, the traits::n_core nearest fragments per pixel are blended exactly
// (sequentially by midpoint depth without overlap resolution, or overlap-exact between the sorted segment endpoints)
// and the rest order-independently; the backward pass uses per-pixel gradient info stored by the forward pass
namespace fever4d::rasterization::kernels::hybrid {

    // with confidence, the per-primitive confidences are blended with the same weights and normalized by the pixel alpha
    template <RenderMode render_mode, DensityFalloff density_falloff, bool confidence>
    __global__ void __launch_bounds__(ModeTraits<render_mode>::block_size_blend) blend_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float4* __restrict__ primitive_color_density,
        const float* __restrict__ primitive_confidences,
        float* __restrict__ image,
        float* __restrict__ alphas,
        float* __restrict__ confidence_map,
        uint* __restrict__ pixel_primitive_indices_core,
        float4* __restrict__ pixel_grad_info_core,  // render mode 1 only
        float4* __restrict__ pixel_grad_info_core_density_color,  // render mode 2 only
        float3* __restrict__ pixel_grad_info_core_t0,  // render mode 2 only
        float3* __restrict__ pixel_grad_info_core_t1,  // render mode 2 only
        float* __restrict__ pixel_grad_info_tail,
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
        static_assert(!traits::global_sort && traits::n_core > 0, "the order-independent blending is specific to the pure hybrid transparency render modes");
        constexpr int n_core = traits::n_core;
        constexpr bool overlap = traits::overlap;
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

        // setup shared memory
        __shared__ uint collected_primitive_indices[traits::block_size_blend];
        __shared__ float4 collected_MT1[traits::block_size_blend];
        __shared__ float4 collected_MT2[traits::block_size_blend];
        __shared__ float4 collected_MT3[traits::block_size_blend];
        __shared__ float3 collected_color[traits::block_size_blend];
        __shared__ float collected_density[traits::block_size_blend];

        // initialize local storage
        float transmittance_tail = 1.0f;
        float4 premultiplied_color_alpha_tail = {0.0f, 0.0f, 0.0f, 0.0f};
        float premultiplied_confidence_tail = 0.0f;
        uint primitive_indices_core[n_core];
        // render mode 1: color + alpha and midpoint depth per core fragment
        float4 color_alphas_core[n_core];
        float depths_core[n_core];
        // render mode 2: entry depth per core fragment (the rest is gathered after the selection)
        float t0s_core[n_core];
        int n_valid_core = 0;
        #pragma unroll
        for (int i = 0; i < n_core; ++i) {
            primitive_indices_core[i] = __UINT32_MAX__;
            if constexpr (overlap) {
                t0s_core[i] = __FLT_MAX__;
            }
            else {
                color_alphas_core[i] = {0.0f, 0.0f, 0.0f, 0.0f};
                depths_core[i] = __FLT_MAX__;
            }
        }

        // collaborative loading and processing
        const uint2 tile_range = tile_instance_ranges[group_index.y * grid_width + group_index.x];
        for (int n_points_remaining = tile_range.y - tile_range.x, current_fetch_idx = tile_range.x + thread_rank; n_points_remaining > 0; n_points_remaining -= traits::block_size_blend, current_fetch_idx += traits::block_size_blend) {
            block.sync();
            if (current_fetch_idx < tile_range.y) {
                const uint primitive_idx = instance_primitive_indices[current_fetch_idx];
                collected_primitive_indices[thread_rank] = primitive_idx;
                collected_MT1[thread_rank] = primitive_MT1[primitive_idx];
                collected_MT2[thread_rank] = primitive_MT2[primitive_idx];
                collected_MT3[thread_rank] = primitive_MT3[primitive_idx];
                const float4 color_density = primitive_color_density[primitive_idx];
                collected_color[thread_rank] = make_float3(color_density);
                collected_density[thread_rank] = color_density.w;
            }
            block.sync();
            if (inside) {
                const int current_batch_size = min(traits::block_size_blend, n_points_remaining);
                for (int j = 0; j < current_batch_size; ++j) {
                    // evaluate primitive
                    const float4 MT1 = collected_MT1[j];
                    const float4 MT2 = collected_MT2[j];
                    const float4 MT3 = collected_MT3[j];
                    const float4 plane_x_local = MT1 - u * MT3;
                    const float4 plane_y_local = MT2 - v * MT3;
                    const float3 plane_x_local_normal = make_float3(plane_x_local);
                    const float3 plane_y_local_normal = make_float3(plane_y_local);
                    const float3 m = plane_x_local.w * plane_y_local_normal - plane_x_local_normal * plane_y_local.w;
                    const float3 d = cross(plane_x_local_normal, plane_y_local_normal);
                    const float numerator = dot(m, m);
                    const float denominator = dot(d, d);
                    if (numerator >= config::max_cutoff_sq * denominator) continue;
                    const float denominator_rcp = 1.0f / denominator;
                    const float3 d_cross_m = cross(d, m);
                    const float3 offset = d * sqrtf(denominator - numerator);
                    const float z_min = dot(make_float3(MT3), (d_cross_m - offset) * denominator_rcp) + MT3.w;
                    const float z_max = dot(make_float3(MT3), (d_cross_m + offset) * denominator_rcp) + MT3.w;
                    if (z_max <= near_plane || z_min >= far_plane) continue;
                    float t0 = fmaxf(z_min, near_plane) * ray_direction_view_z_rcp;
                    float t1 = fminf(z_max, far_plane) * ray_direction_view_z_rcp;
                    const float delta = t1 - t0;
                    if (delta < 0.0f) continue; // should never happen in practice

                    if constexpr (overlap) {
                        // insert into the sorted list of core fragments (entry depth and primitive index only)
                        uint primitive_idx = collected_primitive_indices[j];
                        if (t0 < t0s_core[n_core - 1]) {
                            n_valid_core++;
                            #pragma unroll
                            for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                                if (t0 < t0s_core[core_idx]) {
                                    swap(t0, t0s_core[core_idx]);
                                    swap(primitive_idx, primitive_indices_core[core_idx]);
                                }
                            }
                        }

                        // blend leftover fragment into tail if it is valid; an evicted core fragment is re-fetched
                        if (t0 == __FLT_MAX__) continue;
                        float3 color = collected_color[j];
                        float density = collected_density[j];
                        float leftover_z_min = z_min, leftover_z_max = z_max, leftover_q = numerator * denominator_rcp;
                        if (primitive_idx != collected_primitive_indices[j]) {
                            if (!intersect_primitive(primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx], u, v, leftover_z_min, leftover_z_max, leftover_q)) continue;
                            t1 = fminf(leftover_z_max, far_plane) * ray_direction_view_z_rcp;
                            const float4 color_density = primitive_color_density[primitive_idx];
                            color = make_float3(color_density);
                            density = color_density.w;
                        }
                        density = effective_density<density_falloff>(density, t0, t1, leftover_q, leftover_z_min, leftover_z_max, ray_direction_view_z_rcp);
                        const float alpha = one_minus_exp(density * (t1 - t0));
                        premultiplied_color_alpha_tail += make_float4(color * alpha, alpha);
                        if constexpr (confidence) premultiplied_confidence_tail += alpha * primitive_confidences[primitive_idx];
                        transmittance_tail *= 1.0f - alpha;
                    }
                    else {
                        const float alpha = one_minus_exp(effective_density<density_falloff>(collected_density[j], t0, t1, numerator * denominator_rcp, z_min, z_max, ray_direction_view_z_rcp) * delta);

                        // insert into sorted list of core fragments
                        float4 color_alpha = make_float4(collected_color[j], alpha);
                        float depth = 0.5f * (z_min + z_max);
                        uint primitive_idx = collected_primitive_indices[j];
                        if (depth < depths_core[n_core - 1]) {
                            #pragma unroll
                            for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                                if (depth < depths_core[core_idx]) {
                                    swap(depth, depths_core[core_idx]);
                                    swap(color_alpha, color_alphas_core[core_idx]);
                                    swap(primitive_idx, primitive_indices_core[core_idx]);
                                }
                            }
                        }

                        // blend leftover fragment into tail if it is valid
                        if (depth == __FLT_MAX__) continue;
                        premultiplied_color_alpha_tail += make_float4(color_alpha.x * color_alpha.w, color_alpha.y * color_alpha.w, color_alpha.z * color_alpha.w, color_alpha.w);
                        if constexpr (confidence) premultiplied_confidence_tail += color_alpha.w * primitive_confidences[primitive_idx];
                        transmittance_tail *= 1.0f - color_alpha.w;
                    }
                }
            }
        }
        if (inside) {
            const uint pixel_idx = width * pixel_coords.y + pixel_coords.x;
            const uint n_pixels = width * height;

            // blend core
            float3 color_core = make_float3(0.0f);
            float transmittance_core = 1.0f;
            float intersections[2 * n_core];
            unsigned char intersection_core_indices[2 * n_core]; // requires config::n_core_fragments <= 128
            float3 colors_core[n_core];
            float t1s_core[n_core];
            float densities_core[n_core];
            float centers_core[n_core]; // epanechnikov only
            float half_length_rcps_core[n_core]; // epanechnikov only
            uint clipped_near_core = 0u, clipped_far_core = 0u; // epanechnikov only
            if constexpr (overlap) {
                // gather exit depth, color, and density of the final core fragments (epanechnikov: peak density, chord center
                // and reciprocal half length)
                #pragma unroll
                for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                    const uint primitive_idx = primitive_indices_core[core_idx];
                    if (primitive_idx == __UINT32_MAX__) {
                        colors_core[core_idx] = {0.0f, 0.0f, 0.0f};
                        t1s_core[core_idx] = __FLT_MAX__;
                        densities_core[core_idx] = 0.0f;
                        centers_core[core_idx] = 0.0f;
                        half_length_rcps_core[core_idx] = 1.0f;
                        continue;
                    }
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
                        clipped_near_core |= static_cast<uint>(z_min < near_plane) << core_idx;
                        clipped_far_core |= static_cast<uint>(z_max > far_plane) << core_idx;
                    }
                }
                n_valid_core = min(n_core, n_valid_core);
                core::sort_intersections(t0s_core, t1s_core, intersections, intersection_core_indices);
                float dist_accum = 0.0f, dist_W = 0.0f, dist_WC = 0.0f;
                if constexpr (density_falloff == DensityFalloff::Constant) {
                    color_core = core::blend(
                        intersections, intersection_core_indices, n_valid_core,
                        colors_core, densities_core,
                        transmittance_core,
                        false, 0.0f, dist_accum, dist_W, dist_WC
                    );
                }
                else {
                    color_core = core::blend_epanechnikov(
                        intersections, intersection_core_indices, n_valid_core,
                        colors_core, densities_core, centers_core, half_length_rcps_core,
                        transmittance_core,
                        false, 0.0f, dist_accum, dist_W, dist_WC
                    );
                }
            }
            else {
                #pragma unroll
                for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                    const float4 color_alpha = color_alphas_core[core_idx];
                    color_core += transmittance_core * color_alpha.w * make_float3(color_alpha);
                    transmittance_core *= 1.0f - color_alpha.w;
                }
            }

            // add tail
            float3 color_pixel = color_core;
            float transmittance_pixel = transmittance_core;
            float confidence_pixel = 0.0f;
            const float alpha_sum_tail_rcp = premultiplied_color_alpha_tail.w > 0.0f ? 1.0f / fmaxf(premultiplied_color_alpha_tail.w, config::epsilon) : 0.0f;
            if (premultiplied_color_alpha_tail.w > 0.0f) {
                const float3 color_tail = (1.0f - transmittance_tail) * alpha_sum_tail_rcp * make_float3(premultiplied_color_alpha_tail);
                color_pixel += transmittance_core * color_tail;
                if constexpr (confidence) confidence_pixel = transmittance_core * (1.0f - transmittance_tail) * alpha_sum_tail_rcp * premultiplied_confidence_tail;
                transmittance_pixel *= transmittance_tail;
            }
            // store tail gradient info for every pixel, the backward reads it for all tail fragments (zero alpha sum: zero
            // tail gradients through alpha_sum_tail_rcp = 0)
            pixel_grad_info_tail[pixel_idx] = premultiplied_color_alpha_tail.x;
            pixel_grad_info_tail[n_pixels + pixel_idx] = premultiplied_color_alpha_tail.y;
            pixel_grad_info_tail[2 * n_pixels + pixel_idx] = premultiplied_color_alpha_tail.z;
            pixel_grad_info_tail[3 * n_pixels + pixel_idx] = alpha_sum_tail_rcp;
            pixel_grad_info_tail[4 * n_pixels + pixel_idx] = transmittance_tail;
            pixel_grad_info_tail[5 * n_pixels + pixel_idx] = transmittance_core;

            // re-run core blending for gradient computation
            if constexpr (overlap) {
                #pragma unroll
                for (int k = 0; k < n_core; ++k) {
                    pixel_primitive_indices_core[k * n_pixels + pixel_idx] = primitive_indices_core[k];
                }
                if constexpr (density_falloff == DensityFalloff::Constant) {
                    core::precompute_gradients(
                        intersections, intersection_core_indices, n_valid_core,
                        t0s_core, t1s_core, colors_core, densities_core,
                        color_pixel,
                        pixel_grad_info_core_density_color, pixel_grad_info_core_t0, pixel_grad_info_core_t1,
                        n_pixels, pixel_idx
                    );
                }
                else {
                    float D_segments[2 * n_core - 1], rho_t0_segments[2 * n_core - 1], rho_t1_segments[2 * n_core - 1]; // unused (no distortion)
                    core::precompute_gradients_epanechnikov(
                        intersections, intersection_core_indices, n_valid_core,
                        t0s_core, t1s_core, colors_core, densities_core, centers_core, half_length_rcps_core,
                        clipped_near_core, clipped_far_core, ray_direction_view_z_rcp,
                        color_pixel,
                        pixel_grad_info_core_density_color, pixel_grad_info_core_t0, pixel_grad_info_core_t1,
                        D_segments, rho_t0_segments, rho_t1_segments,
                        n_pixels, pixel_idx
                    );
                }
                // the core blending weight of each fragment is its precomputed color gradient
                if constexpr (confidence) {
                    #pragma unroll
                    for (int k = 0; k < n_core; ++k) {
                        if (t0s_core[k] == __FLT_MAX__) continue; // empty slot
                        confidence_pixel += pixel_grad_info_core_density_color[n_pixels * k + pixel_idx].w * primitive_confidences[pixel_primitive_indices_core[k * n_pixels + pixel_idx]];
                    }
                }
            }
            else {
                float3 color_pixel_after = color_pixel;
                transmittance_core = 1.0f;
                #pragma unroll
                for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                    const uint primitive_idx = primitive_indices_core[core_idx];
                    pixel_primitive_indices_core[core_idx * n_pixels + pixel_idx] = primitive_idx;
                    if (primitive_idx == __UINT32_MAX__) continue;

                    const float4 color_alpha = color_alphas_core[core_idx];
                    const float blending_weight = transmittance_core * color_alpha.w;
                    if constexpr (confidence) confidence_pixel += blending_weight * primitive_confidences[primitive_idx];
                    color_pixel_after -= blending_weight * make_float3(color_alpha);
                    transmittance_core *= 1.0f - color_alpha.w;
                    pixel_grad_info_core[core_idx * n_pixels + pixel_idx] = make_float4(
                        color_alpha.x * transmittance_core - color_pixel_after.x,
                        color_alpha.y * transmittance_core - color_pixel_after.y,
                        color_alpha.z * transmittance_core - color_pixel_after.z,
                        blending_weight
                    );
                }
            }

            // store results
            image[pixel_idx] = color_pixel.x;
            image[n_pixels + pixel_idx] = color_pixel.y;
            image[2 * n_pixels + pixel_idx] = color_pixel.z;
            const float alpha_pixel = 1.0f - transmittance_pixel;
            alphas[pixel_idx] = alpha_pixel;
            if constexpr (confidence) confidence_map[pixel_idx] = alpha_pixel > 0.0f ? confidence_pixel / alpha_pixel : 0.0f;
        }
    }

    // confidence: gradients of the confidence map w.r.t. the confidences (none w.r.t. the geometry)
    // impact: per-primitive max relocation score (impact on the pixel color) and blending weight-weighted structural error sum;
    // the score treats the background as black, i.e., it is exact for black backgrounds and approximate otherwise
    template <RenderMode render_mode, DensityFalloff density_falloff, bool abs_grad, bool confidence, bool impact>
    __global__ void __launch_bounds__(ModeTraits<render_mode>::block_size_blend) blend_backward_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float4* __restrict__ primitive_color_density,
        const float* __restrict__ grad_image,
        const float* __restrict__ grad_alphas,
        const float* __restrict__ grad_confidence_map,
        const float* __restrict__ alphas,
        const float* __restrict__ structural_error_map,
        const uint* __restrict__ pixel_primitive_indices_core,
        const float4* __restrict__ pixel_grad_info_core,  // render mode 1 only
        const float4* __restrict__ pixel_grad_info_core_density_color,  // render mode 2 only
        const float3* __restrict__ pixel_grad_info_core_t0,  // render mode 2 only
        const float3* __restrict__ pixel_grad_info_core_t1,  // render mode 2 only
        const float* __restrict__ pixel_grad_info_tail,
        float4* __restrict__ grad_MT1,
        float4* __restrict__ grad_MT2,
        float4* __restrict__ grad_MT3,
        float* __restrict__ grad_density,
        float* __restrict__ grad_color,
        float* __restrict__ grad_confidences,
        float3* __restrict__ grad_position_view_abs,
        float* __restrict__ relocation_scores,
        float* __restrict__ structural_errors,
        const uint n_primitives,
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
        static_assert(!traits::global_sort && traits::n_core > 0, "the order-independent blending is specific to the pure hybrid transparency render modes");
        constexpr int n_core = traits::n_core;
        constexpr bool overlap = traits::overlap;
        auto block = cg::this_thread_block();
        const dim3 group_index = block.group_index();
        const dim3 thread_index = block.thread_index();
        const uint thread_rank = block.thread_rank();

        // setup shared memory (the gradient info of the core fragments is loaded on demand)
        struct CollectedPixel {
            float4 grad_color_weight_tail; // gradient of the pixel color, full tail weight
            float4 grad_tau; // common and constant tail terms of dL/dtau, gradient from alpha, normalized confidence gradient
        };
        struct CollectedImpact {
            float4 color_grad_tail_common_structural_error; // common tail term of dC/dtau, structural error
            float4 color_grad_tail_a; // constant tail term of dC/dtau
        };
        __shared__ uint collected_primitive_indices_core[n_core * traits::block_size_blend];
        __shared__ CollectedPixel collected_pixel[traits::block_size_blend];
        __shared__ CollectedImpact collected_impact[impact ? traits::block_size_blend : 1];

        // load per-pixel gradient info into shared memory
        const uint n_pixels = width * height;
        const uint2 prefetch_pixel_coords = make_uint2(group_index.x * traits::tile_width + thread_index.x, group_index.y * traits::tile_height + thread_index.y);
        if (prefetch_pixel_coords.x < width && prefetch_pixel_coords.y < height) {
            const uint pixel_idx = width * prefetch_pixel_coords.y + prefetch_pixel_coords.x;
            const float3 grad_pixel = make_float3(
                grad_image[pixel_idx],
                grad_image[n_pixels + pixel_idx],
                grad_image[2 * n_pixels + pixel_idx]
            );

            // core
            const int base_idx = thread_rank * n_core;
            #pragma unroll
            for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                collected_primitive_indices_core[base_idx + core_idx] = pixel_primitive_indices_core[n_pixels * core_idx + pixel_idx];
            }

            // tail
            const float3 color_tail = make_float3(
                pixel_grad_info_tail[pixel_idx],
                pixel_grad_info_tail[n_pixels + pixel_idx],
                pixel_grad_info_tail[2 * n_pixels + pixel_idx]
            );
            const float alpha_sum_tail_rcp = pixel_grad_info_tail[3 * n_pixels + pixel_idx];
            const float transmittance_tail = pixel_grad_info_tail[4 * n_pixels + pixel_idx];
            const float transmittance_core = pixel_grad_info_tail[5 * n_pixels + pixel_idx];
            const float weight_tail = transmittance_core * alpha_sum_tail_rcp;
            const float alpha_tail = 1.0f - transmittance_tail;
            const float full_weight_tail = weight_tail * alpha_tail;
            const float color_tail_dot_grad_pixel = dot(color_tail, grad_pixel);
            const float alpha_pixel = alphas[pixel_idx];
            float grad_confidence = 0.0f;
            if constexpr (confidence) grad_confidence = alpha_pixel > 0.0f ? grad_confidence_map[pixel_idx] / alpha_pixel : 0.0f;
            collected_pixel[thread_rank].grad_color_weight_tail = make_float4(grad_pixel, full_weight_tail);
            collected_pixel[thread_rank].grad_tau = make_float4(
                -full_weight_tail * alpha_sum_tail_rcp * color_tail_dot_grad_pixel,
                weight_tail * transmittance_tail * color_tail_dot_grad_pixel,
                grad_alphas[pixel_idx] * (1.0f - alpha_pixel),
                grad_confidence
            );
            if constexpr (impact) {
                collected_impact[thread_rank].color_grad_tail_common_structural_error = make_float4(
                    -full_weight_tail * alpha_sum_tail_rcp * color_tail,
                    structural_error_map[pixel_idx]
                );
                collected_impact[thread_rank].color_grad_tail_a = make_float4(weight_tail * transmittance_tail * color_tail, 0.0f);
            }
        }

        block.sync();

        // every thread accumulates gradients for one primitive at a time
        uint primitive_idx;
        float4 MT1, MT2, MT3, dL_dMT1_accum, dL_dMT2_accum, dL_dMT3_accum;
        float density, dL_ddensity_accum;
        float3 color, dL_dcolor_accum;
        float3 dL_dposition_view_abs_accum;
        float dL_dconfidence_accum;
        float max_relocation_score;
        float structural_error_accum;

        // process primitives in tile
        const uint2 tile_range = tile_instance_ranges[group_index.y * grid_width + group_index.x];
        for (int n_points_remaining = tile_range.y - tile_range.x, current_fetch_idx = tile_range.x + thread_rank; n_points_remaining > 0; n_points_remaining -= traits::block_size_blend, current_fetch_idx += traits::block_size_blend) {
            if (current_fetch_idx < tile_range.y) {
                // load primitive data
                primitive_idx = instance_primitive_indices[current_fetch_idx];
                MT1 = primitive_MT1[primitive_idx];
                MT2 = primitive_MT2[primitive_idx];
                MT3 = primitive_MT3[primitive_idx];
                const float4 color_density = primitive_color_density[primitive_idx];
                color = make_float3(color_density);
                density = color_density.w;
                // initialize accumulators
                dL_dMT1_accum = {0.0f, 0.0f, 0.0f, 0.0f};
                dL_dMT2_accum = {0.0f, 0.0f, 0.0f, 0.0f};
                dL_dMT3_accum = {0.0f, 0.0f, 0.0f, 0.0f};
                dL_ddensity_accum = 0.0f;
                dL_dcolor_accum = {0.0f, 0.0f, 0.0f};
                dL_dposition_view_abs_accum = {0.0f, 0.0f, 0.0f};
                dL_dconfidence_accum = 0.0f;
                max_relocation_score = 0.0f;
                structural_error_accum = 0.0f;
            }

            // iterate over all pixels in the tile
            const uint2 start_pixel_coords = make_uint2(group_index.x * traits::tile_width, group_index.y * traits::tile_height);
            for (uint pixel_idx_in_tile = 0u; pixel_idx_in_tile < traits::block_size_blend; ++pixel_idx_in_tile) {
                const uint2 tile_coords = make_uint2(pixel_idx_in_tile % traits::tile_width, pixel_idx_in_tile / traits::tile_width);
                const uint2 pixel_coords = make_uint2(start_pixel_coords.x + tile_coords.x, start_pixel_coords.y + tile_coords.y);
                const bool inside = pixel_coords.x < width && pixel_coords.y < height;
                if (inside) {
                    const float pixel_x = __uint2float_rn(pixel_coords.x);
                    const float pixel_y = __uint2float_rn(pixel_coords.y);
                    const float u = pixel_x * focal_x_rcp + offset_x;
                    const float v = pixel_y * focal_y_rcp + offset_y;
                    const float ray_direction_view_z_rcp = sqrtf(u * u + v * v + 1.0f);
                    const float4 plane_x_local = MT1 - u * MT3;
                    const float4 plane_y_local = MT2 - v * MT3;
                    const float3 plane_x_local_normal = make_float3(plane_x_local);
                    const float3 plane_y_local_normal = make_float3(plane_y_local);
                    const float3 m = plane_x_local.w * plane_y_local_normal - plane_x_local_normal * plane_y_local.w;
                    const float3 d = cross(plane_x_local_normal, plane_y_local_normal);
                    const float numerator = dot(m, m);
                    const float denominator = dot(d, d);
                    if (numerator >= config::max_cutoff_sq * denominator) continue;
                    const float denominator_rcp = 1.0f / denominator;
                    const float3 d_cross_m = cross(d, m);
                    const float root = sqrtf(denominator - numerator);
                    const float3 offset = d * root;
                    const float3 x_min_local = (d_cross_m - offset) * denominator_rcp;
                    const float3 x_max_local = (d_cross_m + offset) * denominator_rcp;
                    const float z_min = dot(make_float3(MT3), x_min_local) + MT3.w;
                    const float z_max = dot(make_float3(MT3), x_max_local) + MT3.w;
                    if (z_max <= near_plane || z_min >= far_plane) continue;
                    const bool clip_near = z_min < near_plane;
                    const bool clip_far = z_max > far_plane;
                    const float t0 = (clip_near ? near_plane : z_min) * ray_direction_view_z_rcp;
                    const float t1 = (clip_far ? far_plane : z_max) * ray_direction_view_z_rcp;
                    const float delta = t1 - t0;
                    if (delta < 0.0f) continue; // should never happen in practice
                    const float q = numerator * denominator_rcp;
                    const float alpha = one_minus_exp(effective_density<density_falloff>(density, t0, t1, q, z_min, z_max, ray_direction_view_z_rcp) * delta);
                    const float fragment_transmittance = 1.0f - alpha;

                    // figure out if fragment is in core or tail
                    int core_idx = -1;
                    #pragma unroll
                    for (int i = 0; i < n_core; ++i) {
                        if (primitive_idx == collected_primitive_indices_core[pixel_idx_in_tile * n_core + i]) core_idx = i;
                    }
                    const bool is_core = core_idx >= 0;

                    // blending weight and derivative of the pixel color: core fragments from the per-slot buffers precomputed by
                    // the forward pass, tail fragments from the per-pixel tail info
                    const float4 grad_color_weight_tail = collected_pixel[pixel_idx_in_tile].grad_color_weight_tail;
                    const float3 grad_color_pixel = make_float3(grad_color_weight_tail);
                    const float4 grad_tau = collected_pixel[pixel_idx_in_tile].grad_tau;
                    float blending_weight;
                    float dL_dtau_fragment = grad_tau.z;
                    // render mode 1: dC/dtau; render mode 2: dC/ddensity (epanechnikov: dC/dP with P = density (1 - q))
                    float3 color_grad_core;
                    // render mode 2 only: d L / d {density, t0, t1} (epanechnikov: d L / d {P, z_min, z_max})
                    float dL_dslot_core = 0.0f, dL_dt0_core = 0.0f, dL_dt1_core = 0.0f;
                    if (is_core) {
                        const uint slot_idx = core_idx * n_pixels + width * pixel_coords.y + pixel_coords.x;
                        if constexpr (overlap) {
                            const float4 grad_info_density_color = pixel_grad_info_core_density_color[slot_idx];
                            blending_weight = grad_info_density_color.w;
                            color_grad_core = make_float3(grad_info_density_color);
                            dL_dslot_core = dot(color_grad_core, grad_color_pixel);
                            dL_dt0_core = dot(pixel_grad_info_core_t0[slot_idx], grad_color_pixel);
                            dL_dt1_core = dot(pixel_grad_info_core_t1[slot_idx], grad_color_pixel);
                        }
                        else {
                            const float4 grad_info_core = pixel_grad_info_core[slot_idx];
                            blending_weight = grad_info_core.w;
                            color_grad_core = make_float3(grad_info_core);
                            dL_dtau_fragment += dot(color_grad_core, grad_color_pixel);
                        }
                    }
                    else {
                        blending_weight = grad_color_weight_tail.w * alpha;
                        dL_dtau_fragment += (grad_tau.x + grad_color_weight_tail.w * dot(color, grad_color_pixel)) * fragment_transmittance + grad_tau.y;
                    }

                    // color gradient
                    dL_dcolor_accum += blending_weight * grad_color_pixel;

                    float dL_ddensity = 0.0f, dL_dt0 = 0.0f, dL_dt1 = 0.0f;
                    float dL_dP_core = 0.0f, dL_dz_min_core = 0.0f, dL_dz_max_core = 0.0f; // epanechnikov only
                    if constexpr (overlap) {
                        if constexpr (density_falloff == DensityFalloff::Constant) {
                            dL_ddensity = dL_dslot_core;
                            dL_dt0 = dL_dt0_core;
                            dL_dt1 = dL_dt1_core;
                        }
                        else {
                            dL_dP_core = dL_dslot_core;
                            dL_dz_min_core = dL_dt0_core;
                            dL_dz_max_core = dL_dt1_core;
                            dL_ddensity = dL_dP_core * (1.0f - q);
                        }
                    }

                    // density and segment gradient
                    float dL_dq = 0.0f, dL_dz_min_falloff = 0.0f, dL_dz_max_falloff = 0.0f; // epanechnikov only
                    if constexpr (density_falloff == DensityFalloff::Constant) {
                        dL_ddensity += dL_dtau_fragment * delta;
                        const float dL_ddelta = dL_dtau_fragment * density;
                        dL_dt0 += -dL_ddelta;
                        dL_dt1 += dL_ddelta;
                    }
                    else {
                        const float4 dtau = epanechnikov_optical_depth_backward(density, t0, t1, q, z_min, z_max, ray_direction_view_z_rcp);
                        dL_ddensity += dL_dtau_fragment * dtau.x;
                        dL_dq = dL_dtau_fragment * dtau.y - dL_dP_core * density;
                        dL_dz_min_falloff = dL_dtau_fragment * dtau.z + dL_dz_min_core;
                        dL_dz_max_falloff = dL_dtau_fragment * dtau.w + dL_dz_max_core;
                    }

                    // density gradient
                    dL_ddensity_accum += dL_ddensity;

                    // MT gradient
                    float dL_dz_min = clip_near ? 0.0f : dL_dt0 * ray_direction_view_z_rcp;
                    float dL_dz_max = clip_far ? 0.0f : dL_dt1 * ray_direction_view_z_rcp;
                    if constexpr (density_falloff == DensityFalloff::Epanechnikov) {
                        dL_dz_min += dL_dz_min_falloff;
                        dL_dz_max += dL_dz_max_falloff;
                    }
                    const float4 dz_min_dMT3 = make_float4(x_min_local, 1.0f);
                    const float4 dz_max_dMT3 = make_float4(x_max_local, 1.0f);
                    float4 dL_dMT3 = dL_dz_min * dz_min_dMT3 + dL_dz_max * dz_max_dMT3;
                    const float3 dL_dx_min_local = dL_dz_min * make_float3(MT3);
                    const float3 dL_dx_max_local = dL_dz_max * make_float3(MT3);

                    const float3 dx_min_local_ddenominator_rcp = d_cross_m - offset;
                    const float3 dx_max_local_ddenominator_rcp = d_cross_m + offset;
                    const float dL_ddenominator_rcp = dot(dL_dx_min_local * dx_min_local_ddenominator_rcp + dL_dx_max_local * dx_max_local_ddenominator_rcp, make_float3(1.0f));
                    const float ddenominator_rcp_ddenominator = -denominator_rcp * denominator_rcp;
                    float dL_ddenominator = dL_ddenominator_rcp * ddenominator_rcp_ddenominator;

                    const float3 dL_dd_cross_m = (dL_dx_min_local + dL_dx_max_local) * denominator_rcp;
                    float3 dL_dd = cross(m, dL_dd_cross_m);
                    float3 dL_dm = cross(dL_dd_cross_m, d);

                    const float3 dL_doffset = (dL_dx_max_local - dL_dx_min_local) * denominator_rcp;
                    dL_dd += dL_doffset * root;
                    const float dL_droot = dot(dL_doffset, d);
                    const float droot_ddenominator = 1.0f / (2.0f * root);
                    const float droot_dnumerator = -droot_ddenominator;
                    dL_ddenominator += dL_droot * droot_ddenominator;
                    float dL_dnumerator = dL_droot * droot_dnumerator;
                    if constexpr (density_falloff == DensityFalloff::Epanechnikov) {
                        // q = numerator / denominator
                        dL_dnumerator += dL_dq * denominator_rcp;
                        dL_ddenominator -= dL_dq * q * denominator_rcp;
                    }
                    const float3 ddenominator_dd = 2.0f * d;
                    const float3 dnumerator_dm = 2.0f * m;
                    dL_dd += dL_ddenominator * ddenominator_dd;
                    dL_dm += dL_dnumerator * dnumerator_dm;

                    const float4 dL_dplane_x_local = make_float4(
                        -plane_y_local.w * dL_dm + cross(plane_y_local_normal, dL_dd),
                        dot(plane_y_local_normal, dL_dm)
                    );
                    const float4 dL_dplane_y_local = make_float4(
                        plane_x_local.w * dL_dm + cross(dL_dd, plane_x_local_normal),
                        -dot(plane_x_local_normal, dL_dm)
                    );
                    const float4 dL_dMT1 = dL_dplane_x_local;
                    const float4 dL_dMT2 = dL_dplane_y_local;
                    dL_dMT3 += -u * dL_dplane_x_local - v * dL_dplane_y_local;
                    dL_dMT1_accum += dL_dMT1;
                    dL_dMT2_accum += dL_dMT2;
                    dL_dMT3_accum += dL_dMT3;

                    // absolute position gradient: the view-space position only enters the last column of MT
                    if constexpr (abs_grad) dL_dposition_view_abs_accum += fabsf(make_float3(dL_dMT1.w, dL_dMT2.w, dL_dMT3.w));
                    if constexpr (confidence) dL_dconfidence_accum += blending_weight * grad_tau.w;
                    if constexpr (impact) {
                        const float4 color_grad_tail_common_structural_error = collected_impact[pixel_idx_in_tile].color_grad_tail_common_structural_error;
                        structural_error_accum += blending_weight * color_grad_tail_common_structural_error.w;
                        // impact alpha * |dC/dalpha| + 0.2 * w, with dC/dalpha = (dC/dtau) / (1 - alpha) and
                        // dC/dtau = (dC/ddensity) / delta for the core fragments with overlap
                        float dC_dtau_norm;
                        if (is_core) {
                            const float color_grad_norm_core = length(color_grad_core);
                            if constexpr (overlap) {
                                // epanechnikov: the slot holds dC/dP
                                const float length = density_falloff == DensityFalloff::Constant ? delta : effective_density<density_falloff>(1.0f, t0, t1, 0.0f, z_min, z_max, ray_direction_view_z_rcp) * delta;
                                dC_dtau_norm = length > 0.0f ? color_grad_norm_core / length : 0.0f;
                            }
                            else dC_dtau_norm = color_grad_norm_core;
                        }
                        else {
                            const float3 dC_dtau_tail = (make_float3(color_grad_tail_common_structural_error) + grad_color_weight_tail.w * color) * fragment_transmittance + make_float3(collected_impact[pixel_idx_in_tile].color_grad_tail_a);
                            dC_dtau_norm = length(dC_dtau_tail);
                        }
                        max_relocation_score = fmaxf(max_relocation_score, alpha / fmaxf(fragment_transmittance, config::epsilon) * dC_dtau_norm + 0.2f * blending_weight);
                    }
                }
            }

            // finally add the gradients using atomics
            if (current_fetch_idx < tile_range.y) {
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
                atomicAdd(&grad_density[primitive_idx], dL_ddensity_accum);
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

}
