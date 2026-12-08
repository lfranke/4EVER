#pragma once

#include "rasterization_config.h"
#include "kernel_utils.cuh"
#include "buffer_utils.h"
#include "helper_math.h"
#include "utils.h"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// blending kernels for render mode 1 (hybrid transparency): instances are processed in storage order without any sorting,
// the traits::n_core nearest high-alpha fragments per pixel are blended exactly and the rest order-independently;
// the backward pass uses per-pixel gradient info stored by the forward pass instead of replaying it
namespace faster_htgs4d::rasterization::kernels::hybrid {

    // confidence: also blends the per-Gaussian confidences into a map normalized by the pixel alpha
    template <RenderMode render_mode, bool confidence>
    __global__ void __launch_bounds__(ModeTraits<render_mode>::block_size_blend) blend_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float4* __restrict__ primitive_color_opacity,
        float* __restrict__ image,
        float* __restrict__ alphas,
        const float* __restrict__ confidences,
        float* __restrict__ confidence_map,
        uint* __restrict__ pixel_primitive_indices_core,
        float4* __restrict__ pixel_grad_info_core,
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
        static_assert(render_mode == RenderMode::HybridTransparency, "the order-independent blending is specific to render mode 1");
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

        // setup shared memory
        __shared__ uint collected_primitive_indices[traits::block_size_blend];
        __shared__ float4 collected_q0[traits::block_size_blend];
        __shared__ float4 collected_q1[traits::block_size_blend];
        __shared__ float4 collected_q2[traits::block_size_blend];
        __shared__ float3 collected_depth[traits::block_size_blend];
        __shared__ float3 collected_color[traits::block_size_blend];
        __shared__ float collected_opacity[traits::block_size_blend];
        __shared__ float collected_confidence[confidence ? traits::block_size_blend : 1];

        // initialize local storage
        float transmittance_tail = 1.0f;
        float4 premultiplied_color_alpha_tail = {0.0f, 0.0f, 0.0f, 0.0f};
        float premultiplied_confidence_tail = 0.0f;
        float4 color_alphas_core[traits::n_core];
        float depths_core[traits::n_core];
        uint primitive_indices_core[traits::n_core];
        float confidences_core[confidence ? traits::n_core : 1];
        #pragma unroll
        for (int i = 0; i < traits::n_core; ++i) {
            color_alphas_core[i] = {0.0f, 0.0f, 0.0f, 0.0f};
            depths_core[i] = __FLT_MAX__;
            primitive_indices_core[i] = __UINT32_MAX__;
            if constexpr (confidence) confidences_core[i] = 0.0f;
        }

        // collaborative loading and processing
        const uint2 tile_range = tile_instance_ranges[group_index.y * grid_width + group_index.x];
        for (int n_points_remaining = tile_range.y - tile_range.x, current_fetch_idx = tile_range.x + thread_rank; n_points_remaining > 0; n_points_remaining -= traits::block_size_blend, current_fetch_idx += traits::block_size_blend) {
            block.sync();
            if (current_fetch_idx < tile_range.y) {
                const uint primitive_idx = instance_primitive_indices[current_fetch_idx];
                collected_primitive_indices[thread_rank] = primitive_idx;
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
                collected_color[thread_rank] = make_float3(color_opacity);
                collected_opacity[thread_rank] = color_opacity.w;
                if constexpr (confidence) collected_confidence[thread_rank] = confidences[primitive_idx];
            }
            block.sync();
            if (inside) {
                const int current_batch_size = min(traits::block_size_blend, n_points_remaining);
                for (int j = 0; j < current_batch_size; ++j) {
                    // evaluate Gaussian
                    const float4 q1 = collected_q1[j];
                    const float exponent = fragment_exponent(collected_q0[j], q1, dx, dy);
                    if (!(exponent > 0.0f)) continue;
                    const float denominator_rcp = 1.0f / fragment_denominator(q1, collected_q2[j], dx, dy);
                    const float3 depth_coefficients = collected_depth[j];
                    float depth = fmaf(dx, depth_coefficients.y, fmaf(dy, depth_coefficients.z, depth_coefficients.x)) * denominator_rcp;
                    if (!(depth >= near_plane && depth <= far_plane)) continue;
                    const float alpha = fminf(config::min_alpha_threshold * exp2f(exponent * denominator_rcp), collected_opacity[j]);
                    if (!(alpha >= config::min_alpha_threshold)) continue;

                    // insert into sorted list of core fragments
                    float4 color_alpha = make_float4(collected_color[j], alpha);
                    float fragment_confidence = 0.0f;
                    if constexpr (confidence) fragment_confidence = collected_confidence[j];
                    if (depth < depths_core[traits::n_core - 1] && alpha >= config::min_alpha_threshold_core) {
                        uint primitive_idx = collected_primitive_indices[j];
                        #pragma unroll
                        for (int core_idx = 0; core_idx < traits::n_core; ++core_idx) {
                            if (depth < depths_core[core_idx]) {
                                swap(depth, depths_core[core_idx]);
                                swap(color_alpha, color_alphas_core[core_idx]);
                                swap(primitive_idx, primitive_indices_core[core_idx]);
                                if constexpr (confidence) swap(fragment_confidence, confidences_core[core_idx]);
                            }
                        }
                    }

                    // blend leftover fragment into tail if it is valid
                    if (depth == __FLT_MAX__) continue;
                    premultiplied_color_alpha_tail += make_float4(color_alpha.x * color_alpha.w, color_alpha.y * color_alpha.w, color_alpha.z * color_alpha.w, color_alpha.w);
                    if constexpr (confidence) premultiplied_confidence_tail += fragment_confidence * color_alpha.w;
                    transmittance_tail *= 1.0f - color_alpha.w;
                }
            }
        }
        if (inside) {
            const uint pixel_idx = width * pixel_coords.y + pixel_coords.x;
            const uint n_pixels = width * height;

            // blend core
            float3 color_core = make_float3(0.0f);
            float confidence_pixel = 0.0f;
            float transmittance_core = 1.0f;
            #pragma unroll
            for (int core_idx = 0; core_idx < traits::n_core; ++core_idx) {
                const float4 color_alpha = color_alphas_core[core_idx];
                color_core += transmittance_core * color_alpha.w * make_float3(color_alpha);
                if constexpr (confidence) confidence_pixel += transmittance_core * color_alpha.w * confidences_core[core_idx];
                transmittance_core *= 1.0f - color_alpha.w;
            }

            // add tail
            float3 color_pixel = color_core;
            float transmittance_pixel = transmittance_core;
            const float alpha_sum_tail_rcp = premultiplied_color_alpha_tail.w > 0.0f ? 1.0f / premultiplied_color_alpha_tail.w : 0.0f;
            if (premultiplied_color_alpha_tail.w > 0.0f) {
                const float3 color_tail = (1.0f - transmittance_tail) * alpha_sum_tail_rcp * make_float3(premultiplied_color_alpha_tail);
                color_pixel += transmittance_core * color_tail;
                if constexpr (confidence) confidence_pixel += transmittance_core * (1.0f - transmittance_tail) * alpha_sum_tail_rcp * premultiplied_confidence_tail;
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
            float3 color_pixel_after = color_pixel;
            transmittance_core = 1.0f;
            #pragma unroll
            for (int core_idx = 0; core_idx < traits::n_core; ++core_idx) {
                const uint primitive_idx = primitive_indices_core[core_idx];
                pixel_primitive_indices_core[core_idx * n_pixels + pixel_idx] = primitive_idx;
                if (primitive_idx == __UINT32_MAX__) continue;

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
        }
    }

    // confidence: gradients of the confidence map w.r.t. the confidences (none w.r.t. the geometry)
    // impact: per-Gaussian max relocation score (impact on the pixel color) and blending weight-weighted structural error sum;
    // the score treats the background as black, i.e., it is exact for black backgrounds and approximate otherwise
    template <RenderMode render_mode, bool abs_grad, bool confidence, bool impact>
    __global__ void __launch_bounds__(ModeTraits<render_mode>::block_size_blend) blend_backward_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float4* __restrict__ primitive_color_opacity,
        const float* __restrict__ grad_image,
        const float* __restrict__ grad_alphas,
        const float* __restrict__ grad_confidence_map,
        const float* __restrict__ alphas,
        const float* __restrict__ structural_error_map,
        const uint* __restrict__ pixel_primitive_indices_core,
        const float4* __restrict__ pixel_grad_info_core,
        const float* __restrict__ pixel_grad_info_tail,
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
        const float focal_x_rcp,
        const float focal_y_rcp,
        const float offset_x,
        const float offset_y,
        const float near_plane,
        const float far_plane)
    {
        using traits = ModeTraits<render_mode>;
        static_assert(render_mode == RenderMode::HybridTransparency, "the order-independent blending is specific to render mode 1");
        auto block = cg::this_thread_block();
        const dim3 group_index = block.group_index();
        const dim3 thread_index = block.thread_index();
        const uint thread_rank = block.thread_rank();
        const float u_center = (__uint2float_rn(group_index.x * traits::tile_width) + 0.5f * (traits::tile_width - 1)) * focal_x_rcp + offset_x;
        const float v_center = (__uint2float_rn(group_index.y * traits::tile_height) + 0.5f * (traits::tile_height - 1)) * focal_y_rcp + offset_y;

        // setup shared memory (the gradient info of the core fragments is loaded on demand)
        struct CollectedPixel {
            float4 grad_color_weight_tail; // gradient of the pixel color, full tail weight
            float4 grad_alpha; // common and 1 / (1 - alpha) terms of the tail, gradient from alpha, confidence gradient
        };
        // per-pixel parts of d pixel color / d alpha for the relocation score; the 1 / (1 - alpha) terms are added per fragment
        struct CollectedImpact { float4 dcolor_dalpha_tail_common_structural_error, dcolor_dalpha_tail_a; };
        __shared__ uint collected_primitive_indices_core[traits::n_core * traits::block_size_blend];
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
            const int base_idx = thread_rank * traits::n_core;
            #pragma unroll
            for (int core_idx = 0; core_idx < traits::n_core; ++core_idx) {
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
            collected_pixel[thread_rank].grad_alpha = make_float4(
                -full_weight_tail * alpha_sum_tail_rcp * color_tail_dot_grad_pixel,
                weight_tail * transmittance_tail * color_tail_dot_grad_pixel,
                grad_alphas[pixel_idx] * (1.0f - alpha_pixel),
                grad_confidence
            );

            if constexpr (impact) {
                collected_impact[thread_rank].dcolor_dalpha_tail_common_structural_error = make_float4(-full_weight_tail * alpha_sum_tail_rcp * color_tail, structural_error_map[pixel_idx]);
                collected_impact[thread_rank].dcolor_dalpha_tail_a = make_float4(weight_tail * transmittance_tail * color_tail, 0.0f);
            }
        }

        block.sync();

        // every thread accumulates gradients for one Gaussian at a time
        const uint2 start_pixel_coords = make_uint2(group_index.x * traits::tile_width, group_index.y * traits::tile_height);
        const uint2 tile_range = tile_instance_ranges[group_index.y * grid_width + group_index.x];
        for (uint current_fetch_idx = tile_range.x + thread_rank; current_fetch_idx < tile_range.y; current_fetch_idx += traits::block_size_blend) {
            // load Gaussian data
            const uint primitive_idx = instance_primitive_indices[current_fetch_idx];
            const float4 color_opacity = primitive_color_opacity[primitive_idx];
            const float3 color = make_float3(color_opacity);
            const float opacity = color_opacity.w;
            float4 q0, q1, q2;
            float3 depth_coefficients;
            float position_gradient_x[5], position_gradient_y[5];
            {
                const float4 MT1 = primitive_MT1[primitive_idx];
                const float4 MT2 = primitive_MT2[primitive_idx];
                const float4 MT3 = primitive_MT3[primitive_idx];
                setup_fragment_quadratics(MT1, MT2, MT3, opacity, u_center, v_center, focal_x_rcp, focal_y_rcp, q0, q1, q2);
                depth_coefficients = setup_fragment_depth(MT1, MT2, MT3, u_center, v_center, focal_x_rcp, focal_y_rcp, q1, q2);
                if constexpr (abs_grad) setup_fragment_position_gradients(MT1, MT2, MT3, u_center, v_center, focal_x_rcp, focal_y_rcp, position_gradient_x, position_gradient_y);
            }

            // initialize accumulators
            float dL_dexponent_accum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float dL_ddenominator_accum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float dL_dopacity_accum = 0.0f;
            float3 dL_dcolor_accum = {0.0f, 0.0f, 0.0f};
            float3 dL_dposition_view_abs_accum = {0.0f, 0.0f, 0.0f};
            float dL_dconfidence_accum = 0.0f;
            float max_relocation_score = 0.0f;
            float structural_error_accum = 0.0f;
            bool contributed = false;

            // iterate over all pixels in the tile
            for (uint pixel_idx_in_tile = 0u; pixel_idx_in_tile < traits::block_size_blend; ++pixel_idx_in_tile) {
                const uint2 tile_coords = make_uint2(pixel_idx_in_tile % traits::tile_width, pixel_idx_in_tile / traits::tile_width);
                const uint2 pixel_coords = make_uint2(start_pixel_coords.x + tile_coords.x, start_pixel_coords.y + tile_coords.y);
                const bool inside = pixel_coords.x < width && pixel_coords.y < height;
                if (inside) {
                    const float dx = __uint2float_rn(tile_coords.x) - 0.5f * (traits::tile_width - 1);
                    const float dy = __uint2float_rn(tile_coords.y) - 0.5f * (traits::tile_height - 1);
                    const float exponent = fragment_exponent(q0, q1, dx, dy);
                    if (!(exponent > 0.0f)) continue;
                    const float denominator_rcp = 1.0f / fragment_denominator(q1, q2, dx, dy);
                    const float depth = fmaf(dx, depth_coefficients.y, fmaf(dy, depth_coefficients.z, depth_coefficients.x)) * denominator_rcp;
                    if (!(depth >= near_plane && depth <= far_plane)) continue;
                    const float exponent_normalized = exponent * denominator_rcp;
                    const float alpha = fminf(config::min_alpha_threshold * exp2f(exponent_normalized), opacity);
                    if (!(alpha >= config::min_alpha_threshold)) continue;
                    contributed = true;

                    // figure out if fragment is in core or tail (the margin covers rounding differences to the forward pass)
                    int core_idx = -1;
                    if (alpha >= 0.99f * config::min_alpha_threshold_core) {
                        #pragma unroll
                        for (int i = 0; i < traits::n_core; ++i) {
                            if (primitive_idx == collected_primitive_indices_core[pixel_idx_in_tile * traits::n_core + i]) core_idx = i;
                        }
                    }
                    const bool is_core = core_idx >= 0;

                    // blending weight and derivative of the pixel color w.r.t. alpha: core fragments from the per-slot buffer
                    // precomputed by the forward pass, tail fragments from the per-pixel tail info
                    const float4 grad_color_weight_tail = collected_pixel[pixel_idx_in_tile].grad_color_weight_tail;
                    const float3 grad_color_pixel = make_float3(grad_color_weight_tail);
                    const float4 grad_alpha = collected_pixel[pixel_idx_in_tile].grad_alpha;
                    const float one_minus_alpha_rcp = 1.0f / fmaxf(1.0f - alpha, config::one_minus_alpha_eps);
                    float blending_weight, dL_dalpha_from_color;
                    float3 dcolor_dalpha_core;
                    if (is_core) {
                        const float4 grad_info_core = pixel_grad_info_core[core_idx * n_pixels + width * pixel_coords.y + pixel_coords.x];
                        blending_weight = grad_info_core.w;
                        dcolor_dalpha_core = make_float3(grad_info_core);
                        dL_dalpha_from_color = dot(dcolor_dalpha_core, grad_color_pixel);
                    }
                    else {
                        blending_weight = grad_color_weight_tail.w * alpha;
                        dL_dalpha_from_color = grad_alpha.x + grad_color_weight_tail.w * dot(color, grad_color_pixel) + grad_alpha.y * one_minus_alpha_rcp;
                    }

                    // color gradient
                    dL_dcolor_accum += blending_weight * grad_color_pixel;

                    // alpha gradient
                    const float dL_dalpha = dL_dalpha_from_color + grad_alpha.z * one_minus_alpha_rcp;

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
                        const float u = __uint2float_rn(pixel_coords.x) * focal_x_rcp + offset_x;
                        const float v = __uint2float_rn(pixel_coords.y) * focal_y_rcp + offset_y;
                        const float px = fmaf(dx, fmaf(dy, position_gradient_x[3], position_gradient_x[1]), fmaf(dy, fmaf(dy, position_gradient_x[4], position_gradient_x[2]), position_gradient_x[0]));
                        const float py = fmaf(dx, fmaf(dx, position_gradient_y[3], fmaf(dy, position_gradient_y[4], position_gradient_y[1])), fmaf(dy, position_gradient_y[2], position_gradient_y[0]));
                        dL_dposition_view_abs_accum += fabsf(dL_dexponent) * fabsf(make_float3(px, py, u * px - v * py));
                    }

                    // confidence gradient (none for the geometry)
                    if constexpr (confidence) dL_dconfidence_accum += blending_weight * grad_alpha.w;

                    // impact: color change of the pixel without this Gaussian plus 0.2 times its blending weight
                    if constexpr (impact) {
                        const float4 dcolor_dalpha_tail_common_structural_error = collected_impact[pixel_idx_in_tile].dcolor_dalpha_tail_common_structural_error;
                        structural_error_accum += blending_weight * dcolor_dalpha_tail_common_structural_error.w;
                        const float3 dcolor_pixel_dalpha = is_core
                            ? dcolor_dalpha_core
                            : make_float3(dcolor_dalpha_tail_common_structural_error) + grad_color_weight_tail.w * color +
                              make_float3(collected_impact[pixel_idx_in_tile].dcolor_dalpha_tail_a) * one_minus_alpha_rcp;
                        max_relocation_score = fmaxf(max_relocation_score, alpha * length(dcolor_pixel_dalpha) + 0.2f * blending_weight);
                    }
                }
            }

            // finally add the gradients using atomics
            if (contributed) {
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

}
