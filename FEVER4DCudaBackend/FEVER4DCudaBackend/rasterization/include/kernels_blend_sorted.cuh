#pragma once

#include "rasterization_config.h"
#include "kernel_utils.cuh"
#include "core_utils.cuh"
#include "buffer_utils.h"
#include "helper_math.h"
#include "utils.h"
#include <cub/cub.cuh>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// blending kernels for the globally depth-sorted render modes (0: global sort w/o overlap, 3: hybrid transparency w/
// overlap and global sort for tail); the backward pass replays the forward pass
// from per-bucket checkpoints (https://github.com/humansensinglab/taming-3dgs)
namespace fever4d::rasterization::kernels::sorted {

    // n_core = 0: plain sorted blending (render mode 0); n_core > 0: the n_core nearest fragments per pixel form an
    // overlap-exact core and the remaining fragments are blended as sorted tail (render modes 3 and 4); with confidence,
    // the per-primitive confidences are blended with the same weights and normalized by the pixel alpha; with variance,
    // the per-pixel color variance among the hit primitives, M - |C|^2 / alpha, is rendered for the color variance loss,
    // where the second moment M counts the core as one fragment of its mean color (|C_core|^2 / A_core)
    template <RenderMode render_mode, DensityFalloff density_falloff, bool confidence, bool variance>
    __global__ void __launch_bounds__(ModeTraits<render_mode>::block_size_blend) blend_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ tile_buckets_offset,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float4* __restrict__ primitive_color_density,
        const float* __restrict__ primitive_confidences,
        float* __restrict__ image,
        float* __restrict__ alphas,
        float* __restrict__ distortion,            // per-pixel mip-NeRF 360 distortion over the core (nullptr -> disabled)
        float* __restrict__ color_variance,        // variance only
        float* __restrict__ confidence_map,
        uint* __restrict__ tile_max_n_processed,
        uint* __restrict__ tile_n_processed,
        uint* __restrict__ tile_n_covered,
        uint* __restrict__ pixel_instance_indices_core,
        float4* __restrict__ pixel_grad_info_core_density_color,
        float3* __restrict__ pixel_grad_info_core_t0,
        float3* __restrict__ pixel_grad_info_core_t1,
        float4* __restrict__ pixel_grad_info_core_distortion,  // per-fragment d dist / d {density, t0, t1} (nullptr -> disabled)
        float* __restrict__ pixel_grad_info_core_second_moment,  // per-fragment d second moment / d density (variance only)
        float3* __restrict__ pixel_core_mean_color,  // per-pixel C_core / A_core (variance only)
        float* __restrict__ pixel_second_moment,  // per-pixel second moment (variance only)
        uint* __restrict__ bucket_tile_index,
        float4* __restrict__ bucket_color_transmittance,
        float* __restrict__ bucket_second_moment,  // variance only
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
        const float far_plane,
        const float distortion_s_scale,
        const bool distortion_normalize)
    {
        using traits = ModeTraits<render_mode>;
        static_assert(traits::global_sort, "the bucket-based blending requires globally sorted instances");
        constexpr int n_core = traits::n_core;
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
        const float ray_direction_view_z_rcp = sqrtf(u * u + v * v + 1.0f);
        const float tile_center_x = __uint2float_rn(group_index.x * traits::tile_width) + 0.5f * (traits::tile_width - 1);
        const float tile_center_y = __uint2float_rn(group_index.y * traits::tile_height) + 0.5f * (traits::tile_height - 1);
        const float u_center = tile_center_x * focal_x_rcp + offset_x;
        const float v_center = tile_center_y * focal_y_rcp + offset_y;
        const float dx = pixel_x - tile_center_x;
        const float dy = pixel_y - tile_center_y;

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
        __shared__ FragmentPolynomials collected_polynomials[traits::block_size_blend];
        __shared__ float3 collected_color[traits::block_size_blend];
        __shared__ float collected_density[traits::block_size_blend]; // (log-)density
        __shared__ float collected_confidence[confidence ? traits::block_size_blend : 1];

        // initialize local storage for core computation
        constexpr int n_core_storage = n_core > 0 ? n_core : 1;
        float t0s_core[n_core_storage];
        uint instance_indices_core[n_core_storage];
        int n_valid_core = 0;
        #pragma unroll
        for (int i = 0; i < n_core; ++i) {
            t0s_core[i] = __FLT_MAX__;
            instance_indices_core[i] = __UINT32_MAX__;
        }

        // core selection pass (compiled out for plain sorted blending)
        if constexpr (n_core > 0) {
            // collaborative loading and processing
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
                if (inside) {
                    const int current_batch_size = min(traits::block_size_blend, n_points_remaining);
                    const uint batch_base = tile_range.x + static_cast<uint>(n_points_total - n_points_remaining);
                    for (int j = 0; j < current_batch_size; ++j) {
                        // evaluate primitive
                        float z_min, z_max, q;
                        if (!intersect_primitive(collected_polynomials[j], dx, dy, z_min, z_max, q)) continue;
                        if (z_max <= near_plane || z_min >= far_plane) continue;
                        float t0 = fmaxf(z_min, near_plane) * ray_direction_view_z_rcp;
                        float t1 = fminf(z_max, far_plane) * ray_direction_view_z_rcp;
                        if (t1 - t0 < 0.0f) continue; // should never happen in practice
                        if (t0 >= t0s_core[n_core - 1]) continue;

                        // insert into sorted list of core fragments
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
        }

        // gather t0, t1, color, and density of final core fragments from MT (epanechnikov: peak density, chord center and
        // reciprocal half length)
        float3 colors_core[n_core_storage];
        float t1s_core[n_core_storage];
        float densities_core[n_core_storage];
        float centers_core[n_core_storage];
        float half_length_rcps_core[n_core_storage];
        uint clipped_near_core = 0u, clipped_far_core = 0u; // epanechnikov only
        #pragma unroll
        for (int core_idx = 0; core_idx < n_core; ++core_idx) {
            if (instance_indices_core[core_idx] == __UINT32_MAX__) {
                colors_core[core_idx] = {0.0f, 0.0f, 0.0f};
                t1s_core[core_idx] = __FLT_MAX__;
                densities_core[core_idx] = 0.0f;
                centers_core[core_idx] = 0.0f;
                half_length_rcps_core[core_idx] = 1.0f;
                continue;
            }
            const uint primitive_idx = instance_primitive_indices[instance_indices_core[core_idx]];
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
                clipped_near_core |= static_cast<uint>(z_min < near_plane) << core_idx;
                clipped_far_core |= static_cast<uint>(z_max > far_plane) << core_idx;
            }
        }

        // store the t0-ordered core instance indices for the backward pass, then re-sort the list in place by instance
        // index (with the slot packed into the low bits) so the tail pass can skip core fragments with a single comparison
        if (inside) {
            #pragma unroll
            for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                pixel_instance_indices_core[core_idx * n_pixels + pixel_idx] = instance_indices_core[core_idx];
            }
        }
        if constexpr (n_core > 0) {
            #pragma unroll
            for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                if (instance_indices_core[core_idx] != __UINT32_MAX__) instance_indices_core[core_idx] = (instance_indices_core[core_idx] << 4) | core_idx;
            }
            sort_core_instance_indices<n_core>(instance_indices_core);
        }

        n_valid_core = min(n_core, n_valid_core);

        float3 color_core = make_float3(0.0f);
        float transmittance_core = 1.0f;
        const bool compute_distortion = distortion != nullptr;
        float dist_accum = 0.0f, dist_W = 0.0f, dist_WC = 0.0f;
        constexpr int n_events_storage = 2 * n_core_storage;
        float intersections[n_events_storage];
        unsigned char intersection_core_indices[n_events_storage]; // requires config::n_core_fragments <= 128
        if constexpr (n_core > 0) {
            if (inside) {
                core::sort_intersections(t0s_core, t1s_core, intersections, intersection_core_indices);
                // blend core (with the distortion Pass A)
                if constexpr (density_falloff == DensityFalloff::Constant) {
                    color_core = core::blend(
                        intersections, intersection_core_indices, n_valid_core,
                        colors_core, densities_core,
                        transmittance_core,
                        compute_distortion, distortion_s_scale, dist_accum, dist_W, dist_WC
                    );
                }
                else {
                    color_core = core::blend_epanechnikov(
                        intersections, intersection_core_indices, n_valid_core,
                        colors_core, densities_core, centers_core, half_length_rcps_core,
                        transmittance_core,
                        compute_distortion, distortion_s_scale, dist_accum, dist_W, dist_WC
                    );
                }
            }
        }

        // initialize local storage for tail computation (it runs until the last core fragment to record the core slots)
        float3 color_pixel = color_core;
        float transmittance_pixel = transmittance_core;
        const float alpha_core = 1.0f - transmittance_core;
        float second_moment_pixel = alpha_core > 0.0f ? dot(color_core, color_core) / alpha_core : 0.0f;
        float confidence_pixel = 0.0f;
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
                collected_polynomials[thread_rank] = setup_fragment_polynomials(
                    primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx],
                    u_center, v_center, focal_x_rcp, focal_y_rcp
                );
                const float4 color_density = primitive_color_density[primitive_idx];
                collected_color[thread_rank] = make_float3(color_density);
                collected_density[thread_rank] = color_density.w;
                if constexpr (confidence) collected_confidence[thread_rank] = primitive_confidences[primitive_idx];
            }
            block.sync();
            const int current_batch_size = min(traits::block_size_blend, n_points_remaining);
            const uint batch_base = tile_range.x + static_cast<uint>(n_points_total - n_points_remaining);
            for (int j = 0; !(done && core_done) && j < current_batch_size; ++j) {
                // store current color and transmittance (and the core info of the previous bucket) every 32 primitives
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
                    if constexpr (variance) bucket_second_moment[bucket_offset * traits::block_size_blend + thread_rank] = second_moment_pixel;
                    bucket_offset++;
                }

                // track the number of processed primitives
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

                // evaluate primitive
                float z_min, z_max, q;
                if (!intersect_primitive(collected_polynomials[j], dx, dy, z_min, z_max, q)) continue;
                if (z_max <= near_plane || z_min >= far_plane) continue;
                const float t0 = fmaxf(z_min, near_plane) * ray_direction_view_z_rcp;
                const float t1 = fminf(z_max, far_plane) * ray_direction_view_z_rcp;
                if (t1 - t0 < 0.0f) continue; // should never happen in practice

                // blend fragment into pixel color
                const float density = effective_density<density_falloff>(collected_density[j], t0, t1, q, z_min, z_max, ray_direction_view_z_rcp);
                const float alpha = one_minus_exp(density * (t1 - t0));
                color_pixel += transmittance_pixel * alpha * collected_color[j];
                if constexpr (variance) second_moment_pixel += transmittance_pixel * alpha * dot(collected_color[j], collected_color[j]);
                if constexpr (confidence) confidence_pixel += transmittance_pixel * alpha * collected_confidence[j];

                // update transmittance
                transmittance_pixel *= 1.0f - alpha;

                // update the number of used primitives
                n_processed_and_used = n_processed;

                // early stopping
                if (transmittance_pixel < config::transmittance_threshold) done = true;
            }
        }

        if (inside) {
            if constexpr (n_core > 0) {
                // segment optical depths and end densities, shared by the epanechnikov color and distortion gradients
                float D_segments[n_events_storage - 1], rho_t0_segments[n_events_storage - 1], rho_t1_segments[n_events_storage - 1];
                // re-run core blending for gradient computation
                if constexpr (density_falloff == DensityFalloff::Constant) {
                    core::precompute_gradients<variance>(
                        intersections, intersection_core_indices, n_valid_core,
                        t0s_core, t1s_core, colors_core, densities_core,
                        color_pixel,
                        pixel_grad_info_core_density_color, pixel_grad_info_core_t0, pixel_grad_info_core_t1,
                        n_pixels, pixel_idx,
                        color_core, alpha_core, second_moment_pixel, pixel_grad_info_core_second_moment
                    );
                }
                else {
                    core::precompute_gradients_epanechnikov<variance>(
                        intersections, intersection_core_indices, n_valid_core,
                        t0s_core, t1s_core, colors_core, densities_core, centers_core, half_length_rcps_core,
                        clipped_near_core, clipped_far_core, ray_direction_view_z_rcp,
                        color_pixel,
                        pixel_grad_info_core_density_color, pixel_grad_info_core_t0, pixel_grad_info_core_t1,
                        D_segments, rho_t0_segments, rho_t1_segments,
                        n_pixels, pixel_idx,
                        color_core, alpha_core, second_moment_pixel, pixel_grad_info_core_second_moment
                    );
                }
                if constexpr (variance) pixel_core_mean_color[pixel_idx] = alpha_core > 0.0f ? color_core / alpha_core : make_float3(0.0f);

                // the core blending weight of each fragment is its precomputed color gradient; the core is read back from the
                // stored buffers instead of being kept in registers through the tail pass
                if constexpr (confidence) {
                    #pragma unroll
                    for (int core_idx = 0; core_idx < n_core; ++core_idx) {
                        if (t0s_core[core_idx] == __FLT_MAX__) continue; // empty slot
                        const uint primitive_idx = instance_primitive_indices[pixel_instance_indices_core[core_idx * n_pixels + pixel_idx]];
                        confidence_pixel += pixel_grad_info_core_density_color[n_pixels * core_idx + pixel_idx].w * primitive_confidences[primitive_idx];
                    }
                }

                // distortion gradient precompute (Passes B and C)
                if (compute_distortion && pixel_grad_info_core_distortion != nullptr) {
                    if constexpr (density_falloff == DensityFalloff::Constant) {
                        core::precompute_distortion_gradients(
                            intersections, intersection_core_indices, n_valid_core,
                            t0s_core, t1s_core, densities_core,
                            distortion_s_scale, distortion_normalize, dist_accum, dist_W, dist_WC,
                            pixel_grad_info_core_distortion,
                            n_pixels, pixel_idx
                        );
                    }
                    else {
                        core::precompute_distortion_gradients_epanechnikov(
                            intersections, intersection_core_indices, n_valid_core,
                            t0s_core, densities_core, centers_core, half_length_rcps_core,
                            clipped_near_core, clipped_far_core, ray_direction_view_z_rcp,
                            D_segments, rho_t0_segments, rho_t1_segments,
                            distortion_s_scale, distortion_normalize, dist_accum, dist_W, dist_WC,
                            pixel_grad_info_core_distortion,
                            n_pixels, pixel_idx
                        );
                    }
                }
            }

            // store results
            image[pixel_idx] = color_pixel.x;
            image[n_pixels + pixel_idx] = color_pixel.y;
            image[2 * n_pixels + pixel_idx] = color_pixel.z;
            const float alpha_pixel = 1.0f - transmittance_pixel;
            alphas[pixel_idx] = alpha_pixel;
            if constexpr (variance) {
                color_variance[pixel_idx] = alpha_pixel > 0.0f ? second_moment_pixel - dot(color_pixel, color_pixel) / alpha_pixel : 0.0f;
                pixel_second_moment[pixel_idx] = second_moment_pixel;
            }
            if constexpr (confidence) confidence_map[pixel_idx] = alpha_pixel > 0.0f ? confidence_pixel / alpha_pixel : 0.0f;
            if (compute_distortion) {
                float dist_out = dist_accum;
                if (distortion_normalize) {
                    const float W_clamped = fmaxf(dist_W, distortion_w_eps);
                    dist_out /= W_clamped * W_clamped;
                }
                distortion[pixel_idx] = dist_out;
            }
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
        // max reduce the number of processed primitives per tile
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
    // core fragments (render modes 3 and 4) take their gradients from the per-slot buffers precomputed by the forward pass
    // confidence: gradients of the confidence map w.r.t. the confidences (none w.r.t. the geometry)
    // impact: per-primitive max relocation score (impact on the pixel color) and blending weight-weighted structural error sum;
    // the score treats the background as black, i.e., it is exact for black backgrounds and approximate otherwise
    // variance: gradient of the color variance loss, which reaches colors and densities only (grad_density_shielded)
    template <RenderMode render_mode, DensityFalloff density_falloff, bool abs_grad, bool confidence, bool impact, bool variance>
    __global__ void blend_backward_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ tile_bucket_offsets,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float4* __restrict__ primitive_color_density,
        const float* __restrict__ grad_image,
        const float* __restrict__ grad_alphas,
        const float* __restrict__ grad_distortion,  // per-pixel dL/d(distortion map) (nullptr -> disabled)
        const float* __restrict__ grad_confidence_map,
        const float* __restrict__ grad_color_variance,  // per-pixel dL/d(color variance map) (variance only)
        const float* __restrict__ image,
        const float* __restrict__ alphas,
        const float* __restrict__ structural_error_map,
        const uint* __restrict__ tile_max_n_processed,
        const uint* __restrict__ tile_n_processed,
        const uint* __restrict__ tile_n_covered,
        const float4* __restrict__ pixel_grad_info_core_density_color,
        const float3* __restrict__ pixel_grad_info_core_t0,
        const float3* __restrict__ pixel_grad_info_core_t1,
        const float4* __restrict__ pixel_grad_info_core_distortion,  // per-fragment d dist / d {density, t0, t1} (nullptr -> disabled)
        const float* __restrict__ pixel_grad_info_core_second_moment,  // per-fragment d second moment / d density (variance only)
        const float3* __restrict__ pixel_core_mean_color,  // per-pixel C_core / A_core (variance only)
        const float* __restrict__ pixel_second_moment,  // per-pixel second moment (variance only)
        const uint* __restrict__ bucket_tile_index,
        const float4* __restrict__ bucket_color_transmittance,
        const float* __restrict__ bucket_second_moment,  // variance only
        const uint* __restrict__ bucket_core_mask,
        const uint4* __restrict__ bucket_core_slots,
        float4* __restrict__ grad_MT1,
        float4* __restrict__ grad_MT2,
        float4* __restrict__ grad_MT3,
        float* __restrict__ grad_density,
        float* __restrict__ grad_density_shielded,  // variance only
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
        const float tile_center_x = __uint2float_rn(start_pixel_coords.x) + 0.5f * (traits::tile_width - 1);
        const float tile_center_y = __uint2float_rn(start_pixel_coords.y) + 0.5f * (traits::tile_height - 1);
        const float u_center = tile_center_x * focal_x_rcp + offset_x;
        const float v_center = tile_center_y * focal_y_rcp + offset_y;

        // load primitive data
        uint primitive_idx = 0;
        FragmentPolynomials polynomials;
        float position_gradient_x[5], position_gradient_y[5];
        float density = 0.0f;
        float3 color = {0.0f, 0.0f, 0.0f};
        if (valid_primitive) {
            primitive_idx = instance_primitive_indices[instance_idx];
            const float4 MT1 = primitive_MT1[primitive_idx];
            const float4 MT2 = primitive_MT2[primitive_idx];
            const float4 MT3 = primitive_MT3[primitive_idx];
            polynomials = setup_fragment_polynomials(MT1, MT2, MT3, u_center, v_center, focal_x_rcp, focal_y_rcp);
            if constexpr (abs_grad) setup_fragment_position_gradients(MT1, MT2, MT3, u_center, v_center, focal_x_rcp, focal_y_rcp, position_gradient_x, position_gradient_y);
            const float4 color_density = primitive_color_density[primitive_idx];
            color = make_float3(color_density);
            density = color_density.w;
        }

        // helpers
        const uint n_pixels = width * height;
        const float half_focal_x = 0.5f / focal_x_rcp;
        const float half_focal_y = 0.5f / focal_y_rcp;

        // gradient accumulation
        float dL_ds_accum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float dL_ddenominator_accum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float dL_ddepth_accum[3] = {0.0f, 0.0f, 0.0f};
        float dL_ddet_accum = 0.0f;
        float dL_ddensity_accum = 0.0f;
        float dL_ddensity_shielded_accum = 0.0f;
        float3 dL_dcolor_accum = {0.0f, 0.0f, 0.0f};
        float3 dL_dposition_view_abs_accum = {0.0f, 0.0f, 0.0f};
        float dL_dconfidence_accum = 0.0f;
        float max_relocation_score = 0.0f;
        float structural_error_accum = 0.0f;

        // replayed state, passed through the warp
        float3 color_pixel_after;
        float transmittance;
        float second_moment_pixel_after;

        bucket_color_transmittance += bucket_idx * traits::block_size_blend;
        if constexpr (variance) bucket_second_moment += bucket_idx * traits::block_size_blend;
        __shared__ float4 collected_color_pixel_after_transmittance[32];
        __shared__ float collected_second_moment_pixel_after[variance ? 32 : 1];
        // per-pixel values that stay constant during the replay: a lane handles a pixel up to 31 iterations after its
        // group of 32 was loaded, so the two most recent groups are kept
        __shared__ uint collected_last_contributor[64];
        __shared__ uint collected_n_covered[n_core > 0 ? 64 : 1];
        __shared__ float4 collected_grad_info_pixel[64];
        __shared__ float2 collected_extras_pixel[confidence || impact ? 64 : 1]; // normalized confidence gradient, structural error
        __shared__ float4 collected_grad_info_pixel_shielded[variance ? 64 : 1];
        __shared__ float collected_grad_second_moment_pixel[variance ? 64 : 1];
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
                    const uint collected_idx = local_idx % 64;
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
                        if constexpr (n_core > 0) collected_n_covered[collected_idx] = tile_n_covered[pixel_idx];
                        if constexpr (variance) {
                            // d variance / d {pixel color, alpha} of M - |C|^2 / alpha
                            const float grad_variance = grad_color_variance[pixel_idx];
                            const float alpha_pixel_rcp = alpha_pixel > 0.0f ? 1.0f / alpha_pixel : 0.0f;
                            collected_grad_info_pixel_shielded[collected_idx] = make_float4(
                                -2.0f * grad_variance * alpha_pixel_rcp * color_pixel,
                                grad_variance * dot(color_pixel, color_pixel) * alpha_pixel_rcp * alpha_pixel_rcp * (1.0f - alpha_pixel)
                            );
                            collected_grad_second_moment_pixel[collected_idx] = grad_variance;
                            collected_second_moment_pixel_after[lane_idx] = pixel_second_moment[pixel_idx] - bucket_second_moment[local_idx];
                        }
                        if constexpr (confidence) extras.x = alpha_pixel > 0.0f ? grad_confidence_map[pixel_idx] / alpha_pixel : 0.0f;
                        if constexpr (impact) extras.y = structural_error_map[pixel_idx];
                    }
                    if constexpr (confidence || impact) collected_extras_pixel[collected_idx] = extras;
                    collected_color_pixel_after_transmittance[lane_idx] = make_float4(
                        color_pixel - make_float3(color_transmittance),
                        color_transmittance.w
                    );
                    collected_grad_info_pixel[collected_idx] = make_float4(
                        grad_color_pixel,
                        grad_alpha_pixel * (1.0f - alpha_pixel)
                    );
                    collected_last_contributor[collected_idx] = tile_n_processed[pixel_idx];
                }
                warp.sync();
            }

            if (i > 0) {
                color_pixel_after.x = warp.shfl_up(color_pixel_after.x, 1);
                color_pixel_after.y = warp.shfl_up(color_pixel_after.y, 1);
                color_pixel_after.z = warp.shfl_up(color_pixel_after.z, 1);
                transmittance = warp.shfl_up(transmittance, 1);
                if constexpr (variance) second_moment_pixel_after = warp.shfl_up(second_moment_pixel_after, 1);
            }

            // which pixel index should this thread deal with?
            const int idx = i - static_cast<int>(lane_idx);
            const uint2 pixel_coords = {start_pixel_coords.x + idx % traits::tile_width, start_pixel_coords.y + idx / traits::tile_width};
            const bool valid_pixel = pixel_coords.x < width && pixel_coords.y < height;

            // leader thread loads values from shared memory into registers
            if (valid_primitive && valid_pixel && lane_idx == 0 && idx < traits::block_size_blend) {
                const int current_shmem_index = i % 32;
                const float4 color_pixel_after_transmittance = collected_color_pixel_after_transmittance[current_shmem_index];
                color_pixel_after = make_float3(color_pixel_after_transmittance);
                transmittance = color_pixel_after_transmittance.w;
                if constexpr (variance) second_moment_pixel_after = collected_second_moment_pixel_after[current_shmem_index];
            }

            if (!valid_primitive || !valid_pixel || idx < 0 || idx >= traits::block_size_blend) continue;
            // replay core fragments up to the last instance the pixel visited, tail fragments up to the last contributor
            bool is_core = false;
            uint core_slot = 0;
            const uint pixel_idx = width * pixel_coords.y + pixel_coords.x;
            const int collected_idx = idx % 64;
            if constexpr (n_core > 0) {
                if (tile_primitive_idx >= collected_n_covered[collected_idx]) continue;
                is_core = (collected_core_mask[idx] >> lane_idx) & 1u;
                const uint4 slots = collected_core_slots[idx];
                const uint word = lane_idx < 8 ? slots.x : lane_idx < 16 ? slots.y : lane_idx < 24 ? slots.z : slots.w;
                core_slot = (word >> (4 * (lane_idx % 8))) & 0xFu;
            }
            if (!is_core && tile_primitive_idx >= collected_last_contributor[collected_idx]) continue;

            const float pixel_x = __uint2float_rn(pixel_coords.x);
            const float pixel_y = __uint2float_rn(pixel_coords.y);
            const float u = pixel_x * focal_x_rcp + offset_x;
            const float v = pixel_y * focal_y_rcp + offset_y;
            const float ray_direction_view_z_rcp = sqrtf(u * u + v * v + 1.0f);
            const float dx = pixel_x - tile_center_x;
            const float dy = pixel_y - tile_center_y;
            float z_min, z_max, q, denominator_rcp, root, root_rcp;
            if (!intersect_primitive(polynomials, dx, dy, z_min, z_max, q, denominator_rcp, root, root_rcp)) continue;
            if (z_max <= near_plane || z_min >= far_plane) continue;
            const bool clip_near = z_min < near_plane;
            const bool clip_far = z_max > far_plane;
            const float t0 = (clip_near ? near_plane : z_min) * ray_direction_view_z_rcp;
            const float t1 = (clip_far ? far_plane : z_max) * ray_direction_view_z_rcp;
            const float delta = t1 - t0;
            if (delta < 0.0f) continue; // should never happen in practice
            const float alpha = one_minus_exp(effective_density<density_falloff>(density, t0, t1, q, z_min, z_max, ray_direction_view_z_rcp) * delta);
            const float4 grad_info_pixel = collected_grad_info_pixel[collected_idx];
            const float3 grad_color_pixel = make_float3(grad_info_pixel);
            const float grad_alpha_common = grad_info_pixel.w;
            float3 grad_color_pixel_shielded;
            float grad_alpha_common_shielded, grad_second_moment_pixel;
            if constexpr (variance) {
                const float4 grad_info_pixel_shielded = collected_grad_info_pixel_shielded[collected_idx];
                grad_color_pixel_shielded = make_float3(grad_info_pixel_shielded);
                grad_alpha_common_shielded = grad_info_pixel_shielded.w;
                grad_second_moment_pixel = collected_grad_second_moment_pixel[collected_idx];
            }

            // color, density, and t0/t1 gradients: core fragments from the precomputed per-slot gradients (the alpha path
            // is added here), tail fragments from the replayed blending; dC_dtau_norm feeds the impact score
            float blending_weight, dL_ddensity, dL_dt0, dL_dt1, dC_dtau_norm = 0.0f, dL_ddensity_shielded = 0.0f;
            float dL_dq = 0.0f, dL_dz_min_falloff = 0.0f, dL_dz_max_falloff = 0.0f; // epanechnikov only
            float3 dL_dcolor;
            if constexpr (n_core > 0) {
                if (is_core) {
                    const uint slot_idx = core_slot * n_pixels + pixel_idx;
                    const float4 grad_density_color = pixel_grad_info_core_density_color[slot_idx];
                    blending_weight = grad_density_color.w;
                    dL_dcolor = blending_weight * grad_color_pixel;
                    // the core enters the second moment as one fragment of its mean color
                    if constexpr (variance) dL_dcolor += blending_weight * (grad_color_pixel_shielded + 2.0f * grad_second_moment_pixel * pixel_core_mean_color[pixel_idx]);
                    if constexpr (density_falloff == DensityFalloff::Constant) {
                        dL_ddensity = dot(make_float3(grad_density_color), grad_color_pixel) + grad_alpha_common * delta;
                        dL_dt0 = dot(pixel_grad_info_core_t0[slot_idx], grad_color_pixel) - grad_alpha_common * density;
                        dL_dt1 = dot(pixel_grad_info_core_t1[slot_idx], grad_color_pixel) + grad_alpha_common * density;
                        if (pixel_grad_info_core_distortion != nullptr) {
                            const float grad_distortion_pixel = grad_distortion[pixel_idx];
                            const float4 grad_distortion_fragment = pixel_grad_info_core_distortion[slot_idx];
                            dL_ddensity += grad_distortion_pixel * grad_distortion_fragment.x;
                            dL_dt0 += grad_distortion_pixel * grad_distortion_fragment.y;
                            dL_dt1 += grad_distortion_pixel * grad_distortion_fragment.z;
                        }
                        if constexpr (variance) dL_ddensity_shielded = dot(make_float3(grad_density_color), grad_color_pixel_shielded) + grad_alpha_common_shielded * delta + grad_second_moment_pixel * pixel_grad_info_core_second_moment[slot_idx];
                        if constexpr (impact) dC_dtau_norm = delta > 0.0f ? length(make_float3(grad_density_color)) / delta : 0.0f;  // dC/dtau = (dC/ddensity) / delta
                    }
                    else {
                        // the slots hold d C / d {P = density (1 - q), z_min, z_max}
                        const float4 dtau = epanechnikov_optical_depth_backward(density, t0, t1, q, z_min, z_max, ray_direction_view_z_rcp);
                        float dL_dP = dot(make_float3(grad_density_color), grad_color_pixel);
                        dL_dz_min_falloff = dot(pixel_grad_info_core_t0[slot_idx], grad_color_pixel) + grad_alpha_common * dtau.z;
                        dL_dz_max_falloff = dot(pixel_grad_info_core_t1[slot_idx], grad_color_pixel) + grad_alpha_common * dtau.w;
                        if (pixel_grad_info_core_distortion != nullptr) {
                            const float grad_distortion_pixel = grad_distortion[pixel_idx];
                            const float4 grad_distortion_fragment = pixel_grad_info_core_distortion[slot_idx];
                            dL_dP += grad_distortion_pixel * grad_distortion_fragment.x;
                            dL_dz_min_falloff += grad_distortion_pixel * grad_distortion_fragment.y;
                            dL_dz_max_falloff += grad_distortion_pixel * grad_distortion_fragment.z;
                        }
                        dL_ddensity = dL_dP * (1.0f - q) + grad_alpha_common * dtau.x;
                        dL_dq = -dL_dP * density + grad_alpha_common * dtau.y;
                        dL_dt0 = 0.0f;
                        dL_dt1 = 0.0f;
                        if constexpr (variance) dL_ddensity_shielded = (dot(make_float3(grad_density_color), grad_color_pixel_shielded) + grad_second_moment_pixel * pixel_grad_info_core_second_moment[slot_idx]) * (1.0f - q) + grad_alpha_common_shielded * dtau.x;
                        if constexpr (impact) dC_dtau_norm = dtau.x > 0.0f ? length(make_float3(grad_density_color)) * (1.0f - q) / dtau.x : 0.0f;  // dC/dtau = (dC/dP) / (dtau/dP)
                    }
                }
            }
            if (!is_core) {
                blending_weight = transmittance * alpha;
                dL_dcolor = blending_weight * grad_color_pixel;
                color_pixel_after -= blending_weight * color;
                transmittance *= 1.0f - alpha;
                const float dL_dalpha_helper = dot(transmittance * color - color_pixel_after, grad_color_pixel) + grad_alpha_common;
                float dtau_ddensity = delta;
                if constexpr (density_falloff == DensityFalloff::Constant) {
                    dL_dt0 = -dL_dalpha_helper * density;
                    dL_dt1 = dL_dalpha_helper * density;
                }
                else {
                    const float4 dtau = epanechnikov_optical_depth_backward(density, t0, t1, q, z_min, z_max, ray_direction_view_z_rcp);
                    dtau_ddensity = dtau.x;
                    dL_dq = dL_dalpha_helper * dtau.y;
                    dL_dz_min_falloff = dL_dalpha_helper * dtau.z;
                    dL_dz_max_falloff = dL_dalpha_helper * dtau.w;
                    dL_dt0 = 0.0f;
                    dL_dt1 = 0.0f;
                }
                dL_ddensity = dL_dalpha_helper * dtau_ddensity;
                if constexpr (variance) {
                    const float color_sq = dot(color, color);
                    dL_dcolor += blending_weight * (grad_color_pixel_shielded + 2.0f * grad_second_moment_pixel * color);
                    second_moment_pixel_after -= blending_weight * color_sq;
                    dL_ddensity_shielded = (dot(transmittance * color - color_pixel_after, grad_color_pixel_shielded) + grad_alpha_common_shielded
                        + (transmittance * color_sq - second_moment_pixel_after) * grad_second_moment_pixel) * dtau_ddensity;
                }
                if constexpr (impact) dC_dtau_norm = length(transmittance * color - color_pixel_after);
            }
            dL_dcolor_accum += dL_dcolor;
            dL_ddensity_accum += dL_ddensity;
            if constexpr (variance) dL_ddensity_shielded_accum += dL_ddensity_shielded;

            // MT gradient
            float dL_dz_min = clip_near ? 0.0f : dL_dt0 * ray_direction_view_z_rcp;
            float dL_dz_max = clip_far ? 0.0f : dL_dt1 * ray_direction_view_z_rcp;
            if constexpr (density_falloff == DensityFalloff::Epanechnikov) {
                dL_dz_min += dL_dz_min_falloff;
                dL_dz_max += dL_dz_max_falloff;
            }
            // gradients w.r.t. the values of the fragment polynomials
            const float dL_dz_diff = (dL_dz_max - dL_dz_min) * denominator_rcp;
            const float dL_ddepth = (dL_dz_min + dL_dz_max) * denominator_rcp;
            float dL_ds = 0.5f * dL_dz_diff * polynomials.det * root_rcp;
            float dL_ddenominator = -(dL_dz_min * z_min + dL_dz_max * z_max) * denominator_rcp;
            if constexpr (density_falloff == DensityFalloff::Epanechnikov) {
                // q = 1 - s / denominator
                dL_ds -= dL_dq * denominator_rcp;
                dL_ddenominator += dL_dq * (1.0f - q) * denominator_rcp;
            }
            const float monomials[6] = {1.0f, dx, dy, dx * dx, dx * dy, dy * dy};
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                dL_ds_accum[j] += dL_ds * monomials[j];
                dL_ddenominator_accum[j] += dL_ddenominator * monomials[j];
            }
            #pragma unroll
            for (int j = 0; j < 3; ++j) dL_ddepth_accum[j] += dL_ddepth * monomials[j];
            dL_ddet_accum += dL_dz_diff * root;

            // absolute position gradient: the view-space position only enters the last column of MT
            if constexpr (abs_grad) {
                const float px = fmaf(dx, fmaf(dy, position_gradient_x[3], position_gradient_x[1]), fmaf(dy, fmaf(dy, position_gradient_x[4], position_gradient_x[2]), position_gradient_x[0]));
                const float py = fmaf(dx, fmaf(dx, position_gradient_y[3], fmaf(dy, position_gradient_y[4], position_gradient_y[1])), fmaf(dy, position_gradient_y[2], position_gradient_y[0]));
                // the depth numerator adds half the derivative of the denominator w.r.t. the ray (u, v)
                const float ddenominator_ddx = fmaf(2.0f * dx, polynomials.denominator[3], fmaf(dy, polynomials.denominator[4], polynomials.denominator[1]));
                const float ddenominator_ddy = fmaf(2.0f * dy, polynomials.denominator[5], fmaf(dx, polynomials.denominator[4], polynomials.denominator[2]));
                const float dL_dMT1_w = dL_ddepth * half_focal_x * ddenominator_ddx - 2.0f * dL_ds * px;
                const float dL_dMT2_w = dL_ddepth * half_focal_y * ddenominator_ddy + 2.0f * dL_ds * py;
                const float dL_dMT3_w = dL_dz_min + dL_dz_max - u * dL_dMT1_w - v * dL_dMT2_w;
                dL_dposition_view_abs_accum += fabsf(make_float3(dL_dMT1_w, dL_dMT2_w, dL_dMT3_w));
            }
            if constexpr (confidence) dL_dconfidence_accum += blending_weight * collected_extras_pixel[collected_idx].x;
            if constexpr (impact) {
                structural_error_accum += blending_weight * collected_extras_pixel[collected_idx].y;
                // impact alpha * |dC/dalpha| + 0.2 * w, with dC/dalpha = (dC/dtau) / (1 - alpha)
                max_relocation_score = fmaxf(max_relocation_score, alpha / fmaxf(1.0f - alpha, config::epsilon) * dC_dtau_norm + 0.2f * blending_weight);
            }
        }

        // finally add the gradients using atomics
        if (valid_primitive) {
            // chain rule from the fragment polynomials to MT
            float4 dL_dMT1_accum, dL_dMT2_accum, dL_dMT3_accum;
            fragment_polynomials_backward(
                primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx],
                u_center, v_center, focal_x_rcp, focal_y_rcp,
                dL_ds_accum, dL_ddenominator_accum, dL_ddepth_accum, dL_ddet_accum,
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
            atomicAdd(&grad_density[primitive_idx], dL_ddensity_accum);
            if constexpr (variance) atomicAdd(&grad_density_shielded[primitive_idx], dL_ddensity_shielded_accum);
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
