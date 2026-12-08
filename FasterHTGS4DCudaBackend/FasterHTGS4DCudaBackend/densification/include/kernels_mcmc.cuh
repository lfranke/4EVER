#pragma once

#include "densification_config.h"
#include "helper_math.h"
#include <cfloat>
#include <cstdint>

namespace faster_htgs4d::densification::kernels::mcmc {

    __global__ void dead_mask_cu(
        const float3* __restrict__ spatial_means,
        const float3* __restrict__ raw_spatial_scales,
        const float4* __restrict__ raw_left_isoclinic_rotations,
        const float4* __restrict__ raw_right_isoclinic_rotations,
        const float* __restrict__ raw_opacities,
        const float3* __restrict__ camera_centers,
        bool* __restrict__ dead_mask,
        const float raw_opacity_threshold,
        const float min_camera_distance,
        const uint n_cameras,
        const uint n_primitives)
    {
        const uint primitive_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (primitive_idx >= n_primitives) return;

        bool dead = raw_opacities[primitive_idx] <= raw_opacity_threshold;
        const float4 left_rotation = raw_left_isoclinic_rotations[primitive_idx];
        dead |= dot(left_rotation, left_rotation) < 1e-8f;
        const float4 right_rotation = raw_right_isoclinic_rotations[primitive_idx];
        dead |= dot(right_rotation, right_rotation) < 1e-8f;
        if (!dead && n_cameras > 0) {
            const float3 raw_scale = raw_spatial_scales[primitive_idx];
            const float extent = config::truncation_sigma * expf(fmaxf(raw_scale.x, fmaxf(raw_scale.y, raw_scale.z)));
            const float3 spatial_mean = spatial_means[primitive_idx];
            float min_distance_sq = INFINITY;
            for (uint camera_idx = 0; camera_idx < n_cameras; camera_idx++) {
                const float3 offset = spatial_mean - camera_centers[camera_idx];
                min_distance_sq = fminf(min_distance_sq, dot(offset, offset));
            }
            dead = sqrtf(min_distance_sq) - extent < min_camera_distance;
        }
        dead_mask[primitive_idx] = dead;
    }

    // precompute coefficients for Eq. (9) of 3DGS-MCMC paper
    __constant__ float c_relocation_coefficients[config::mcmc_max_n_samples * config::mcmc_max_n_samples];
    bool relocation_coefficients_initialized = false;
    void init_relocation_coefficients() {
        if (relocation_coefficients_initialized) return;  // only copy once
        float relocation_coefficients[config::mcmc_max_n_samples * config::mcmc_max_n_samples] = {};
        for (int n = 0; n < config::mcmc_max_n_samples; n++) {
            double binom = 1.0f;
            double sign = 1.0f;
            for (int k = 0; k <= n; k++, sign = -sign) {
                const double coefficient = binom * sign * rsqrt(static_cast<double>(k + 1));
                relocation_coefficients[n * config::mcmc_max_n_samples + k] = static_cast<float>(coefficient);
                binom *= static_cast<double>(n - k) / static_cast<double>(k + 1);
            }
        }
        cudaMemcpyToSymbol(c_relocation_coefficients, relocation_coefficients, sizeof(relocation_coefficients));
        relocation_coefficients_initialized = true;
    }

    __global__ void relocation_cu(
        const float* __restrict__ old_opacities,
        const float3* __restrict__ old_scales,
        const int64_t* __restrict__ n_samples_per_primitive,
        float* __restrict__ new_opacities,
        float3* __restrict__ new_scales,
        const uint n_primitives)
    {
        const uint primitive_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (primitive_idx >= n_primitives) return;

        const float old_opacity = fminf(old_opacities[primitive_idx], 1.0f - FLT_EPSILON);
        const float3 old_scale = old_scales[primitive_idx];
        const int n_samples = clamp(static_cast<int>(n_samples_per_primitive[primitive_idx]), 1, config::mcmc_max_n_samples);

        // compute new opacity
        const float new_opacity = 1.0f - powf(1.0f - old_opacity, 1.0f / static_cast<float>(n_samples));
        new_opacities[primitive_idx] = new_opacity;
        // compute new scale
        float denominator = 0.0f;
        for (int n = 0; n < n_samples; n++) {
            float new_opacity_power = new_opacity;
            for (int k = 0; k <= n; k++, new_opacity_power *= new_opacity) {
                denominator += c_relocation_coefficients[n * config::mcmc_max_n_samples + k] * new_opacity_power;
            }
        }
        const float scaling_factor = old_opacity / denominator;
        const float3 new_scale = scaling_factor * old_scale;
        new_scales[primitive_idx] = new_scale;
    }

}
