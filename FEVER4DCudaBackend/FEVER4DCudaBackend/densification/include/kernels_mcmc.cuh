#pragma once

#include "densification_config.h"
#include "helper_math.h"

namespace fever4d::densification::kernels::mcmc {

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
            // largest spatial scale
            const float3 raw_scale = raw_spatial_scales[primitive_idx];
            const float max_raw_scale = fmaxf(raw_scale.x, fmaxf(raw_scale.y, raw_scale.z));
            const float extent = expf(max_raw_scale);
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

}
