#pragma once

#include "helper_math.h"
#include <cstdint>

namespace faster_htgs4d::densification {

    void compute_dead_mask(
        const float3* spatial_means,
        const float3* raw_spatial_scales,
        const float4* raw_left_isoclinic_rotations,
        const float4* raw_right_isoclinic_rotations,
        const float* raw_opacities,
        const float3* camera_centers,
        bool* dead_mask,
        const float raw_opacity_threshold,
        const float min_camera_distance,
        const int n_cameras,
        const int n_primitives,
        const cudaStream_t stream);

    void relocation_adjustment(
        const float* old_opacities,
        const float3* old_scales,
        const int64_t* n_samples_per_primitive,
        float* new_opacities,
        float3* new_scales,
        const int n_primitives,
        const cudaStream_t stream);

}
