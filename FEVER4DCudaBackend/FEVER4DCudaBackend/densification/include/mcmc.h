#pragma once

#include "helper_math.h"

namespace fever4d::densification {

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

}
