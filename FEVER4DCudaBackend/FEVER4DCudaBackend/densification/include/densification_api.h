#pragma once

#include <torch/extension.h>

namespace fever4d::densification {

    torch::Tensor
    dead_mask_wrapper(
        const torch::Tensor& spatial_means,
        const torch::Tensor& raw_spatial_scales,
        const torch::Tensor& raw_left_isoclinic_rotations,
        const torch::Tensor& raw_right_isoclinic_rotations,
        const torch::Tensor& raw_opacities,
        const torch::Tensor& camera_centers,
        const float raw_opacity_threshold,
        const float min_camera_distance);

}
