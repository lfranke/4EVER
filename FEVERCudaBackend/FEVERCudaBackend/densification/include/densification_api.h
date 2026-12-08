#pragma once

#include <torch/extension.h>

namespace fever::densification {

    void
    add_noise_wrapper(
        const torch::Tensor& raw_scales,
        const torch::Tensor& raw_rotations,
        const torch::Tensor& raw_opacities,
        torch::Tensor& means,
        const float current_lr);

}
