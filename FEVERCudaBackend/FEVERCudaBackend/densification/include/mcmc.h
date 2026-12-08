#pragma once

#include "helper_math.h"
#include <cstdint>

namespace fever::densification {

    void add_noise(
        const float3* raw_scales,
        const float4* raw_rotations,
        const float* raw_opacities,
        float3* means,
        const int n_primitives,
        const float current_lr,
        const uint64_t seed,
        const uint64_t offset,
        const cudaStream_t stream);

}
