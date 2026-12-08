#include "mcmc.h"
#include "kernels_mcmc.cuh"
#include "densification_config.h"
#include "utils.h"
#include "helper_math.h"
#include <cstdint>

void fever::densification::add_noise(
    const float3* raw_scales,
    const float4* raw_rotations,
    const float* raw_opacities,
    float3* means,
    const int n_primitives,
    const float current_lr,
    const uint64_t seed,
    const uint64_t offset,
    const cudaStream_t stream)
{
    kernels::mcmc::add_noise_cu<<<div_round_up(n_primitives, config::block_size_add_noise), config::block_size_add_noise, 0, stream>>>(
        raw_scales,
        raw_rotations,
        raw_opacities,
        means,
        n_primitives,
        current_lr,
        seed,
        offset
    );
    CHECK_CUDA(config::debug, "add_noise")
}
