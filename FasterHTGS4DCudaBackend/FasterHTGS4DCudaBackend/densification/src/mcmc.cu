#include "mcmc.h"
#include "kernels_mcmc.cuh"
#include "densification_config.h"
#include "utils.h"
#include "helper_math.h"
#include <cstdint>

void faster_htgs4d::densification::compute_dead_mask(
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
    const cudaStream_t stream)
{
    kernels::mcmc::dead_mask_cu<<<div_round_up(n_primitives, config::block_size_dead_mask), config::block_size_dead_mask, 0, stream>>>(
        spatial_means,
        raw_spatial_scales,
        raw_left_isoclinic_rotations,
        raw_right_isoclinic_rotations,
        raw_opacities,
        camera_centers,
        dead_mask,
        raw_opacity_threshold,
        min_camera_distance,
        n_cameras,
        n_primitives
    );
    CHECK_CUDA(config::debug, "compute_dead_mask")
}

void faster_htgs4d::densification::relocation_adjustment(
    const float* old_opacities,
    const float3* old_scales,
    const int64_t* n_samples_per_primitive,
    float* new_opacities,
    float3* new_scales,
    const int n_primitives,
    const cudaStream_t stream)
{
    kernels::mcmc::init_relocation_coefficients();
    kernels::mcmc::relocation_cu<<<div_round_up(n_primitives, config::block_size_relocation), config::block_size_relocation, 0, stream>>>(
        old_opacities,
        old_scales,
        n_samples_per_primitive,
        new_opacities,
        new_scales,
        n_primitives
    );
    CHECK_CUDA(config::debug, "relocation_adjustment")
}
