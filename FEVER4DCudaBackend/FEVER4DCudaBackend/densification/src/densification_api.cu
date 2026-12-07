#include "densification_api.h"
#include "mcmc.h"
#include "densification_config.h"
#include "helper_math.h"
#include "torch_utils.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

torch::Tensor
fever4d::densification::dead_mask_wrapper(
    const torch::Tensor& spatial_means,
    const torch::Tensor& raw_spatial_scales,
    const torch::Tensor& raw_left_isoclinic_rotations,
    const torch::Tensor& raw_right_isoclinic_rotations,
    const torch::Tensor& raw_opacities,
    const torch::Tensor& camera_centers,
    const float raw_opacity_threshold,
    const float min_camera_distance)
{
    const at::cuda::CUDAGuard device_guard(spatial_means.device());

    const int n_primitives = spatial_means.size(0);
    const int n_cameras = camera_centers.size(0);
    torch::Tensor dead_mask = torch::empty({n_primitives}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));

    compute_dead_mask(
        reinterpret_cast<float3*>(spatial_means.contiguous().data_ptr<float>()),
        reinterpret_cast<float3*>(raw_spatial_scales.contiguous().data_ptr<float>()),
        reinterpret_cast<float4*>(raw_left_isoclinic_rotations.contiguous().data_ptr<float>()),
        reinterpret_cast<float4*>(raw_right_isoclinic_rotations.contiguous().data_ptr<float>()),
        raw_opacities.contiguous().data_ptr<float>(),
        reinterpret_cast<float3*>(camera_centers.contiguous().data_ptr<float>()),
        dead_mask.data_ptr<bool>(),
        raw_opacity_threshold,
        min_camera_distance,
        n_cameras,
        n_primitives,
        at::cuda::getCurrentCUDAStream()
    );

    return dead_mask;
}
