#pragma once

#include "appearance_params.h"
#include "rasterization_config.h"
#include "helper_math.h"
#include <tiny-cuda-nn/rtc_kernel.h>
#include <functional>

namespace faster_htgs4d::rasterization {

    void backward(
        tcnn::CudaRtcKernel* rtc_preprocess_backward,
        const float* grad_image,
        const float* grad_alpha,
        const float* grad_confidence_map,
        const float* image,
        const float* alpha,
        const float* structural_error_map,
        const float3* spatial_means,
        const float* temporal_means,
        const float3* spatial_scales,
        const float* temporal_scales,
        const float4* left_isoclinic_rotations,
        const float4* right_isoclinic_rotations,
        const float* opacities,
        const AppearanceInputs& appearance,
        const float4* w2c,
        const float3* cam_position,
        char* primitive_buffers_blob,
        char* tile_buffers_blob,
        char* instance_buffers_blob,
        char* blend_buffers_blob,
        float4* grad_MT1,
        float4* grad_MT2,
        float4* grad_MT3,
        float* grad_color_helper,
        float3* grad_spatial_means,
        float* grad_temporal_means,
        float3* grad_spatial_scales,
        float* grad_temporal_scales,
        float4* grad_left_isoclinic_rotations,
        float4* grad_right_isoclinic_rotations,
        float* grad_opacities,
        const AppearanceGradients& grad_appearance,
        float* grad_confidences,
        float* densification_info,
        float3* grad_position_view_abs,
        float* relocation_scores,
        float* structural_errors,
        const int n_primitives,
        const int n_instances,
        const int n_buckets,
        const int instance_primitive_indices_selector,
        const int backward_shmem_bytes,
        const int appearance_degree,
        const int width,
        const int height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane,
        const bool proper_antialiasing,
        const float timestamp,
        const RenderMode render_mode,
        const bool render_base,
        const cudaStream_t stream);

}
