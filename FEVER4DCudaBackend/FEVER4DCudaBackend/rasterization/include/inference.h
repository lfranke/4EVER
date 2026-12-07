#pragma once

#include "appearance_params.h"
#include "buffer_utils.h"
#include "rasterization_config.h"
#include "helper_math.h"
#include <tiny-cuda-nn/rtc_kernel.h>
#include <functional>

namespace fever4d::rasterization {

    void inference(
        std::function<char* (size_t)> resize_primitive_buffers,
        std::function<char* (size_t)> resize_tile_buffers,
        std::function<char* (size_t)> resize_instance_buffers,
        tcnn::CudaRtcKernel* rtc_preprocess,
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
        const float* confidences,
        float3* primitive_motion,
        const float3* bg_color,
        float* image,
        float* alpha,
        float* image_core,
        float* alpha_core,
        float* image_tail,
        float* alpha_tail,
        float* depth,
        float* speed,
        float* flow,
        float* confidence_map,
        const int n_primitives,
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
        const DensityFalloff density_falloff,
        const bool render_base,
        const bool render_extras,
        const bool to_chw,
        const bool clamp_output,
        const cudaStream_t stream);

    template <typename KeyT>
    void rasterize(
        std::function<char* (size_t)>& resize_instance_buffers,
        PrimitiveBuffers& primitive_buffers,
        uint2* tile_instance_ranges,
        const dim3& grid,
        const dim3& block,
        const float* confidences,
        const float3* primitive_motion,
        const float3* bg_color,
        float* image,
        float* alpha,
        float* image_core,
        float* alpha_core,
        float* image_tail,
        float* alpha_tail,
        float* depth,
        float* speed,
        float* flow,
        float* confidence_map,
        const cudaStream_t stream,
        const int n_primitives_to_process,
        const int n_instances,
        const int end_bit,
        const int width,
        const int height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane,
        const RenderMode render_mode,
        const DensityFalloff density_falloff,
        const bool render_extras,
        const bool to_chw,
        const bool clamp_output);

}
