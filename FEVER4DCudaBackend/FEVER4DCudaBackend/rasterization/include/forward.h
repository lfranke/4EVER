#pragma once

#include "appearance_params.h"
#include "buffer_utils.h"
#include "rasterization_config.h"
#include "helper_math.h"
#include <tiny-cuda-nn/rtc_kernel.h>
#include <functional>
#include <tuple>

namespace fever4d::rasterization {

    // returns (n_instances, n_buckets, instance_primitive_indices_selector); n_buckets is 0 for the pure hybrid transparency render modes
    std::tuple<int, int, int> forward(
        std::function<char* (size_t)> resize_primitive_buffers,
        std::function<char* (size_t)> resize_tile_buffers,
        std::function<char* (size_t)> resize_instance_buffers,
        std::function<char* (size_t)> resize_blend_buffers,
        tcnn::CudaRtcKernel* rtc_preprocess,
        const float3* spatial_means,
        const float* temporal_means,
        const float3* spatial_scales,
        const float* temporal_scales,
        const float4* left_isoclinic_rotations,
        const float4* right_isoclinic_rotations,
        const float* opacities,
        const AppearanceInputs& appearance,
        const float* confidences,
        const float4* w2c,
        const float3* cam_position,
        float* image,
        float* alpha,
        float* distortion,
        float* color_variance,                     // per-pixel variance of the sampled color (nullptr -> disabled)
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
        const float distortion_s_scale,
        const bool distortion_normalize,
        const RenderMode render_mode,
        const DensityFalloff density_falloff,
        const bool render_base,
        const cudaStream_t stream);

    template <typename KeyT>
    void diff_rasterize(
        std::function<char* (size_t)>& resize_instance_buffers,
        std::function<char* (size_t)>& resize_blend_buffers,
        PrimitiveBuffers& primitive_buffers,
        TileBuffers& tile_buffers,
        const dim3& grid,
        const dim3& block,
        float* image,
        float* alpha,
        float* distortion,
        float* color_variance,
        const float* confidences,
        float* confidence_map,
        const cudaStream_t stream,
        const int n_primitives_to_process,
        const int n_instances,
        const int n_tiles,
        const int end_bit,
        const int width,
        const int height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane,
        const float distortion_s_scale,
        const bool distortion_normalize,
        const RenderMode render_mode,
        const DensityFalloff density_falloff,
        int& n_buckets,
        int& instance_primitive_indices_selector);

}
