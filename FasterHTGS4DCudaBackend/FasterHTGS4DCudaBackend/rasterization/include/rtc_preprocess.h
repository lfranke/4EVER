#pragma once

#include "appearance_params.h"
#include "buffer_utils.h"
#include "rasterization_config.h"
#include "utils.h"
#include <tiny-cuda-nn/rtc_kernel.h>

namespace faster_htgs4d::rasterization {

    inline void launch_rtc_preprocess(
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
        PrimitiveBuffers& primitive_buffers,
        float3* primitive_motion,
        const int n_primitives,
        const int appearance_degree,
        const dim3& grid,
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
        const bool render_base,
        const cudaStream_t stream)
    {
        rtc_preprocess->launch(
            div_round_up(n_primitives, config::block_size_preprocess), config::block_size_preprocess, 0, stream,
            spatial_means,
            temporal_means,
            spatial_scales,
            temporal_scales,
            left_isoclinic_rotations,
            right_isoclinic_rotations,
            opacities,
            appearance,
            w2c,
            cam_position,
            primitive_buffers.depth_keys.Current(),
            primitive_buffers.primitive_indices.Current(),
            primitive_buffers.n_touched_tiles,
            primitive_buffers.screen_bounds,
            primitive_buffers.center_shifted,
            primitive_buffers.conic_rho_cutoff,
            primitive_buffers.cov3d,
            primitive_buffers.mean3d,
            primitive_motion,
            primitive_buffers.MT1,
            primitive_buffers.MT2,
            primitive_buffers.MT3,
            primitive_buffers.color_opacity,
            primitive_buffers.counters,
            n_primitives,
            appearance_degree,
            grid.x,
            grid.y,
            static_cast<float>(width),
            static_cast<float>(height),
            focal_x,
            focal_y,
            center_x,
            center_y,
            near_plane,
            far_plane,
            proper_antialiasing,
            timestamp,
            render_base
        );
    }

}
