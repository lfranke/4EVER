// note: this header is compiled in two environments: included by the aot-compiled kernels, and
// spliced verbatim into the jit-compiled preprocess kernel source (see appearance.cu), which
// nvrtc compiles with c++14; it must therefore avoid host-only includes outside the guard below
// and c++17 syntax (helper_math.h is spliced before it)
#ifndef __CUDACC_RTC__
#pragma once
#include "helper_math.h"
#endif

namespace faster_htgs4d { namespace rasterization {

    // based on https://github.com/r4dl/StopThePop-Rasterization/blob/d8cad09919ff49b11be3d693d1e71fa792f559bb/cuda_rasterizer/stopthepop/stopthepop_common.cuh#L131
    template <int tile_width, int tile_height>
    __device__ inline bool will_primitive_contribute(
        const float2& center,
        const float3& conic,
        const uint tile_x,
        const uint tile_y,
        const float rho_cutoff)
    {
        const float2 rect_min = make_float2(static_cast<float>(tile_x * tile_width), static_cast<float>(tile_y * tile_height));
        const float2 rect_max = make_float2(static_cast<float>((tile_x + 1) * tile_width - 1), static_cast<float>((tile_y + 1) * tile_height - 1));

        const float x_min_diff = rect_min.x - center.x;
        const float x_left = static_cast<float>(x_min_diff >= 0.0f);
        const float not_in_x_range = x_left + static_cast<float>(center.x > rect_max.x);

        const float y_min_diff = rect_min.y - center.y;
        const float y_above = static_cast<float>(y_min_diff >= 0.0f);
        const float not_in_y_range = y_above + static_cast<float>(center.y > rect_max.y);

        // let's hope the compiler optimizes this properly
        if (not_in_y_range + not_in_x_range == 0.0f) return true;
        else {
            const float2 closest_corner = make_float2(
                lerpf(rect_max.x, rect_min.x, x_left),
                lerpf(rect_max.y, rect_min.y, y_above)
            );

            const float2 diff = center - closest_corner;

            const float2 d = make_float2(
                copysignf(static_cast<float>(tile_width - 1), x_min_diff),
                copysignf(static_cast<float>(tile_height - 1), y_min_diff)
            );

            const float2 t = make_float2(
                not_in_y_range * __saturatef((d.x * conic.x * diff.x + d.x * conic.y * diff.y) / (d.x * conic.x * d.x)),
                not_in_x_range * __saturatef((d.y * conic.y * diff.x + d.y * conic.z * diff.y) / (d.y * conic.z * d.y))
            );

            const float2 max_contribution_point = closest_corner + t * d;
            const float2 delta = center - max_contribution_point;
            const float max_rho = conic.x * delta.x * delta.x + conic.z * delta.y * delta.y + 2.0f * conic.y * delta.x * delta.y;
            return max_rho <= rho_cutoff;
        }
    }

}}
