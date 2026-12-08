// shared helpers for the jit-compiled preprocess kernels; concatenated into the rtc source by
// appearance.cu (see assemble_rtc_source for the assembly order) after helper_math.h and appearance_params.h,
// so it must stay self-contained: no project includes, no cooperative_groups, only nvrtc built-ins
//
// tokens defined by the preamble generated in appearance.cu:
//   JIT_GLOBAL_SORT: whether the render mode compacts the visible primitives for the global depth sort (modes 0, 3, 4)
//   JIT_APPEARANCE_MODEL: 0 = precomputed colors, 1 = spherical harmonics, 2 = spherical voronoi, 3 = nasg, 4 = nasgabor, 5 = neural (residual mlp), 6 = spherical beta
//   JIT_BASE_ACTIVATION: 0 = none, 1 = exp (exp(3x))
//   JIT_RESIDUAL_ACTIVATION: 0 = none, 1 = tanh, 2 = softplus (beta=10)
//   JIT_COLOR_ACTIVATION: 0 = none, 1 = relu, 2 = softplus (beta=10), 3 = sigmoid (sigmoid(4x)), 4 = hardsigmoid (clamp(x + 0.5, 0, 1)), 5 = satexp (1 - exp(-x))
//   JIT_DIRECTION_GRADIENT: whether the color backward propagates through the view direction
//   JIT_SH_REST_BASES, the neural tokens JIT_N_INPUT_DIMS, JIT_N_FEATURE_DIMS, JIT_BASE_INPUT,
//   JIT_N_FREQUENCIES, JIT_CTX_BYTES, JIT_LOSS_SCALE, JIT_SH_DEGREE_MASK, JIT_NASG_N_LOBES, JIT_NASGABOR_N_LOBES, JIT_SV_N_SITES, and JIT_SB_N_LOBES
// the fever::config constants (tile size of the render mode) are emitted into the preamble from rasterization_config.h

// compiler builtins the static kernels used, not provided by nvrtc
#ifndef __FLT_MAX__
#define __FLT_MAX__ 3.402823466e+38f
#endif
#ifndef __UINT32_MAX__
#define __UINT32_MAX__ 0xffffffffu
#endif

namespace fever {

    using rasterization::AppearanceInputs;
    using rasterization::AppearanceGradients;
    using rasterization::will_primitive_contribute;

    struct mat3x3 {
        float m11, m12, m13;
        float m21, m22, m23;
        float m31, m32, m33;
    };

    __device__ inline float norm_rcp(const float3& v) { return rsqrtf(fmaxf(dot(v, v), 1e-24f)); }
    // the single-argument normalize is helper_math's (found via argument-dependent lookup), bit-exact with the former static kernels
    __device__ inline float3 normalize(const float3& v, float& v_norm_rcp) { v_norm_rcp = norm_rcp(v); return v_norm_rcp * v; }
    __device__ inline float sigmoid(const float x) { return 1.0f / (1.0f + ::expf(-x)); }
    __device__ inline float sigmoid_grad(const float y) { return y - y * y; }
    __device__ inline float relu(const float x) { return fmaxf(x, 0.0f); }
    __device__ inline float relu_grad(const float y) { return y > 0.0f ? 1.0f : 0.0f; }
    __device__ inline float softplus(const float x, const float beta) { return (relu(beta * x) + log1pf(::expf(-fabsf(beta * x)))) / beta; }
    __device__ inline float softplus_grad(const float y, const float beta) { return -expm1f(-beta * y); }
    __device__ inline float hard_sigmoid(const float x) { return clamp(x / 6.0f + 0.5f, 0.0f, 1.0f); }
    __device__ inline float hard_sigmoid_grad(const float y) { return (y > 0.0f && y < 1.0f) ? (1.0f / 6.0f) : 0.0f; }
    __device__ inline float satexp(const float x) { return -expm1f(-x); }
    __device__ inline float satexp_grad(const float y) { return 1.0f - y; }

    // base term entering the color activation (JIT_BASE_ACTIVATION: 0 = none, the 0-centered
    // pre-activation color, 1 = exp: the non-negative log-parametrized intensity exp(3x))
    __device__ inline float base_activation(const float x) {
        switch (JIT_BASE_ACTIVATION) {
            case 0: return x;
            case 1: return ::expf(3.0f * x);
            default: __trap();
        }
        return x;
    }

    // derivative of the base activation with respect to its input value
    __device__ inline float base_activation_grad(const float x) {
        switch (JIT_BASE_ACTIVATION) {
            case 0: return 1.0f;
            case 1: return 3.0f * ::expf(3.0f * x);
            default: __trap();
        }
        return 1.0f;
    }

    // optional activation on the view-dependent amplitudes (JIT_RESIDUAL_ACTIVATION: 0 = none,
    // 1 = tanh, bounding the pre-activation swing to (-1, 1) per amplitude,
    // 2 = softplus with beta=10, rectifying the amplitudes into non-negative intensities)
    __device__ inline float residual_activation(const float x) {
        switch (JIT_RESIDUAL_ACTIVATION) {
            case 0: return x;
            case 1: return tanhf(x);
            case 2: return softplus(x, 10.0f);
            default: __trap();
        }
        return x;
    }

    // derivative of the residual activation, expressed in terms of its output value
    __device__ inline float residual_activation_grad(const float y) {
        switch (JIT_RESIDUAL_ACTIVATION) {
            case 0: return 1.0f;
            case 1: return 1.0f - y * y;
            case 2: return softplus_grad(y, 10.0f);
            default: __trap();
        }
        return 1.0f;
    }

    // activations scaled to behave more similar to ReLU and shifted so x is 0-centered for activation(x) in [0, 1];
    // shared by all appearance models, which parametrize the 0-centered pre-activation color (satexp maps a
    // non-negative intensity sum and is anchored at black instead, so it takes x unshifted)
    __device__ inline float color_activation(const float x) {
        switch (JIT_COLOR_ACTIVATION) {
            case 0: return x + 0.5f;
            case 1: return relu(x + 0.5f);
            case 2: return softplus(x + 0.5f, 10.0f);
            case 3: return sigmoid(4.0f * x);
            case 4: return hard_sigmoid(6.0f * x);
            case 5: return satexp(x);
            default: __trap();
        }
        return x;
    }

    // derivative of the color activation, expressed in terms of its output value
    __device__ inline float color_activation_grad(const float y) {
        switch (JIT_COLOR_ACTIVATION) {
            case 0: return 1.0f;
            case 1: return relu_grad(y);
            case 2: return softplus_grad(y, 10.0f);
            case 3: return 4.0f * sigmoid_grad(y);
            case 4: return 6.0f * hard_sigmoid_grad(y);
            case 5: return satexp_grad(y);
            default: __trap();
        }
        return 1.0f;
    }

    __device__ inline float3 base_activation(const float3& x) { return ::make_float3(base_activation(x.x), base_activation(x.y), base_activation(x.z)); }
    __device__ inline float3 base_activation_grad(const float3& x) { return ::make_float3(base_activation_grad(x.x), base_activation_grad(x.y), base_activation_grad(x.z)); }
    __device__ inline float3 residual_activation(const float3& x) { return ::make_float3(residual_activation(x.x), residual_activation(x.y), residual_activation(x.z)); }
    __device__ inline float3 residual_activation_grad(const float3& y) { return ::make_float3(residual_activation_grad(y.x), residual_activation_grad(y.y), residual_activation_grad(y.z)); }
    __device__ inline float3 color_activation(const float3& raw_color) { return ::make_float3(color_activation(raw_color.x), color_activation(raw_color.y), color_activation(raw_color.z)); }
    __device__ inline float3 color_activation_grad(const float3& color) { return ::make_float3(color_activation_grad(color.x), color_activation_grad(color.y), color_activation_grad(color.z)); }

    // raw opacity (log optical depth of the reference intersection, reference_delta = 2 * max(scale), epanechnikov:
    // 4/3 * max(scale), detached) -> density
    __device__ inline float opacity2density(const float raw_opacity, const float3 raw_scale) {
        constexpr float reference_integral_rcp = JIT_DENSITY_FALLOFF == 1 ? 0.75f : 0.5f;
        return reference_integral_rcp * ::expf(raw_opacity - fmaxf(raw_scale.x, fmaxf(raw_scale.y, raw_scale.z)));
    }

    __device__ inline mat3x3 convert_quaternion_to_rotation_matrix(
        const float4& quaternion,
        float& norm_sq)
    {
        const float r = quaternion.x, x = quaternion.y, y = quaternion.z, z = quaternion.w;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float rx = r * x, ry = r * y, rz = r * z;
        norm_sq = r * r + xx + yy + zz;
        const float norm_sq_rcp = 1.0f / norm_sq;
        return {
            1.0f - 2.0f * (yy + zz) * norm_sq_rcp, 2.0f * (xy - rz) * norm_sq_rcp, 2.0f * (xz + ry) * norm_sq_rcp,
            2.0f * (xy + rz) * norm_sq_rcp, 1.0f - 2.0f * (xx + zz) * norm_sq_rcp, 2.0f * (yz - rx) * norm_sq_rcp,
            2.0f * (xz - ry) * norm_sq_rcp, 2.0f * (yz + rx) * norm_sq_rcp, 1.0f - 2.0f * (xx + yy) * norm_sq_rcp
        };
    }

    __device__ inline float4 convert_quaternion_to_rotation_matrix_backward(
        const float4& quaternion,
        const mat3x3& dL_dR)
    {
        const float r = quaternion.x, x = quaternion.y, y = quaternion.z, z = quaternion.w;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float rx = r * x, ry = r * y, rz = r * z;
        const float norm_sq = r * r + xx + yy + zz;
        const float norm_sq_rcp = 1.0f / norm_sq;
        const float dL_dxx = dL_dR.m22 + dL_dR.m33;
        const float dL_dyy = dL_dR.m11 + dL_dR.m33;
        const float dL_dzz = dL_dR.m11 + dL_dR.m22;
        const float dL_drz = dL_dR.m21 - dL_dR.m12;
        const float dL_dxy = dL_dR.m21 + dL_dR.m12;
        const float dL_dry = dL_dR.m13 - dL_dR.m31;
        const float dL_dxz = dL_dR.m13 + dL_dR.m31;
        const float dL_drx = dL_dR.m32 - dL_dR.m23;
        const float dL_dyz = dL_dR.m32 + dL_dR.m23;
        const float two_over_norm_sq = 2.0f * norm_sq_rcp;
        const float dL_dnorm_helper = two_over_norm_sq * (xy * dL_dxy + xz * dL_dxz + yz * dL_dyz + rx * dL_drx + ry * dL_dry + rz * dL_drz - xx * dL_dxx - yy * dL_dyy - zz * dL_dzz);
        return two_over_norm_sq * ::make_float4(
            x * dL_drx + y * dL_dry + z * dL_drz - r * dL_dnorm_helper,
            r * dL_drx - 2.0f * x * dL_dxx + y * dL_dxy + z * dL_dxz - x * dL_dnorm_helper,
            r * dL_dry + x * dL_dxy - 2.0f * y * dL_dyy + z * dL_dyz - y * dL_dnorm_helper,
            r * dL_drz + x * dL_dxz + y * dL_dyz - 2.0f * z * dL_dzz - z * dL_dnorm_helper
        );
    }

    // ray-splat culling helpers (the per-tile test is in rasterization/include/tile_culling.cuh)
    __device__ inline float max_contrib_plane(
        const float4 plane,
        const float4 VPMT1,
        const float4 VPMT2,
        const float4 VPMT3,
        const float4 VPMT4,
        float4& max_pos_screen)
    {
        const float norm = plane.w / (plane.x * plane.x + plane.y * plane.y + plane.z * plane.z);
        const float4 max_pos_local = -norm * plane;
        max_pos_screen.x = dot(make_float3(VPMT1), make_float3(max_pos_local)) + VPMT1.w;
        max_pos_screen.y = dot(make_float3(VPMT2), make_float3(max_pos_local)) + VPMT2.w;
        max_pos_screen.z = dot(make_float3(VPMT3), make_float3(max_pos_local)) + VPMT3.w;
        max_pos_screen.w = dot(make_float3(VPMT4), make_float3(max_pos_local)) + VPMT4.w;
        return -max_pos_local.w;
    }

    __device__ inline float max_contrib_ray(
        const float4 plane_a,
        const float4 plane_b,
        float3& max_pos)
    {
        const float3 d = {
            plane_a.y * plane_b.z - plane_a.z * plane_b.y,
            plane_a.z * plane_b.x - plane_a.x * plane_b.z,
            plane_a.x * plane_b.y - plane_a.y * plane_b.x,
        };
        const float3 m = {
            plane_a.w * plane_b.x - plane_a.x * plane_b.w,
            plane_a.w * plane_b.y - plane_a.y * plane_b.w,
            plane_a.w * plane_b.z - plane_a.z * plane_b.w,
        };
        const float3 m_div_dd = m / dot(d, d);
        max_pos = cross(d, m_div_dd);
        return dot(m, m_div_dd);
    }

    __device__ inline float max_contrib_ray(
        const float4 plane_a,
        const float4 plane_b,
        const float4 VPMT1,
        const float4 VPMT2,
        const float4 VPMT3,
        const float4 VPMT4,
        float4& max_pos_screen)
    {
        float3 max_pos_local;
        const float contrib = max_contrib_ray(plane_a, plane_b, max_pos_local);
        max_pos_screen.x = dot(make_float3(VPMT1), max_pos_local) + VPMT1.w;
        max_pos_screen.y = dot(make_float3(VPMT2), max_pos_local) + VPMT2.w;
        max_pos_screen.z = dot(make_float3(VPMT3), max_pos_local) + VPMT3.w;
        max_pos_screen.w = dot(make_float3(VPMT4), max_pos_local) + VPMT4.w;
        return contrib;
    }

    __device__ inline bool in_screen_range(
        const float position,
        const float range_from,
        const float extent,
        const float position_h)
    {
        const float d = position - range_from * position_h;
        return d > 0.0f && d < extent * position_h;
    }

    __device__ inline float max_contrib_frustum(
        const float4 VPMT1,
        const float4 VPMT2,
        const float4 VPMT3,
        const float4 VPMT4,
        const float width,
        const float height)
    {
        float max_contrib = __FLT_MAX__;

        const float3 range_from = make_float3(
            0.0f, // TODO: optimize based on the fact that this is 0
            0.0f, // TODO: optimize based on the fact that this is 0
            -1.0f
        );
        const float3 extent = make_float3(
            width - 1.0f,
            height - 1.0f,
            2.0f
        );

        const float3 d = make_float3(
            VPMT1.w - range_from.x * VPMT4.w,
            VPMT2.w - range_from.y * VPMT4.w,
            VPMT3.w - range_from.z * VPMT4.w
        );
        const bool between_x = d.x > 0.0f && d.x < extent.x * VPMT4.w;
        const bool between_y = d.y > 0.0f && d.y < extent.y * VPMT4.w;
        const bool between_z = d.z > 0.0f && d.z < extent.z * VPMT4.w;
        if (between_x && between_y && between_z) return 0.0f;

        const float dx = copysignf(extent.x * 0.5f, d.x - (extent.x * 0.5f * VPMT4.w));
        const float dy = copysignf(extent.y * 0.5f, d.y - (extent.y * 0.5f * VPMT4.w));

        const float4 closer_plane_x = VPMT1 - VPMT4 * (range_from.x + extent.x * 0.5f + dx);
        const float4 closer_plane_y = VPMT2 - VPMT4 * (range_from.y + extent.y * 0.5f + dy);

        float4 pos_screen;
        float contrib = max_contrib_plane(closer_plane_x, VPMT1, VPMT2, VPMT3, VPMT4, pos_screen);
        if (contrib < max_contrib && in_screen_range(pos_screen.y, range_from.y, extent.y, pos_screen.w) && in_screen_range(pos_screen.z, range_from.z, extent.z, pos_screen.w)) max_contrib = contrib;

        contrib = max_contrib_plane(closer_plane_y, VPMT1, VPMT2, VPMT3, VPMT4, pos_screen);
        if (contrib < max_contrib && in_screen_range(pos_screen.x, range_from.x, extent.x, pos_screen.w) && in_screen_range(pos_screen.z, range_from.z, extent.z, pos_screen.w)) max_contrib = contrib;

        contrib = max_contrib_ray(closer_plane_x, closer_plane_y, VPMT1, VPMT2, VPMT3, VPMT4, pos_screen);
        if (contrib < max_contrib && in_screen_range(pos_screen.z, range_from.z, extent.z, pos_screen.w)) max_contrib = contrib;

        const float4 other_plane_y = VPMT2 - VPMT4 * (range_from.y + extent.y * 0.5f - dy);
        contrib = max_contrib_ray(closer_plane_x, other_plane_y, VPMT1, VPMT2, VPMT3, VPMT4, pos_screen);
        if (contrib < max_contrib && in_screen_range(pos_screen.z, range_from.z, extent.z, pos_screen.w)) max_contrib = contrib;

        const float4 other_plane_x = VPMT1 - VPMT4 * (range_from.x + extent.x * 0.5f - dx);
        contrib = max_contrib_ray(other_plane_x, closer_plane_y, VPMT1, VPMT2, VPMT3, VPMT4, pos_screen);
        if (contrib < max_contrib && in_screen_range(pos_screen.z, range_from.z, extent.z, pos_screen.w)) max_contrib = contrib;

        return max_contrib;
    }

    __device__ inline float normalize_angle(float theta) {
        constexpr float pi = 3.141592654f;
        constexpr float two_pi = 2.0f * pi;
        theta = fmodf(theta, two_pi); // wrap to (-2pi, 2pi)
        if (theta > pi) theta -= two_pi; // adjust to (-pi, pi]
        if (theta <= -pi) theta += two_pi;
        return theta;
    }

    __device__ inline void compute_aabb_view(
        const float4 MT1,
        const float4 MT2,
        const float4 MT3,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        float2& center,
        float2& extent)
    {
        constexpr float pi = 3.141592654f;
        constexpr float two_pi = 2.0f * pi;
        constexpr float max_theta = 0.5f * pi - 1e-5f;
        const float4 t = make_float4(1.0f, 1.0f, 1.0f, -1.0f);
        const float3 view_direction = normalize(make_float3(MT1.w, MT2.w, MT3.w));

        auto compute_theta = [&](const int axis) {
            const bool is_x = axis == 0;
            const float theta_mu = atan2f(is_x ? view_direction.x : view_direction.y, view_direction.z);

            const float4 MT_axis = is_x ? MT1 : MT2;
            const float squared_axis = dot(t, MT_axis * MT_axis);
            const float squared_z = dot(t, MT3 * MT3);
            const float mid = dot(t, MT_axis * MT3);
            const float inside_sqrt = mid * mid - squared_z * squared_axis;

            // set default to full screen
            float2 result = make_float2(-max_theta, max_theta);
            if (inside_sqrt > 0.0f) {
                float2 theta_axis = make_float2(
                    atan2f(-(mid + sqrtf(inside_sqrt)), -squared_z),
                    atan2f(-(mid - sqrtf(inside_sqrt)), -squared_z)
                );

                // rotate to get correct order
                while (theta_axis.x > theta_mu) theta_axis.x -= pi;
                while (theta_axis.x < (theta_mu - pi)) theta_axis.x += pi;
                while (theta_axis.y < theta_mu) theta_axis.y += pi;
                while (theta_axis.y > (theta_mu + pi)) theta_axis.y -= pi;

                const float2 theta_axis_norm = make_float2(normalize_angle(theta_axis.x), normalize_angle(theta_axis.y));
                if (theta_mu < 0.0f && fabsf(theta_axis_norm.x) < fabsf(theta_axis_norm.y)) theta_axis += two_pi;
                else if (theta_mu > 0.0f && fabsf(theta_axis_norm.y) < fabsf(theta_axis_norm.x)) theta_axis -= two_pi;

                // constrain angles to be in front of the camera
                result = make_float2(fmaxf(result.x, theta_axis.x), fminf(result.y, theta_axis.y));
            }

            return make_float2(tanf(result.x), tanf(result.y));
        };

        const float2 bounds_x = center_x + focal_x * compute_theta(0);
        const float2 bounds_y = center_y + focal_y * compute_theta(1);

        center = make_float2((bounds_x.y + bounds_x.x) / 2.0f, (bounds_y.y + bounds_y.x) / 2.0f);
        extent = make_float2((bounds_x.y - bounds_x.x) / 2.0f, (bounds_y.y - bounds_y.x) / 2.0f);
    }

    // based on https://github.com/r4dl/StopThePop-Rasterization/blob/d8cad09919ff49b11be3d693d1e71fa792f559bb/cuda_rasterizer/stopthepop/stopthepop_common.cuh#L177
    // (warp intrinsics instead of cooperative groups, which nvrtc does not provide)
    template <int tile_width, int tile_height>
    __device__ inline uint32_t compute_exact_n_touched_tiles(
        const float2& center_shifted,
        const float3& conic,
        const uint4& screen_bounds,
        const uint32_t tile_count,
        const bool active)
    {
        constexpr uint32_t warp_size = 32;
        constexpr uint32_t full_mask = 0xffffffff;
        const uint32_t lane_idx = threadIdx.x % warp_size;

        uint32_t n_touched_tiles = 0;
        const uint32_t screen_bounds_width = screen_bounds.y - screen_bounds.x;
        for (uint32_t instance_idx = 0; active && instance_idx < tile_count && instance_idx < config::n_sequential_threshold; instance_idx++) {
            const uint32_t tile_x = screen_bounds.x + (instance_idx % screen_bounds_width);
            const uint32_t tile_y = screen_bounds.z + (instance_idx / screen_bounds_width);
            if (will_primitive_contribute<tile_width, tile_height>(center_shifted, conic, tile_x, tile_y)) n_touched_tiles++;
        }

        const bool compute_cooperatively = active && tile_count > config::n_sequential_threshold;
        const uint32_t remaining_threads = __ballot_sync(full_mask, compute_cooperatively);
        if (remaining_threads == 0) return n_touched_tiles;

        const uint32_t n_remaining_threads = __popc(remaining_threads);
        for (uint32_t n = 0; n < n_remaining_threads && n < warp_size; n++) {
            const uint32_t current_lane = __fns(remaining_threads, 0, n + 1);

            const uint2 min_screen_bounds_coop = make_uint2(
                __shfl_sync(full_mask, screen_bounds.x, current_lane),
                __shfl_sync(full_mask, screen_bounds.z, current_lane)
            );
            const uint32_t screen_bounds_width_coop = __shfl_sync(full_mask, screen_bounds_width, current_lane);
            const uint32_t tile_count_coop = __shfl_sync(full_mask, tile_count, current_lane);

            const float2 center_shifted_coop = make_float2(
                __shfl_sync(full_mask, center_shifted.x, current_lane),
                __shfl_sync(full_mask, center_shifted.y, current_lane)
            );
            const float3 conic_coop = make_float3(
                __shfl_sync(full_mask, conic.x, current_lane),
                __shfl_sync(full_mask, conic.y, current_lane),
                __shfl_sync(full_mask, conic.z, current_lane)
            );
            const uint32_t remaining_tile_count = tile_count_coop - config::n_sequential_threshold;
            const uint32_t n_iterations = (remaining_tile_count + warp_size - 1) / warp_size;
            for (uint32_t i = 0; i < n_iterations; i++) {
                const uint32_t instance_idx = i * warp_size + lane_idx + config::n_sequential_threshold;
                const uint32_t tile_x = min_screen_bounds_coop.x + (instance_idx % screen_bounds_width_coop);
                const uint32_t tile_y = min_screen_bounds_coop.y + (instance_idx / screen_bounds_width_coop);
                const bool contributes = instance_idx < tile_count_coop && will_primitive_contribute<tile_width, tile_height>(center_shifted_coop, conic_coop, tile_x, tile_y);
                const uint32_t contributes_ballot = __ballot_sync(full_mask, contributes);
                const uint32_t n_contributes = __popc(contributes_ballot);
                n_touched_tiles += (current_lane == lane_idx) * n_contributes;
            }
        }

        return n_touched_tiles;
    }

}
