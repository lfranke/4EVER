#pragma once

#include "rasterization_config.h"
#include "helper_math.h"
#include "buffer_utils.h"

#ifdef _WIN32
#include <cfloat>
#include <climits>
#define __UINT32_MAX__ UINT32_MAX
#define __FLT_MAX__ FLT_MAX
#endif

namespace fever4d::rasterization::kernels {

    // 1 - exp(-x): series below 1/16 where the subtraction cancels
    __device__ inline float one_minus_exp(const float x) {
        return x < 0.0625f ? x * (1.0f - x * (0.5f - x * (0.16666667f - x * 0.041666668f))) : 1.0f - expf(-x);
    }

    template <typename T>
    __device__ inline void swap(T& a, T& b) {
        const T temp = a;
        a = b;
        b = temp;
    }

    // clamp for the per-pixel core weight total when normalizing the distortion loss: below
    // this the denominator freezes, so near-empty cores fade out smoothly instead of amplifying
    // noise (L = O(W^2) -> L / eps^2 -> 0 as W -> 0).
    constexpr float distortion_w_eps = 0.01f;

    // zip-NeRF power transform: s(t) = 5 - 5 * (0.8 * scale * t + 1)^(-1/4), monotone with
    // s in [0, 5) for t >= 0 (ray distances are positive after near-plane clipping, so no
    // sign handling). u^(-1/4) is computed as rsqrtf(sqrtf(u)) because -use_fast_math lowers
    // powf to the low-accuracy __powf.
    __device__ inline float power_transform(
        const float t,
        const float scale,
        float* ds_dt = nullptr)
    {
        const float u = 0.8f * scale * t + 1.0f;
        const float p = rsqrtf(sqrtf(u));   // u^(-1/4)
        if (ds_dt) *ds_dt = scale * p / u;  // scale * u^(-5/4)
        return 5.0f - 5.0f * p;
    }

    // depth range of the pixel ray (u, v) inside a primitive given by its local-to-view transform, and the squared local
    // distance q of the ray to the center; false if the ray misses or grazes the ellipsoid (config::max_cutoff_sq)
    __device__ inline bool intersect_primitive(const float4 MT1, const float4 MT2, const float4 MT3, const float u, const float v, float& z_min, float& z_max, float& q) {
        const float4 plane_x_local = MT1 - u * MT3;
        const float4 plane_y_local = MT2 - v * MT3;
        const float3 plane_x_local_normal = make_float3(plane_x_local);
        const float3 plane_y_local_normal = make_float3(plane_y_local);
        const float3 m = plane_x_local.w * plane_y_local_normal - plane_x_local_normal * plane_y_local.w;
        const float3 d = cross(plane_x_local_normal, plane_y_local_normal);
        const float numerator = dot(m, m);
        const float denominator = dot(d, d);
        if (numerator >= config::max_cutoff_sq * denominator) return false;
        const float denominator_rcp = 1.0f / denominator;
        const float3 d_cross_m = cross(d, m);
        const float3 offset = d * sqrtf(denominator - numerator);
        z_min = dot(make_float3(MT3), (d_cross_m - offset) * denominator_rcp) + MT3.w;
        z_max = dot(make_float3(MT3), (d_cross_m + offset) * denominator_rcp) + MT3.w;
        q = numerator * denominator_rcp;
        return true;
    }

    // the depth range of a pixel ray inside a primitive is z_{min,max} = (depth -/+ det * sqrt(s)) / den and its squared local
    // distance to the center is q = 1 - s / den, where den and s = den - num are quadratic and depth is linear in the pixel
    // position while det is constant. Per tile, they are expanded around the tile center (which keeps the fp32 cancellation
    // harmless) as p(dx, dy) = p0 + p1 * dx + p2 * dy + p3 * dx^2 + p4 * dx * dy + p5 * dy^2 for the pixel offset (dx, dy)
    // in pixels. The ray hits the primitive iff s > (1 - config::max_cutoff_sq) * den.
    struct FragmentPolynomials {
        float s[6];
        float denominator[6];
        float depth[3];
        float det;
    };

    __device__ inline FragmentPolynomials setup_fragment_polynomials(
        const float4 MT1,
        const float4 MT2,
        const float4 MT3,
        const float u_center,
        const float v_center,
        const float focal_x_rcp,
        const float focal_y_rcp)
    {
        const float4 plane_x_local = MT1 - u_center * MT3;
        const float4 plane_y_local = MT2 - v_center * MT3;
        const float3 a = make_float3(plane_x_local);
        const float3 b = make_float3(plane_y_local);
        const float3 c = make_float3(MT3);
        // m = m0 + dx * m1 + dy * m2 and d = d0 + dx * d1 + dy * d2 are affine in the pixel offset
        const float3 m0 = plane_x_local.w * b - plane_y_local.w * a;
        const float3 m1 = focal_x_rcp * (plane_y_local.w * c - MT3.w * b);
        const float3 m2 = focal_y_rcp * (MT3.w * a - plane_x_local.w * c);
        const float3 d0 = cross(a, b);
        const float3 d1 = focal_x_rcp * cross(b, c);
        const float3 d2 = focal_y_rcp * cross(c, a);
        FragmentPolynomials polynomials;
        polynomials.denominator[0] = dot(d0, d0);
        polynomials.denominator[1] = 2.0f * dot(d0, d1);
        polynomials.denominator[2] = 2.0f * dot(d0, d2);
        polynomials.denominator[3] = dot(d1, d1);
        polynomials.denominator[4] = 2.0f * dot(d1, d2);
        polynomials.denominator[5] = dot(d2, d2);
        polynomials.s[0] = polynomials.denominator[0] - dot(m0, m0);
        polynomials.s[1] = polynomials.denominator[1] - 2.0f * dot(m0, m1);
        polynomials.s[2] = polynomials.denominator[2] - 2.0f * dot(m0, m2);
        polynomials.s[3] = polynomials.denominator[3] - dot(m1, m1);
        polynomials.s[4] = polynomials.denominator[4] - 2.0f * dot(m1, m2);
        polynomials.s[5] = polynomials.denominator[5] - dot(m2, m2);
        // the quadratic terms of the depth numerator cancel
        polynomials.depth[0] = dot(c, cross(d0, m0)) + MT3.w * polynomials.denominator[0];
        polynomials.depth[1] = dot(c, cross(d0, m1) + cross(d1, m0)) + MT3.w * polynomials.denominator[1];
        polynomials.depth[2] = dot(c, cross(d0, m2) + cross(d2, m0)) + MT3.w * polynomials.denominator[2];
        polynomials.det = dot(c, d0);
        return polynomials;
    }

    __device__ inline float fragment_quadratic(const float (&p)[6], const float dx, const float dy) {
        return fmaf(dx, fmaf(dx, p[3], fmaf(dy, p[4], p[1])), fmaf(dy, fmaf(dy, p[5], p[2]), p[0]));
    }

    // depth range of a pixel ray inside a primitive from its fragment polynomials, and the squared local distance q of the ray
    // to the center; false if the ray misses or grazes the ellipsoid (config::max_cutoff_sq)
    __device__ inline bool intersect_primitive(
        const FragmentPolynomials& polynomials,
        const float dx,
        const float dy,
        float& z_min,
        float& z_max,
        float& q,
        float& denominator_rcp,
        float& root,
        float& root_rcp)
    {
        const float denominator = fragment_quadratic(polynomials.denominator, dx, dy);
        const float s = fragment_quadratic(polynomials.s, dx, dy);
        if (s <= (1.0f - config::max_cutoff_sq) * denominator) return false;
        denominator_rcp = 1.0f / denominator;
        root_rcp = rsqrtf(s);
        root = s * root_rcp;
        const float z_center = fmaf(dx, polynomials.depth[1], fmaf(dy, polynomials.depth[2], polynomials.depth[0])) * denominator_rcp;
        const float z_half_extent = polynomials.det * root * denominator_rcp;
        z_min = z_center - z_half_extent;
        z_max = z_center + z_half_extent;
        q = 1.0f - s * denominator_rcp;
        return true;
    }

    __device__ inline bool intersect_primitive(const FragmentPolynomials& polynomials, const float dx, const float dy, float& z_min, float& z_max, float& q) {
        float denominator_rcp, root, root_rcp;
        return intersect_primitive(polynomials, dx, dy, z_min, z_max, q, denominator_rcp, root, root_rcp);
    }

    // depth range and squared local distance of the pixel ray (u, v) for a fragment that passed the polynomial hit test,
    // evaluated directly from MT; the rounding differs from the polynomials, so s is clamped to the cutoff and all
    // values of a fragment must come from the same evaluation
    __device__ inline void intersect_core_primitive(const float4 MT1, const float4 MT2, const float4 MT3, const float u, const float v, float& z_min, float& z_max, float& q) {
        const float4 plane_x_local = MT1 - u * MT3;
        const float4 plane_y_local = MT2 - v * MT3;
        const float3 a = make_float3(plane_x_local);
        const float3 b = make_float3(plane_y_local);
        const float3 c = make_float3(MT3);
        const float3 m = plane_x_local.w * b - plane_y_local.w * a;
        const float3 d = cross(a, b);
        const float denominator = dot(d, d);
        const float s = fmaxf(denominator - dot(m, m), (1.0f - config::max_cutoff_sq) * denominator);
        const float denominator_rcp = 1.0f / denominator;
        const float z_center = dot(c, cross(d, m)) * denominator_rcp + MT3.w;
        const float z_half_extent = dot(c, d) * sqrtf(s) * denominator_rcp;
        z_min = z_center - z_half_extent;
        z_max = z_center + z_half_extent;
        q = 1.0f - s * denominator_rcp;
    }

    // polynomials for the gradients w.r.t. the last column of MT, which only enters m: px = dot(plane_y_local_normal, m) over
    // (1, dx, dy, dx * dy, dy^2) and py = dot(plane_x_local_normal, m) over (1, dx, dy, dx^2, dx * dy).
    __device__ inline void setup_fragment_position_gradients(
        const float4 MT1,
        const float4 MT2,
        const float4 MT3,
        const float u_center,
        const float v_center,
        const float focal_x_rcp,
        const float focal_y_rcp,
        float (&px)[5],
        float (&py)[5])
    {
        const float4 plane_x_local = MT1 - u_center * MT3;
        const float4 plane_y_local = MT2 - v_center * MT3;
        const float3 a = make_float3(plane_x_local);
        const float3 b = make_float3(plane_y_local);
        const float3 c = make_float3(MT3);
        const float3 m0 = plane_x_local.w * b - plane_y_local.w * a;
        const float3 m1 = focal_x_rcp * (plane_y_local.w * c - MT3.w * b);
        const float3 m2 = focal_y_rcp * (MT3.w * a - plane_x_local.w * c);
        const float3 c_x = focal_x_rcp * c;
        const float3 c_y = focal_y_rcp * c;
        px[0] = dot(b, m0);
        px[1] = dot(b, m1);
        px[2] = dot(b, m2) - dot(c_y, m0);
        px[3] = -dot(c_y, m1);
        px[4] = -dot(c_y, m2);
        py[0] = dot(a, m0);
        py[1] = dot(a, m1) - dot(c_x, m0);
        py[2] = dot(a, m2);
        py[3] = -dot(c_x, m1);
        py[4] = -dot(c_x, m2);
    }

    // chain rule from the fragment polynomials to MT. The inputs hold the gradients w.r.t. the polynomial values times the
    // monomials (1, dx, dy, dx^2, dx * dy, dy^2), summed over the fragments of the primitive.
    __device__ inline void fragment_polynomials_backward(
        const float4 MT1,
        const float4 MT2,
        const float4 MT3,
        const float u_center,
        const float v_center,
        const float focal_x_rcp,
        const float focal_y_rcp,
        const float (&dL_ds)[6],
        const float (&dL_ddenominator)[6],
        const float (&dL_ddepth)[3],
        const float dL_ddet,
        float4& dL_dMT1,
        float4& dL_dMT2,
        float4& dL_dMT3)
    {
        const float4 plane_x_local = MT1 - u_center * MT3;
        const float4 plane_y_local = MT2 - v_center * MT3;
        const float3 a = make_float3(plane_x_local);
        const float3 b = make_float3(plane_y_local);
        const float3 c = make_float3(MT3);
        const float3 m0 = plane_x_local.w * b - plane_y_local.w * a;
        const float3 m1 = focal_x_rcp * (plane_y_local.w * c - MT3.w * b);
        const float3 m2 = focal_y_rcp * (MT3.w * a - plane_x_local.w * c);
        const float3 d0 = cross(a, b);
        const float3 d1 = focal_x_rcp * cross(b, c);
        const float3 d2 = focal_y_rcp * cross(c, a);
        // gradients w.r.t. the Gram matrices of (m0, m1, m2) and (d0, d1, d2); the depth polynomial holds MT3.w * den
        float dL_dnum[6], dL_dden[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            dL_dnum[i] = -2.0f * dL_ds[i];
            dL_dden[i] = 2.0f * (dL_ds[i] + dL_ddenominator[i]);
        }
        #pragma unroll
        for (int i = 0; i < 3; ++i) dL_dden[i] += 2.0f * MT3.w * dL_ddepth[i];
        const float3 dL_dd0 = cross(dL_ddepth[0] * m0 + dL_ddepth[1] * m1 + dL_ddepth[2] * m2, c) + dL_ddet * c
            + dL_dden[0] * d0 + dL_dden[1] * d1 + dL_dden[2] * d2;
        const float3 dL_dd1 = focal_x_rcp * (dL_ddepth[1] * cross(m0, c) + dL_dden[1] * d0 + dL_dden[3] * d1 + dL_dden[4] * d2);
        const float3 dL_dd2 = focal_y_rcp * (dL_ddepth[2] * cross(m0, c) + dL_dden[2] * d0 + dL_dden[4] * d1 + dL_dden[5] * d2);
        const float3 dL_dm0 = cross(c, dL_ddepth[0] * d0 + dL_ddepth[1] * d1 + dL_ddepth[2] * d2)
            + dL_dnum[0] * m0 + dL_dnum[1] * m1 + dL_dnum[2] * m2;
        const float3 dL_dm1 = focal_x_rcp * (dL_ddepth[1] * cross(c, d0) + dL_dnum[1] * m0 + dL_dnum[3] * m1 + dL_dnum[4] * m2);
        const float3 dL_dm2 = focal_y_rcp * (dL_ddepth[2] * cross(c, d0) + dL_dnum[2] * m0 + dL_dnum[4] * m1 + dL_dnum[5] * m2);
        const float4 dL_dplane_x_local = make_float4(
            MT3.w * dL_dm2 - plane_y_local.w * dL_dm0 + cross(b, dL_dd0) + cross(dL_dd2, c),
            dot(b, dL_dm0) - dot(c, dL_dm2)
        );
        const float4 dL_dplane_y_local = make_float4(
            plane_x_local.w * dL_dm0 - MT3.w * dL_dm1 + cross(dL_dd0, a) + cross(c, dL_dd1),
            dot(c, dL_dm1) - dot(a, dL_dm0)
        );
        // direct dependence of the depth polynomial and det on MT3
        const float3 dL_dc = dL_ddepth[0] * cross(d0, m0) + dL_ddepth[1] * (cross(d0, m1) + cross(d1, m0))
            + dL_ddepth[2] * (cross(d0, m2) + cross(d2, m0)) + dL_ddet * d0;
        const float dL_dcw = dL_ddepth[0] * dot(d0, d0) + 2.0f * (dL_ddepth[1] * dot(d0, d1) + dL_ddepth[2] * dot(d0, d2));
        dL_dMT1 = dL_dplane_x_local;
        dL_dMT2 = dL_dplane_y_local;
        dL_dMT3 = make_float4(
            dL_dc + plane_y_local.w * dL_dm1 - plane_x_local.w * dL_dm2 + cross(dL_dd1, b) + cross(a, dL_dd2),
            dL_dcw + dot(a, dL_dm2) - dot(b, dL_dm1)
        ) - u_center * dL_dplane_x_local - v_center * dL_dplane_y_local;
    }

    // mean density of the fragment [t0, t1] on the chord [z_min, z_max]; epanechnikov: (1 - q) (1 - w^2) along the chord
    // with w in [-1, 1], averaging (1 - q) (1 - (w0^2 + w0 w1 + w1^2) / 3) over [w0, w1]
    template <DensityFalloff density_falloff>
    __device__ inline float effective_density(
        const float density,
        const float t0,
        const float t1,
        const float q,
        const float z_min,
        const float z_max,
        const float ray_direction_view_z_rcp)
    {
        if constexpr (density_falloff == DensityFalloff::Constant) return density;
        else {
            const float center = 0.5f * (z_min + z_max) * ray_direction_view_z_rcp;
            const float half_length_rcp = 2.0f / ((z_max - z_min) * ray_direction_view_z_rcp);
            const float w0 = (t0 - center) * half_length_rcp;
            const float w1 = (t1 - center) * half_length_rcp;
            return density * (1.0f - q) * (1.0f - (w0 * w0 + w0 * w1 + w1 * w1) * (1.0f / 3.0f));
        }
    }

    // gradient of the epanechnikov optical depth tau = effective_density * (t1 - t0) w.r.t. the density, q, z_min, and z_max
    // (unclipped endpoints add nothing, the density vanishes at the chord ends)
    __device__ inline float4 epanechnikov_optical_depth_backward(
        const float density,
        const float t0,
        const float t1,
        const float q,
        const float z_min,
        const float z_max,
        const float ray_direction_view_z_rcp)
    {
        const float center = 0.5f * (z_min + z_max) * ray_direction_view_z_rcp;
        const float half_length_rcp = 2.0f / ((z_max - z_min) * ray_direction_view_z_rcp);
        const float w0 = (t0 - center) * half_length_rcp;
        const float w1 = (t1 - center) * half_length_rcp;
        const float profile = 1.0f - (w0 * w0 + w0 * w1 + w1 * w1) * (1.0f / 3.0f);
        const float delta = t1 - t0;
        // d tau / d z_{min,max} = density (1 - q) k ((w1^2 - w0^2) / 2 -/+ (w1^3 - w0^3) / 3)
        const float scale = density * (1.0f - q) * ray_direction_view_z_rcp;
        const float shift = 0.5f * (w1 * w1 - w0 * w0);
        const float stretch = (w1 * w1 * w1 - w0 * w0 * w0) * (1.0f / 3.0f);
        return make_float4(
            (1.0f - q) * profile * delta,
            -density * profile * delta,
            scale * (shift - stretch),
            scale * (shift + stretch)
        );
    }

    // Batcher odd-even mergesort over the core instance indices
    template <int n_core>
    __device__ inline void sort_core_instance_indices(uint (&indices)[n_core]) {
        constexpr uint n = n_core;
        static_assert((n & (n - 1)) == 0, "Batcher odd-even mergesort requires a power-of-two size");
        #pragma unroll
        for (uint p = 1; p < n; p <<= 1) {
            #pragma unroll
            for (uint k = p; k >= 1; k >>= 1) {
                #pragma unroll
                for (uint j = k % p; j + k < n; j += 2 * k) {
                    #pragma unroll
                    for (uint i = 0; i < k; ++i) {
                        if ((i + j) / (2 * p) == (i + j + k) / (2 * p)) {
                            if (indices[i + j] > indices[i + j + k]) swap(indices[i + j], indices[i + j + k]);
                        }
                    }
                }
            }
        }
    }

}
