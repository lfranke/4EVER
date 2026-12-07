#pragma once

#include "rasterization_config.h"
#include "kernel_utils.cuh"
#include "buffer_utils.h"
#include "helper_math.h"
#include <type_traits>

// overlap-exact core compositing shared by the hybrid transparency render modes with overlap resolution (2: per-pixel
// core in registers, 3: globally sorted tail, 4: tail sorted per tile): the K core fragments give ray segments [t0, t1]
// whose union is walked between the sorted endpoints, blending each segment with the aggregate density and the
// density-weighted color of its active set
namespace fever4d::rasterization::kernels::core {

    constexpr int n_core = config::n_core_fragments;
    constexpr int n_events = 2 * n_core;

    // concatenates and sorts the t0/t1 endpoints of the core fragments, tracking the encoded fragment index of each
    // (2 * core_idx: entry, 2 * core_idx + 1: exit); empty slots (t0 = t1 = FLT_MAX) sort last
    __device__ inline void sort_intersections(
        const float (&t0s_core)[n_core],
        const float (&t1s_core)[n_core],
        float (&intersections)[n_events],
        unsigned char (&intersection_core_indices)[n_events])
    {
        // extend indices and concat t0/t1 into a single array
        #pragma unroll
        for (int idx = 0; idx < n_core; ++idx) {
            const unsigned char base_idx = 2 * idx;
            intersection_core_indices[base_idx] = base_idx;
            intersection_core_indices[base_idx + 1] = base_idx + 1;
            intersections[base_idx] = t0s_core[idx];
            intersections[base_idx + 1] = t1s_core[idx];
        }

        // sort intersections and associated core fragment indices
        #pragma unroll
        for (int i = 1; i < n_events; i++) {
            const float t = intersections[i];
            const unsigned char idx = intersection_core_indices[i];
            int j = i - 1;
            while (j >= 0 && intersections[j] > t) {
                intersections[j + 1] = intersections[j];
                intersection_core_indices[j + 1] = intersection_core_indices[j];
                j--;
            }
            intersections[j + 1] = t;
            intersection_core_indices[j + 1] = idx;
        }
    }

    // forward walk over the sorted segments: returns the core color and the transmittance behind the core; with
    // compute_distortion the per-pixel mip-NeRF 360 distortion over the core segments (Pass A of three) is accumulated,
    // L = sum_ij w_i w_j |c_i - c_j| + (1/3) sum_i w_i^2 ds_i, evaluated in O(S) via prefix sums (segments are
    // depth-sorted, so the s-space midpoints c_i are non-decreasing); the weight/weight-midpoint totals dist_W/dist_WC
    // are reused by the gradient passes; is_signed skips the clamping at zero for signed values (e.g., optical flow)
    template <bool is_signed = false>
    __device__ inline float3 blend(
        const float (&intersections)[n_events],
        const unsigned char (&intersection_core_indices)[n_events],
        const int n_valid_core,
        const float3 (&colors_core)[n_core],
        const float (&densities_core)[n_core],
        float& transmittance_core,
        const bool compute_distortion,
        const float distortion_s_scale,
        float& dist_accum,
        float& dist_W,
        float& dist_WC)
    {
        float density_accum = 0.0f;
        float3 unnormalized_color_accum = make_float3(0.0f);
        float3 color_core = make_float3(0.0f);
        int n_overlapping_primitives = 0;
        for (int i = 0; i < n_valid_core * 2 - 1; ++i) {
            const unsigned char t0_encoded_core_idx = intersection_core_indices[i];
            const bool t0_is_entry = t0_encoded_core_idx % 2 == 0;
            n_overlapping_primitives += t0_is_entry ? 1 : -1;
            if (n_overlapping_primitives == 0) {
                density_accum = 0.0f;
                unnormalized_color_accum = make_float3(0.0f);
                continue;
            };
            const unsigned char t0_core_idx = t0_encoded_core_idx / 2;
            const float density = densities_core[t0_core_idx];
            const float delta_density = t0_is_entry ? density : -density;
            density_accum = fmaxf(density_accum + delta_density, 0.0f);
            unnormalized_color_accum += delta_density * colors_core[t0_core_idx];
            if constexpr (!is_signed) unnormalized_color_accum = fmaxf(unnormalized_color_accum, 0.0f);
            const float density_accum_rcp = 1.0f / fmaxf(density_accum, config::epsilon);
            const float3 color = unnormalized_color_accum * density_accum_rcp;
            const float t0 = intersections[i];
            const float t1 = intersections[i + 1];
            const float delta = fmaxf(t1 - t0, 0.0f);
            const float alpha = one_minus_exp(density_accum * delta);
            const float blending_weight = alpha * transmittance_core;
            color_core += blending_weight * color;
            if (compute_distortion && delta > 0.0f) {
                const float s0 = power_transform(t0, distortion_s_scale);
                const float s1 = power_transform(t1, distortion_s_scale);
                const float c = 0.5f * (s0 + s1);
                dist_accum += 2.0f * blending_weight * (c * dist_W - dist_WC) + (1.0f / 3.0f) * blending_weight * blending_weight * (s1 - s0);
                dist_W += blending_weight;
                dist_WC += blending_weight * c;
            }
            transmittance_core *= 1.0f - alpha;
        }
        return color_core;
    }

    // terms of the expansion of e^(-delta) (tau_correction) and the moments they need
    constexpr int n_correction_terms = config::epanechnikov_tau_correction ? 7 : 1;
    constexpr int n_moments = n_correction_terms + 3;

    // E_n(D) = int_0^1 x^n e^(-D x) dx for n < n_moments, dE_n/dD = -E_(n+1): below D = 8, E_N (N = n_moments - 1) from
    // its positive series e^(-D) sum_m D^m N! / (m + N + 1)! (24 terms reach float precision) and the stable downward
    // recurrence E_(n-1) = (D E_n + e^(-D)) / n; above, the upward recurrence E_n = (n E_(n-1) - e^(-D)) / D (stable for D > n)
    __device__ inline void exponential_moments(const float D, float (&E)[n_moments]) {
        const float transmittance = expf(-D);
        if (D < 8.0f) {
            float term = 1.0f / n_moments;
            float sum = term;
            #pragma unroll
            for (int m = 1; m < 24; ++m) {
                term *= D * (1.0f / (n_moments + m));
                sum += term;
            }
            E[n_moments - 1] = transmittance * sum;
            #pragma unroll
            for (int n = n_moments - 1; n > 0; --n) E[n - 1] = (D * E[n] + transmittance) * (1.0f / n);
        }
        else {
            const float D_rcp = 1.0f / D;
            E[0] = one_minus_exp(D) * D_rcp;
            #pragma unroll
            for (int n = 1; n < n_moments; ++n) E[n] = (n * E[n - 1] - transmittance) * D_rcp;
        }
    }

    // the optical depth of a segment is cubic in the segment coordinate x, tau(x) = D x + delta(x) with
    // delta(x) = a x + b x^2 + c x^3, b = L Q1 / 2, c = L Q2 / 3, and a = -(b + c); the fragment weights
    // int_0^1 e^(-tau(x)) rho_k(x) dx become sum_j q_kj F_j with F_j = sum_n s_n E_(n+j), where s holds the coefficients
    // of 1 - delta + delta^2 / 2 (positive for any delta), or s = (1) for a linear optical depth; returns (a, b, c)
    __device__ inline float3 tau_correction(const float length, const float3 Q, float (&s)[n_correction_terms]) {
        s[0] = 1.0f;
        if constexpr (!config::epanechnikov_tau_correction) return make_float3(0.0f);
        else {
            const float b = 0.5f * length * Q.y;
            const float c = (1.0f / 3.0f) * length * Q.z;
            const float a = -(b + c);
            s[1] = -a;
            s[2] = 0.5f * a * a - b;
            s[3] = a * b - c;
            s[4] = 0.5f * b * b + a * c;
            s[5] = b * c;
            s[6] = 0.5f * c * c;
            return make_float3(a, b, c);
        }
    }

    // sum_n s_n E_(n+offset) for offsets 0..2
    __device__ inline float3 corrected_moments(const float (&s)[n_correction_terms], const float (&E)[n_moments], const int offset) {
        float3 F = make_float3(0.0f);
        #pragma unroll
        for (int n = 0; n < n_correction_terms; ++n) F += s[n] * make_float3(E[n + offset], E[n + offset + 1], E[n + offset + 2]);
        return F;
    }

    // sums over the active fragments of their density on the segment [t0, t0 + length] as a quadratic in the segment
    // coordinate x in [0, 1]: fragment k contributes P_k ((1 - w0^2) - 2 w0 r x - r^2 x^2) with w0 = (t0 - c_k) / h_k
    // and r = length / h_k; Q holds the summed coefficients and C0/C1/C2 their color-weighted sums. They are rebuilt
    // for every segment: entering and leaving fragments incrementally (as for the constant falloff) cancels for thin
    // fragments; without colors (nullptr), C0/C1/C2 stay zero
    template <typename Colors>
    __device__ inline void epanechnikov_segment_sums(
        const uint active,
        const float t0,
        const float length,
        const Colors& colors_core,
        const float (&densities_core)[n_core],
        const float (&centers_core)[n_core],
        const float (&half_length_rcps_core)[n_core],
        float3& Q,
        float3& C0,
        float3& C1,
        float3& C2)
    {
        Q = make_float3(0.0f);
        C0 = C1 = C2 = make_float3(0.0f);
        #pragma unroll
        for (int k = 0; k < n_core; ++k) {
            if (!((active >> k) & 1u)) continue;
            const float half_length_rcp = half_length_rcps_core[k];
            const float w0 = (t0 - centers_core[k]) * half_length_rcp;
            const float r = length * half_length_rcp;
            const float density = densities_core[k];
            // the profile is concave in x, so clamping both segment ends to >= 0 keeps it non-negative on the whole
            // segment (rounding at the chord ends otherwise yields negative weights, and the normalized color diverges)
            const float q0 = fmaxf(density * (1.0f - w0 * w0), 0.0f);
            const float q2 = -density * r * r;
            const float3 q = make_float3(q0, fmaxf(-2.0f * density * w0 * r, -q0 - q2), q2);
            Q += q;
            if constexpr (!std::is_same_v<Colors, std::nullptr_t>) {
                C0 += q.x * colors_core[k];
                C1 += q.y * colors_core[k];
                C2 += q.z * colors_core[k];
            }
        }
    }

    // blend() for the epanechnikov falloff: fragment k has density densities_core[k] * (1 - w^2) along the ray, with w
    // = (t - centers_core[k]) * half_length_rcps_core[k]; per segment, the optical depth D is exact and the fragment
    // weights use the second-order expansion of e^(-tau) around a linear optical depth (tau_correction), rescaled to sum
    // to the exact alpha 1 - e^(-D)
    __device__ inline float3 blend_epanechnikov(
        const float (&intersections)[n_events],
        const unsigned char (&intersection_core_indices)[n_events],
        const int n_valid_core,
        const float3 (&colors_core)[n_core],
        const float (&densities_core)[n_core],
        const float (&centers_core)[n_core],
        const float (&half_length_rcps_core)[n_core],
        float& transmittance_core,
        const bool compute_distortion,
        const float distortion_s_scale,
        float& dist_accum,
        float& dist_W,
        float& dist_WC)
    {
        float3 color_core = make_float3(0.0f);
        uint active = 0u;
        for (int i = 0; i < n_valid_core * 2 - 1; ++i) {
            active ^= 1u << (intersection_core_indices[i] / 2);
            const float t0 = intersections[i];
            const float t1 = intersections[i + 1];
            if (active == 0u || !(t1 > t0)) continue;
            const float length = t1 - t0;
            float3 Q, C0, C1, C2;
            epanechnikov_segment_sums(active, t0, length, colors_core, densities_core, centers_core, half_length_rcps_core, Q, C0, C1, C2);
            const float D = length * fmaxf(Q.x + 0.5f * Q.y + (1.0f / 3.0f) * Q.z, 0.0f);
            float E[n_moments], s[n_correction_terms];
            exponential_moments(D, E);
            tau_correction(length, Q, s);
            const float3 F = corrected_moments(s, E, 0);
            const float weight_sum = Q.x * F.x + Q.y * F.y + Q.z * F.z;
            const float3 weighted_color = C0 * F.x + C1 * F.y + C2 * F.z;
            const float alpha = one_minus_exp(D);
            const float blending_weight = alpha * transmittance_core;
            if (weight_sum > 0.0f) color_core += blending_weight / weight_sum * weighted_color;
            if (compute_distortion) {
                const float s0 = power_transform(t0, distortion_s_scale);
                const float s1 = power_transform(t1, distortion_s_scale);
                const float c = 0.5f * (s0 + s1);
                dist_accum += 2.0f * blending_weight * (c * dist_W - dist_WC) + (1.0f / 3.0f) * blending_weight * blending_weight * (s1 - s0);
                dist_W += blending_weight;
                dist_WC += blending_weight * c;
            }
            transmittance_core *= 1.0f - alpha;
        }
        return color_core;
    }

    // precompute_gradients() for the epanechnikov falloff: the slots hold d C / d {peak density P, z_min, z_max} (view
    // depths) instead of d C / d {density, t0, t1}; segment ends go to the owning fragment unless clipped. The forward
    // walk stores the per-segment quantities, then every slot sums its own segments in registers and is written once,
    // which keeps the global slots out of the walk; the segment optical depths and the densities at the segment ends
    // are returned for the distortion gradients
    template <bool variance = false>
    __device__ inline void precompute_gradients_epanechnikov(
        const float (&intersections)[n_events],
        const unsigned char (&intersection_core_indices)[n_events],
        const int n_valid_core,
        const float (&t0s_core)[n_core],
        const float (&t1s_core)[n_core],
        const float3 (&colors_core)[n_core],
        const float (&densities_core)[n_core],
        const float (&centers_core)[n_core],
        const float (&half_length_rcps_core)[n_core],
        const uint clipped_near_core,
        const uint clipped_far_core,
        const float ray_direction_view_z_rcp,
        const float3 color_pixel,
        float4* __restrict__ pixel_grad_info_core_density_color,
        float3* __restrict__ pixel_grad_info_core_t0,
        float3* __restrict__ pixel_grad_info_core_t1,
        float (&D_segments)[n_events - 1],
        float (&rho_t0_segments)[n_events - 1],
        float (&rho_t1_segments)[n_events - 1],
        const uint n_pixels,
        const uint pixel_idx,
        const float3 color_core = make_float3(0.0f),
        const float alpha_core = 0.0f,
        const float second_moment_pixel = 0.0f,
        float* __restrict__ pixel_grad_info_core_second_moment = nullptr)
    {
        const int n_segments = n_valid_core * 2 - 1;
        // d C / d q_kj = weight_factor_j c_k + dC_dq_j for the density coefficients q_kj of an active fragment (its weight,
        // its optical depth, and the correction are all linear in them)
        float3 weight_factor_segments[n_events - 1]; // blending weight / weight sum * F
        float3 dC_dq0_segments[n_events - 1];
        float3 dC_dq1_segments[n_events - 1];
        float3 dC_dq2_segments[n_events - 1];
        float3 dC_dt0_segments[n_events - 1]; // d C / d segment start, summed over the active fragments
        float3 dC_dt1_segments[n_events - 1]; // d C / d segment end, summed over the active fragments
        float3 color_pixel_after = color_pixel;
        float transmittance_core = 1.0f;
        uint active = 0u;
        for (int i = 0; i < n_segments; ++i) {
            active ^= 1u << (intersection_core_indices[i] / 2);
            dC_dt0_segments[i] = make_float3(0.0f);
            dC_dt1_segments[i] = make_float3(0.0f);
            D_segments[i] = rho_t0_segments[i] = rho_t1_segments[i] = 0.0f;
            if (active == 0u) continue;
            const float t0 = intersections[i];
            const float t1 = intersections[i + 1];
            const float length = fmaxf(t1 - t0, 0.0f);
            float3 Q, C0, C1, C2;
            epanechnikov_segment_sums(active, t0, length, colors_core, densities_core, centers_core, half_length_rcps_core, Q, C0, C1, C2);
            const float D = length * fmaxf(Q.x + 0.5f * Q.y + (1.0f / 3.0f) * Q.z, 0.0f);
            float E[n_moments], s[n_correction_terms];
            exponential_moments(D, E);
            const float3 abc = tau_correction(length, Q, s);
            const float3 F = corrected_moments(s, E, 0);
            const float3 G = corrected_moments(s, E, 1); // -dF/dD
            const float weight_sum = Q.x * F.x + Q.y * F.y + Q.z * F.z;
            const float3 weighted_color = C0 * F.x + C1 * F.y + C2 * F.z;
            const float weight_sum_rcp = weight_sum > 0.0f ? 1.0f / weight_sum : 0.0f;
            const float3 color = weighted_color * weight_sum_rcp;
            const float alpha = one_minus_exp(D);
            const float blending_weight = alpha * transmittance_core;
            color_pixel_after -= blending_weight * color;
            transmittance_core *= 1.0f - alpha;
            const float color_factor = blending_weight * weight_sum_rcp;
            // d color / d D (d weight_k / d D = -(q0 G0 + q1 G1 + q2 G2)) and the segment ends: d tau / d t0 = -rho(t0)
            // and d tau / d t1 = rho(t1), the weights move through w0 and r via sum_k P_k w0 / h_k = -q1 / (2 L) and
            // sum_k P_k r / h_k = -q2 / L (zero-length segments have no color factor)
            const float3 dcolor_dD = color * (Q.x * G.x + Q.y * G.y + Q.z * G.z) - (C0 * G.x + C1 * G.y + C2 * G.z);
            // the correction: with H_n = sum_j (C_j - color Q_j) E_(n+j), weight_sum * d color / d {a, b, c} is
            // H_{a, b, c} = a H_(n+1) + b H_(n+2) + c H_(n+3) - H_n for n = 1, 2, 3; Q1 and Q2 enter through (a, b, c), the
            // segment ends through L and the fragment sums (d Q1 / d t0 = 2 Q2 / L, d Q1 / d L = Q1 / L, d Q2 / d L = 2 Q2 / L),
            // which leaves d / d t1 = Q1 H_ba + Q2 H_ca and d / d t0 = Q2 H_ba - d / d t1 with H_ba = H_b - H_a, H_ca = H_c - H_a
            float3 H_ba = make_float3(0.0f);
            float3 H_ca = make_float3(0.0f);
            if constexpr (config::epanechnikov_tau_correction) {
                float3 H[7];
                #pragma unroll
                for (int n = 1; n < 7; ++n) H[n] = C0 * E[n] + C1 * E[n + 1] + C2 * E[n + 2] - color * (Q.x * E[n] + Q.y * E[n + 1] + Q.z * E[n + 2]);
                const float3 H_a = abc.x * H[2] + abc.y * H[3] + abc.z * H[4] - H[1];
                H_ba = abc.x * H[3] + abc.y * H[4] + abc.z * H[5] - H[2] - H_a;
                H_ca = abc.x * H[4] + abc.y * H[5] + abc.z * H[6] - H[3] - H_a;
            }
            const float3 dcorrection_dt1 = Q.y * H_ba + Q.z * H_ca;
            const float3 dcorrection_dt0 = Q.z * H_ba - dcorrection_dt1;
            const float dD_dt0 = -Q.x;
            const float dD_dt1 = Q.x + Q.y + Q.z;
            D_segments[i] = D;
            rho_t0_segments[i] = Q.x;
            rho_t1_segments[i] = dD_dt1;
            float3 dcolor_dt0 = make_float3(0.0f);
            float3 dcolor_dt1 = make_float3(0.0f);
            if (length > 0.0f) {
                const float length_rcp = 1.0f / length;
                const float3 color_shift_w0 = -0.5f * length_rcp * (C1 - Q.y * color); // sum_k P_k w0 / h_k (c_k - color)
                const float3 color_shift_r = -length_rcp * (C2 - Q.z * color); // sum_k P_k r / h_k (c_k - color)
                dcolor_dt0 = -2.0f * ((F.x - F.y) * color_shift_w0 + (F.y - F.z) * color_shift_r);
                dcolor_dt1 = -2.0f * (F.y * color_shift_w0 + F.z * color_shift_r);
            }
            dcolor_dt0 += dcorrection_dt0;
            dcolor_dt1 += dcorrection_dt1;
            const float3 dC_dD = color * transmittance_core - color_pixel_after + color_factor * dcolor_dD;
            // tau_k = L (q_k0 + q_k1 / 2 + q_k2 / 3), u_k = sum_j q_kj F_j, and Q1, Q2 move the correction
            const float3 weight_factor = color_factor * F;
            weight_factor_segments[i] = weight_factor;
            dC_dq0_segments[i] = length * dC_dD - weight_factor.x * color;
            dC_dq1_segments[i] = (0.5f * length) * (dC_dD + color_factor * H_ba) - weight_factor.y * color;
            dC_dq2_segments[i] = ((1.0f / 3.0f) * length) * (dC_dD + color_factor * H_ca) - weight_factor.z * color;
            dC_dt0_segments[i] = dC_dD * dD_dt0 + color_factor * dcolor_dt0;
            dC_dt1_segments[i] = dC_dD * dD_dt1 + color_factor * dcolor_dt1;
        }
        // fragment k is active on the segments between the positions of its entry and exit events
        unsigned char event_positions[n_events];
        for (int i = 0; i < n_events; ++i) event_positions[intersection_core_indices[i]] = i;
        #pragma unroll
        for (int k = 0; k < n_core; ++k) {
            if (t0s_core[k] == __FLT_MAX__) continue; // empty slot
            const int entry_position = event_positions[2 * k];
            const int exit_position = event_positions[2 * k + 1];
            const float density = densities_core[k];
            const float center = centers_core[k];
            const float half_length_rcp = half_length_rcps_core[k];
            // with A_j = d C / d q_kj = weight_factor_j c_k + dC_dq_j, w0 = (t0 - center) / h, and r = length / h:
            // d C / d P = sum A_0 - B, d C / d center = 2 P / h sum W, and d C / d h = 2 P / h sum B for
            // B = w0^2 A_0 + 2 w0 r A_1 + r^2 A_2 and W = w0 A_0 + r A_1; the factors of c_k are summed as scalars
            float3 A_sum = make_float3(0.0f);
            float3 B_sum = make_float3(0.0f);
            float3 W_sum = make_float3(0.0f);
            float a_sum = 0.0f;
            float b_sum = 0.0f;
            float w_sum = 0.0f;
            float weight_sum = 0.0f;
            for (int i = entry_position; i < exit_position; ++i) {
                const float t0 = intersections[i];
                const float length = fmaxf(intersections[i + 1] - t0, 0.0f);
                const float w0 = (t0 - center) * half_length_rcp;
                const float r = length * half_length_rcp;
                // q_k = P (1 - w0^2, -2 w0 r, -r^2), zero where the clamped profile vanishes
                const float mask = 1.0f - w0 * w0 - w0 * r - r * r * (1.0f / 3.0f) > 0.0f ? 1.0f : 0.0f;
                const float3 weight_factor = weight_factor_segments[i];
                const float3 dC_dq0 = dC_dq0_segments[i];
                const float3 dC_dq1 = dC_dq1_segments[i];
                const float3 dC_dq2 = dC_dq2_segments[i];
                const float w0_masked = w0 * mask;
                const float r_masked = r * mask;
                const float w0_sq = w0 * w0_masked;
                const float w0_r = 2.0f * w0 * r_masked;
                const float r_sq = r * r_masked;
                const float a = mask * weight_factor.x;
                const float b = w0_sq * weight_factor.x + w0_r * weight_factor.y + r_sq * weight_factor.z;
                a_sum += a;
                b_sum += b;
                w_sum += w0_masked * weight_factor.x + r_masked * weight_factor.y;
                weight_sum += fmaxf(a - b, 0.0f);
                A_sum += mask * dC_dq0;
                B_sum += w0_sq * dC_dq0 + w0_r * dC_dq1 + r_sq * dC_dq2;
                W_sum += w0_masked * dC_dq0 + r_masked * dC_dq1;
            }
            const float3 color = colors_core[k];
            const float3 dC_dhalf_length = b_sum * color + B_sum;
            const float3 dC_dcenter = w_sum * color + W_sum;
            const float4 dC_dP_and_weight = make_float4(a_sum * color + A_sum - dC_dhalf_length, density * weight_sum);
            const float endpoint_factor = density * half_length_rcp * ray_direction_view_z_rcp;
            float3 dC_dz_min = endpoint_factor * (dC_dcenter - dC_dhalf_length);
            float3 dC_dz_max = endpoint_factor * (dC_dcenter + dC_dhalf_length);
            // the entry event starts segment entry and ends segment entry - 1, the exit event likewise
            if (!((clipped_near_core >> k) & 1u)) {
                if (entry_position < n_segments) dC_dz_min += ray_direction_view_z_rcp * dC_dt0_segments[entry_position];
                if (entry_position > 0) dC_dz_min += ray_direction_view_z_rcp * dC_dt1_segments[entry_position - 1];
            }
            if (!((clipped_far_core >> k) & 1u)) {
                if (exit_position < n_segments) dC_dz_max += ray_direction_view_z_rcp * dC_dt0_segments[exit_position];
                dC_dz_max += ray_direction_view_z_rcp * dC_dt1_segments[exit_position - 1];
            }
            pixel_grad_info_core_density_color[n_pixels * k + pixel_idx] = dC_dP_and_weight;
            pixel_grad_info_core_t0[n_pixels * k + pixel_idx] = dC_dz_min;
            pixel_grad_info_core_t1[n_pixels * k + pixel_idx] = dC_dz_max;
        }
        if constexpr (variance) {
            // as in precompute_gradients with tau_k / P_k as the length
            #pragma unroll
            for (int k = 0; k < n_core; ++k) {
                if (t0s_core[k] == __FLT_MAX__) continue;
                const float half_length_rcp = half_length_rcps_core[k];
                const float w0 = (t0s_core[k] - centers_core[k]) * half_length_rcp;
                const float w1 = (t1s_core[k] - centers_core[k]) * half_length_rcp;
                const float length = (t1s_core[k] - t0s_core[k]) * (1.0f - (w0 * w0 + w0 * w1 + w1 * w1) * (1.0f / 3.0f));
                const float3 dC_dP = make_float3(pixel_grad_info_core_density_color[n_pixels * k + pixel_idx]);
                const float core_term = alpha_core > 0.0f ? dot(color_core, color_core) / alpha_core : 0.0f;
                const float dcore_dP = alpha_core > 0.0f ? (2.0f * dot(color_core, dC_dP + length * (color_pixel - color_core)) - core_term * length * (1.0f - alpha_core)) / alpha_core : 0.0f;
                pixel_grad_info_core_second_moment[n_pixels * k + pixel_idx] = dcore_dP - length * (second_moment_pixel - core_term);
            }
        }
    }

    // re-run of the core blending for the gradient precompute: for every core fragment the segment walk is replayed
    // (O(K^3)) accumulating d(pixel color) / d {density, color, t0, t1} of that fragment, which the backward pass
    // contracts with the incoming pixel gradient; endpoint gradients go to the fragment owning the event, so tied
    // endpoints (e.g., fresh clones) stay exact; with variance, d(second moment) / d density is stored as well, with the
    // core entering the second moment as one fragment of its mean color (|C_core|^2 / A_core)
    template <bool variance = false>
    __device__ inline void precompute_gradients(
        const float (&intersections)[n_events],
        const unsigned char (&intersection_core_indices)[n_events],
        const int n_valid_core,
        const float (&t0s_core)[n_core],
        const float (&t1s_core)[n_core],
        const float3 (&colors_core)[n_core],
        const float (&densities_core)[n_core],
        const float3 color_pixel,
        float4* __restrict__ pixel_grad_info_core_density_color,
        float3* __restrict__ pixel_grad_info_core_t0,
        float3* __restrict__ pixel_grad_info_core_t1,
        const uint n_pixels,
        const uint pixel_idx,
        const float3 color_core = make_float3(0.0f),
        const float alpha_core = 0.0f,
        const float second_moment_pixel = 0.0f,
        float* __restrict__ pixel_grad_info_core_second_moment = nullptr)
    {
        #pragma unroll
        for (int k = 0; k < n_core; ++k) {
            if (t0s_core[k] == __FLT_MAX__) continue; // empty slot

            float density_accum = 0.0f;
            float3 unnormalized_color_accum = make_float3(0.0f);
            float3 color_pixel_after = color_pixel;
            float transmittance_core = 1.0f;
            int n_overlapping_primitives = 0;

            float3 dC_ddensity_accum = make_float3(0.0f);
            float dC_dcolor_accum = 0.0f;
            float3 dC_dt0_accum = make_float3(0.0f);
            float3 dC_dt1_accum = make_float3(0.0f);

            const float3 primitive_color = colors_core[k];
            const float primitive_density = densities_core[k];
            const float primitive_t0 = t0s_core[k];
            const float primitive_t1 = t1s_core[k];

            for (int i = 0; i < n_valid_core * 2 - 1; ++i) {
                // gather control flow info for interval
                const unsigned char t0_encoded_core_idx = intersection_core_indices[i];
                const unsigned char t0_core_idx = t0_encoded_core_idx / 2;
                const bool t0_is_entry = t0_encoded_core_idx % 2 == 0;
                const float t0 = intersections[i];
                const float t1 = intersections[i + 1];

                if (t0 > primitive_t1) break; // in this case we are guaranteed to be done

                // own boundary event: moving it inserts or removes a slab of this primitive's density,
                // dC/dt = -/+ density * (color * T - C_after) with the state in front of the event
                if (t0_core_idx == k) {
                    const float3 dC_dt_event = primitive_density * (primitive_color * transmittance_core - color_pixel_after);
                    if (t0_is_entry) dC_dt0_accum -= dC_dt_event;
                    else dC_dt1_accum += dC_dt_event;
                }

                // skip if interval is empty and reset accumulators to avoid floating point precision issues
                n_overlapping_primitives += t0_is_entry ? 1 : -1;
                if (n_overlapping_primitives == 0) {
                    density_accum = 0.0f;
                    unnormalized_color_accum = make_float3(0.0f);
                    continue;
                }

                // update interval accumulators
                const float density = densities_core[t0_core_idx];
                const float delta_density = t0_is_entry ? density : -density;
                density_accum = fmaxf(density_accum + delta_density, 0.0f);
                unnormalized_color_accum = fmaxf(unnormalized_color_accum + delta_density * colors_core[t0_core_idx], 0.0f);
                const float density_accum_rcp = 1.0f / fmaxf(density_accum, config::epsilon);
                const float3 color = unnormalized_color_accum * density_accum_rcp;

                // skip collapsed intervals
                if (t0 == t1) continue;

                // compute interval contribution
                const float delta = fmaxf(t1 - t0, 0.0f);
                const float alpha = one_minus_exp(density_accum * delta);
                const float blending_weight = alpha * transmittance_core;
                color_pixel_after -= blending_weight * color;
                transmittance_core *= 1.0f - alpha;

                // check if primitive can possibly participate in the interval at this point
                if (t1 < primitive_t0) continue;

                // compute gradients
                const float3 dC_dtau = color * transmittance_core - color_pixel_after;
                const float dC_dcolor = blending_weight;
                const float dcolor_dprimitive_color = primitive_density * density_accum_rcp;
                const float dC_dprimitive_color = dC_dcolor * dcolor_dprimitive_color;
                const float3 dcolor_dprimitive_density = (primitive_color - color) * density_accum_rcp;
                const float3 dC_dprimitive_density = dC_dcolor * dcolor_dprimitive_density + dC_dtau * delta;

                // accumulate gradients where required
                if (t0 >= primitive_t0 && t1 <= primitive_t1) {
                    dC_dcolor_accum += dC_dprimitive_color;
                    dC_ddensity_accum += dC_dprimitive_density;
                }
            }
            // the deepest breakpoint starts no segment; if it is this primitive's exit, it sees the final state
            if (intersection_core_indices[2 * n_valid_core - 1] == 2 * k + 1) {
                dC_dt1_accum += primitive_density * (primitive_color * transmittance_core - color_pixel_after);
            }

            pixel_grad_info_core_t0[n_pixels * k + pixel_idx] = dC_dt0_accum;
            pixel_grad_info_core_t1[n_pixels * k + pixel_idx] = dC_dt1_accum;
            pixel_grad_info_core_density_color[n_pixels * k + pixel_idx] = make_float4(dC_ddensity_accum, dC_dcolor_accum);
            if constexpr (variance) {
                // d C_core / d density = dC_ddensity_accum + length * (C - C_core) and d A_core / d density = length * (1 - A_core); the tail scales with the core transmittance
                const float length = primitive_t1 - primitive_t0;
                const float core_term = alpha_core > 0.0f ? dot(color_core, color_core) / alpha_core : 0.0f;
                const float dcore_ddensity = alpha_core > 0.0f ? (2.0f * dot(color_core, dC_ddensity_accum + length * (color_pixel - color_core)) - core_term * length * (1.0f - alpha_core)) / alpha_core : 0.0f;
                pixel_grad_info_core_second_moment[n_pixels * k + pixel_idx] = dcore_ddensity - length * (second_moment_pixel - core_term);
            }
        }
    }

    // mip-NeRF 360 distortion gradients (core-only), Passes B and C. With g_i = dL/dw_i the chain through the
    // compositing weights w_i = T_i * alpha_i gives
    //     dL/dtau_i = g_i * T_{i+1} - sum_{j>i} g_j * w_j,
    // so Pass B accumulates the total G = sum_j g_j * w_j and Pass C turns G minus a running inclusive prefix into the
    // suffix term. Both passes replay the forward event walk exactly (fresh accumulators, same reset-on-empty behavior);
    // per-segment quantities are recomputed from the running prefixes and the Pass-A totals (dist_W/dist_WC). Pass C
    // scatters d dist / d {density, t0, t1} into the per-fragment slots (thread-exclusive, plain +=); segment endpoint
    // gradients combine the optical-depth path (-/+ D) with the s-space metric path (dL/dc, dL/dds times ds/dt) and
    // go to the fragments owning the segment endpoints, also for collapsed segments (the discrete distortion is not
    // differentiable at tied breakpoints; these are the partials for the fixed event order). The density lane matches
    // the backend's grad_density chain (dtau/ddensity_k = delta).
    __device__ inline void precompute_distortion_gradients(
        const float (&intersections)[n_events],
        const unsigned char (&intersection_core_indices)[n_events],
        const int n_valid_core,
        const float (&t0s_core)[n_core],
        const float (&t1s_core)[n_core],
        const float (&densities_core)[n_core],
        const float distortion_s_scale,
        const bool distortion_normalize,
        const float dist_accum,
        const float dist_W,
        const float dist_WC,
        float4* __restrict__ pixel_grad_info_core_distortion,
        const uint n_pixels,
        const uint pixel_idx)
    {
        #pragma unroll
        for (int k = 0; k < n_core; ++k) {
            if (t0s_core[k] == __FLT_MAX__) continue;  // backward skips unused slots
            pixel_grad_info_core_distortion[n_pixels * k + pixel_idx] = make_float4(0.0f);
        }
        // normalized variant: L_hat = L / max(W, eps)^2. The per-weight gradient becomes
        // g_hat = (g - 2 L / W) / W^2 -- the -2L/W redistribution term appears because W
        // itself depends on every weight; it vanishes in the clamped regime (W <= eps),
        // where the denominator is constant. Geometry paths (dL/dc, dL/dds) scale by 1/W^2.
        const float W_clamped = fmaxf(dist_W, distortion_w_eps);
        const float norm_scale = distortion_normalize ? 1.0f / (W_clamped * W_clamped) : 1.0f;
        const float g_shift = (distortion_normalize && dist_W > distortion_w_eps) ? 2.0f * dist_accum / dist_W : 0.0f;
        float G = 0.0f;
        {   // Pass B
            float density_accum = 0.0f;
            float transmittance_core = 1.0f;
            int n_overlapping_primitives = 0;
            float W_pre = 0.0f, WC_pre = 0.0f;
            for (int i = 0; i < n_valid_core * 2 - 1; ++i) {
                const unsigned char t0_encoded_core_idx = intersection_core_indices[i];
                const bool t0_is_entry = t0_encoded_core_idx % 2 == 0;
                n_overlapping_primitives += t0_is_entry ? 1 : -1;
                if (n_overlapping_primitives == 0) {
                    density_accum = 0.0f;
                    continue;
                }
                const unsigned char t0_core_idx = t0_encoded_core_idx / 2;
                const float density = densities_core[t0_core_idx];
                density_accum = fmaxf(density_accum + (t0_is_entry ? density : -density), 0.0f);
                const float t0 = intersections[i];
                const float t1 = intersections[i + 1];
                if (t0 == t1) continue;  // collapsed interval
                const float delta = fmaxf(t1 - t0, 0.0f);
                const float alpha = one_minus_exp(density_accum * delta);
                const float w = alpha * transmittance_core;
                transmittance_core *= 1.0f - alpha;
                const float s0 = power_transform(t0, distortion_s_scale);
                const float s1 = power_transform(t1, distortion_s_scale);
                const float c = 0.5f * (s0 + s1);
                const float W_suf = dist_W - W_pre - w;
                const float WC_suf = dist_WC - WC_pre - w * c;
                float g = 2.0f * (c * W_pre - WC_pre) + 2.0f * (WC_suf - c * W_suf) + (2.0f / 3.0f) * w * (s1 - s0);
                g = norm_scale * (g - g_shift);
                G += g * w;
                W_pre += w;
                WC_pre += w * c;
            }
        }
        {   // Pass C
            float density_accum = 0.0f;
            float transmittance_core = 1.0f;
            int n_overlapping_primitives = 0;
            float W_pre = 0.0f, WC_pre = 0.0f, P_incl = 0.0f;
            for (int i = 0; i < n_valid_core * 2 - 1; ++i) {
                const unsigned char t0_encoded_core_idx = intersection_core_indices[i];
                const bool t0_is_entry = t0_encoded_core_idx % 2 == 0;
                n_overlapping_primitives += t0_is_entry ? 1 : -1;
                if (n_overlapping_primitives == 0) {
                    density_accum = 0.0f;
                    continue;
                }
                const unsigned char t0_core_idx = t0_encoded_core_idx / 2;
                const float density = densities_core[t0_core_idx];
                density_accum = fmaxf(density_accum + (t0_is_entry ? density : -density), 0.0f);
                const float t0 = intersections[i];
                const float t1 = intersections[i + 1];
                const float delta = fmaxf(t1 - t0, 0.0f);
                const float alpha = one_minus_exp(density_accum * delta);
                const float w = alpha * transmittance_core;
                transmittance_core *= 1.0f - alpha;  // now T_{i+1}
                float ds0_dt, ds1_dt;
                const float s0 = power_transform(t0, distortion_s_scale, &ds0_dt);
                const float s1 = power_transform(t1, distortion_s_scale, &ds1_dt);
                const float c = 0.5f * (s0 + s1);
                const float W_suf = dist_W - W_pre - w;
                const float WC_suf = dist_WC - WC_pre - w * c;
                float g = 2.0f * (c * W_pre - WC_pre) + 2.0f * (WC_suf - c * W_suf) + (2.0f / 3.0f) * w * (s1 - s0);
                g = norm_scale * (g - g_shift);
                P_incl += g * w;
                const float dL_dtau = g * transmittance_core - (G - P_incl);
                const float dL_dc = norm_scale * 2.0f * w * (W_pre - W_suf);
                const float dL_dds = norm_scale * (1.0f / 3.0f) * w * w;
                const float ddist_dt0_seg = dL_dtau * (-density_accum) + (0.5f * dL_dc - dL_dds) * ds0_dt;
                const float ddist_dt1_seg = dL_dtau * density_accum + (0.5f * dL_dc + dL_dds) * ds1_dt;
                W_pre += w;
                WC_pre += w * c;
                if (delta > 0.0f) {
                    #pragma unroll
                    for (int k = 0; k < n_core; ++k) {  // dtau/ddensity_k = delta
                        if (t0 >= t0s_core[k] && t1 <= t1s_core[k]) pixel_grad_info_core_distortion[n_pixels * k + pixel_idx].x += dL_dtau * delta;
                    }
                }
                const unsigned char t1_encoded_core_idx = intersection_core_indices[i + 1];
                pixel_grad_info_core_distortion[n_pixels * t0_core_idx + pixel_idx] += t0_is_entry ? make_float4(0.0f, ddist_dt0_seg, 0.0f, 0.0f) : make_float4(0.0f, 0.0f, ddist_dt0_seg, 0.0f);
                pixel_grad_info_core_distortion[n_pixels * (t1_encoded_core_idx / 2) + pixel_idx] += t1_encoded_core_idx % 2 == 0 ? make_float4(0.0f, ddist_dt1_seg, 0.0f, 0.0f) : make_float4(0.0f, 0.0f, ddist_dt1_seg, 0.0f);
            }
        }
    }

    // precompute_distortion_gradients() for the epanechnikov falloff; the slots hold d dist / d {P, z_min, z_max}; the
    // segment optical depths and end densities come from precompute_gradients_epanechnikov(), Pass C stores the
    // per-segment gradients and, as there, every slot is written once
    __device__ inline void precompute_distortion_gradients_epanechnikov(
        const float (&intersections)[n_events],
        const unsigned char (&intersection_core_indices)[n_events],
        const int n_valid_core,
        const float (&t0s_core)[n_core],
        const float (&densities_core)[n_core],
        const float (&centers_core)[n_core],
        const float (&half_length_rcps_core)[n_core],
        const uint clipped_near_core,
        const uint clipped_far_core,
        const float ray_direction_view_z_rcp,
        const float (&D_segments)[n_events - 1],
        const float (&rho_t0_segments)[n_events - 1],
        const float (&rho_t1_segments)[n_events - 1],
        const float distortion_s_scale,
        const bool distortion_normalize,
        const float dist_accum,
        const float dist_W,
        const float dist_WC,
        float4* __restrict__ pixel_grad_info_core_distortion,
        const uint n_pixels,
        const uint pixel_idx)
    {
        const int n_segments = n_valid_core * 2 - 1;
        float dL_dD_segments[n_events - 1];
        float ddist_dt0_segments[n_events - 1];
        float ddist_dt1_segments[n_events - 1];
        const float W_clamped = fmaxf(dist_W, distortion_w_eps);
        const float norm_scale = distortion_normalize ? 1.0f / (W_clamped * W_clamped) : 1.0f;
        const float g_shift = (distortion_normalize && dist_W > distortion_w_eps) ? 2.0f * dist_accum / dist_W : 0.0f;
        float G = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {  // Pass B accumulates G, Pass C stores the segment gradients
            float transmittance_core = 1.0f;
            float W_pre = 0.0f, WC_pre = 0.0f, P_incl = 0.0f;
            uint active = 0u;
            for (int i = 0; i < n_segments; ++i) {
                active ^= 1u << (intersection_core_indices[i] / 2);
                if (active == 0u) {
                    if (pass == 1) {
                        dL_dD_segments[i] = 0.0f;
                        ddist_dt0_segments[i] = 0.0f;
                        ddist_dt1_segments[i] = 0.0f;
                    }
                    continue;
                }
                const float t0 = intersections[i];
                const float t1 = intersections[i + 1];
                const float D = D_segments[i];
                const float alpha = one_minus_exp(D);
                const float w = alpha * transmittance_core;
                transmittance_core *= 1.0f - alpha;  // now T_{i+1}
                float ds0_dt, ds1_dt;
                const float s0 = power_transform(t0, distortion_s_scale, &ds0_dt);
                const float s1 = power_transform(t1, distortion_s_scale, &ds1_dt);
                const float c = 0.5f * (s0 + s1);
                const float W_suf = dist_W - W_pre - w;
                const float WC_suf = dist_WC - WC_pre - w * c;
                float g = 2.0f * (c * W_pre - WC_pre) + 2.0f * (WC_suf - c * W_suf) + (2.0f / 3.0f) * w * (s1 - s0);
                g = norm_scale * (g - g_shift);
                if (pass == 0) {
                    G += g * w;
                    W_pre += w;
                    WC_pre += w * c;
                    continue;
                }
                P_incl += g * w;
                const float dL_dD = g * transmittance_core - (G - P_incl);
                const float dL_dc = norm_scale * 2.0f * w * (W_pre - W_suf);
                const float dL_dds = norm_scale * (1.0f / 3.0f) * w * w;
                W_pre += w;
                WC_pre += w * c;
                dL_dD_segments[i] = dL_dD;
                ddist_dt0_segments[i] = -dL_dD * rho_t0_segments[i] + (0.5f * dL_dc - dL_dds) * ds0_dt; // d D / d t0 = -rho(t0)
                ddist_dt1_segments[i] = dL_dD * rho_t1_segments[i] + (0.5f * dL_dc + dL_dds) * ds1_dt; // d D / d t1 = rho(t1)
            }
        }
        // fragment k is active on the segments between the positions of its entry and exit events
        unsigned char event_positions[n_events];
        for (int i = 0; i < n_events; ++i) event_positions[intersection_core_indices[i]] = i;
        #pragma unroll
        for (int k = 0; k < n_core; ++k) {
            if (t0s_core[k] == __FLT_MAX__) continue;  // backward skips unused slots
            const int entry_position = event_positions[2 * k];
            const int exit_position = event_positions[2 * k + 1];
            const float density = densities_core[k];
            const float half_length_rcp = half_length_rcps_core[k];
            float3 ddist = make_float3(0.0f); // d dist / d {P, z_min, z_max}
            for (int i = entry_position; i < exit_position; ++i) {
                const float t0 = intersections[i];
                const float length = fmaxf(intersections[i + 1] - t0, 0.0f);
                const float w0 = (t0 - centers_core[k]) * half_length_rcp;
                const float r = length * half_length_rcp;
                const float profile = 1.0f - w0 * w0 - w0 * r - r * r * (1.0f / 3.0f);
                if (!(profile > 0.0f)) continue; // clamped
                const float dL_dD = dL_dD_segments[i];
                const float dD_dw0 = -density * length * (2.0f * w0 + r);
                const float dD_dr = -density * length * (w0 + (2.0f / 3.0f) * r);
                const float dL_dcenter = dL_dD * dD_dw0 * -half_length_rcp;
                const float dL_dhalf_length = dL_dD * (dD_dw0 * w0 + dD_dr * r) * -half_length_rcp;
                ddist += make_float3(
                    dL_dD * length * profile,
                    0.5f * ray_direction_view_z_rcp * (dL_dcenter - dL_dhalf_length),
                    0.5f * ray_direction_view_z_rcp * (dL_dcenter + dL_dhalf_length)
                );
            }
            // the entry event starts segment entry and ends segment entry - 1, the exit event likewise
            if (!((clipped_near_core >> k) & 1u)) {
                if (entry_position < n_segments) ddist.y += ray_direction_view_z_rcp * ddist_dt0_segments[entry_position];
                if (entry_position > 0) ddist.y += ray_direction_view_z_rcp * ddist_dt1_segments[entry_position - 1];
            }
            if (!((clipped_far_core >> k) & 1u)) {
                if (exit_position < n_segments) ddist.z += ray_direction_view_z_rcp * ddist_dt0_segments[exit_position];
                ddist.z += ray_direction_view_z_rcp * ddist_dt1_segments[exit_position - 1];
            }
            pixel_grad_info_core_distortion[n_pixels * k + pixel_idx] = make_float4(ddist, 0.0f);
        }
    }

}
