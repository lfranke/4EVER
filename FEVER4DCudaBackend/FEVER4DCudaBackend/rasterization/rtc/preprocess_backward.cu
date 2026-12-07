// jit-compiled backward preprocess kernel of the 4d ray-ellipsoid renderer for every appearance model
// (JIT_APPEARANCE_MODEL: 0 = precomputed colors, 1 = sh, 2 = spherical voronoi, 3 = nasg, 4 = nasgabor, 5 = neural, 6 = sb);
// the token preamble, helper_math.h, appearance_params.h, preprocess_common.cuh, and the selected appearance file are
// prepended by the loader (plus, for the neural model, the tcnn-generated eval_model and backward_eval_model)
//
// the blend backward accumulates the raw gradient w.r.t. the activated per-primitive color into grad_color, the
// gradients w.r.t. the local-to-view transform rows into grad_MT1/2/3, and the gradient w.r.t. the filtered
// (log-)density into grad_opacities (overwritten here with the gradient w.r.t. the raw opacity); this kernel recovers
// the color activation derivative from the stored (post-activation) primitive color, backpropagates through the
// appearance model (for precomputed colors the raw gradient is returned to python untouched), through the
// ray-ellipsoid geometry of the conditional 3d primitive (loaded from the forward pass' stash), and through the
// temporal slicing onto the 4d parameters (temporal mean/scale and the isoclinic rotation pair); grad_density_shielded
// (color variance loss) reaches the raw opacity only, not the dilation or the slice factor
//
// neural only: backward_eval_model consumes the forward context written by the forward preprocess kernel, accumulates
// loss-scaled parameter gradients via block-wide reduction + atomics (requires the dynamic shared memory the launcher
// passes), and returns input gradients via dL_dx, no early exits are allowed before it
//
// JIT_KERNEL_NAME expands to preprocess_backward_{precomputed|sh|sv|nasg|nasgabor|neural|sb}_m{mode}_cu

__global__ void JIT_KERNEL_NAME(
    const float3* __restrict__ spatial_means,
    const float* __restrict__ temporal_means,
    const float3* __restrict__ spatial_scales,
    const float* __restrict__ temporal_scales,
    const float4* __restrict__ left_isoclinic_rotations,
    const float4* __restrict__ right_isoclinic_rotations,
    const float* __restrict__ opacities,
    const fever4d::AppearanceInputs appearance,
    const float4* __restrict__ w2c,
    const float3* __restrict__ cam_position_tensor,
    const uint32_t* __restrict__ primitive_n_touched_tiles,
    const float* __restrict__ primitive_cov3d,
    const float* __restrict__ primitive_mean3d,
    const float4* __restrict__ primitive_color_density,
    const float4* __restrict__ grad_MT1,
    const float4* __restrict__ grad_MT2,
    const float4* __restrict__ grad_MT3,
    const float* __restrict__ grad_color,
    float3* __restrict__ grad_spatial_means,
    float* __restrict__ grad_temporal_means,
    float3* __restrict__ grad_spatial_scales,
    float* __restrict__ grad_temporal_scales,
    float4* __restrict__ grad_left_isoclinic_rotations,
    float4* __restrict__ grad_right_isoclinic_rotations,
    float* __restrict__ grad_opacities,
    const float* __restrict__ grad_density_shielded,
    const fever4d::AppearanceGradients grad_appearance,
    float* __restrict__ densification_info,
    const float3* __restrict__ grad_position_view_abs,
    const uint32_t n_primitives,
    const uint32_t appearance_degree,
    const float max_focal,
    const bool proper_antialiasing,
    const float timestamp,
    const bool render_base)
{
    using namespace fever4d;
    const uint32_t thread_idx = blockIdx.x * blockDim.x + threadIdx.x;

#if JIT_APPEARANCE_MODEL == 5
    // advance the forward context pointer to this warp's segment (must match preprocess_forward_cu)
    const uint8_t* fwd_ctx = appearance.fwd_ctx + ((threadIdx.x / 32) * 32 + blockIdx.x * blockDim.x) * JIT_CTX_BYTES;

    // no early exits are allowed before the mlp backward: its parameter gradient reduction is block-wide,
    // so every thread of the block must reach it (non-contributing lanes carry zero gradients, and warps
    // culled in the forward pass read the forward context segment they zeroed themselves before exiting)
    const uint32_t lane_idx = threadIdx.x % 32;
    const bool valid = thread_idx < n_primitives;
    const uint32_t primitive_idx = valid ? thread_idx : n_primitives - 1;
    const bool contributes = valid && primitive_n_touched_tiles[primitive_idx] > 0;
#elif JIT_APPEARANCE_MODEL != 0
    // threads stay alive until the warp-wide residual gradient write below
    const uint32_t lane_idx = threadIdx.x % 32;
    if (thread_idx - lane_idx >= n_primitives) return;
    const bool valid = thread_idx < n_primitives;
    const uint32_t primitive_idx = valid ? thread_idx : n_primitives - 1;
    const bool contributes = valid && primitive_n_touched_tiles[primitive_idx] > 0;
#else
    const uint32_t primitive_idx = thread_idx;
    if (primitive_idx >= n_primitives) return;
    constexpr bool valid = true;
    const bool contributes = primitive_n_touched_tiles[primitive_idx] > 0;
#endif

    // gradients are not zero-initialized
    if (valid && !contributes) {
        grad_spatial_means[primitive_idx] = make_float3(0.0f, 0.0f, 0.0f);
        grad_temporal_means[primitive_idx] = 0.0f;
        grad_spatial_scales[primitive_idx] = make_float3(0.0f, 0.0f, 0.0f);
        grad_temporal_scales[primitive_idx] = 0.0f;
        grad_left_isoclinic_rotations[primitive_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        grad_right_isoclinic_rotations[primitive_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if JIT_APPEARANCE_MODEL == 0
        grad_appearance.precomputed_colors[primitive_idx] = make_float3(0.0f, 0.0f, 0.0f);
#endif
    }
#if JIT_APPEARANCE_MODEL == 0
    if (!contributes) return;
#endif

    // load camera data
    const float3 cam_position = cam_position_tensor[0];

    // raw gradient w.r.t. the activated primitive color, as accumulated by the blend backward
    const float3 dL_dcolor = contributes ? make_float3(grad_color[primitive_idx], grad_color[n_primitives + primitive_idx], grad_color[2 * n_primitives + primitive_idx]) : make_float3(0.0f, 0.0f, 0.0f);
#if JIT_APPEARANCE_MODEL != 0
    // the color activation derivative is recovered from the stored (post-activation) primitive color
    const float3 color = contributes ? make_float3(primitive_color_density[primitive_idx]) : make_float3(0.0f, 0.0f, 0.0f);
    const float3 dL_dpre = color_activation_grad(color) * dL_dcolor;

    // shared base gradient
    if (valid) grad_appearance.base_colors[primitive_idx] = contributes && render_base ? base_activation_grad(appearance.base_colors[primitive_idx]) * dL_dpre : make_float3(0.0f, 0.0f, 0.0f);
#endif

    // load spatial 3d mean (the appearance models take it as the primitive position, see preprocess_forward.cu)
    const float3 spatial_mean = spatial_means[primitive_idx];

    float3 dL_dspatial_mean_from_color = make_float3(0.0f, 0.0f, 0.0f);
#if JIT_APPEARANCE_MODEL == 0
    grad_appearance.precomputed_colors[primitive_idx] = dL_dcolor;
#else
    // residual parameters per primitive and those used at the current appearance degree
#if JIT_APPEARANCE_MODEL == 1
    constexpr uint32_t n_residual_params = 3 * JIT_SH_REST_BASES;
    const uint32_t n_active_residual_params = 3 * ((appearance_degree + 1) * (appearance_degree + 1) - 1);
#elif JIT_APPEARANCE_MODEL == 2
    constexpr uint32_t n_residual_params = sv_params_per_site * JIT_SV_N_SITES;
    const uint32_t n_active_residual_params = sv_params_per_site * appearance_degree;
#elif JIT_APPEARANCE_MODEL == 3
    constexpr uint32_t n_residual_params = nasg_params_per_lobe * JIT_NASG_N_LOBES;
    const uint32_t n_active_residual_params = nasg_params_per_lobe * appearance_degree;
#elif JIT_APPEARANCE_MODEL == 4
    constexpr uint32_t n_residual_params = nasgabor_params_per_lobe * JIT_NASGABOR_N_LOBES;
    const uint32_t n_active_residual_params = nasgabor_params_per_lobe * appearance_degree;
#elif JIT_APPEARANCE_MODEL == 5
    constexpr uint32_t n_residual_params = JIT_N_FEATURE_DIMS;
    const uint32_t n_active_residual_params = appearance_degree > 0 ? JIT_N_FEATURE_DIMS : 0;
#elif JIT_APPEARANCE_MODEL == 6
    constexpr uint32_t n_residual_params = sb_params_per_lobe * JIT_SB_N_LOBES;
    const uint32_t n_active_residual_params = sb_params_per_lobe * appearance_degree;
#endif

    // residual gradients are collected in shared memory for a coalesced write unless they exceed the static maximum
    // of 48 KiB (32 KiB for neural, leaving room for the dynamic shared memory of the mlp backward)
    constexpr bool collect_residual_gradients = n_residual_params > 0 && n_residual_params * config::block_size_preprocess * sizeof(float) <= (JIT_APPEARANCE_MODEL == 5 ? 32768 : 49152);
    __shared__ __align__(16) float collected_grad_residual_params[collect_residual_gradients ? config::block_size_preprocess * n_residual_params : 1];
    float* grad_residual_params_primitive = collect_residual_gradients
        ? collected_grad_residual_params + threadIdx.x * n_residual_params
        : grad_appearance.residual_params + primitive_idx * n_residual_params;
#if JIT_APPEARANCE_MODEL == 1
    if (contributes) dL_dspatial_mean_from_color = sh_residual_backward(
        reinterpret_cast<const float3*>(appearance.residual_params),
        dL_dpre,
        reinterpret_cast<float3*>(grad_residual_params_primitive),
        spatial_mean, cam_position, primitive_idx,
        appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 2
    if (contributes) dL_dspatial_mean_from_color = sv_residual_backward(
        appearance.residual_params,
        dL_dpre,
        grad_residual_params_primitive,
        spatial_mean, cam_position, primitive_idx,
        appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 3
    if (contributes) dL_dspatial_mean_from_color = nasg_residual_backward(
        appearance.residual_params,
        dL_dpre,
        grad_residual_params_primitive,
        spatial_mean, cam_position, primitive_idx,
        appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 4
    if (contributes) dL_dspatial_mean_from_color = nasgabor_residual_backward(
        appearance.residual_params,
        dL_dpre,
        grad_residual_params_primitive,
        spatial_mean, cam_position, primitive_idx,
        appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 5
    dL_dspatial_mean_from_color = neural_residual_backward(
        appearance,
        dL_dpre,
        grad_appearance,
        grad_residual_params_primitive,
        spatial_mean, cam_position, fwd_ctx,
        primitive_idx, n_primitives,
        appearance_degree,
        contributes
    );
#elif JIT_APPEARANCE_MODEL == 6
    if (contributes) dL_dspatial_mean_from_color = sb_residual_backward(
        appearance.residual_params,
        dL_dpre,
        grad_residual_params_primitive,
        spatial_mean, cam_position, primitive_idx,
        appearance_degree
    );
#endif
    // zero the gradients of inactive residual parameters and invisible primitives
    if (valid) for (uint32_t i = contributes ? n_active_residual_params : 0; i < n_residual_params; i++) grad_residual_params_primitive[i] = 0.0f;

    if (collect_residual_gradients) {
        __syncwarp();
        // warp-wide write using 16 byte stores where possible (the warp's first primitive is a multiple of 32)
        const uint32_t warp_primitive_offset = thread_idx - lane_idx;
        // the neural model keeps warps past the last primitive alive, which must not write
        const uint32_t n_floats_warp = warp_primitive_offset < n_primitives ? min(32u, n_primitives - warp_primitive_offset) * n_residual_params : 0;
        const float* collected_grad_residual_params_warp = collected_grad_residual_params + (threadIdx.x - lane_idx) * n_residual_params;
        float* grad_residual_params_warp = grad_appearance.residual_params + warp_primitive_offset * n_residual_params;
        const uint32_t n_float4_warp = n_floats_warp / 4;
        for (uint32_t i = lane_idx; i < n_float4_warp; i += 32) reinterpret_cast<float4*>(grad_residual_params_warp)[i] = reinterpret_cast<const float4*>(collected_grad_residual_params_warp)[i];
        for (uint32_t i = 4 * n_float4_warp + lane_idx; i < n_floats_warp; i += 32) grad_residual_params_warp[i] = collected_grad_residual_params_warp[i];
    }
    if (!contributes) return;
#endif

    // load camera data
    const float4 M1 = w2c[0];
    const float4 M2 = w2c[1];
    const float4 M3 = w2c[2];
    const float3 M_c1 = make_float3(M1.x, M2.x, M3.x);
    const float3 M_c2 = make_float3(M1.y, M2.y, M3.y);
    const float3 M_c3 = make_float3(M1.z, M2.z, M3.z);

    // load stored conditional 3d mean and covariance (covariance was stored before spatial anti-aliasing)
    const float3 mean3d = make_float3(
        primitive_mean3d[primitive_idx],
        primitive_mean3d[n_primitives + primitive_idx],
        primitive_mean3d[2 * n_primitives + primitive_idx]
    );
    const fever4d::mat3x3_triu cov3d_before_saa = {
        primitive_cov3d[primitive_idx],
        primitive_cov3d[n_primitives + primitive_idx],
        primitive_cov3d[2 * n_primitives + primitive_idx],
        primitive_cov3d[3 * n_primitives + primitive_idx],
        primitive_cov3d[4 * n_primitives + primitive_idx],
        primitive_cov3d[5 * n_primitives + primitive_idx],
    };

    // compute view-space z aka depth
    const float z = dot(make_float3(M3), mean3d) + M3.w;

    // compute conditional 3d primitive
    const float3 raw_spatial_scale = spatial_scales[primitive_idx];
    const float3 spatial_scale = expf(raw_spatial_scale);
    const float4 raw_left_isoclinic_rotation = left_isoclinic_rotations[primitive_idx];
    const float left_norm_sqrt_rcp = rsqrtf(dot(raw_left_isoclinic_rotation, raw_left_isoclinic_rotation));
    const float4 left_normalized = raw_left_isoclinic_rotation * left_norm_sqrt_rcp;
    const float a = left_normalized.x, b = left_normalized.y, c = left_normalized.z, d = left_normalized.w;
    const float4 raw_right_isoclinic_rotation = right_isoclinic_rotations[primitive_idx];
    const float right_norm_sqrt_rcp = rsqrtf(dot(raw_right_isoclinic_rotation, raw_right_isoclinic_rotation));
    const float4 right_normalized = raw_right_isoclinic_rotation * right_norm_sqrt_rcp;
    const float p = right_normalized.x, q = right_normalized.y, r = right_normalized.z, s = right_normalized.w;
    const fever4d::mat4x4 R = {
        a*p - b*q - c*r - d*s, -a*q - b*p + c*s - d*r, -a*r - b*s - c*p + d*q, -a*s + b*r - c*q - d*p,
        a*q + b*p + c*s - d*r, a*p - b*q + c*r + d*s, a*s - b*r - c*q - d*p, -a*r - b*s + c*p - d*q,
        a*r - b*s + c*p + d*q, -a*s - b*r - c*q + d*p, a*p + b*q - c*r + d*s, a*q - b*p - c*s - d*r,
        a*s + b*r - c*q + d*p, a*r - b*s - c*p - d*q, -a*q + b*p - c*s - d*r, a*p + b*q + c*r - d*s
    };
    const float raw_temporal_scale = temporal_scales[primitive_idx];
    const float temporal_scale = expf(raw_temporal_scale);
    const float4 scale = make_float4(spatial_scale, temporal_scale);
    const float4 variance = scale * scale;
    const fever4d::mat4x4 RSS = {
        R.m11 * variance.x, R.m12 * variance.y, R.m13 * variance.z, R.m14 * variance.w,
        R.m21 * variance.x, R.m22 * variance.y, R.m23 * variance.z, R.m24 * variance.w,
        R.m31 * variance.x, R.m32 * variance.y, R.m33 * variance.z, R.m34 * variance.w,
        R.m41 * variance.x, R.m42 * variance.y, R.m43 * variance.z, R.m44 * variance.w
    };
    const fever4d::mat4x4_triu cov4d = {
        RSS.m11 * R.m11 + RSS.m12 * R.m12 + RSS.m13 * R.m13 + RSS.m14 * R.m14,
        RSS.m11 * R.m21 + RSS.m12 * R.m22 + RSS.m13 * R.m23 + RSS.m14 * R.m24,
        RSS.m11 * R.m31 + RSS.m12 * R.m32 + RSS.m13 * R.m33 + RSS.m14 * R.m34,
        RSS.m11 * R.m41 + RSS.m12 * R.m42 + RSS.m13 * R.m43 + RSS.m14 * R.m44,
        RSS.m21 * R.m21 + RSS.m22 * R.m22 + RSS.m23 * R.m23 + RSS.m24 * R.m24,
        RSS.m21 * R.m31 + RSS.m22 * R.m32 + RSS.m23 * R.m33 + RSS.m24 * R.m34,
        RSS.m21 * R.m41 + RSS.m22 * R.m42 + RSS.m23 * R.m43 + RSS.m24 * R.m44,
        RSS.m31 * R.m31 + RSS.m32 * R.m32 + RSS.m33 * R.m33 + RSS.m34 * R.m34,
        RSS.m31 * R.m41 + RSS.m32 * R.m42 + RSS.m33 * R.m43 + RSS.m34 * R.m44,
        RSS.m41 * R.m41 + RSS.m42 * R.m42 + RSS.m43 * R.m43 + RSS.m44 * R.m44
    };
    const float cov4d_m44_rcp = 1.0f / cov4d.m44;
    const float temporal_mean = temporal_means[primitive_idx];
    const float delta_t = timestamp - temporal_mean;
    const float one_minus_k = delta_t * delta_t * cov4d_m44_rcp;
    const float k = 1.0f - one_minus_k;

    // anti-aliasing filter (part 1)
    const float filter_scale_view = z / max_focal; // can be negative but it's fine as only the squared value is used
    const float filter_variance_view = filter_scale_view * filter_scale_view;
    // det(cov3d) = k^3 (s_x s_y s_z s_t)^2 / cov4d_m44
    const float scale_product = scale.x * scale.y * scale.z * scale.w;
    const float determinant_original = k * k * k * scale_product * scale_product * cov4d_m44_rcp;
    const float cov3d_m11_after_saa = cov3d_before_saa.m11 + filter_variance_view;
    const float cov3d_m22_after_saa = cov3d_before_saa.m22 + filter_variance_view;
    const float cov3d_m33_after_saa = cov3d_before_saa.m33 + filter_variance_view;

    // Cholesky decomposition of conditional 3d covariance
    const float L11 = sqrtf(cov3d_m11_after_saa);
    const float L11_rcp = 1.0f / L11;
    const float L21 = cov3d_before_saa.m12 * L11_rcp;
    const float L31 = cov3d_before_saa.m13 * L11_rcp;
    const float L22 = sqrtf(cov3d_m22_after_saa - L21 * L21);
    const float L22_rcp = 1.0f / L22;
    const float L32 = (cov3d_before_saa.m23 - L21 * L31) * L22_rcp;
    const float L33 = sqrtf(cov3d_m33_after_saa - L31 * L31 - L32 * L32);
    // the forward culls failed decompositions, but this recomputation can fail independently
    // (fast-math compiles the same expressions differently in the two kernels) -> skip the
    // primitive instead of dividing by zero/NaN pivots below
    if (!(L33 > 0.0f)) {
        grad_opacities[primitive_idx] = 0.0f;
        grad_spatial_means[primitive_idx] = make_float3(0.0f, 0.0f, 0.0f);
        grad_temporal_means[primitive_idx] = 0.0f;
        grad_spatial_scales[primitive_idx] = make_float3(0.0f, 0.0f, 0.0f);
        grad_temporal_scales[primitive_idx] = 0.0f;
        grad_left_isoclinic_rotations[primitive_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        grad_right_isoclinic_rotations[primitive_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    // load opacity
    const float raw_opacity = opacities[primitive_idx];

    // anti-aliasing filter (part 2)
    const float determinant_filtered = L11 * L22 * L33;
    const float density_peak = opacity2density(raw_opacity, raw_spatial_scale);
    const float density = JIT_DENSITY_FALLOFF == 1 ? k * density_peak : density_peak;  // epanechnikov: peak density of the slice
    const float determinant_original_sqrt = sqrtf(determinant_original);
    const float dilation_factor = proper_antialiasing ? determinant_original_sqrt / determinant_filtered : 1.0f;

    // opacity gradient (reference_delta is detached -> no scale term)
    const float dL_ddensity_filtered = grad_opacities[primitive_idx];
    const float dL_ddensity_filtered_shielded = grad_density_shielded != nullptr ? grad_density_shielded[primitive_idx] : 0.0f;
    const float dL_ddensity = (dL_ddensity_filtered + dL_ddensity_filtered_shielded) * dilation_factor;
    grad_opacities[primitive_idx] = dL_ddensity * density;

    // gradients from anti-aliasing
    const float dL_ddilation_factor = proper_antialiasing ? dL_ddensity_filtered * density : 0.0f;
    const float dL_ddeterminant_original = proper_antialiasing ? dL_ddilation_factor * 0.5f / (determinant_filtered * determinant_original_sqrt) : 0.0f;
    const float dL_dL11_from_filter = dL_ddilation_factor * -dilation_factor / L11;
    const float dL_dL22_from_filter = dL_ddilation_factor * -dilation_factor / L22;
    const float dL_dL33_from_filter = dL_ddilation_factor * -dilation_factor / L33;
    // the determinant of the stored (pre-filter) conditional covariance enters through its adjugate
    const fever4d::mat3x3_triu dL_dcov3d_before_saa_from_filter = {
        dL_ddeterminant_original * (cov3d_before_saa.m22 * cov3d_before_saa.m33 - cov3d_before_saa.m23 * cov3d_before_saa.m23),
        dL_ddeterminant_original * 2.0f * (cov3d_before_saa.m13 * cov3d_before_saa.m23 - cov3d_before_saa.m33 * cov3d_before_saa.m12),
        dL_ddeterminant_original * 2.0f * (cov3d_before_saa.m12 * cov3d_before_saa.m23 - cov3d_before_saa.m22 * cov3d_before_saa.m13),
        dL_ddeterminant_original * (cov3d_before_saa.m11 * cov3d_before_saa.m33 - cov3d_before_saa.m13 * cov3d_before_saa.m13),
        dL_ddeterminant_original * 2.0f * (cov3d_before_saa.m12 * cov3d_before_saa.m13 - cov3d_before_saa.m11 * cov3d_before_saa.m23),
        dL_ddeterminant_original * (cov3d_before_saa.m11 * cov3d_before_saa.m22 - cov3d_before_saa.m12 * cov3d_before_saa.m12)
    };

    // load MT gradient
    const float4 dL_dMT1 = grad_MT1[primitive_idx];
    const float4 dL_dMT2 = grad_MT2[primitive_idx];
    const float4 dL_dMT3 = grad_MT3[primitive_idx];
    const float3 dL_dMT_c1 = make_float3(dL_dMT1.x, dL_dMT2.x, dL_dMT3.x);
    const float3 dL_dMT_c2 = make_float3(dL_dMT1.y, dL_dMT2.y, dL_dMT3.y);
    const float3 dL_dMT_c3 = make_float3(dL_dMT1.z, dL_dMT2.z, dL_dMT3.z);
    const float3 dL_dMT_c4 = make_float3(dL_dMT1.w, dL_dMT2.w, dL_dMT3.w);

    // conditional 3d mean gradient from MT
    const float3 dL_dmean3d_from_MT = make_float3(
        dot(M_c1, dL_dMT_c4),
        dot(M_c2, dL_dMT_c4),
        dot(M_c3, dL_dMT_c4)
    );

    // L gradients from MT
    const float dL_dL11_from_MT = dot(M_c1, dL_dMT_c1);
    const float dL_dL21_from_MT = dot(M_c2, dL_dMT_c1);
    const float dL_dL31_from_MT = dot(M_c3, dL_dMT_c1);
    const float dL_dL22_from_MT = dot(M_c2, dL_dMT_c2);
    const float dL_dL32_from_MT = dot(M_c3, dL_dMT_c2);
    const float dL_dL33_from_MT = dot(M_c3, dL_dMT_c3);

    // total L gradients
    float dL_dL11 = dL_dL11_from_MT + dL_dL11_from_filter;
    float dL_dL21 = dL_dL21_from_MT;
    float dL_dL31 = dL_dL31_from_MT;
    float dL_dL22 = dL_dL22_from_MT + dL_dL22_from_filter;
    float dL_dL32 = dL_dL32_from_MT;
    float dL_dL33 = dL_dL33_from_MT + dL_dL33_from_filter;

    // gradients of conditional 3d covariance from L
    fever4d::mat3x3_triu dL_dcov3d_after_saa = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // L33 = sqrt(m33 - L31^2 - L32^2)
    const float L33_rcp = 1.0f / L33;
    const float dL_dL33_radicand = 0.5f * dL_dL33 * L33_rcp;
    dL_dcov3d_after_saa.m33 += dL_dL33_radicand;
    dL_dL31 += -2.0f * L31 * dL_dL33_radicand;
    dL_dL32 += -2.0f * L32 * dL_dL33_radicand;
    // L32 = (m23 - L21*L31) / L22
    const float dL_dL32_dividend = dL_dL32 * L22_rcp;
    dL_dcov3d_after_saa.m23 += dL_dL32_dividend;
    dL_dL21 += -L31 * dL_dL32_dividend;
    dL_dL31 += -L21 * dL_dL32_dividend;
    dL_dL22 += -L32 * dL_dL32_dividend;
    // L22 = sqrt(m22 - L21^2)
    const float dL_dL22_radicand = 0.5f * dL_dL22 * L22_rcp;
    dL_dcov3d_after_saa.m22 += dL_dL22_radicand;
    dL_dL21 += -2.0f * L21 * dL_dL22_radicand;
    // L31 = m13 / L11
    const float dL_dL31_dividend = dL_dL31 * L11_rcp;
    dL_dcov3d_after_saa.m13 += dL_dL31_dividend;
    dL_dL11 += -L31 * dL_dL31_dividend;
    // L21 = m12 / L11
    const float dL_dL21_dividend = dL_dL21 * L11_rcp;
    dL_dcov3d_after_saa.m12 += dL_dL21_dividend;
    dL_dL11 += -L21 * dL_dL21_dividend;
    // L11 = sqrt(m11)
    const float dL_dL11_radicand = 0.5f * dL_dL11 * L11_rcp;
    dL_dcov3d_after_saa.m11 += dL_dL11_radicand;

    // total conditional 3d covariance gradient
    const fever4d::mat3x3_triu dL_dcov3d = {
        dL_dcov3d_before_saa_from_filter.m11 + dL_dcov3d_after_saa.m11,
        dL_dcov3d_before_saa_from_filter.m12 + dL_dcov3d_after_saa.m12,
        dL_dcov3d_before_saa_from_filter.m13 + dL_dcov3d_after_saa.m13,
        dL_dcov3d_before_saa_from_filter.m22 + dL_dcov3d_after_saa.m22,
        dL_dcov3d_before_saa_from_filter.m23 + dL_dcov3d_after_saa.m23,
        dL_dcov3d_before_saa_from_filter.m33 + dL_dcov3d_after_saa.m33
    };

    // conditional 3d mean gradient from anti-aliasing
    const float dL_dfilter_variance_view = dL_dcov3d_after_saa.m11 + dL_dcov3d_after_saa.m22 + dL_dcov3d_after_saa.m33;
    const float dfilter_variance_view_dz = 2.0f * filter_scale_view / max_focal;
    const float dL_dz = dL_dfilter_variance_view * dfilter_variance_view_dz;
    const float3 dL_dmean3d_from_filter = dL_dz * make_float3(M3);

    // total conditional 3d mean gradient
    const float3 dL_dmean3d = dL_dmean3d_from_MT + dL_dmean3d_from_filter;

    // total spatial mean gradient; sole JIT_DIRECTION_GRADIENT gate: with the token disabled, the inlined
    // direction-gradient computation (and loads feeding only it) is dead-code eliminated
    const float3 dL_dspatial_mean = dL_dmean3d + (JIT_DIRECTION_GRADIENT ? dL_dspatial_mean_from_color : make_float3(0.0f, 0.0f, 0.0f));
    grad_spatial_means[primitive_idx] = dL_dspatial_mean;

    // for adaptive density control
    if (densification_info != nullptr) {
        // create densification_info from spatial mean gradient (z is the depth of the conditional mean)
        const float z_scale = config::use_distance_scaling ? z * 0.5f : 1.0f;
        densification_info[primitive_idx] += 1.0f;
        densification_info[n_primitives + primitive_idx] += length(dL_dspatial_mean * z_scale);
        if (grad_position_view_abs != nullptr) densification_info[2 * n_primitives + primitive_idx] += length(grad_position_view_abs[primitive_idx]) * z_scale;
    }

    // temporal mean and 4d covariance gradient from conditional 3d mean
    const float dL_dcov4d_m14_from_mean3d = dL_dmean3d.x * delta_t * cov4d_m44_rcp;
    const float dL_dcov4d_m24_from_mean3d = dL_dmean3d.y * delta_t * cov4d_m44_rcp;
    const float dL_dcov4d_m34_from_mean3d = dL_dmean3d.z * delta_t * cov4d_m44_rcp;
    const float dL_dtemporal_mean_from_mean3d = -cov4d_m44_rcp * dot(dL_dmean3d, make_float3(cov4d.m14, cov4d.m24, cov4d.m34));
    const float dL_dcov4d_m44_from_mean3d = delta_t * cov4d_m44_rcp * dL_dtemporal_mean_from_mean3d;

    // temporal mean and 4d covariance gradient from the slice factor k
    const float dL_dk = dL_dcov3d.m11 * (cov4d.m11 - cov4d.m14 * cov4d.m14 * cov4d_m44_rcp)
                      + dL_dcov3d.m12 * (cov4d.m12 - cov4d.m14 * cov4d.m24 * cov4d_m44_rcp)
                      + dL_dcov3d.m13 * (cov4d.m13 - cov4d.m14 * cov4d.m34 * cov4d_m44_rcp)
                      + dL_dcov3d.m22 * (cov4d.m22 - cov4d.m24 * cov4d.m24 * cov4d_m44_rcp)
                      + dL_dcov3d.m23 * (cov4d.m23 - cov4d.m24 * cov4d.m34 * cov4d_m44_rcp)
                      + dL_dcov3d.m33 * (cov4d.m33 - cov4d.m34 * cov4d.m34 * cov4d_m44_rcp)
                      + (JIT_DENSITY_FALLOFF == 1 ? dL_ddensity_filtered * dilation_factor * density_peak : 0.0f);
    const float dL_dcov4d_m44_from_k = dL_dk * one_minus_k * cov4d_m44_rcp;
    const float dL_dtemporal_mean_from_k = dL_dk * 2.0f * delta_t * cov4d_m44_rcp;

    // write total temporal mean gradient
    const float dL_dtemporal_mean = dL_dtemporal_mean_from_mean3d + dL_dtemporal_mean_from_k;
    grad_temporal_means[primitive_idx] = dL_dtemporal_mean;

    // 4d covariance gradient from conditional 3d covariance
    const float dL_dcov4d_m11_from_cov3d = k * dL_dcov3d.m11;
    const float dL_dcov4d_m12_from_cov3d = k * dL_dcov3d.m12;
    const float dL_dcov4d_m13_from_cov3d = k * dL_dcov3d.m13;
    const float dL_dcov4d_m14_from_cov3d = k * -cov4d_m44_rcp * (
        2.0f * cov4d.m14 * dL_dcov3d.m11 + cov4d.m24 * dL_dcov3d.m12 + cov4d.m34 * dL_dcov3d.m13
    );
    const float dL_dcov4d_m22_from_cov3d = k * dL_dcov3d.m22;
    const float dL_dcov4d_m23_from_cov3d = k * dL_dcov3d.m23;
    const float dL_dcov4d_m24_from_cov3d = k * -cov4d_m44_rcp * (
        2.0f * cov4d.m24 * dL_dcov3d.m22 + cov4d.m14 * dL_dcov3d.m12 + cov4d.m34 * dL_dcov3d.m23
    );
    const float dL_dcov4d_m33_from_cov3d = k * dL_dcov3d.m33;
    const float dL_dcov4d_m34_from_cov3d = k * -cov4d_m44_rcp * (
        2.0f * cov4d.m34 * dL_dcov3d.m33 + cov4d.m14 * dL_dcov3d.m13 + cov4d.m24 * dL_dcov3d.m23
    );
    const float dL_dcov4d_m44_from_cov3d = k * cov4d_m44_rcp * cov4d_m44_rcp * (
        cov4d.m14 * cov4d.m14 * dL_dcov3d.m11 +
        cov4d.m14 * cov4d.m24 * dL_dcov3d.m12 +
        cov4d.m14 * cov4d.m34 * dL_dcov3d.m13 +
        cov4d.m24 * cov4d.m24 * dL_dcov3d.m22 +
        cov4d.m24 * cov4d.m34 * dL_dcov3d.m23 +
        cov4d.m34 * cov4d.m34 * dL_dcov3d.m33
    );

    // total 4d covariance gradient
    const fever4d::mat4x4_triu dL_dcov4d = {
        dL_dcov4d_m11_from_cov3d,
        dL_dcov4d_m12_from_cov3d,
        dL_dcov4d_m13_from_cov3d,
        dL_dcov4d_m14_from_cov3d + dL_dcov4d_m14_from_mean3d,
        dL_dcov4d_m22_from_cov3d,
        dL_dcov4d_m23_from_cov3d,
        dL_dcov4d_m24_from_cov3d + dL_dcov4d_m24_from_mean3d,
        dL_dcov4d_m33_from_cov3d,
        dL_dcov4d_m34_from_cov3d + dL_dcov4d_m34_from_mean3d,
        dL_dcov4d_m44_from_cov3d + dL_dcov4d_m44_from_mean3d + dL_dcov4d_m44_from_k
    };

    // scale gradient
    const float4 dL_dvariance = make_float4(
        R.m11 * R.m11 * dL_dcov4d.m11 + R.m11 * R.m21 * dL_dcov4d.m12 + R.m11 * R.m31 * dL_dcov4d.m13 + R.m11 * R.m41 * dL_dcov4d.m14
                                      + R.m21 * R.m21 * dL_dcov4d.m22 + R.m21 * R.m31 * dL_dcov4d.m23 + R.m21 * R.m41 * dL_dcov4d.m24
                                                                      + R.m31 * R.m31 * dL_dcov4d.m33 + R.m31 * R.m41 * dL_dcov4d.m34
                                                                                                      + R.m41 * R.m41 * dL_dcov4d.m44,
        R.m12 * R.m12 * dL_dcov4d.m11 + R.m12 * R.m22 * dL_dcov4d.m12 + R.m12 * R.m32 * dL_dcov4d.m13 + R.m12 * R.m42 * dL_dcov4d.m14
                                      + R.m22 * R.m22 * dL_dcov4d.m22 + R.m22 * R.m32 * dL_dcov4d.m23 + R.m22 * R.m42 * dL_dcov4d.m24
                                                                      + R.m32 * R.m32 * dL_dcov4d.m33 + R.m32 * R.m42 * dL_dcov4d.m34
                                                                                                      + R.m42 * R.m42 * dL_dcov4d.m44,
        R.m13 * R.m13 * dL_dcov4d.m11 + R.m13 * R.m23 * dL_dcov4d.m12 + R.m13 * R.m33 * dL_dcov4d.m13 + R.m13 * R.m43 * dL_dcov4d.m14
                                      + R.m23 * R.m23 * dL_dcov4d.m22 + R.m23 * R.m33 * dL_dcov4d.m23 + R.m23 * R.m43 * dL_dcov4d.m24
                                                                      + R.m33 * R.m33 * dL_dcov4d.m33 + R.m33 * R.m43 * dL_dcov4d.m34
                                                                                                      + R.m43 * R.m43 * dL_dcov4d.m44,
        R.m14 * R.m14 * dL_dcov4d.m11 + R.m14 * R.m24 * dL_dcov4d.m12 + R.m14 * R.m34 * dL_dcov4d.m13 + R.m14 * R.m44 * dL_dcov4d.m14
                                      + R.m24 * R.m24 * dL_dcov4d.m22 + R.m24 * R.m34 * dL_dcov4d.m23 + R.m24 * R.m44 * dL_dcov4d.m24
                                                                      + R.m34 * R.m34 * dL_dcov4d.m33 + R.m34 * R.m44 * dL_dcov4d.m34
                                                                                                      + R.m44 * R.m44 * dL_dcov4d.m44
    );
    const float4 dL_dscale = 2.0f * scale * dL_dvariance;
    const float3 dL_draw_spatial_scale = spatial_scale * make_float3(dL_dscale);
    grad_spatial_scales[primitive_idx] = dL_draw_spatial_scale;
    const float dL_draw_temporal_scale = temporal_scale * dL_dscale.w;
    grad_temporal_scales[primitive_idx] = dL_draw_temporal_scale;

    // rotation gradient
    const fever4d::mat4x4 dL_dR = {
        2.0f * RSS.m11 * dL_dcov4d.m11 + RSS.m21 * dL_dcov4d.m12 + RSS.m31 * dL_dcov4d.m13 + RSS.m41 * dL_dcov4d.m14,
        2.0f * RSS.m12 * dL_dcov4d.m11 + RSS.m22 * dL_dcov4d.m12 + RSS.m32 * dL_dcov4d.m13 + RSS.m42 * dL_dcov4d.m14,
        2.0f * RSS.m13 * dL_dcov4d.m11 + RSS.m23 * dL_dcov4d.m12 + RSS.m33 * dL_dcov4d.m13 + RSS.m43 * dL_dcov4d.m14,
        2.0f * RSS.m14 * dL_dcov4d.m11 + RSS.m24 * dL_dcov4d.m12 + RSS.m34 * dL_dcov4d.m13 + RSS.m44 * dL_dcov4d.m14,

        RSS.m11 * dL_dcov4d.m12 + 2.0f * RSS.m21 * dL_dcov4d.m22 + RSS.m31 * dL_dcov4d.m23 + RSS.m41 * dL_dcov4d.m24,
        RSS.m12 * dL_dcov4d.m12 + 2.0f * RSS.m22 * dL_dcov4d.m22 + RSS.m32 * dL_dcov4d.m23 + RSS.m42 * dL_dcov4d.m24,
        RSS.m13 * dL_dcov4d.m12 + 2.0f * RSS.m23 * dL_dcov4d.m22 + RSS.m33 * dL_dcov4d.m23 + RSS.m43 * dL_dcov4d.m24,
        RSS.m14 * dL_dcov4d.m12 + 2.0f * RSS.m24 * dL_dcov4d.m22 + RSS.m34 * dL_dcov4d.m23 + RSS.m44 * dL_dcov4d.m24,

        RSS.m11 * dL_dcov4d.m13 + RSS.m21 * dL_dcov4d.m23 + 2.0f * RSS.m31 * dL_dcov4d.m33 + RSS.m41 * dL_dcov4d.m34,
        RSS.m12 * dL_dcov4d.m13 + RSS.m22 * dL_dcov4d.m23 + 2.0f * RSS.m32 * dL_dcov4d.m33 + RSS.m42 * dL_dcov4d.m34,
        RSS.m13 * dL_dcov4d.m13 + RSS.m23 * dL_dcov4d.m23 + 2.0f * RSS.m33 * dL_dcov4d.m33 + RSS.m43 * dL_dcov4d.m34,
        RSS.m14 * dL_dcov4d.m13 + RSS.m24 * dL_dcov4d.m23 + 2.0f * RSS.m34 * dL_dcov4d.m33 + RSS.m44 * dL_dcov4d.m34,

        RSS.m11 * dL_dcov4d.m14 + RSS.m21 * dL_dcov4d.m24 + RSS.m31 * dL_dcov4d.m34 + 2.0f * RSS.m41 * dL_dcov4d.m44,
        RSS.m12 * dL_dcov4d.m14 + RSS.m22 * dL_dcov4d.m24 + RSS.m32 * dL_dcov4d.m34 + 2.0f * RSS.m42 * dL_dcov4d.m44,
        RSS.m13 * dL_dcov4d.m14 + RSS.m23 * dL_dcov4d.m24 + RSS.m33 * dL_dcov4d.m34 + 2.0f * RSS.m43 * dL_dcov4d.m44,
        RSS.m14 * dL_dcov4d.m14 + RSS.m24 * dL_dcov4d.m24 + RSS.m34 * dL_dcov4d.m34 + 2.0f * RSS.m44 * dL_dcov4d.m44
    };

    // left isoclinic rotation gradient
    const float dL_da = dL_dR.m11 * p + dL_dR.m12 * -q + dL_dR.m13 * -r + dL_dR.m14 * -s
                      + dL_dR.m21 * q + dL_dR.m22 * p + dL_dR.m23 * s + dL_dR.m24 * -r
                      + dL_dR.m31 * r + dL_dR.m32 * -s + dL_dR.m33 * p + dL_dR.m34 * q
                      + dL_dR.m41 * s + dL_dR.m42 * r + dL_dR.m43 * -q + dL_dR.m44 * p;
    const float dL_db = dL_dR.m11 * -q + dL_dR.m12 * -p + dL_dR.m13 * -s + dL_dR.m14 * r
                      + dL_dR.m21 * p + dL_dR.m22 * -q + dL_dR.m23 * -r + dL_dR.m24 * -s
                      + dL_dR.m31 * -s + dL_dR.m32 * -r + dL_dR.m33 * q + dL_dR.m34 * -p
                      + dL_dR.m41 * r + dL_dR.m42 * -s + dL_dR.m43 * p + dL_dR.m44 * q;
    const float dL_dc = dL_dR.m11 * -r + dL_dR.m12 * s + dL_dR.m13 * -p + dL_dR.m14 * -q
                      + dL_dR.m21 * s + dL_dR.m22 * r + dL_dR.m23 * -q + dL_dR.m24 * p
                      + dL_dR.m31 * p + dL_dR.m32 * -q + dL_dR.m33 * -r + dL_dR.m34 * -s
                      + dL_dR.m41 * -q + dL_dR.m42 * -p + dL_dR.m43 * -s + dL_dR.m44 * r;
    const float dL_dd = dL_dR.m11 * -s + dL_dR.m12 * -r + dL_dR.m13 * q + dL_dR.m14 * -p
                      + dL_dR.m21 * -r + dL_dR.m22 * s + dL_dR.m23 * -p + dL_dR.m24 * -q
                      + dL_dR.m31 * q + dL_dR.m32 * p + dL_dR.m33 * s + dL_dR.m34 * -r
                      + dL_dR.m41 * p + dL_dR.m42 * -q + dL_dR.m43 * -r + dL_dR.m44 * -s;
    const float4 dL_dleft_normalized = make_float4(dL_da, dL_db, dL_dc, dL_dd);
    const float4 dL_dleft_isoclinic_rotation = (dL_dleft_normalized - dot(dL_dleft_normalized, left_normalized) * left_normalized) * left_norm_sqrt_rcp;
    grad_left_isoclinic_rotations[primitive_idx] = dL_dleft_isoclinic_rotation;

    // right isoclinic rotation gradient
    const float dL_dp = dL_dR.m11 * a + dL_dR.m12 * -b + dL_dR.m13 * -c + dL_dR.m14 * -d
                      + dL_dR.m21 * b + dL_dR.m22 * a + dL_dR.m23 * -d + dL_dR.m24 * c
                      + dL_dR.m31 * c + dL_dR.m32 * d + dL_dR.m33 * a + dL_dR.m34 * -b
                      + dL_dR.m41 * d + dL_dR.m42 * -c + dL_dR.m43 * b + dL_dR.m44 * a;
    const float dL_dq = dL_dR.m11 * -b + dL_dR.m12 * -a + dL_dR.m13 * d + dL_dR.m14 * -c
                      + dL_dR.m21 * a + dL_dR.m22 * -b + dL_dR.m23 * -c + dL_dR.m24 * -d
                      + dL_dR.m31 * d + dL_dR.m32 * -c + dL_dR.m33 * b + dL_dR.m34 * a
                      + dL_dR.m41 * -c + dL_dR.m42 * -d + dL_dR.m43 * -a + dL_dR.m44 * b;
    const float dL_dr = dL_dR.m11 * -c + dL_dR.m12 * -d + dL_dR.m13 * -a + dL_dR.m14 * b
                      + dL_dR.m21 * -d + dL_dR.m22 * c + dL_dR.m23 * -b + dL_dR.m24 * -a
                      + dL_dR.m31 * a + dL_dR.m32 * -b + dL_dR.m33 * -c + dL_dR.m34 * -d
                      + dL_dR.m41 * b + dL_dR.m42 * a + dL_dR.m43 * -d + dL_dR.m44 * c;
    const float dL_ds = dL_dR.m11 * -d + dL_dR.m12 * c + dL_dR.m13 * -b + dL_dR.m14 * -a
                      + dL_dR.m21 * c + dL_dR.m22 * d + dL_dR.m23 * a + dL_dR.m24 * -b
                      + dL_dR.m31 * -b + dL_dR.m32 * -a + dL_dR.m33 * d + dL_dR.m34 * -c
                      + dL_dR.m41 * a + dL_dR.m42 * -b + dL_dR.m43 * -c + dL_dR.m44 * -d;
    const float4 dL_dright_normalized = make_float4(dL_dp, dL_dq, dL_dr, dL_ds);
    const float4 dL_dright_isoclinic_rotation = (dL_dright_normalized - dot(dL_dright_normalized, right_normalized) * right_normalized) * right_norm_sqrt_rcp;
    grad_right_isoclinic_rotations[primitive_idx] = dL_dright_isoclinic_rotation;
}
