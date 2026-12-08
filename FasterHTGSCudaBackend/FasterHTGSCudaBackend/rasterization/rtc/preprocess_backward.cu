// jit-compiled backward preprocess kernel of the ray-splat renderer for every appearance model (JIT_APPEARANCE_MODEL:
// 0 = precomputed colors, 1 = sh, 2 = spherical voronoi, 3 = nasg, 4 = nasgabor, 5 = neural, 6 = sb); the token preamble,
// helper_math.h, appearance_params.h, preprocess_common.cuh, and the selected appearance file are prepended by the
// loader (plus, for the neural model, the tcnn-generated eval_model and backward_eval_model)
//
// the blend backward accumulates the raw gradient w.r.t. the activated per-primitive color into grad_color, the
// gradients w.r.t. the local-to-view transform rows into grad_MT1/2/3, and the gradient w.r.t. the filtered opacity
// into grad_opacities (overwritten here with the gradient w.r.t. the raw opacity); this kernel recovers the color
// activation derivative from the stored (post-activation) primitive color, backpropagates through the appearance model
// (for precomputed colors the raw gradient is returned to python untouched), and through the ray-splat geometry
//
// neural only: backward_eval_model consumes the forward context written by the forward preprocess kernel, accumulates
// loss-scaled parameter gradients via block-wide reduction + atomics (requires the dynamic shared memory the launcher
// passes), and returns input gradients via dL_dx, no early exits are allowed before it
//
// JIT_KERNEL_NAME expands to preprocess_backward_{precomputed|sh|sv|nasg|nasgabor|neural|sb}_m{mode}_cu

__global__ void JIT_KERNEL_NAME(
    const float3* __restrict__ means,
    const float3* __restrict__ scales,
    const float4* __restrict__ rotations,
    const float* __restrict__ opacities,
    const faster_htgs::AppearanceInputs appearance,
    const float4* __restrict__ w2c,
    const float3* __restrict__ cam_position_tensor,
    const uint32_t* __restrict__ primitive_n_touched_tiles,
    const float4* __restrict__ primitive_color_opacity,
    const float4* __restrict__ grad_MT1,
    const float4* __restrict__ grad_MT2,
    const float4* __restrict__ grad_MT3,
    const float* __restrict__ grad_color,
    float3* __restrict__ grad_means,
    float3* __restrict__ grad_scales,
    float4* __restrict__ grad_rotations,
    float* __restrict__ grad_opacities,
    const faster_htgs::AppearanceGradients grad_appearance,
    float* __restrict__ densification_info,
    const float3* __restrict__ grad_position_view_abs,
    const uint32_t n_primitives,
    const uint32_t appearance_degree,
    const float max_focal,
    const bool proper_antialiasing,
    const bool render_base)
{
    using namespace faster_htgs;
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
        grad_means[primitive_idx] = make_float3(0.0f, 0.0f, 0.0f);
        grad_scales[primitive_idx] = make_float3(0.0f, 0.0f, 0.0f);
        grad_rotations[primitive_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
    const float3 color = contributes ? make_float3(primitive_color_opacity[primitive_idx]) : make_float3(0.0f, 0.0f, 0.0f);
    const float3 dL_dpre = color_activation_grad(color) * dL_dcolor;

    // shared base gradient
    if (valid) grad_appearance.base_colors[primitive_idx] = contributes && render_base ? base_activation_grad(appearance.base_colors[primitive_idx]) * dL_dpre : make_float3(0.0f, 0.0f, 0.0f);
#endif

    // load 3d mean
    const float3 position = means[primitive_idx];

    float3 dL_dposition_from_color = make_float3(0.0f, 0.0f, 0.0f);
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
    if (contributes) dL_dposition_from_color = sh_residual_backward(
        reinterpret_cast<const float3*>(appearance.residual_params),
        dL_dpre,
        reinterpret_cast<float3*>(grad_residual_params_primitive),
        position, cam_position, primitive_idx,
        appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 2
    if (contributes) dL_dposition_from_color = sv_residual_backward(
        appearance.residual_params,
        dL_dpre,
        grad_residual_params_primitive,
        position, cam_position, primitive_idx,
        appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 3
    if (contributes) dL_dposition_from_color = nasg_residual_backward(
        appearance.residual_params,
        dL_dpre,
        grad_residual_params_primitive,
        position, cam_position, primitive_idx,
        appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 4
    if (contributes) dL_dposition_from_color = nasgabor_residual_backward(
        appearance.residual_params,
        dL_dpre,
        grad_residual_params_primitive,
        position, cam_position, primitive_idx,
        appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 5
    dL_dposition_from_color = neural_residual_backward(
        appearance,
        dL_dpre,
        grad_appearance,
        grad_residual_params_primitive,
        position, cam_position, fwd_ctx,
        primitive_idx, n_primitives,
        appearance_degree,
        contributes
    );
#elif JIT_APPEARANCE_MODEL == 6
    if (contributes) dL_dposition_from_color = sb_residual_backward(
        appearance.residual_params,
        dL_dpre,
        grad_residual_params_primitive,
        position, cam_position, primitive_idx,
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

    // load attributes
    const float3 raw_scale = scales[primitive_idx];
    const float4 raw_rotation = rotations[primitive_idx];
    const float raw_opacity = opacities[primitive_idx];

    // activations
    const float3 original_scale = expf(raw_scale);
    float quaternion_norm_sq;
    const faster_htgs::mat3x3 R = convert_quaternion_to_rotation_matrix(raw_rotation, quaternion_norm_sq);
    const float opacity = sigmoid(raw_opacity);

    // compute view-space z aka depth
    const float z = dot(make_float3(M3), position) + M3.w;

    // anti-aliasing filter
    const float filter_scale_view = z / max_focal; // can be negative but it's fine as only the squared value is used
    const float filter_variance_view = filter_scale_view * filter_scale_view * config::aa_filter_size;
    const float3 original_variance = original_scale * original_scale;
    const float3 variance = original_variance + filter_variance_view;
    const float3 scale = make_float3(sqrtf(variance.x), sqrtf(variance.y), sqrtf(variance.z));
    const float3 view_dir_world_raw = position - cam_position;
    const float3 view_dir_world = normalize(view_dir_world_raw);
    const float3 view_dir_local = make_float3(
        R.m11 * view_dir_world.x + R.m21 * view_dir_world.y + R.m31 * view_dir_world.z,
        R.m12 * view_dir_world.x + R.m22 * view_dir_world.y + R.m32 * view_dir_world.z,
        R.m13 * view_dir_world.x + R.m23 * view_dir_world.y + R.m33 * view_dir_world.z
    );
    const float3 r = view_dir_local * view_dir_local;
    const float det_mul_ray_var = dot(r, make_float3(original_variance.y * original_variance.z, original_variance.z * original_variance.x, original_variance.x * original_variance.y));
    const float det_mul_ray_var_dil = dot(r, make_float3(variance.y * variance.z, variance.z * variance.x, variance.x * variance.y));
    const float dilation_factor = proper_antialiasing ? sqrtf(__saturatef(det_mul_ray_var / det_mul_ray_var_dil)) : 1.0f;
    const float dL_dopacity_filtered = grad_opacities[primitive_idx];
    const float dL_dopacity = dL_dopacity_filtered * dilation_factor;
    const float dL_draw_opacity = dL_dopacity * opacity * (1.0f - opacity);
    grad_opacities[primitive_idx] = dL_draw_opacity;

    // load MT gradient
    const float4 dL_dMT1 = grad_MT1[primitive_idx];
    const float4 dL_dMT2 = grad_MT2[primitive_idx];
    const float4 dL_dMT3 = grad_MT3[primitive_idx];
    const float3 dL_dMT_c1 = make_float3(dL_dMT1.x, dL_dMT2.x, dL_dMT3.x);
    const float3 dL_dMT_c2 = make_float3(dL_dMT1.y, dL_dMT2.y, dL_dMT3.y);
    const float3 dL_dMT_c3 = make_float3(dL_dMT1.z, dL_dMT2.z, dL_dMT3.z);
    const float3 dL_dMT_c4 = make_float3(dL_dMT1.w, dL_dMT2.w, dL_dMT3.w);

    // position gradient from MT
    const float3 dL_dposition_from_MT = make_float3(
        dot(M_c1, dL_dMT_c4),
        dot(M_c2, dL_dMT_c4),
        dot(M_c3, dL_dMT_c4)
    );

    // scale gradient from MT
    const float3 R_c1 = make_float3(R.m11, R.m21, R.m31);
    const float3 R_c2 = make_float3(R.m12, R.m22, R.m32);
    const float3 R_c3 = make_float3(R.m13, R.m23, R.m33);
    const float3 dL_dscale_from_MT = make_float3(
        dot(make_float3(dot(make_float3(M1), R_c1), dot(make_float3(M2), R_c1), dot(make_float3(M3), R_c1)), dL_dMT_c1),
        dot(make_float3(dot(make_float3(M1), R_c2), dot(make_float3(M2), R_c2), dot(make_float3(M3), R_c2)), dL_dMT_c2),
        dot(make_float3(dot(make_float3(M1), R_c3), dot(make_float3(M2), R_c3), dot(make_float3(M3), R_c3)), dL_dMT_c3)
    );
    const float3 dL_doriginal_scale_from_MT = dL_dscale_from_MT * original_scale / scale;

    // rotation gradient from MT
    const faster_htgs::mat3x3 dL_dR_from_MT = {
        dot(M_c1, dL_dMT_c1) * scale.x, dot(M_c1, dL_dMT_c2) * scale.y, dot(M_c1, dL_dMT_c3) * scale.z,
        dot(M_c2, dL_dMT_c1) * scale.x, dot(M_c2, dL_dMT_c2) * scale.y, dot(M_c2, dL_dMT_c3) * scale.z,
        dot(M_c3, dL_dMT_c1) * scale.x, dot(M_c3, dL_dMT_c2) * scale.y, dot(M_c3, dL_dMT_c3) * scale.z
    };

    const float dL_ddilation_factor = proper_antialiasing ? dL_dopacity_filtered * opacity : 0.0f;
    const float dL_dfilter_helper = dL_ddilation_factor * dilation_factor / (det_mul_ray_var * det_mul_ray_var_dil);
    const float3 ddet_mul_ray_var_doriginal_scale = make_float3(
        original_scale.x * (r.y * original_variance.z + r.z * original_variance.y),
        original_scale.y * (r.x * original_variance.z + r.z * original_variance.x),
        original_scale.z * (r.x * original_variance.y + r.y * original_variance.x)
    );
    const float3 ddet_mul_ray_var_dil_dvariance = make_float3(
        r.y * variance.z + r.z * variance.y,
        r.x * variance.z + r.z * variance.x,
        r.x * variance.y + r.y * variance.x
    );
    const float3 ddet_mul_ray_var_dil_doriginal_scale = original_scale * ddet_mul_ray_var_dil_dvariance;
    const float dL_ddet_mul_ray_var_dil = dL_ddilation_factor * -dilation_factor / det_mul_ray_var_dil;
    const float dL_dfilter_variance_view_from_filter = dL_ddet_mul_ray_var_dil * (ddet_mul_ray_var_dil_dvariance.x + ddet_mul_ray_var_dil_dvariance.y + ddet_mul_ray_var_dil_dvariance.z);
    const float dL_dfilter_variance_view_from_MT = dot(dL_dscale_from_MT / scale, make_float3(1.0f));
    const float dL_dfilter_variance_view = dL_dfilter_variance_view_from_filter + dL_dfilter_variance_view_from_MT;
    const float dL_dz = dL_dfilter_variance_view * filter_scale_view * config::aa_filter_size / max_focal; // factor of 2 fused into previous computations
    const float3 ddet_mul_ray_var_dview_dir_local = make_float3(
        view_dir_local.x * original_variance.y * original_variance.z,
        view_dir_local.y * original_variance.x * original_variance.z,
        view_dir_local.z * original_variance.x * original_variance.y
    );
    const float3 ddet_mul_ray_var_dil_dview_dir_local = make_float3(
        view_dir_local.x * variance.y * variance.z,
        view_dir_local.y * variance.x * variance.z,
        view_dir_local.z * variance.x * variance.y
    );
    const float3 dL_dview_dir_local = dL_dfilter_helper * (det_mul_ray_var_dil * ddet_mul_ray_var_dview_dir_local - det_mul_ray_var * ddet_mul_ray_var_dil_dview_dir_local);

    const float3 dL_dview_dir_world = make_float3(
        R.m11 * dL_dview_dir_local.x + R.m12 * dL_dview_dir_local.y + R.m13 * dL_dview_dir_local.z,
        R.m21 * dL_dview_dir_local.x + R.m22 * dL_dview_dir_local.y + R.m23 * dL_dview_dir_local.z,
        R.m31 * dL_dview_dir_local.x + R.m32 * dL_dview_dir_local.y + R.m33 * dL_dview_dir_local.z
    );

    const float x_raw = view_dir_world_raw.x, y_raw = view_dir_world_raw.y, z_raw = view_dir_world_raw.z;
    const float xx_raw = x_raw * x_raw, yy_raw = y_raw * y_raw, zz_raw = z_raw * z_raw;
    const float xy_raw = x_raw * y_raw, xz_raw = x_raw * z_raw, yz_raw = y_raw * z_raw;
    const float norm_sq = xx_raw + yy_raw + zz_raw;

    const float3 dL_dposition_from_filter = dL_dz * make_float3(M3) + make_float3(
        (yy_raw + zz_raw) * dL_dview_dir_world.x - xy_raw * dL_dview_dir_world.y - xz_raw * dL_dview_dir_world.z,
        -xy_raw * dL_dview_dir_world.x + (xx_raw + zz_raw) * dL_dview_dir_world.y - yz_raw * dL_dview_dir_world.z,
        -xz_raw * dL_dview_dir_world.x - yz_raw * dL_dview_dir_world.y + (xx_raw + yy_raw) * dL_dview_dir_world.z
    ) * rsqrtf(norm_sq * norm_sq * norm_sq);

    const float3 dL_doriginal_scale_from_filter = dL_dfilter_helper * (det_mul_ray_var_dil * ddet_mul_ray_var_doriginal_scale - det_mul_ray_var * ddet_mul_ray_var_dil_doriginal_scale);

    const faster_htgs::mat3x3 dL_dR_from_filter = {
        view_dir_world.x * dL_dview_dir_local.x, view_dir_world.x * dL_dview_dir_local.y, view_dir_world.x * dL_dview_dir_local.z,
        view_dir_world.y * dL_dview_dir_local.x, view_dir_world.y * dL_dview_dir_local.y, view_dir_world.y * dL_dview_dir_local.z,
        view_dir_world.z * dL_dview_dir_local.x, view_dir_world.z * dL_dview_dir_local.y, view_dir_world.z * dL_dview_dir_local.z
    };

    // full position gradient; sole JIT_DIRECTION_GRADIENT gate: with the token disabled, the inlined
    // direction-gradient computation (and loads feeding only it) is dead-code eliminated
    const float3 dL_dposition = (JIT_DIRECTION_GRADIENT ? dL_dposition_from_color : make_float3(0.0f, 0.0f, 0.0f)) + dL_dposition_from_MT + dL_dposition_from_filter;
    grad_means[primitive_idx] = dL_dposition;

    // for adaptive density control
    if (densification_info != nullptr) {
        // create densification_info from position gradient
        const float z_scale = config::use_distance_scaling ? z * 0.5f : 1.0f;
        densification_info[primitive_idx] += 1.0f;
        densification_info[n_primitives + primitive_idx] += length(dL_dposition * z_scale);
        if (grad_position_view_abs != nullptr) densification_info[2 * n_primitives + primitive_idx] += length(grad_position_view_abs[primitive_idx]) * z_scale;
    }

    // full scale gradient
    const float3 dL_doriginal_scale = dL_doriginal_scale_from_MT + dL_doriginal_scale_from_filter;
    const float3 dL_draw_scale = original_scale * dL_doriginal_scale;
    grad_scales[primitive_idx] = dL_draw_scale;

    // full rotation gradient
    const faster_htgs::mat3x3 dL_dR = {
        dL_dR_from_MT.m11 + dL_dR_from_filter.m11, dL_dR_from_MT.m12 + dL_dR_from_filter.m12, dL_dR_from_MT.m13 + dL_dR_from_filter.m13,
        dL_dR_from_MT.m21 + dL_dR_from_filter.m21, dL_dR_from_MT.m22 + dL_dR_from_filter.m22, dL_dR_from_MT.m23 + dL_dR_from_filter.m23,
        dL_dR_from_MT.m31 + dL_dR_from_filter.m31, dL_dR_from_MT.m32 + dL_dR_from_filter.m32, dL_dR_from_MT.m33 + dL_dR_from_filter.m33
    };
    const float4 dL_drotation = convert_quaternion_to_rotation_matrix_backward(raw_rotation, dL_dR);
    grad_rotations[primitive_idx] = dL_drotation;
}
