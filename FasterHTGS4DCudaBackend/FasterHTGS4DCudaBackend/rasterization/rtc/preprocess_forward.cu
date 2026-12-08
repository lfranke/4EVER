// jit-compiled forward preprocess kernel of the 4d ray-splat renderer, shared by all render modes (the render mode fixes
// the tile size and whether the visible Gaussians are compacted for the global depth sort, see JIT_GLOBAL_SORT) and
// every appearance model (JIT_APPEARANCE_MODEL: 0 = precomputed colors, 1 = sh, 2 = spherical voronoi, 3 = nasg,
// 4 = nasgabor, 5 = neural, 6 = sb); the token preamble, helper_math.h, appearance_params.h, preprocess_common.cuh, and the
// selected appearance file are prepended by the loader (plus, for the neural model, the tcnn-generated eval_model)
//
// every 4d Gaussian is conditioned on the timestamp: the temporal marginal scales its opacity and the conditional 3d
// mean and covariance (schur complement of the 4d covariance) define the rendered 3d Gaussian; the conditional
// covariance before the anti-aliasing filter and the conditional mean are stored for the backward pass, the speed and
// image-space flow for the inference extras, and the appearance models see the spatial (unconditioned) mean as the Gaussian
// position
//
// the appearance tensors are bundled in an AppearanceInputs struct (see appearance_params.h) and appearance_degree is
// the appearance degree used for rendering (sh: active sh degree, neural: number of enabled direction degrees,
// nasgabor/sb: number of active lobes, sv: number of active sites); the stored per-primitive color is the activated color
// JIT_KERNEL_NAME expands to preprocess_forward_{precomputed|sh|sv|nasg|nasgabor|neural|sb}_m{mode}_cu

__global__ void JIT_KERNEL_NAME(
    const float3* __restrict__ spatial_means,
    const float* __restrict__ temporal_means,
    const float3* __restrict__ spatial_scales,
    const float* __restrict__ temporal_scales,
    const float4* __restrict__ left_isoclinic_rotations,
    const float4* __restrict__ right_isoclinic_rotations,
    const float* __restrict__ opacities,
    const faster_htgs4d::AppearanceInputs appearance,
    const float4* __restrict__ w2c,
    const float3* __restrict__ cam_position_tensor,
    float* __restrict__ primitive_depth_keys,
    uint32_t* __restrict__ primitive_indices,
    uint32_t* __restrict__ primitive_n_touched_tiles,
    ushort4* __restrict__ primitive_screen_bounds,
    float2* __restrict__ primitive_center_shifted,
    float4* __restrict__ primitive_conic_rho_cutoff,
    float* __restrict__ primitive_cov3d,
    float* __restrict__ primitive_mean3d,
    float3* __restrict__ primitive_motion,  // speed and image-space flow (nullptr -> not stored)
    float4* __restrict__ primitive_MT1,
    float4* __restrict__ primitive_MT2,
    float4* __restrict__ primitive_MT3,
    float4* __restrict__ primitive_color_opacity,
    uint2* __restrict__ counters,
    const uint32_t n_primitives,
    const uint32_t appearance_degree,
    const uint32_t grid_width,
    const uint32_t grid_height,
    const float width,
    const float height,
    const float focal_x,
    const float focal_y,
    const float center_x,
    const float center_y,
    const float near_plane,
    const float far_plane,
    const bool proper_antialiasing,
    const float timestamp,
    const bool render_base)
{
    using namespace faster_htgs4d;
    constexpr uint32_t full_mask = 0xffffffff;
    const uint32_t thread_idx = blockIdx.x * blockDim.x + threadIdx.x;

#if JIT_APPEARANCE_MODEL == 5
    // advance the forward context pointer to this warp's segment (see tcnn's generate_kernel)
    uint8_t* fwd_ctx = appearance.fwd_ctx;
    if (fwd_ctx != nullptr) fwd_ctx += ((threadIdx.x / 32) * 32 + blockIdx.x * blockDim.x) * JIT_CTX_BYTES;
#endif

    bool active = true;
    uint32_t primitive_idx = thread_idx;
    if (primitive_idx >= n_primitives) {
        active = false;
        primitive_idx = n_primitives - 1;
    }

    if (active) primitive_n_touched_tiles[primitive_idx] = 0;

    // compute conditional 3d Gaussian
    const float4 raw_left_isoclinic_rotation = left_isoclinic_rotations[primitive_idx];
    const float left_isoclinic_rotation_norm_sq = dot(raw_left_isoclinic_rotation, raw_left_isoclinic_rotation);
    if (left_isoclinic_rotation_norm_sq < 1e-8f) active = false;
    const float4 left_isoclinic_rotation = raw_left_isoclinic_rotation * rsqrtf(left_isoclinic_rotation_norm_sq);
    const float a = left_isoclinic_rotation.x, b = left_isoclinic_rotation.y, c = left_isoclinic_rotation.z, d = left_isoclinic_rotation.w;
    const float4 raw_right_isoclinic_rotation = right_isoclinic_rotations[primitive_idx];
    const float right_isoclinic_rotation_norm_sq = dot(raw_right_isoclinic_rotation, raw_right_isoclinic_rotation);
    if (right_isoclinic_rotation_norm_sq < 1e-8f) active = false;
    const float4 right_isoclinic_rotation = raw_right_isoclinic_rotation * rsqrtf(right_isoclinic_rotation_norm_sq);
    const float p = right_isoclinic_rotation.x, q = right_isoclinic_rotation.y, r = right_isoclinic_rotation.z, s = right_isoclinic_rotation.w;
    const faster_htgs4d::mat4x4 R = {
        a*p - b*q - c*r - d*s, -a*q - b*p + c*s - d*r, -a*r - b*s - c*p + d*q, -a*s + b*r - c*q - d*p,
        a*q + b*p + c*s - d*r, a*p - b*q + c*r + d*s, a*s - b*r - c*q - d*p, -a*r - b*s + c*p - d*q,
        a*r - b*s + c*p + d*q, -a*s - b*r - c*q + d*p, a*p + b*q - c*r + d*s, a*q - b*p - c*s - d*r,
        a*s + b*r - c*q + d*p, a*r - b*s - c*p - d*q, -a*q + b*p - c*s - d*r, a*p + b*q + c*r - d*s
    };
    const float3 raw_spatial_scale = spatial_scales[primitive_idx];
    const float raw_temporal_scale = temporal_scales[primitive_idx];
    const float3 spatial_scale = expf(raw_spatial_scale);
    const float temporal_scale = expf(raw_temporal_scale);
    const float4 scale = make_float4(spatial_scale, temporal_scale);
    const float4 RS1 = make_float4(R.m11 * scale.x, R.m12 * scale.y, R.m13 * scale.z, R.m14 * scale.w);
    const float4 RS2 = make_float4(R.m21 * scale.x, R.m22 * scale.y, R.m23 * scale.z, R.m24 * scale.w);
    const float4 RS3 = make_float4(R.m31 * scale.x, R.m32 * scale.y, R.m33 * scale.z, R.m34 * scale.w);
    const float4 RS4 = make_float4(R.m41 * scale.x, R.m42 * scale.y, R.m43 * scale.z, R.m44 * scale.w);
    const float cov4d_m14 = dot(RS1, RS4);
    const float cov4d_m24 = dot(RS2, RS4);
    const float cov4d_m34 = dot(RS3, RS4);
    const float cov4d_m44 = dot(RS4, RS4);
    const float cov4d_m44_rcp = 1.0f / cov4d_m44;
    const float temporal_mean = temporal_means[primitive_idx];
    const float delta_t = timestamp - temporal_mean;
    const float marginal_t = expf(-0.5f * delta_t * delta_t * cov4d_m44_rcp);
    if (marginal_t < config::min_alpha_threshold) active = false;
    // cancellation-free schur complement: C C^T with the rows of RS projected onto the complement of RS4
    const float4 C1 = RS1 - cov4d_m14 * cov4d_m44_rcp * RS4;
    const float4 C2 = RS2 - cov4d_m24 * cov4d_m44_rcp * RS4;
    const float4 C3 = RS3 - cov4d_m34 * cov4d_m44_rcp * RS4;
    faster_htgs4d::mat3x3_triu cov3d {
        dot(C1, C1),
        dot(C1, C2),
        dot(C1, C3),
        dot(C2, C2),
        dot(C2, C3),
        dot(C3, C3),
    };
    const float3 spatial_mean = spatial_means[primitive_idx];
    const float3 mean3d = make_float3(
        spatial_mean.x + cov4d_m14 * delta_t * cov4d_m44_rcp,
        spatial_mean.y + cov4d_m24 * delta_t * cov4d_m44_rcp,
        spatial_mean.z + cov4d_m34 * delta_t * cov4d_m44_rcp
    );

    // store parameters of conditional 3d Gaussian before spatial anti-aliasing for backward pass
    if (active) {
        primitive_cov3d[primitive_idx] = cov3d.m11;
        primitive_cov3d[n_primitives + primitive_idx] = cov3d.m12;
        primitive_cov3d[2 * n_primitives + primitive_idx] = cov3d.m13;
        primitive_cov3d[3 * n_primitives + primitive_idx] = cov3d.m22;
        primitive_cov3d[4 * n_primitives + primitive_idx] = cov3d.m23;
        primitive_cov3d[5 * n_primitives + primitive_idx] = cov3d.m33;
        primitive_mean3d[primitive_idx] = mean3d.x;
        primitive_mean3d[n_primitives + primitive_idx] = mean3d.y;
        primitive_mean3d[2 * n_primitives + primitive_idx] = mean3d.z;
    }

    // load camera data
    const float3 cam_position = cam_position_tensor[0];
    const float4 M1 = w2c[0];
    const float4 M2 = w2c[1];
    const float4 M3 = w2c[2];
    const float z_range_rcp = 1.0f / (far_plane - near_plane);
    const float vp11 = focal_x;
    const float vp13 = center_x - 0.5f;
    const float vp22 = focal_y;
    const float vp23 = center_y - 0.5f;
    const float vp33 = (far_plane + near_plane) * z_range_rcp;
    const float vp34 = -2.0f * far_plane * near_plane * z_range_rcp;
    // the view-projection rows VP1 = (vp11, 0, vp13, 0), VP2 = (0, vp22, vp23, 0), VP3 = (0, 0, vp33, vp34), and
    // VP4 = (0, 0, 1, 0) are folded into VPM = VP @ M with the implicit M4 = (0, 0, 0, 1), so VPM4 = M3
    const float4 VPM1 = make_float4(vp11 * M1.x + vp13 * M3.x, vp11 * M1.y + vp13 * M3.y, vp11 * M1.z + vp13 * M3.z, vp11 * M1.w + vp13 * M3.w);
    const float4 VPM2 = make_float4(vp22 * M2.x + vp23 * M3.x, vp22 * M2.y + vp23 * M3.y, vp22 * M2.z + vp23 * M3.z, vp22 * M2.w + vp23 * M3.w);
    const float4 VPM3 = make_float4(vp33 * M3.x, vp33 * M3.y, vp33 * M3.z, vp33 * M3.w + vp34);

    // load attributes
    const float raw_opacity = opacities[primitive_idx];

    // activations and early exits
    float opacity = sigmoid(raw_opacity) * marginal_t;
    if (opacity < config::min_alpha_threshold) active = false;

    // compute view-space z aka depth
    const float z = dot(make_float3(M3), mean3d) + M3.w;

    // inference extras: speed and image-space flow, the time derivative of the projected conditional mean
    if (primitive_motion != nullptr && active) {
        const float3 velocity = make_float3(cov4d_m14, cov4d_m24, cov4d_m34) * cov4d_m44_rcp;
        const float3 velocity_view = make_float3(dot(make_float3(M1), velocity), dot(make_float3(M2), velocity), dot(make_float3(M3), velocity));
        const float x = dot(make_float3(M1), mean3d) + M1.w;
        const float y = dot(make_float3(M2), mean3d) + M2.w;
        const float z_rcp = 1.0f / z;
        primitive_motion[primitive_idx] = make_float3(
            length(velocity),
            focal_x * (velocity_view.x - x * z_rcp * velocity_view.z) * z_rcp,
            focal_y * (velocity_view.y - y * z_rcp * velocity_view.z) * z_rcp
        );
    }

    // anti-aliasing filter (part 1)
    const float max_focal = fmaxf(focal_x, focal_y);
    const float filter_scale_view = z / max_focal; // can be negative but it's fine as only the squared value is used
    const float filter_variance_view = filter_scale_view * filter_scale_view * config::aa_filter_size;
    // view-dependent opacity dilation: v^T adj(cov) v is the full-covariance generalization of the
    // diagonal-variance form used in the 3d method, here det(cov) v^T cov^-1 v with
    // det(cov) = (s_x s_y s_z s_t)^2 / cov4d_m44 and cov^-1 = sum_j r_j r_j^T / s_j^2 (r_j: spatial part of column j of R)
    const float3 view_dir_world = normalize(mean3d - cam_position);
    const float4 v_dot_r = make_float4(
        dot(view_dir_world, make_float3(R.m11, R.m21, R.m31)),
        dot(view_dir_world, make_float3(R.m12, R.m22, R.m32)),
        dot(view_dir_world, make_float3(R.m13, R.m23, R.m33)),
        dot(view_dir_world, make_float3(R.m14, R.m24, R.m34))
    );
    const float4 variance = scale * scale;
    const float variance_xy = variance.x * variance.y;
    const float variance_zw = variance.z * variance.w;
    const float det_mul_ray_var = (v_dot_r.x * v_dot_r.x * variance.y * variance_zw + v_dot_r.y * v_dot_r.y * variance.x * variance_zw
                                 + v_dot_r.z * v_dot_r.z * variance_xy * variance.w + v_dot_r.w * v_dot_r.w * variance_xy * variance.z) * cov4d_m44_rcp;
    cov3d.m11 += filter_variance_view;
    cov3d.m22 += filter_variance_view;
    cov3d.m33 += filter_variance_view;
    const float det_mul_ray_var_dil = det_mul_ray_var + filter_variance_view * (rejection_norm_sq(view_dir_world, C1, C2, C3) + filter_variance_view);
    if (proper_antialiasing) opacity *= sqrtf(__saturatef(det_mul_ray_var / det_mul_ray_var_dil));
    if (opacity < config::min_alpha_threshold) active = false;

    // tight cutoff for the used opacity threshold
    const float rho_cutoff = 2.0f * logf(opacity * config::min_alpha_threshold_rcp);

    // Cholesky decomposition of conditional 3d covariance
    const float L11 = sqrtf(cov3d.m11);
    const float L11_rcp = 1.0f / L11;
    const float L21 = cov3d.m12 * L11_rcp;
    const float L31 = cov3d.m13 * L11_rcp;
    const float L22 = sqrtf(cov3d.m22 - L21 * L21);
    const float L32 = (cov3d.m23 - L21 * L31) / L22;
    const float L33 = sqrtf(cov3d.m33 - L31 * L31 - L32 * L32);
    // cull if the decomposition failed (fp32 can push a near-singular conditional covariance
    // indefinite; a failed L11/L22 propagates NaN into L33, so one check covers all pivots)
    if (!(L33 > 0.0f)) active = false;

    // cull if camera is inside Gaussian
    const float3 cam_position_shifted = cam_position - mean3d;
    const float cam_position_local_x = cam_position_shifted.x / L11;
    const float cam_position_local_y = (cam_position_shifted.y - L21 * cam_position_local_x) / L22;
    const float cam_position_local_z = (cam_position_shifted.z - L31 * cam_position_local_x - L32 * cam_position_local_y) / L33;
    const float3 cam_position_local = make_float3(cam_position_local_x, cam_position_local_y, cam_position_local_z);
    if (dot(cam_position_local, cam_position_local) < rho_cutoff) active = false;

    // compute the transformation from local to screen space // TODO: optimize this to skip 0 multiplications
    const float3 u = make_float3(L11, L21, L31); // first column of L
    const float3 v = make_float3(0.0f, L22, L32); // second column of L
    const float3 w = make_float3(0.0f, 0.0f, L33); // third column of L
    const float4 VPMT1 = make_float4(dot(make_float3(VPM1), u), dot(make_float3(VPM1), v), dot(make_float3(VPM1), w), dot(make_float3(VPM1), mean3d) + VPM1.w);
    const float4 VPMT2 = make_float4(dot(make_float3(VPM2), u), dot(make_float3(VPM2), v), dot(make_float3(VPM2), w), dot(make_float3(VPM2), mean3d) + VPM2.w);
    const float4 VPMT3 = make_float4(dot(make_float3(VPM3), u), dot(make_float3(VPM3), v), dot(make_float3(VPM3), w), dot(make_float3(VPM3), mean3d) + VPM3.w);
    const float4 MT3 = make_float4(dot(make_float3(M3), u), dot(make_float3(M3), v), dot(make_float3(M3), w), z); // note: VPM4 = MT3 -> VPMT4 = MT3

    // compute point with minimal mahalanobis distance inside viewing frustum
    const float max_contribution = max_contrib_frustum(VPMT1, VPMT2, VPMT3, MT3, width, height);
    if (max_contribution > rho_cutoff) active = false;

    // early exit if whole warp is inactive
    if (__ballot_sync(full_mask, active) == 0) {
#if JIT_APPEARANCE_MODEL == 5
        if (fwd_ctx != nullptr) zero_warp_fwd_ctx(fwd_ctx);
#endif
        return;
    }

    // compute bounding box center and extent // TODO: optimize this when u, v, w come from Cholesky decomposition
    const float4 MT1 = make_float4(dot(make_float3(M1), u), dot(make_float3(M1), v), dot(make_float3(M1), w), dot(make_float3(M1), mean3d) + M1.w);
    const float4 MT2 = make_float4(dot(make_float3(M2), u), dot(make_float3(M2), v), dot(make_float3(M2), w), dot(make_float3(M2), mean3d) + M2.w);
    float2 center, extent;
    compute_aabb_view(MT1, MT2, MT3, focal_x, focal_y, center_x, center_y, rho_cutoff, center, extent);

    // compute screen-space bounding box in tile coordinates
    const uint4 screen_bounds = make_uint4(
        min(grid_width, static_cast<uint32_t>(max(0, __float2int_rd((center.x - extent.x) / static_cast<float>(config::tile_width))))), // x_min
        min(grid_width, static_cast<uint32_t>(max(0, __float2int_ru((center.x + extent.x) / static_cast<float>(config::tile_width))))), // x_max
        min(grid_height, static_cast<uint32_t>(max(0, __float2int_rd((center.y - extent.y) / static_cast<float>(config::tile_height))))), // y_min
        min(grid_height, static_cast<uint32_t>(max(0, __float2int_ru((center.y + extent.y) / static_cast<float>(config::tile_height))))) // y_max
    );

    const uint32_t n_touched_tiles_max = (screen_bounds.y - screen_bounds.x) * (screen_bounds.w - screen_bounds.z);
    if (n_touched_tiles_max == 0) active = false;

    // early exit if whole warp is inactive
    if (__ballot_sync(full_mask, active) == 0) {
#if JIT_APPEARANCE_MODEL == 5
        if (fwd_ctx != nullptr) zero_warp_fwd_ctx(fwd_ctx);
#endif
        return;
    }

    // compute the projected cutoff ellipse from the dual conic for exact per-tile culling;
    // the pixel origin is shifted to the projected center to avoid fp32 cancellation
    const float2 pixel_offset = make_float2(VPMT1.w / MT3.w, VPMT2.w / MT3.w);
    const float4 VPMT1_shifted = VPMT1 - pixel_offset.x * MT3;
    const float4 VPMT2_shifted = VPMT2 - pixel_offset.y * MT3;
    const float4 t = make_float4(rho_cutoff, rho_cutoff, rho_cutoff, -1.0f);
    const float dual_d = dot(t, MT3 * MT3);
    const float4 f = (1.0f / dual_d) * t;
    const float2 conic_center = make_float2(dot(f, VPMT1_shifted * MT3), dot(f, VPMT2_shifted * MT3));
    const float2 extent_sq = make_float2(
        conic_center.x * conic_center.x - dot(f, VPMT1_shifted * VPMT1_shifted),
        conic_center.y * conic_center.y - dot(f, VPMT2_shifted * VPMT2_shifted)
    );
    const float sxy = conic_center.x * conic_center.y - dot(f, VPMT1_shifted * VPMT2_shifted);
    const float det_s = extent_sq.x * extent_sq.y - sxy * sxy;
    // invalid or near-degenerate ellipses get a zero conic that accepts all tiles
    const bool valid_conic = dual_d < 0.0f && extent_sq.x > 0.0f && extent_sq.y > 0.0f && det_s > 1e-4f * extent_sq.x * extent_sq.y;
    const float det_s_rcp_cutoff = rho_cutoff / det_s;
    const float3 conic = valid_conic
        ? make_float3(extent_sq.y * det_s_rcp_cutoff, -sxy * det_s_rcp_cutoff, extent_sq.x * det_s_rcp_cutoff)
        : make_float3(0.0f, 0.0f, 0.0f);
    const float2 center_shifted = valid_conic ? pixel_offset + conic_center : center;

    // compute exact number of tiles the primitive overlaps
    const uint32_t n_touched_tiles = compute_exact_n_touched_tiles<config::tile_width, config::tile_height>(
        center_shifted, conic, screen_bounds,
        rho_cutoff, n_touched_tiles_max, active
    );

#if JIT_APPEARANCE_MODEL == 5
    // residual mlp evaluation where all lanes of surviving warps must participate (warp-cooperative mma)
    tvec<__half, 3> mlp_output;
    const float3 residual = neural_residual(
        appearance,
        spatial_mean, cam_position,
        timestamp,
        fwd_ctx,
        mlp_output,
        primitive_idx,
        appearance_degree
    );
#endif

    // cooperative threads no longer needed
    if (n_touched_tiles == 0 || !active) return;

    // store results
    primitive_n_touched_tiles[primitive_idx] = n_touched_tiles;
    primitive_screen_bounds[primitive_idx] = make_ushort4(
        static_cast<unsigned short>(screen_bounds.x),
        static_cast<unsigned short>(screen_bounds.y),
        static_cast<unsigned short>(screen_bounds.z),
        static_cast<unsigned short>(screen_bounds.w)
    );
    primitive_center_shifted[primitive_idx] = center_shifted;
    primitive_conic_rho_cutoff[primitive_idx] = make_float4(conic, rho_cutoff);
    primitive_MT1[primitive_idx] = MT1;
    primitive_MT2[primitive_idx] = MT2;
    primitive_MT3[primitive_idx] = MT3;

    // activated per-primitive color (the appearance models take the spatial mean as the Gaussian position)
#if JIT_APPEARANCE_MODEL == 0
    const float3 color = appearance.precomputed_colors[primitive_idx];
#else
#if JIT_APPEARANCE_MODEL == 1
    const float3 residual = sh_residual(
        reinterpret_cast<const float3*>(appearance.residual_params),
        spatial_mean, cam_position,
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 2
    const float3 residual = sv_residual(
        appearance.residual_params,
        spatial_mean, cam_position,
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 3
    const float3 residual = nasg_residual(
        appearance.residual_params,
        spatial_mean, cam_position,
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 4
    const float3 residual = nasgabor_residual(
        appearance.residual_params,
        spatial_mean, cam_position,
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 5
#if JIT_RESIDUAL_ACTIVATION != 0
    // store raw mlp outputs for the backward pass
    if (appearance.mlp_outputs != nullptr && appearance_degree > 0) {
        appearance.mlp_outputs[primitive_idx] = mlp_output[0];
        appearance.mlp_outputs[n_primitives + primitive_idx] = mlp_output[1];
        appearance.mlp_outputs[2 * n_primitives + primitive_idx] = mlp_output[2];
    }
#endif
#elif JIT_APPEARANCE_MODEL == 6
    const float3 residual = sb_residual(
        appearance.residual_params,
        spatial_mean, cam_position,
        primitive_idx, appearance_degree
    );
#endif
    const float3 base = base_activation(appearance.base_colors[primitive_idx]);
    float3 color = color_activation(base + residual);
    if (!render_base) {
        const float3 base_color = color_activation(base);
        color = make_float3(
            fabsf(color.x - base_color.x),
            fabsf(color.y - base_color.y),
            fabsf(color.z - base_color.z)
        );
    }
#endif
    primitive_color_opacity[primitive_idx] = make_float4(color, opacity);

    atomicAdd(&counters[0].y, n_touched_tiles);
#if JIT_GLOBAL_SORT
    const uint32_t offset = atomicAdd(&counters[0].x, 1);
    primitive_depth_keys[offset] = z;
    primitive_indices[offset] = primitive_idx;
#endif
}
