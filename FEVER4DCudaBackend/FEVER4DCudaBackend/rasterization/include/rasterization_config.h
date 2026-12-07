#pragma once

#include "helper_math.h"
#include <type_traits>

#define DEF inline constexpr

namespace fever4d::rasterization::config {
    DEF bool debug = false;
    // rendering constants
    DEF float epsilon = 1e-6f;
    DEF float transmittance_threshold = 1e-4f;
    DEF float max_cutoff_sq = 0.99f; // for numerically stable gradients through intersection points
    DEF bool use_distance_scaling = true;
    DEF float mlp_grad_loss_scale = 128.0f; // fp16 loss scaling for the fused mlp weight gradient accumulation
    // hybrid transparency constants (render modes 1-4)
    DEF int n_core_fragments = 16;
    // epanechnikov core: second-order correction of the linear optical depth across a segment (false: linear tau)
    DEF bool epanechnikov_tau_correction = true;
    // block size constants
    DEF int block_size_preprocess = 128;
    DEF int block_size_apply_depth_ordering = 256;
    DEF int block_size_create_instances = 256;
    DEF int block_size_extract_instance_ranges = 256;
    DEF int block_size_extract_bucket_counts = 256;
    DEF int n_sequential_threshold = 4;
}

namespace config = fever4d::rasterization::config;

#undef DEF

namespace fever4d::rasterization {

    // 0: global sort w/o overlap, 1: hybrid transparency w/o overlap, 2: hybrid transparency w/ overlap,
    // 3: hybrid transparency w/ overlap and global sort for tail, 4: as 3 with the tail sorted per tile
    enum class RenderMode : int {
        GlobalSort = 0,
        HybridTransparency = 1,
        HybridTransparencyOverlap = 2,
        HybridTransparencyGlobalSortTail = 3,
        HybridTransparencyTileSortTail = 4,
    };

    // compile-time properties of a render mode (the blending kernels and tile buffers are instantiated per mode)
    template <RenderMode render_mode>
    struct ModeTraits {
        static constexpr RenderMode mode = render_mode;
        // whether instances are globally depth sorted and blended front-to-back with per-bucket checkpoints
        static constexpr bool global_sort = render_mode != RenderMode::HybridTransparency && render_mode != RenderMode::HybridTransparencyOverlap;
        // number of exactly blended core fragments per pixel (0: plain sorted blending)
        static constexpr int n_core = render_mode == RenderMode::GlobalSort ? 0 : config::n_core_fragments;
        // whether the core resolves overlapping primitives exactly (segments between sorted intersections)
        static constexpr bool overlap = render_mode != RenderMode::GlobalSort && render_mode != RenderMode::HybridTransparency;
        // whether the per-pixel mip-NeRF 360 distortion over the core is supported
        static constexpr bool distortion = global_sort && n_core > 0;
        // the hybrid transparency modes keep the per-pixel core in registers and use smaller tiles
        static constexpr int tile_width = render_mode == RenderMode::GlobalSort ? 16 : 8;
        static constexpr int tile_height = render_mode == RenderMode::GlobalSort ? 16 : 8;
        static constexpr int block_size_blend = tile_width * tile_height;
        // whether the low 16 bits of the tile sort key hold the depth of the primitive in that tile (render mode 4)
        static constexpr bool tile_depth_key = render_mode == RenderMode::HybridTransparencyTileSortTail;
    };

    // runtime access to the traits of a render mode (host side)
    template <typename F>
    constexpr auto with_mode_traits(const RenderMode render_mode, F&& f) {
        switch (render_mode) {
            case RenderMode::HybridTransparency: return f(ModeTraits<RenderMode::HybridTransparency>{});
            case RenderMode::HybridTransparencyOverlap: return f(ModeTraits<RenderMode::HybridTransparencyOverlap>{});
            case RenderMode::HybridTransparencyGlobalSortTail: return f(ModeTraits<RenderMode::HybridTransparencyGlobalSortTail>{});
            case RenderMode::HybridTransparencyTileSortTail: return f(ModeTraits<RenderMode::HybridTransparencyTileSortTail>{});
            case RenderMode::GlobalSort:
            default: return f(ModeTraits<RenderMode::GlobalSort>{});
        }
    }

    inline constexpr bool uses_global_sort(const RenderMode render_mode) {
        return with_mode_traits(render_mode, [](auto traits) { return decltype(traits)::global_sort; });
    }

    inline constexpr bool uses_tile_depth_key(const RenderMode render_mode) {
        return with_mode_traits(render_mode, [](auto traits) { return decltype(traits)::tile_depth_key; });
    }

    inline constexpr int n_core_of(const RenderMode render_mode) {
        return with_mode_traits(render_mode, [](auto traits) { return decltype(traits)::n_core; });
    }

    inline constexpr bool supports_distortion(const RenderMode render_mode) {
        return with_mode_traits(render_mode, [](auto traits) { return decltype(traits)::distortion; });
    }

    inline constexpr int tile_width_of(const RenderMode render_mode) {
        return with_mode_traits(render_mode, [](auto traits) { return decltype(traits)::tile_width; });
    }

    inline constexpr int tile_height_of(const RenderMode render_mode) {
        return with_mode_traits(render_mode, [](auto traits) { return decltype(traits)::tile_height; });
    }

    inline constexpr int block_size_blend_of(const RenderMode render_mode) {
        return with_mode_traits(render_mode, [](auto traits) { return decltype(traits)::block_size_blend; });
    }

    // density profile inside a primitive's unit ball: constant or epanechnikov (1 - r^2)
    enum class DensityFalloff : int {
        Constant = 0,
        Epanechnikov = 1,
    };

    // runtime dispatch to a compile-time density falloff (host side)
    template <typename F>
    constexpr auto with_density_falloff(const DensityFalloff density_falloff, F&& f) {
        switch (density_falloff) {
            case DensityFalloff::Epanechnikov: return f(std::integral_constant<DensityFalloff, DensityFalloff::Epanechnikov>{});
            case DensityFalloff::Constant:
            default: return f(std::integral_constant<DensityFalloff, DensityFalloff::Constant>{});
        }
    }

}
