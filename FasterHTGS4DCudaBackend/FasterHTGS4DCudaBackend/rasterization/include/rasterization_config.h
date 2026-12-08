#pragma once

#include "helper_math.h"

#define DEF inline constexpr

namespace faster_htgs4d::rasterization::config {
    DEF bool debug = false;
    // rendering constants
    DEF float one_minus_alpha_eps = 1e-6f;
    DEF float transmittance_threshold = 1e-4f;
    DEF float min_alpha_threshold_rcp = 255.0f;
    DEF float min_alpha_threshold = 1.0f / min_alpha_threshold_rcp; // 0.00392156862
    DEF float max_cutoff_sq = 11.0825270903f; // logf(min_alpha_threshold_rcp * min_alpha_threshold_rcp)
    DEF float max_cutoff = 3.32904296913f; // sqrtf(max_cutoff_sq)
    DEF float aa_filter_size = 1.0f / max_cutoff_sq;
    DEF bool use_distance_scaling = true;
    DEF float mlp_grad_loss_scale = 128.0f; // fp16 loss scaling for the fused mlp weight gradient accumulation
    // hybrid transparency constants (render modes 1-3)
    DEF int n_core_fragments = 16;
    DEF bool use_higher_core_threshold = true;
    DEF float min_alpha_threshold_core_rcp = use_higher_core_threshold ? 20.0f : min_alpha_threshold_rcp;
    DEF float min_alpha_threshold_core = 1.0f / min_alpha_threshold_core_rcp; // 0.05
    DEF float min_alpha_threshold_core_log2 = use_higher_core_threshold ? 3.67242534197f : 0.0f; // log2f(min_alpha_threshold_core / min_alpha_threshold)
    // block size constants
    DEF int block_size_preprocess = 128;
    DEF int block_size_apply_depth_ordering = 256;
    DEF int block_size_create_instances = 256;
    DEF int block_size_extract_instance_ranges = 256;
    DEF int block_size_extract_bucket_counts = 256;
    DEF int n_sequential_threshold = 4;
}

namespace config = faster_htgs4d::rasterization::config;

#undef DEF

namespace faster_htgs4d::rasterization {

    // 0: global sort, 1: hybrid transparency, 2: hybrid transparency w/ global sort for tail, 3: as 2 with the tail sorted per tile
    enum class RenderMode : int {
        GlobalSort = 0,
        HybridTransparency = 1,
        HybridTransparencyGlobalSortTail = 2,
        HybridTransparencyTileSortTail = 3,
    };

    // compile-time properties of a render mode (the blending kernels and tile buffers are instantiated per mode)
    template <RenderMode render_mode>
    struct ModeTraits {
        static constexpr RenderMode mode = render_mode;
        // whether instances are globally depth sorted and blended front-to-back with per-bucket checkpoints
        static constexpr bool global_sort = render_mode != RenderMode::HybridTransparency;
        // number of exactly blended core fragments per pixel (0: plain sorted blending)
        static constexpr int n_core = render_mode == RenderMode::GlobalSort ? 0 : config::n_core_fragments;
        // the hybrid transparency modes keep the per-pixel core in registers and use smaller tiles
        static constexpr int tile_width = render_mode == RenderMode::GlobalSort ? 16 : 8;
        static constexpr int tile_height = render_mode == RenderMode::GlobalSort ? 16 : 8;
        static constexpr int block_size_blend = tile_width * tile_height;
        // whether the low 16 bits of the tile sort key hold the depth of the primitive in that tile (render mode 3)
        static constexpr bool tile_depth_key = render_mode == RenderMode::HybridTransparencyTileSortTail;
    };

    // runtime access to the traits of a render mode (host side)
    template <typename F>
    constexpr auto with_mode_traits(const RenderMode render_mode, F&& f) {
        switch (render_mode) {
            case RenderMode::HybridTransparency: return f(ModeTraits<RenderMode::HybridTransparency>{});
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

    inline constexpr int tile_width_of(const RenderMode render_mode) {
        return with_mode_traits(render_mode, [](auto traits) { return decltype(traits)::tile_width; });
    }

    inline constexpr int tile_height_of(const RenderMode render_mode) {
        return with_mode_traits(render_mode, [](auto traits) { return decltype(traits)::tile_height; });
    }

    inline constexpr int block_size_blend_of(const RenderMode render_mode) {
        return with_mode_traits(render_mode, [](auto traits) { return decltype(traits)::block_size_blend; });
    }

}
