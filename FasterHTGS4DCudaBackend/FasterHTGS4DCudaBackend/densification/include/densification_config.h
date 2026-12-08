#pragma once

#include "helper_math.h"

#define DEF inline constexpr

namespace faster_htgs4d::densification::config {
    DEF bool debug = false;
    // mcmc constants
    DEF int mcmc_max_n_samples = 50;
    DEF float truncation_sigma = 3.3290429936f;  // sqrt(rasterization::config::max_cutoff_sq)
    // block size constants
    DEF int block_size_relocation = 256;
    DEF int block_size_dead_mask = 256;
}

namespace config = faster_htgs4d::densification::config;

#undef DEF
