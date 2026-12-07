#pragma once

#define DEF inline constexpr

namespace fever4d::densification::config {
    DEF bool debug = false;
    // block size constants
    DEF int block_size_dead_mask = 256;
}

namespace config = fever4d::densification::config;

#undef DEF
