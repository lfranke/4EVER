#pragma once

#include "helper_math.h"

#define DEF inline constexpr

namespace fever::densification::config {
    DEF bool debug = false;
    // block size constants
    DEF int block_size_add_noise = 256;
}

namespace config = fever::densification::config;

#undef DEF
