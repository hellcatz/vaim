// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
#pragma once

#include <cstdio>
// verus_clhash.h uses std::stringstream and does not include <sstream>.
#include <sstream>
#include <string>

// verus_clhash.h formats debug hex with strprintf. The hasher does not call it.
inline std::string strprintf(const char* fmt, unsigned int value) {
    char out[32];
    std::snprintf(out, sizeof(out), fmt, value);
    return std::string(out);
}
