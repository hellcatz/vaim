// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
#pragma once

#include <cstdarg>
#include <cstdio>

extern "C" {
// level: 0 INFO, 1 WARN, 2 ERROR, 3 DEBUG
void vaim_log(int level, const char* component, const char* message);
}

enum VaimLogLevel {
    VAIM_LOG_INFO = 0,
    VAIM_LOG_WARN = 1,
    VAIM_LOG_ERROR = 2,
    VAIM_LOG_DEBUG = 3
};

#if defined(__GNUC__)
__attribute__((format(printf, 3, 4)))
#endif
inline void vaim_logf(int level, const char* component, const char* fmt, ...) {
    char buf[1600];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    vaim_log(level, component, buf);
}
