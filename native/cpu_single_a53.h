// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
#pragma once

#include "cpu_single.h"

// Cortex-A53 mode. The walk stays in cpu_single_a53.cpp so the shared
// walk's schedule does not move. The caller names this mode. This header
// does not copy the walk.

#if defined(__aarch64__)
extern "C" uint32_t vaim_a53_batch(const VaimSingleJob* job);
// 1 when this walk matches the shared walk on the job. A mismatch is logged
// by the kernel. The caller decides the mode.
extern "C" int vaim_a53_accept(const VaimSingleJob* job);
#endif
