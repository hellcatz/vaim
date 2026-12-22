// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Elapsed-log interval for the OpenCL kernel build. It is 10 seconds.
int vaim_build_progress_seconds(void);

// `work` runs on the calling thread. A helper thread logs the start, an
// elapsed line every `progress_s` seconds, and, when `work` returns 0,
// the finish line.
// When `stopped` returns non-zero, the helper calls `on_stop` and does not
// wait for `work`. `on_stop` may exit the process. The build call itself
// cannot be cancelled.
// `note` receives each line. A null `note` skips logging.
// `progress_s` below 1 is treated as 1.
// Returns whatever `work` returns.
int vaim_watch_work(int (*work)(void* user), void* user, int (*stopped)(void), void (*on_stop)(void),
                    void (*note)(const char* message, void* note_user), void* note_user, int progress_s);

void vaim_format_opencl_device_line(char* out, size_t out_len, int index, const char* platform,
                                    const char* name, const char* driver);

#ifdef __cplusplus
}
#endif
