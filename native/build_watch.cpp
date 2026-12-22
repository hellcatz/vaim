// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
// The OpenCL build call cannot be cancelled. This watcher logs progress on
// another thread and, on interrupt, exits the process from that thread.

#include "build_watch.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

namespace {

void emit(void (*note)(const char*, void*), void* user, const char* text) {
    if (note != nullptr && text != nullptr) {
        note(text, user);
    }
}

long long elapsed_seconds(std::chrono::steady_clock::time_point started) {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - started).count();
}

}  // namespace

int vaim_build_progress_seconds(void) { return 10; }

int vaim_watch_work(int (*work)(void* user), void* user, int (*stopped)(void), void (*on_stop)(void),
                    void (*note)(const char*, void*), void* note_user, int progress_s) {
    if (work == nullptr) {
        return -1;
    }
    const int interval = progress_s < 1 ? 1 : progress_s;
    std::atomic<int> done(0);
    const auto started = std::chrono::steady_clock::now();
    emit(note, note_user, "OpenCL kernel build started");
    std::thread helper([&] {
        int ticks = 0;
        while (done.load(std::memory_order_relaxed) == 0) {
            if (stopped != nullptr && stopped() != 0) {
                // A build that already returned keeps the finish line.
                if (done.load(std::memory_order_acquire) != 0) {
                    break;
                }
                if (on_stop != nullptr) {
                    on_stop();
                }
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (done.load(std::memory_order_relaxed) != 0) {
                break;
            }
            const long long elapsed = elapsed_seconds(started);
            const long long step = static_cast<long long>(interval);
            if (elapsed >= step * (static_cast<long long>(ticks) + 1)) {
                ticks = static_cast<int>(elapsed / step);
                char line[96];
                std::snprintf(line, sizeof(line), "OpenCL kernel build running elapsed_s=%lld", elapsed);
                emit(note, note_user, line);
            }
        }
    });
    const int result = work(user);
    done.store(1, std::memory_order_release);
    helper.join();
    if (result == 0) {
        char built[96];
        std::snprintf(built, sizeof(built), "OpenCL kernel built in %lld s", elapsed_seconds(started));
        emit(note, note_user, built);
    }
    return result;
}

void vaim_format_opencl_device_line(char* out, size_t out_len, int index, const char* platform,
                                    const char* name, const char* driver) {
    if (out == nullptr || out_len == 0) {
        return;
    }
    const char* platform_text = (platform != nullptr && platform[0] != 0) ? platform : "unknown";
    const char* name_text = (name != nullptr && name[0] != 0) ? name : "unknown";
    const char* driver_text = (driver != nullptr && driver[0] != 0) ? driver : "unknown";
    std::snprintf(out, out_len, "OpenCL device index=%d platform=%s name=%s driver=%s", index, platform_text,
                  name_text, driver_text);
}
