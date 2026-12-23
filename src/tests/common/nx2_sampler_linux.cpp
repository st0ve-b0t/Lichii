// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include <sys/mman.h>

#include "common/nx2_sampler.h"
#include "common/thread.h"
#include "tests/common/temp_dir.h"

// tools/nx2/sampler_probe.cpp checks shares of time and more kinds of threads; these are the parts
// that hold on a loaded machine too.

TEST_CASE("Nx2Sampler ends a stack walk at generated code", "[common][nx2_sampler]") {
    // void Spin(const unsigned char* stop), with a guest value in rbp and no unwind data.
    const unsigned char spin[] = {
        0x55,                                                       // push rbp
        0x48, 0xBD, 0x78, 0x56, 0x34, 0x12, 0x78, 0x56, 0x34, 0x12, // mov rbp, guest value
        0xF3, 0x90,                                                 // pause
        0x80, 0x3F, 0x00,                                           // cmp byte ptr [rdi], 0
        0x74, 0xF9,                                                 // je to the pause
        0x5D,                                                       // pop rbp
        0xC3,                                                       // ret
    };
    void* const memory = mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(memory != MAP_FAILED);
    std::memcpy(memory, spin, sizeof(spin));

    // Made before the thread starts: this can throw, and a joinable thread must not be unwound.
    const Tests::TempDir directory{"lichii-nx2-sampler-test"};
    std::atomic<unsigned char> stop{0};
    std::atomic<bool> started{false};
    std::thread thread{[&] {
        Common::SetCurrentThreadName("Nx2SamplerTestLongName");
        started = true;
        reinterpret_cast<void (*)(const void*)>(memory)(&stop);
    }};
    while (!started) {
        std::this_thread::yield();
    }
    const auto out = directory / "nx2_sampler_test.txt";
    const std::string report = Nx2Sampler::Sample("Nx2SamplerTestLongName", 0.3, out.string());
    stop = 1;
    thread.join();
    munmap(memory, 0x1000);

    CHECK(report.find("=== thread \"Nx2SamplerTestL\": ") != std::string::npos);
    CHECK(report.find("(jit)") != std::string::npos);
}

TEST_CASE("Nx2Sampler counts a sleeping thread apart", "[common][nx2_sampler]") {
    const Tests::TempDir directory{"lichii-nx2-sampler-test"};
    std::mutex mutex;
    std::condition_variable condition;
    bool sleeping = false;
    bool stop = false;
    std::thread thread{[&] {
        Common::SetCurrentThreadName("Nx2SamplerWait");
        std::unique_lock lock{mutex};
        sleeping = true;
        condition.wait(lock, [&] { return stop; });
    }};
    const auto asleep = [&] {
        std::scoped_lock lock{mutex};
        return sleeping;
    };
    while (!asleep()) {
        std::this_thread::yield();
    }
    const auto out = directory / "nx2_sampler_test.txt";
    Nx2Sampler::Sample("Nx2SamplerWait", 0.3, out.string());
    {
        std::scoped_lock lock{mutex};
        stop = true;
    }
    condition.notify_all();
    thread.join();

    std::ifstream file{out.string() + ".folded"};
    unsigned waiting = 0;
    unsigned running = 0;
    for (std::string line; std::getline(file, line);) {
        const unsigned count =
            static_cast<unsigned>(std::stoul(line.substr(line.rfind(' ') + 1)));
        (line.starts_with("Nx2SamplerWait (waiting)") ? waiting : running) += count;
    }
    CHECK(waiting > 10);
    CHECK(running < waiting);
}
