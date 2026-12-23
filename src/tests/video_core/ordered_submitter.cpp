// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/ordered_submitter.h"

using Vulkan::OrderedSubmitter;

TEST_CASE("Ordered submitter runs jobs in push order", "[video_core][ordered_submitter]") {
    std::vector<int> ran;
    OrderedSubmitter<int> submitter{4, [&](int& job) { ran.push_back(job); }};
    for (int i = 0; i < 1000; ++i) {
        submitter.Push(i);
    }
    submitter.Drain();
    REQUIRE(ran.size() == 1000);
    for (int i = 0; i < 1000; ++i) {
        REQUIRE(ran[i] == i);
    }
}

TEST_CASE("Ordered submitter drain covers the running job", "[video_core][ordered_submitter]") {
    std::atomic<bool> finished{};
    OrderedSubmitter<int> submitter{4, [&](int&) {
                                        std::this_thread::sleep_for(std::chrono::milliseconds{20});
                                        finished = true;
                                    }};
    submitter.Drain();
    submitter.Push(0);
    submitter.Drain();
    REQUIRE(finished.load());
}

TEST_CASE("Ordered submitter push waits at capacity", "[video_core][ordered_submitter]") {
    std::atomic<bool> release{};
    std::atomic<int> pushed{};
    std::atomic<int> ran{};
    OrderedSubmitter<int> submitter{2, [&](int&) {
                                        release.wait(false);
                                        ++ran;
                                    }};
    std::thread producer{[&] {
        for (int i = 0; i < 3; ++i) {
            submitter.Push(i);
            ++pushed;
        }
    }};
    std::this_thread::sleep_for(std::chrono::milliseconds{50});
    const int pushed_while_blocked = pushed.load();
    release = true;
    release.notify_all();
    producer.join();
    submitter.Drain();
    REQUIRE(pushed_while_blocked <= 2);
    REQUIRE(ran.load() == 3);
}

TEST_CASE("Ordered submitter runs pending jobs before it ends", "[video_core][ordered_submitter]") {
    int ran{};
    {
        OrderedSubmitter<int> submitter{16, [&](int&) {
                                            std::this_thread::sleep_for(
                                                std::chrono::milliseconds{1});
                                            ++ran;
                                        }};
        for (int i = 0; i < 10; ++i) {
            submitter.Push(i);
        }
    }
    REQUIRE(ran == 10);
}
