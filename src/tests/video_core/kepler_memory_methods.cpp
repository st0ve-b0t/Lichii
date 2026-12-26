// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>

#include <catch2/catch_test_macros.hpp>

#include "core/core.h"
#include "core/device_memory.h"
#include "tests/core/system_test_context.h"
#include "video_core/engines/kepler_memory.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/memory_manager.h"

// A command header holds 13 bits of method, far more than the engine has registers.
TEST_CASE("KeplerMemory ignores methods past its registers", "[video_core][kepler_memory]") {
    using Tegra::Engines::KeplerMemory;
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    Tegra::MemoryManager memory{system, device_memory, 32, 1ULL << 31};

    // Room after the engine for every method a header can name.
    constexpr u32 method = 0x1FFF;
    struct Storage {
        alignas(KeplerMemory) std::array<std::byte, sizeof(KeplerMemory)> engine;
        std::array<u32, method + 1> after;
    };
    const auto storage = std::make_unique<Storage>();
    storage->after.fill(0);
    const auto untouched = [&] {
        return std::ranges::all_of(storage->after, [](u32 word) { return word == 0; });
    };
    const auto destroy = [](KeplerMemory* engine) { std::destroy_at(engine); };
    const std::unique_ptr<KeplerMemory, decltype(destroy)> engine{
        new (storage->engine.data()) KeplerMemory{memory}, destroy};

    engine->CallMethod(system, method, 0xFFFFFFFF, true);
    CHECK(untouched());
    engine->method_sink.emplace_back(method, 0xFFFFFFFF);
    engine->method_sink.emplace_back(KeplerMemory::Regs::NUM_REGS - 1, 5);
    engine->ConsumeSink(system);
    CHECK(untouched());
    CHECK(engine->method_sink.empty());
    CHECK(engine->regs.reg_array.back() == 5);
}
