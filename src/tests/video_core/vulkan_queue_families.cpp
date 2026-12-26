// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <catch2/catch_test_macros.hpp>

#include "video_core/vulkan_common/vulkan_device.h"

namespace {

constexpr VkQueueFamilyProperties Family(VkQueueFlags flags, u32 count = 1) {
    VkQueueFamilyProperties family{};
    family.queueFlags = flags;
    family.queueCount = count;
    return family;
}

constexpr auto Graphics = VK_QUEUE_GRAPHICS_BIT;
constexpr auto Compute = VK_QUEUE_COMPUTE_BIT;
constexpr auto Both = Graphics | Compute;

} // Anonymous namespace

TEST_CASE("Vulkan queue selection prefers one family for all three operations", "[queue_families]") {
    const std::array families{Family(Graphics), Family(Both), Family(Both | VK_QUEUE_TRANSFER_BIT)};
    const auto selected = Vulkan::SelectQueueFamilies(families, true, [](u32 i) { return i != 1; });
    REQUIRE(selected.graphics == 2);
    REQUIRE(selected.present == 2);
}

TEST_CASE("Vulkan permits a separate present family in either order", "[queue_families]") {
    for (const u32 present : {0U, 1U}) {
        std::array families{Family(Both), Family(Both)};
        families[present] = Family(Graphics);
        const auto selected = Vulkan::SelectQueueFamilies(
            families, true, [present](u32 i) { return i == present; });
        REQUIRE(selected.graphics == 1U - present);
        REQUIRE(selected.present == present);
    }
}

TEST_CASE("Vulkan prefers the largest main family for split presentation", "[queue_families]") {
    const std::array families{Family(Both), Family(Both, 16), Family(Both, 16), Family(Graphics, 32)};
    const auto split = Vulkan::SelectQueueFamilies(families, true, [](u32 i) { return i == 3; });
    REQUIRE(split.graphics == 1);
    REQUIRE(split.present == 3);

    const auto unified = Vulkan::SelectQueueFamilies(families, true, [](u32 i) { return i == 0; });
    REQUIRE(unified.graphics == 0);
    REQUIRE(unified.present == 0);

    const auto headless = Vulkan::SelectQueueFamilies(families, false, [](u32) { return false; });
    REQUIRE(headless.graphics == 0);
    REQUIRE(headless.present == 0);
}

TEST_CASE("Vulkan rejects empty and incomplete main families", "[queue_families]") {
    const std::array families{Family(Both, 0), Family(Compute), Family(Graphics)};
    const auto selected = Vulkan::SelectQueueFamilies(families, true, [](u32 i) {
        REQUIRE(i != 0);
        return i == 2;
    });
    REQUIRE_FALSE(selected.graphics);
    REQUIRE(selected.present == 2);
}

TEST_CASE("Vulkan requires presentation support only with a surface", "[queue_families]") {
    const std::array families{Family(Graphics), Family(Both)};
    const auto missing = Vulkan::SelectQueueFamilies(families, true, [](u32) { return false; });
    REQUIRE(missing.graphics == 1);
    REQUIRE_FALSE(missing.present);

    bool queried = false;
    const auto headless = Vulkan::SelectQueueFamilies(families, false, [&](u32) {
        queried = true;
        return false;
    });
    REQUIRE_FALSE(queried);
    REQUIRE(headless.graphics == 1);
    REQUIRE(headless.present == 1);
}
