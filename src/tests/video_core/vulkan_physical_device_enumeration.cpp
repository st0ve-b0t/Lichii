// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "common/settings.h"
#include "video_core/renderer_vulkan/renderer_vulkan.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace {

using namespace Vulkan;

struct Answer {
    VkResult count_result;
    u32 count;
    VkResult fetch_result;
    u32 available;
};

// The last answer repeats.
std::vector<Answer> answers;
size_t rounds{};
bool honours_room{};

VkPhysicalDevice Gpu(uintptr_t id) {
    return reinterpret_cast<VkPhysicalDevice>(id);
}

VKAPI_ATTR VkResult VKAPI_CALL Enumerate(VkInstance, u32* count, VkPhysicalDevice* devices) {
    const Answer& answer = answers[std::min(rounds, answers.size() - 1)];
    if (devices == nullptr) {
        *count = answer.count;
        return answer.count_result;
    }
    ++rounds;
    const u32 room = *count;
    *count = std::min(room, answer.available);
    for (u32 i = 0; i < *count; ++i) {
        devices[i] = Gpu(i + 1);
    }
    return honours_room && room >= answer.available ? VK_SUCCESS : answer.fetch_result;
}

VKAPI_ATTR void VKAPI_CALL Properties(VkPhysicalDevice device, VkPhysicalDeviceProperties* out) {
    *out = {};
    out->deviceName[0] = static_cast<char>('z' - reinterpret_cast<uintptr_t>(device));
}

VKAPI_ATTR void VKAPI_CALL DestroyInstance(VkInstance, const VkAllocationCallbacks*) {}

struct FakeDriver {
    FakeDriver(std::vector<Answer> script, bool honour = false) {
        answers = std::move(script);
        rounds = 0;
        honours_room = honour;
        dld.vkEnumeratePhysicalDevices = Enumerate;
        dld.vkGetPhysicalDeviceProperties = Properties;
        dld.vkDestroyInstance = DestroyInstance;
    }

    vk::InstanceDispatch dld;
    vk::Instance instance{reinterpret_cast<VkInstance>(uintptr_t{1}), dld};
};

} // Anonymous namespace

TEST_CASE("Vulkan device list: a complete answer is asked for once", "[vulkan_enumeration]") {
    FakeDriver driver{{{VK_SUCCESS, 2, VK_SUCCESS, 2}}};
    CHECK(driver.instance.EnumeratePhysicalDevices() == std::vector{Gpu(1), Gpu(2)});
    CHECK(rounds == 1);
}

TEST_CASE("Vulkan device list: a layer that never completes it still gives its devices",
          "[vulkan_enumeration]") {
    SECTION("the fetch is incomplete") {
        FakeDriver driver{{{VK_SUCCESS, 1, VK_INCOMPLETE, 1}}};
        CHECK(driver.instance.EnumeratePhysicalDevices() == std::vector{Gpu(1)});
    }
    SECTION("the count is incomplete too") {
        FakeDriver driver{{{VK_INCOMPLETE, 1, VK_INCOMPLETE, 1}}};
        CHECK(driver.instance.EnumeratePhysicalDevices() == std::vector{Gpu(1)});
    }
    SECTION("the count promises more than the fetch writes") {
        FakeDriver driver{{{VK_SUCCESS, 2, VK_INCOMPLETE, 1}}};
        CHECK(driver.instance.EnumeratePhysicalDevices() == std::vector{Gpu(1)});
    }
}

TEST_CASE("Vulkan device list: a short count doesn't hide a device", "[vulkan_enumeration]") {
    FakeDriver driver{{{VK_SUCCESS, 1, VK_INCOMPLETE, 2}}, true};
    CHECK(driver.instance.EnumeratePhysicalDevices() == std::vector{Gpu(1), Gpu(2)});
    CHECK(rounds == 2);
}

TEST_CASE("Vulkan device list: a device that appears or leaves between the calls",
          "[vulkan_enumeration]") {
    SECTION("appears") {
        FakeDriver driver{{{VK_SUCCESS, 1, VK_INCOMPLETE, 1}, {VK_SUCCESS, 2, VK_SUCCESS, 2}}};
        CHECK(driver.instance.EnumeratePhysicalDevices() == std::vector{Gpu(1), Gpu(2)});
    }
    SECTION("leaves") {
        FakeDriver driver{{{VK_SUCCESS, 2, VK_SUCCESS, 1}}};
        CHECK(driver.instance.EnumeratePhysicalDevices() == std::vector{Gpu(1)});
    }
}

TEST_CASE("Vulkan device list: errors and empty lists stay as they were",
          "[vulkan_enumeration]") {
    SECTION("no devices") {
        FakeDriver driver{{{VK_SUCCESS, 0, VK_SUCCESS, 0}}};
        CHECK(driver.instance.EnumeratePhysicalDevices().empty());
    }
    SECTION("incomplete with nothing returned") {
        FakeDriver driver{{{VK_SUCCESS, 1, VK_INCOMPLETE, 0}}};
        CHECK_THROWS_AS(driver.instance.EnumeratePhysicalDevices(), vk::Exception);
    }
    SECTION("the count fails") {
        FakeDriver driver{{{VK_ERROR_INITIALIZATION_FAILED, 0, VK_SUCCESS, 0}}};
        CHECK_THROWS_AS(driver.instance.EnumeratePhysicalDevices(), vk::Exception);
        CHECK(rounds == 0);
    }
    SECTION("the fetch fails") {
        FakeDriver driver{{{VK_SUCCESS, 1, VK_ERROR_INITIALIZATION_FAILED, 1}}};
        CHECK_THROWS_AS(driver.instance.EnumeratePhysicalDevices(), vk::Exception);
        CHECK(rounds == 1);
    }
}

TEST_CASE("Vulkan device choice: the saved index, or the first device if it is out of range",
          "[vulkan_enumeration]") {
    auto& setting = Settings::values.vulkan_device;
    const u32 previous = setting.GetValue();
    SCOPE_EXIT {
        setting.SetValue(previous);
    };
    FakeDriver driver{{{VK_SUCCESS, 2, VK_SUCCESS, 2}}};
    setting.SetValue(1);
    CHECK(SelectPhysicalDevice(driver.instance) == Gpu(2));
    // What the graphics tab saved while the list was empty.
    setting.SetValue(std::numeric_limits<u32>::max());
    CHECK(SelectPhysicalDevice(driver.instance) == Gpu(1));

    FakeDriver none{{{VK_SUCCESS, 0, VK_SUCCESS, 0}}};
    CHECK_THROWS_AS(SelectPhysicalDevice(none.instance), vk::Exception);
}
