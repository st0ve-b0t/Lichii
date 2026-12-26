// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstdlib>
#include <future>
#include <memory>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/page_table.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"
#include "tests/core/system_test_context.h"
#include "video_core/framebuffer_config.h"
#include "video_core/gpu.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/host1x/host1x.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/renderer_base.h"
#include "video_core/textures/decoders.h"

namespace {

namespace FastDraw = VideoCommon::Nx2FastDraw;
using Service::android::BufferTransformFlags;
using Settings::ScalingFilter;

class HeadlessContext final : public Core::Frontend::GraphicsContext {};

class HeadlessWindow final : public Core::Frontend::EmuWindow {
public:
    HeadlessWindow() {
        window_info.type = Core::Frontend::WindowSystemType::Headless;
        UpdateCurrentFramebufferLayout(64, 64);
    }
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<HeadlessContext>();
    }
    bool IsShown() const override {
        return true;
    }
};

struct Picture {
    u32 width{};
    u32 height{};
    std::vector<u8> pixels; ///< Four bytes a pixel
};

/// The settings the tests change, and the device features the renderer leaves for fast draws.
struct RestoreGlobals {
    ~RestoreGlobals() {
        Settings::values.renderer_backend.SetValue(backend);
        Settings::values.use_asynchronous_gpu_emulation.SetValue(async);
        Settings::values.anti_aliasing.SetValue(anti_aliasing);
        Settings::values.scaling_filter.SetValue(filter);
        FastDraw::g_dynamic_vertex_input.store(vertex_input);
        FastDraw::g_dynamic_vertex_streams.store(vertex_streams);
        FastDraw::g_dynamic_state_mask.store(state_mask);
    }
    const Settings::RendererBackend backend = Settings::values.renderer_backend.GetValue();
    const bool async = Settings::values.use_asynchronous_gpu_emulation.GetValue();
    const Settings::AntiAliasing anti_aliasing = Settings::values.anti_aliasing.GetValue();
    const ScalingFilter filter = Settings::values.scaling_filter.GetValue();
    const bool vertex_input = FastDraw::g_dynamic_vertex_input.load();
    const bool vertex_streams = FastDraw::g_dynamic_vertex_streams.load();
    const u8 state_mask = FastDraw::g_dynamic_state_mask.load();
};

/// Shows pictures from guest memory in a window of any size through the Vulkan renderer.
class Presenter {
public:
    Presenter() {
        Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Vulkan);
        Settings::values.use_asynchronous_gpu_emulation.SetValue(false);
        Settings::values.anti_aliasing.SetValue(Settings::AntiAliasing::None);
        REQUIRE(system.Initialize());
        if (system.InitializeForGpuReplay(window, 0) != Core::SystemResultStatus::Success) {
            SKIP("No Vulkan device");
        }
        powered = true;

        process = std::make_unique<Kernel::KProcess>(system.Kernel());
        auto& table = process->GetPageTable().GetImpl();
        table.Resize(36, PageBits);
        process->GetMemory().SetCurrentPageTable(*process);
        auto* const base = system.DeviceMemory().buffer.BackingBasePointer();
        for (u64 offset = 0; offset < MemorySize; offset += u64{1} << PageBits) {
            table.entries.GetAndFault((Address + offset) >> PageBits)
                .Store(false, Common::PageType::Memory, 1, reinterpret_cast<uintptr_t>(base));
        }
        auto& smmu = system.Host1x().MemoryManager();
        const Core::Asid asid = smmu.RegisterProcess(&process->GetMemory());
        smmu.AllocateFixed(Address, MemorySize);
        smmu.Map(Address, Address, MemorySize, asid);
    }

    ~Presenter() {
        if (powered) {
            system.ShutdownMainProcess();
        }
        if (process) {
            system.Kernel().UnregisterKernelObject(process.get());
        }
    }

    Picture Show(const Picture& picture, ScalingFilter filter, u32 width, u32 height,
                 Common::Rectangle<int> crop = {}, BufferTransformFlags transform = {}) {
        const size_t size = Tegra::Texture::CalculateSize(true, 4, picture.width, picture.height, 1,
                                                          BlockHeight, 0);
        REQUIRE(size <= MemorySize);
        Tegra::Texture::SwizzleTexture(
            {system.DeviceMemory().buffer.BackingBasePointer() + Address, size}, picture.pixels, 4,
            picture.width, picture.height, 1, BlockHeight, 0);

        Settings::values.scaling_filter.SetValue(filter);
        Tegra::FramebufferConfig config{};
        config.address = Address;
        config.width = picture.width;
        config.height = picture.height;
        config.stride = picture.width;
        config.pixel_format = Service::android::PixelFormat::Rgba8888;
        config.crop_rect = crop;
        config.transform_flags = transform;

        Picture shown{width, height, std::vector<u8>(size_t{width} * height * 4)};
        std::promise<void> captured;
        auto& renderer = system.GPU().Renderer();
        renderer.RequestScreenshot(
            shown.pixels.data(), [&captured](bool) { captured.set_value(); },
            Layout::FramebufferLayout{width, height, {0, 0, width, height}});
        renderer.Composite({&config, 1});
        captured.get_future().wait();
        return shown;
    }

private:
    static constexpr u64 PageBits = 12;
    static constexpr u64 Address = 0x10000000;
    static constexpr u64 MemorySize = 0x4000000;
    static constexpr u32 BlockHeight = 4;

    const RestoreGlobals restore;
    ScopedSystemTestContext context;
    Core::System system;
    HeadlessWindow window;
    std::unique_ptr<Kernel::KProcess> process;
    bool powered{};
};

Picture Draw(u32 width, u32 height, auto&& shade) {
    Picture picture{width, height, std::vector<u8>(size_t{width} * height * 4, 0xFF)};
    for (u32 y = 0; y < height; ++y) {
        for (u32 x = 0; x < width; ++x) {
            const std::array<u8, 3> color = shade(x, y);
            std::ranges::copy(color, &picture.pixels[(size_t{y} * width + x) * 4]);
        }
    }
    return picture;
}

std::array<u8, 3> Grey(u8 value) {
    return {value, value, value};
}

/// The green of the middle of the picture, away from its border: darkest and lightest.
std::pair<int, int> GreenRange(const Picture& picture) {
    std::pair<int, int> range{255, 0};
    for (u32 y = 8; y < picture.height - 8; ++y) {
        for (u32 x = 8; x < picture.width - 8; ++x) {
            const int green = picture.pixels[(size_t{y} * picture.width + x) * 4 + 1];
            range = {std::min(range.first, green), std::max(range.second, green)};
        }
    }
    return range;
}

int LargestDifference(const Picture& a, const Picture& b) {
    REQUIRE(a.pixels.size() == b.pixels.size());
    int largest = 0;
    for (size_t i = 0; i < a.pixels.size(); ++i) {
        largest = std::max(largest, std::abs(int{a.pixels[i]} - int{b.pixels[i]}));
    }
    return largest;
}

} // Anonymous namespace

TEST_CASE("FSR leaves no false pattern in a picture larger than the window",
          "[video_core][vulkan][window_filter]") {
    Presenter presenter;
    const auto filter = GENERATE(ScalingFilter::Fsr, ScalingFilter::Fsr3);
    // Lines a pixel wide are too fine for these windows: they can only show as even grey.
    const Picture columns =
        Draw(960, 540, [](u32 x, u32) { return Grey(x % 2 == 0 ? 40 : 200); });
    const Picture rows = Draw(960, 540, [](u32, u32 y) { return Grey(y % 2 == 0 ? 40 : 200); });
    const auto check = [&](const Picture& picture, u32 width, u32 height) {
        INFO(width << "x" << height);
        const auto [low, high] = GreenRange(presenter.Show(picture, filter, width, height));
        CHECK(low >= 108);
        CHECK(high <= 132);
    };
    for (const Picture* const picture : {&columns, &rows}) {
        check(*picture, 368, 207);
        check(*picture, 180, 101);
    }
    check(columns, 368, 540);
    check(columns, 368, 700);
    check(rows, 960, 207);
    check(rows, 1200, 207);
}

TEST_CASE("A reduced picture keeps to its crop and follows its flips",
          "[video_core][vulkan][window_filter]") {
    Presenter presenter;
    const Picture picture = Draw(640, 360, [](u32 x, u32 y) -> std::array<u8, 3> {
        const bool shown = x >= 33 && x < 513 && y >= 17 && y < 287;
        return shown ? std::array<u8, 3>{0, static_cast<u8>(x / 4 + y / 4), 90}
                     : std::array<u8, 3>{255, 0, 0};
    });
    const Common::Rectangle<int> crop{33, 17, 513, 287};
    const Picture shown = presenter.Show(picture, ScalingFilter::Fsr, 191, 107, crop);
    int red = 0;
    for (size_t i = 0; i < shown.pixels.size(); i += 4) {
        red = std::max(red, int{shown.pixels[i + 2]});
    }
    CHECK(red == 0);

    Picture turned = presenter.Show(picture, ScalingFilter::Fsr, 191, 107, crop,
                                    BufferTransformFlags::FlipH | BufferTransformFlags::FlipV);
    auto* const pixels = reinterpret_cast<u32*>(turned.pixels.data());
    std::reverse(pixels, pixels + turned.pixels.size() / 4);
    CHECK(LargestDifference(shown, turned) <= 1);
}

TEST_CASE("FSR still draws a picture that fits the window", "[video_core][vulkan][window_filter]") {
    Presenter presenter;
    const auto filter = GENERATE(ScalingFilter::Fsr, ScalingFilter::Fsr3);
    const Picture picture = Draw(640, 360, [](u32 x, u32 y) {
        return Grey(static_cast<u8>(60 + std::min<u32>((x + y) % 40, 8) * 14));
    });
    const auto sharpened = [&](u32 width, u32 height, Common::Rectangle<int> crop) {
        INFO(width << "x" << height);
        const Picture plain =
            presenter.Show(picture, ScalingFilter::Bilinear, width, height, crop);
        CHECK(LargestDifference(plain, presenter.Show(picture, filter, width, height, crop)) > 4);
    };
    sharpened(640, 360, {});
    sharpened(533, 299, {0, 0, 533, 299});
    sharpened(533, 299, {5, 3, 538, 302});
    sharpened(960, 540, {});
}

TEST_CASE("The Area filter averages the pixels it covers", "[video_core][vulkan][window_filter]") {
    Presenter presenter;
    const Picture picture = Draw(640, 360, [](u32 x, u32 y) {
        return Grey((x + y) % 2 == 0 ? 40 : 200);
    });
    const auto [low, high] =
        GreenRange(presenter.Show(picture, ScalingFilter::Area, 320, 180));
    CHECK(low == 120);
    CHECK(high == 120);
}
