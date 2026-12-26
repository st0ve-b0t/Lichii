// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <span>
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
#include "core/frontend/graphics_context.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"
#include "tests/core/system_test_context.h"
#include "video_core/control/channel_state.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/pte_kind.h"
#include "video_core/texture_cache/samples_helper.h"

// Last: Vulkan's headers bring X11's macros, which break enumerators in the headers above
#include "tests/video_core/vulkan_test_device.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace {

using Tegra::Engines::Fermi2D;
using Tegra::Engines::MaxwellDMA;

class HeadlessContext final : public Core::Frontend::GraphicsContext {};

class HeadlessWindow final : public Core::Frontend::EmuWindow {
public:
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<HeadlessContext>();
    }
    bool IsShown() const override {
        return false;
    }
};

constexpr u32 ImageWidth = 64;
constexpr u32 ImageHeight = 16;
constexpr u32 ImagePitch = ImageWidth * sizeof(u32);
constexpr u32 ImageWords = ImageWidth * ImageHeight;
constexpr u32 ImageBytes = ImageWords * sizeof(u32);

constexpr DAddr DeviceBase = 0x10000;
constexpr u32 MappedSize = 0x40000;
constexpr GPUVAddr GpuBase = 0x100000;
constexpr GPUVAddr Storage = GpuBase;          ///< The storage buffer and the image over it
constexpr GPUVAddr Lines = GpuBase + 0x8000;   ///< An image that is copied to the split pages
constexpr GPUVAddr Copies = GpuBase + 0x10000; ///< Where the blits put the image
constexpr GPUVAddr Other = GpuBase + 0x18000;  ///< Another storage buffer or image
constexpr GPUVAddr Program = GpuBase + 0x20000;
constexpr GPUVAddr Constants = GpuBase + 0x30000;
constexpr GPUVAddr VertexProgram = Program + 0x1030; ///< Its code is aligned, not its header
constexpr GPUVAddr SplitPages = GpuBase + 0x100000;  ///< See Fixture::MapSplit
constexpr GPUVAddr Between = Other + 0x1800;         ///< Starts between the split pages
constexpr u32 StoragePointer = 0x310; ///< In constant buffer 0, where NVN keeps them

/// What writes to the split pages (Fixture::TryWriteSplit)
enum class SplitWrite { Draw, ImageCopy };

/// Adds one to the word its workgroup's X names in the storage buffer.
constexpr std::array<u64, 12> AddOne{
    0x001f8000fc0007e0ULL,                                       // sched
    0xf0c8000002570002ULL,                                       // S2R R2, SR_CTAID.X
    0x3848000000270202ULL,                                       // SHL R2, R2, 2
    0x4c10800000070200ULL | (u64{StoragePointer / 4} << 20),     // IADD R0.CC, R2, c[0][pointer]
    0x001f8000fc0007e0ULL,                                       // sched
    0x4c1008000007ff01ULL | (u64{StoragePointer / 4 + 1} << 20), // IADD.X R1, RZ, c[0][pointer + 4]
    0xeed4200000070003ULL,                                       // LDG.E R3, [R0]
    0x1c00000000170303ULL,                                       // IADD32I R3, R3, 1
    0x001f8000fc0007e0ULL,                                       // sched
    0xeedc200000070003ULL,                                       // STG.E [R0], R3
    0xe30000000007000fULL,                                       // EXIT
    0xe2400fffff87000fULL,                                       // BRA itself, the program's end
};

/// A vertex program: adds one to the word its vertex's index names in the storage buffer, and
/// outputs 9 as the x of the first generic output.
constexpr std::array<u64, 26> AddOnePerVertex{
    0x0000000000000461ULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, // The header
    0x001f8000fc0007e0ULL,                                       // sched
    0xefd87f802fc7ff02ULL,                                       // ALD.B32 R2, a[vertex index]
    0x3848000000270202ULL,                                       // SHL R2, R2, 2
    0x4c10800000070200ULL | (u64{StoragePointer / 4} << 20),     // IADD R0.CC, R2, c[0][pointer]
    0x001f8000fc0007e0ULL,                                       // sched
    0x4c1008000007ff01ULL | (u64{StoragePointer / 4 + 1} << 20), // IADD.X R1, RZ, c[0][pointer + 4]
    0xeed4200000070003ULL,                                       // LDG.E R3, [R0]
    0x1c00000000170303ULL,                                       // IADD32I R3, R3, 1
    0x001f8000fc0007e0ULL,                                       // sched
    0xeedc200000070003ULL,                                       // STG.E [R0], R3
    0x010411000007f004ULL,                                       // MOV32I R4, 9.0
    0xeff07f800807ff04ULL,                                       // AST.B32 a[generic 0.x], R4
    0x001f8000fc0007e0ULL,                                       // sched
    0xe30000000007000fULL,                                       // EXIT
    0xe2400fffff87000fULL,                                       // BRA itself, the program's end
    0,
};

/// Puts back what a pipeline cache tells the whole process about its device's dynamic state.
struct ScopedDynamicState {
    ~ScopedDynamicState() {
        VideoCommon::Nx2FastDraw::g_dynamic_vertex_input = vertex_input;
        VideoCommon::Nx2FastDraw::g_dynamic_vertex_streams = vertex_streams;
        VideoCommon::Nx2FastDraw::g_dynamic_state_mask = state_mask;
    }

    const bool vertex_input = VideoCommon::Nx2FastDraw::g_dynamic_vertex_input;
    const bool vertex_streams = VideoCommon::Nx2FastDraw::g_dynamic_vertex_streams;
    const u8 state_mask = VideoCommon::Nx2FastDraw::g_dynamic_state_mask;
};

/// The resolution scale for the caches made while it lives.
struct ScopedResolution {
    explicit ScopedResolution(Settings::ResolutionSetup setup) {
        Settings::values.resolution_setup.SetValue(setup);
        Settings::values.UpdateRescalingInfo(0);
    }
    ~ScopedResolution() {
        Settings::values.resolution_setup.SetValue(previous);
        Settings::values.UpdateRescalingInfo(0);
    }

    const Settings::ResolutionSetup previous = Settings::values.resolution_setup.GetValue();
};

/// Whether the GPU's own writes skip the buffer cache, while it lives
struct ScopedSkipInvalidation {
    explicit ScopedSkipInvalidation(bool skip) {
        Settings::values.skip_cpu_inner_invalidation.SetValue(skip);
    }
    ~ScopedSkipInvalidation() {
        Settings::values.skip_cpu_inner_invalidation.SetValue(previous);
    }

    const bool previous = Settings::values.skip_cpu_inner_invalidation.GetValue();
};

/// Has the pipeline caches made while it lives build at once: a draw is skipped until its pipeline
/// is there.
struct ScopedSynchronousPipelines {
    ScopedSynchronousPipelines() {
        Settings::values.use_asynchronous_shaders.SetValue(false);
    }
    ~ScopedSynchronousPipelines() {
        Settings::values.use_asynchronous_shaders.SetValue(previous);
    }

    const bool previous = Settings::values.use_asynchronous_shaders.GetValue();
};

/// Has a rasterizer made while it lives hand its host work to a render thread, once the split runs.
struct ScopedRenderThread {
    ScopedRenderThread() {
        Settings::values.render_thread.SetValue(true);
        Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Vulkan);
    }
    ~ScopedRenderThread() {
        Settings::values.render_thread.SetValue(render_thread);
        Settings::values.renderer_backend.SetValue(backend);
        Tegra::g_nx2_ampere.store(ampere);
        Tegra::Nx2ClearGpuWrittenPages();
    }

    const bool render_thread = Settings::values.render_thread.GetValue();
    const Settings::RendererBackend backend = Settings::values.renderer_backend.GetValue();
    const bool ampere = Tegra::g_nx2_ampere.load();
};

/// Watches the commands a device records: Vulkan takes no dispatch inside a render pass.
class CommandWatch {
public:
    explicit CommandWatch(Vulkan::Device& device)
        : dispatch{const_cast<Vulkan::vk::DeviceDispatch&>(device.GetDispatchLoader())} {
        original = dispatch;
        in_pass.clear();
        pass_widths.clear();
        dispatches = 0;
        dispatches_in_pass = 0;
        dispatch.vkCmdBeginRenderPass = [](VkCommandBuffer cmdbuf,
                                           const VkRenderPassBeginInfo* begin,
                                           VkSubpassContents contents) {
            {
                std::scoped_lock lock{mutex};
                in_pass[cmdbuf] = true;
                pass_widths.push_back(begin->renderArea.extent.width);
            }
            original.vkCmdBeginRenderPass(cmdbuf, begin, contents);
        };
        dispatch.vkCmdEndRenderPass = [](VkCommandBuffer cmdbuf) {
            {
                std::scoped_lock lock{mutex};
                in_pass[cmdbuf] = false;
            }
            original.vkCmdEndRenderPass(cmdbuf);
        };
        dispatch.vkCmdDispatch = [](VkCommandBuffer cmdbuf, u32 x, u32 y, u32 z) {
            {
                std::scoped_lock lock{mutex};
                ++dispatches;
                dispatches_in_pass += in_pass[cmdbuf] ? 1 : 0;
            }
            original.vkCmdDispatch(cmdbuf, x, y, z);
        };
    }
    ~CommandWatch() {
        dispatch = original;
    }

    static inline std::mutex mutex;
    static inline std::map<VkCommandBuffer, bool> in_pass;
    static inline std::vector<u32> pass_widths;
    static inline u32 dispatches{};
    static inline u32 dispatches_in_pass{};

private:
    static inline Vulkan::vk::DeviceDispatch original;
    Vulkan::vk::DeviceDispatch& dispatch;
};

/// The whole Vulkan rasterizer over guest memory of its own, without a window's surface.
/// Keep it on the heap: the buffer cache's page table alone is larger than Windows' stack.
struct Fixture {
    ScopedDynamicState dynamic_state;
    ScopedResolution resolution;
    ScopedSynchronousPipelines synchronous_pipelines;
    VideoCore::Tests::VulkanTestDevice vulkan;
    CommandWatch watch{*vulkan.device};
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    Tegra::GPU gpu{system, false, false};
    HeadlessWindow window;
    Vulkan::MemoryAllocator allocator{*vulkan.device};
    Vulkan::StateTracker tracker;
    Vulkan::Scheduler scheduler{*vulkan.device, tracker};
    std::optional<Vulkan::RasterizerVulkan> rasterizer;
    std::unique_ptr<Kernel::KProcess> process;
    Core::Asid asid{};
    std::shared_ptr<Tegra::MemoryManager> memory;
    Tegra::Control::ChannelState channel{0};
    u8* bytes{};
    Fermi2D::MemoryLayout layout = Fermi2D::MemoryLayout::Pitch; ///< Of the images blits make
    Tegra::RenderTargetFormat format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM; ///< Of them too

    explicit Fixture(Settings::ResolutionSetup setup = Settings::ResolutionSetup::Res1X)
        : resolution{setup} {
        system.Initialize();
        process = std::make_unique<Kernel::KProcess>(system.Kernel());
        auto& table = process->GetPageTable().GetImpl();
        table.Resize(24, 12);
        bytes = physical.GetPointerFromRaw<u8>(DeviceBase);
        std::memset(bytes, 0, MappedSize);
        for (u64 page = 0; page < MappedSize / 0x1000; ++page) {
            table.entries.GetAndFault((DeviceBase >> 12) + page)
                .Store(false, Common::PageType::Memory, 1,
                       reinterpret_cast<uintptr_t>(bytes) - DeviceBase);
        }
        process->GetMemory().SetCurrentPageTable(*process);
        asid = device_memory.RegisterProcess(&process->GetMemory());
        rasterizer.emplace(window, gpu, device_memory, *vulkan.device, allocator, tracker,
                           scheduler);
        device_memory.BindInterface(&*rasterizer);
        device_memory.Map(DeviceBase, DeviceBase, MappedSize, asid);
        memory = std::make_shared<Tegra::MemoryManager>(system, device_memory, 32, 1ULL << 31, 16);
        channel.memory_manager = memory.get();
        channel.Init(system, 0);
        channel.BindRasterizer(&*rasterizer);
        memory->Map(GpuBase, DeviceBase, MappedSize, Tegra::PTEKind::PITCH, true);
        rasterizer->InitializeChannel(channel);
        rasterizer->BindChannel(channel);

        std::memcpy(Bytes(Program), AddOne.data(), sizeof(AddOne));
        std::memcpy(Bytes(VertexProgram), AddOnePerVertex.data(), sizeof(AddOnePerVertex));
    }

    ~Fixture() {
        scheduler.Finish();
        rasterizer->ReleaseChannel(channel.bind_id);
        rasterizer.reset();
        device_memory.UnregisterProcess(asid);
        system.Kernel().UnregisterKernelObject(process.get());
    }

    u8* Bytes(GPUVAddr address) {
        return bytes + (address - GpuBase);
    }

    /// Copies one image to another with the 2D engine, which makes the images there are none of.
    void Blit(GPUVAddr source, GPUVAddr destination) {
        REQUIRE(TryBlit(source, destination));
    }

    /// The same, for other threads: a failed REQUIRE there ends the process.
    [[nodiscard]] bool TryBlit(GPUVAddr source, GPUVAddr destination) {
        const auto surface = [this](GPUVAddr address) {
            Fermi2D::Surface result{};
            result.format = format;
            result.linear = layout;
            result.depth = 1;
            result.pitch = ImagePitch;
            result.width = ImageWidth;
            result.height = ImageHeight;
            result.addr_upper = static_cast<u32>(address >> 32);
            result.addr_lower = static_cast<u32>(address);
            return result;
        };
        const Fermi2D::Config config{
            .operation = Fermi2D::Operation::SrcCopy,
            .filter = Fermi2D::Filter::Point,
            .must_accelerate = true,
            .dst_x0 = 0,
            .dst_y0 = 0,
            .dst_x1 = static_cast<s32>(ImageWidth),
            .dst_y1 = static_cast<s32>(ImageHeight),
            .src_x0 = 0,
            .src_y0 = 0,
            .src_x1 = static_cast<s32>(ImageWidth),
            .src_y1 = static_cast<s32>(ImageHeight),
        };
        return rasterizer->AccelerateSurfaceCopy(surface(source), surface(destination), config);
    }

    /// Clears a depth target over the storage buffer. Its size is in samples.
    void ClearDepth(float depth, u32 width = ImageWidth, u32 height = ImageHeight,
                    Tegra::Texture::MsaaMode mode = Tegra::Texture::MsaaMode::Msaa1x1) {
        const auto [samples_x, samples_y] = VideoCommon::SamplesLog2(VideoCommon::NumSamples(mode));
        auto& regs = channel.payload->maxwell_3d.regs;
        regs.zeta.address_high = static_cast<u32>(Storage >> 32);
        regs.zeta.address_low = static_cast<u32>(Storage);
        regs.zeta.format = Tegra::DepthFormat::Z32_FLOAT;
        regs.zeta.array_pitch = ImageBytes / sizeof(u32);
        regs.zeta_size.width = width;
        regs.zeta_size.height = height;
        regs.zeta_size.depth.Assign(1);
        regs.zeta_enable = 1;
        regs.anti_alias_samples_mode = mode;
        regs.surface_clip.width.Assign(width >> samples_x);
        regs.surface_clip.height.Assign(height >> samples_y);
        regs.clear_depth = depth;
        regs.clear_surface.raw = 0;
        regs.clear_surface.Z.Assign(1);
        channel.payload->maxwell_3d.dirty.flags.set();
        rasterizer->Clear(1);
    }

    /// Clears a colour target to zero.
    void ClearColour(GPUVAddr address) {
        auto& regs = channel.payload->maxwell_3d.regs;
        auto& target = regs.rt[0];
        target.address_high = static_cast<u32>(address >> 32);
        target.address_low = static_cast<u32>(address);
        target.width = ImageWidth;
        target.height = ImageHeight;
        target.format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
        target.tile_mode.block_height.Assign(1); // Two GOBs: the whole image
        target.depth.Assign(1);
        target.array_pitch = ImageBytes / sizeof(u32);
        regs.rt_control.count.Assign(1);
        regs.surface_clip.width.Assign(ImageWidth);
        regs.surface_clip.height.Assign(ImageHeight);
        regs.clear_color = {};
        regs.clear_surface.raw = 0;
        regs.clear_surface.R.Assign(1);
        regs.clear_surface.G.Assign(1);
        regs.clear_surface.B.Assign(1);
        regs.clear_surface.A.Assign(1);
        channel.payload->maxwell_3d.dirty.flags.set();
        rasterizer->Clear(1);
    }

    void SetStorage(GPUVAddr address, u32 words) {
        const std::array<u32, 4> pointer{static_cast<u32>(address), static_cast<u32>(address >> 32),
                                         static_cast<u32>(words * sizeof(u32)), 0};
        memory->WriteBlock(Constants + StoragePointer, pointer.data(), sizeof(pointer));
    }

    /// Draws a point for each of `words` words of a storage buffer, with AddOnePerVertex and
    /// without a rasterizer.
    void Draw(GPUVAddr address, u32 words) {
        SetStorage(address, words);
        auto& maxwell = channel.payload->maxwell_3d;
        auto& regs = maxwell.regs;
        regs.program_region.address_high = static_cast<u32>(Program >> 32);
        regs.program_region.address_low = static_cast<u32>(Program);
        using Regs = Tegra::Engines::Maxwell3D::Regs;
        auto& program = regs.pipelines[static_cast<size_t>(Regs::ShaderType::VertexB)];
        program.enable.Assign(1);
        program.program.Assign(Regs::ShaderType::VertexB);
        program.offset = static_cast<u32>(VertexProgram - Program);
        regs.rasterize_enable = 0;
        maxwell.state.shader_stages[0].const_buffers[0] = {
            .address = Constants, .size = 0x1000, .enabled = true};
        maxwell.dirty.flags.set();
        maxwell.draw_manager.DrawArray(maxwell, Regs::PrimitiveTopology::Points, 0, words, 0, 1);
    }

    /// Runs AddOne over a storage buffer of `words` words.
    void Dispatch(GPUVAddr address = Storage, u32 words = ImageWords) {
        SetStorage(address, words);
        LaunchCompute(words);
    }

    /// Dispatches over what SetStorage set.
    void LaunchCompute(u32 words = ImageWords) {
        auto& compute = channel.payload->kepler_compute;
        compute.regs.code_loc.address_high = static_cast<u32>(Program >> 32);
        compute.regs.code_loc.address_low = static_cast<u32>(Program);
        auto& launch = compute.launch_description;
        launch.program_start = 0;
        launch.grid_dim_x.Assign(words);
        launch.grid_dim_y.Assign(1);
        launch.grid_dim_z.Assign(1);
        launch.block_dim_x.Assign(1);
        launch.block_dim_y.Assign(1);
        launch.block_dim_z.Assign(1);
        launch.const_buffer_enable_mask.Assign(1);
        launch.const_buffer_config[0].address_low = static_cast<u32>(Constants);
        launch.const_buffer_config[0].address_high.Assign(static_cast<u32>(Constants >> 32));
        launch.const_buffer_config[0].size.Assign(0x1000);
        rasterizer->DispatchCompute();
    }

    /// Fills a buffer as the copy engine does for a remapped constant.
    void Fill(u32 value, GPUVAddr address = Storage, u32 words = ImageWords) {
        SetDma(0x408, static_cast<u32>(address >> 32));
        SetDma(0x40c, static_cast<u32>(address));
        SetDma(0x418, words);
        SetDma(0x700, value);
        SetDma(0x708, 4U | (3U << 16)); // X is constant A, four bytes
        LaunchDma(1U << 10);            // Remap
    }

    /// Copies one buffer to another as the copy engine does, in one line.
    void Copy(GPUVAddr source, GPUVAddr destination, u32 size = ImageBytes) {
        SetDma(0x400, static_cast<u32>(source >> 32));
        SetDma(0x404, static_cast<u32>(source));
        SetDma(0x408, static_cast<u32>(destination >> 32));
        SetDma(0x40c, static_cast<u32>(destination));
        SetDma(0x418, size);
        LaunchDma(0);
    }

    /// Copies a block linear image to lines `pitch` bytes apart.
    void CopyToLines(GPUVAddr source, GPUVAddr destination, u32 pitch) {
        SetDma(0x400, static_cast<u32>(source >> 32));
        SetDma(0x404, static_cast<u32>(source));
        SetDma(0x408, static_cast<u32>(destination >> 32));
        SetDma(0x40c, static_cast<u32>(destination));
        SetDma(0x414, pitch);
        SetDma(0x418, ImagePitch);
        SetDma(0x728, 0); // Blocks of one GOB
        SetDma(0x72c, ImagePitch);
        SetDma(0x730, ImageHeight);
        SetDma(0x734, 1);
        LaunchDma((1U << 8) | (1U << 9), ImageHeight); // To pitch, more than one line
    }

    /// Two pages that follow each other to the GPU, with another between them in device memory
    void MapSplit() {
        constexpr DAddr First = DeviceBase + (Other - GpuBase);
        memory->Map(SplitPages, First, 0x1000, Tegra::PTEKind::PITCH, false);
        memory->Map(SplitPages + 0x1000, First + 0x4000, 0x1000, Tegra::PTEKind::PITCH, false);
    }

    /// Writes to the split pages with the GPU. A DMA copy from an image always goes on past the
    /// first page instead of to the second one's place. A draw does where storage buffers don't
    /// bind sparse memory (DrawStrays).
    [[nodiscard]] bool TryWriteSplit(SplitWrite write) {
        if (write == SplitWrite::Draw) {
            Draw(SplitPages, 2 * ImageWords);
            return true;
        }
        const auto previous = std::exchange(layout, Fermi2D::MemoryLayout::BlockLinear);
        bool blitted = true;
        Write(Lines + 0x2000, 9);
        for (int copy = 0; copy < 2; ++copy) {
            // The first one may go through guest memory, and leaves the image as if only read
            blitted &= TryBlit(Lines + 0x2000, Lines);
            CopyToLines(Lines, SplitPages, 2 * ImagePitch);
        }
        layout = previous;
        return blitted;
    }

    /// Whether a draw wrote to the first of the split pages, as it does on every driver, and
    /// whether it went on past it.
    struct SplitDraw {
        bool drew;
        bool strayed;
    };
    SplitDraw ReadSplitDraw() {
        return {Read(Other)[0] != 0, Read(Other + 0x1000)[0] != 0};
    }

    void SetDma(u32 byte_offset, u32 word) {
        channel.payload->maxwell_dma.CallMethod(system, byte_offset / 4, word, true);
    }

    void LaunchDma(u32 flags, u32 lines = 1) {
        SetDma(0x41c, lines);
        SetDma(MaxwellDMA::LaunchDmaMethod * 4,
               static_cast<u32>(MaxwellDMA::LaunchDMA::DataTransferType::NON_PIPELINED) | flags);
    }

    /// Writes a buffer from the CPU.
    void Write(GPUVAddr address, u32 value) {
        const std::vector<u32> words(ImageWords, value);
        memory->WriteBlock(address, words.data(), ImageBytes);
    }

    /// What the CPU reads at a GPU address once the GPU is done.
    std::vector<u32> Read(GPUVAddr address) {
        rasterizer->FlushRegion(DeviceBase + (address - GpuBase), ImageBytes,
                                VideoCommon::CacheType::All);
        std::vector<u32> words(ImageWords);
        std::memcpy(words.data(), Bytes(address), ImageBytes);
        return words;
    }
};

size_t Count(const std::vector<u32>& words, u32 value) {
    UNSCOPED_INFO("The first and last words are " << words.front() << " and " << words.back());
    return static_cast<size_t>(std::ranges::count(words, value));
}

} // Anonymous namespace

TEST_CASE("A dispatch adds to what a DMA fill left in its buffer, not to the image over it",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    f.layout = GENERATE(Fermi2D::MemoryLayout::Pitch, Fermi2D::MemoryLayout::BlockLinear);
    f.Blit(Storage, Copies);
    SECTION("the image holds the last dispatch's words") {
        f.Dispatch();
        f.Blit(Storage, Copies);
        CHECK(Count(f.Read(Copies), 1) == ImageWords);
    }
    SECTION("the image was written after the last dispatch") {
        f.Dispatch();
        f.Write(Other, 5);
        f.Blit(Other, Storage);
    }
    SECTION("the image was written and there is no buffer yet") {
        f.Write(Other, 5);
        f.Blit(Other, Storage);
    }
    f.Fill(0);
    f.Dispatch();
    CHECK(Count(f.Read(Storage), 1) == ImageWords);
    f.Blit(Storage, Copies);
    CHECK(Count(f.Read(Copies), 1) == ImageWords);
}

TEST_CASE("A dispatch adds to what a DMA copy left in its buffer, not to the image over it",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    f.Blit(Copies, Storage);
    // Guest memory doesn't have the words this writes, so the copy leaves the image as it is.
    f.Dispatch(Other);
    f.Dispatch(Other);
    f.Copy(Other, Storage);
    f.Dispatch();
    CHECK(Count(f.Read(Storage), 3) == ImageWords);
}

TEST_CASE("A dispatch adds to what one over part of the image left in its buffer",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    f.Blit(Storage, Copies);
    f.Dispatch();
    f.Dispatch(Storage, ImageWords / 2);
    f.Dispatch();
    const std::vector<u32> words = f.Read(Storage);
    CHECK(std::ranges::count(std::span{words}.first(ImageWords / 2), 3U) == ImageWords / 2);
    CHECK(std::ranges::count(std::span{words}.last(ImageWords / 2), 2U) == ImageWords / 2);
}

TEST_CASE("A dispatch adds to what the GPU wrote to the image over its buffer",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    f.Write(Other, 5);
    for (u32 frame = 0; frame < 2; ++frame) {
        CAPTURE(frame);
        // A clear by compute, then a write to the image, then a dispatch that needs both.
        f.Dispatch();
        f.Blit(Other, Storage);
        f.Dispatch();
        CHECK(Count(f.Read(Storage), 6) == ImageWords);
        f.Blit(Storage, Copies);
        CHECK(Count(f.Read(Copies), 6) == ImageWords);
    }
}

TEST_CASE("A DMA fill says nothing about an image its pages don't reach",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    // Two pages: the one before the image, and one that isn't the image's
    constexpr GPUVAddr Split = GpuBase + 0x100000;
    f.memory->Map(Split, DeviceBase + (Other - GpuBase), 0x1000, Tegra::PTEKind::PITCH, false);
    f.memory->Map(Split + 0x1000, DeviceBase + (Other - GpuBase) + 0x4000, 0x1000,
                  Tegra::PTEKind::PITCH, false);
    f.Write(Copies, 5);
    f.Blit(Copies, Other + 0x1000);
    f.Fill(0, Split, 2 * ImageWords);
    f.Dispatch(Other + 0x1000);
    CHECK(Count(f.Read(Other + 0x1000), 6) == ImageWords);
}

TEST_CASE("A DMA fill over split pages leaves the bytes between them alone",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    // Two pages, with the image's between them in device memory
    constexpr GPUVAddr Split = GpuBase + 0x100000;
    constexpr GPUVAddr Image = Other + ImageBytes;
    f.memory->Map(Split, DeviceBase + (Other - GpuBase), 0x1000, Tegra::PTEKind::PITCH, false);
    f.memory->Map(Split + 0x1000, DeviceBase + (Other - GpuBase) + 0x4000, 0x1000,
                  Tegra::PTEKind::PITCH, false);
    f.Write(Copies, 5);
    f.Blit(Copies, Image);
    // The buffer has the image's words from here on, so a later dispatch doesn't copy them
    f.Dispatch(Image);
    f.Dispatch(Other);
    f.Dispatch(Other + 0x4000);
    f.Fill(3, Split, 2 * ImageWords);
    f.Dispatch(Image);
    CHECK(Count(f.Read(Image), 7) == ImageWords);
    // Both pages of the fill reach their buffers
    f.Dispatch(Other);
    f.Dispatch(Other + 0x4000);
    CHECK(Count(f.Read(Other), 4) == ImageWords);
    CHECK(Count(f.Read(Other + 0x4000), 4) == ImageWords);
}

TEST_CASE("A dispatch adds to what a DMA fill over split pages left, not to the images over them",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    // Two pages next to each other in device memory, and one further on
    constexpr GPUVAddr Split = GpuBase + 0x100000;
    GPUVAddr image = Other;
    SECTION("an image on one of the pages") {
        f.memory->Map(Split, DeviceBase + (Other - GpuBase), 0x1000, Tegra::PTEKind::PITCH, false);
        f.memory->Map(Split + 0x1000, DeviceBase + (Other - GpuBase) + 0x4000, 0x1000,
                      Tegra::PTEKind::PITCH, false);
    }
    SECTION("an image over the end of the fill and its start") {
        image = Other + 0x800;
        f.memory->Map(Split, DeviceBase + (Other - GpuBase) + 0x1000, 0x1000,
                      Tegra::PTEKind::PITCH, false);
        f.memory->Map(Split + 0x1000, DeviceBase + (Other - GpuBase), 0x1000,
                      Tegra::PTEKind::PITCH, false);
    }
    f.Write(Copies, 5);
    f.Blit(Copies, image);
    f.Fill(3, Split, 2 * ImageWords);
    f.Dispatch(image);
    CHECK(Count(f.Read(image), 4) == ImageWords);
}

TEST_CASE("A DMA fill skips the pages without memory",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    // Three pages, the middle one unmapped or reserved
    constexpr GPUVAddr Split = GpuBase + 0x100000;
    if (GENERATE(false, true)) {
        f.memory->MapSparse(Split, 0x3000, false);
    }
    f.memory->Map(Split, DeviceBase + (Other - GpuBase), 0x1000, Tegra::PTEKind::PITCH, false);
    f.memory->Map(Split + 0x2000, DeviceBase + (Other - GpuBase) + 0x4000, 0x1000,
                  Tegra::PTEKind::PITCH, false);
    for (u32 page = 0; page < 6; ++page) {
        f.Dispatch(Other + page * 0x1000);
    }
    f.Fill(3, Split, 3 * ImageWords);
    for (u32 page = 0; page < 6; ++page) {
        f.Dispatch(Other + page * 0x1000);
        CAPTURE(page);
        CHECK(Count(f.Read(Other + page * 0x1000), page % 4 == 0 ? 4 : 2) == ImageWords);
    }
}

TEST_CASE("A DMA fill that starts inside a word reaches the buffers",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    constexpr GPUVAddr Split = GpuBase + 0x100000;
    f.memory->Map(Split, DeviceBase + (Other - GpuBase), 0x1000, Tegra::PTEKind::PITCH, false);
    f.memory->Map(Split + 0x1000, DeviceBase + (Other - GpuBase) + 0x4000, 0x1000,
                  Tegra::PTEKind::PITCH, false);
    f.Dispatch(Other);
    f.Dispatch(Other + 0x4000);
    // Two bytes of the first word on one page, the other six on the next
    f.Fill(0x04030201, Split + 0xffe, 2);
    f.Dispatch(Other);
    f.Dispatch(Other + 0x4000);
    const std::vector<u32> first = f.Read(Other);
    CHECK(first.back() == 0x02010001 + 1);
    CHECK(Count(first, 2) == ImageWords - 1);
    const std::vector<u32> second = f.Read(Other + 0x4000);
    CHECK(second[0] == 0x02010403 + 1);
    CHECK(second[1] == 0x00000403 + 1);
    CHECK(Count(second, 2) == ImageWords - 2);
}

TEST_CASE("A DMA fill over split pages starts and ends inside them",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    constexpr GPUVAddr Split = GpuBase + 0x100000;
    f.memory->Map(Split, DeviceBase + (Other - GpuBase), 0x1000, Tegra::PTEKind::PITCH, false);
    f.memory->Map(Split + 0x1000, DeviceBase + (Other - GpuBase) + 0x4000, 0x1000,
                  Tegra::PTEKind::PITCH, false);
    f.Dispatch(Other);
    f.Dispatch(Other + 0x4000);
    f.Fill(3, Split + 0x800, ImageWords);
    f.Dispatch(Other);
    f.Dispatch(Other + 0x4000);
    const std::vector<u32> first = f.Read(Other);
    CHECK(std::count(first.begin(), first.begin() + 0x200, 2u) == 0x200);
    CHECK(std::count(first.begin() + 0x200, first.end(), 4u) == ImageWords - 0x200);
    const std::vector<u32> second = f.Read(Other + 0x4000);
    CHECK(std::count(second.begin(), second.begin() + 0x200, 4u) == 0x200);
    CHECK(std::count(second.begin() + 0x200, second.end(), 2u) == ImageWords - 0x200);
}

TEST_CASE("A dispatch adds to what a DMA fill that starts inside a word left, not to the image",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    if (GENERATE(false, true)) {
        f.Dispatch(Other); // Makes the buffer
    }
    f.Write(Copies, 5);
    f.Blit(Copies, Other);
    f.Fill(0x04030201, Other - 2, ImageWords + 1);
    f.Dispatch(Other);
    CHECK(Count(f.Read(Other), 0x02010403 + 1) == ImageWords);
}

TEST_CASE("A DMA fill that leaves the address space doesn't replace the images it would reach",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    // The last page of the address space, and the one before it
    constexpr GPUVAddr Last = (1ULL << 32) - 0x1000;
    f.memory->Map(Last - 0x1000, DeviceBase + (Other - GpuBase) - 0x1000, 0x2000,
                  Tegra::PTEKind::PITCH, false);
    f.Dispatch(Other); // Makes the buffer
    f.Write(Copies, 5);
    f.Blit(Copies, Other);
    // It starts inside a word, so the host can't do it, and ends two bytes past the last page
    f.Fill(3, Last - 2, ImageWords + 1);
    f.Dispatch(Other);
    CHECK(Count(f.Read(Other), 6) == ImageWords);
}

TEST_CASE("A DMA fill that leaves the address space doesn't reach the buffers either",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    // The last page of the address space
    constexpr GPUVAddr Last = (1ULL << 32) - 0x1000;
    f.memory->Map(Last, DeviceBase + (Other - GpuBase), 0x1000, Tegra::PTEKind::PITCH, false);
    f.Write(Other, 5);
    const bool image = GENERATE(false, true);
    CAPTURE(image);
    if (image) {
        f.Write(Copies, 5);
        f.Blit(Copies, Other);
    }
    f.Dispatch(Other); // The buffer and the image hold the same words
    SECTION("by one word") {
        f.Fill(3, Last, ImageWords + 1);
        f.Dispatch(Other);
        CHECK(Count(f.Read(Other), 7) == ImageWords);
    }
    SECTION("but not one that ends with it") {
        f.Fill(3, Last, ImageWords);
        f.Dispatch(Other);
        CHECK(Count(f.Read(Other), 4) == ImageWords);
    }
}

TEST_CASE("A dispatch adds to what a DMA copy left in part of an image's buffer",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    f.Write(Copies, 5);
    f.Blit(Copies, Other);
    f.Dispatch(Other); // The buffer and the image hold the same words
    // Whether guest memory has the copy's words too
    const bool gpu_written = GENERATE(false, true);
    CAPTURE(gpu_written);
    f.Write(Storage, gpu_written ? 2 : 3);
    if (gpu_written) {
        f.Dispatch(Storage);
    }
    f.Copy(Storage, Other, ImageBytes / 2);
    f.Dispatch(Other);
    const std::vector<u32> words = f.Read(Other);
    CHECK(Count(words, 4) == ImageWords / 2);
    CHECK(Count(words, 7) == ImageWords / 2);
}

TEST_CASE("A DMA copy over split pages doesn't keep a dispatch from an image's contents",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    // Two pages that follow each other to the GPU, with another between them in device memory
    constexpr GPUVAddr Split = GpuBase + 0x100000;
    constexpr DAddr First = DeviceBase + (Other - GpuBase);
    f.memory->Map(Split, First, 0x1000, Tegra::PTEKind::PITCH, false);
    f.memory->Map(Split + 0x1000, First + 0x4000, 0x1000, Tegra::PTEKind::PITCH, false);
    SECTION("to them, and the image starts inside the page between them") {
        constexpr GPUVAddr Neighbour = Other + 0x1800;
        f.Write(Copies, 5);
        f.Blit(Copies, Neighbour);
        f.Dispatch(Neighbour); // The buffer and the image hold the same words
        f.Write(Storage, 3);
        f.Write(Storage + ImageBytes, 8);
        f.Copy(Storage, Split, 2 * ImageBytes);
        f.Dispatch(Neighbour);
        CHECK(Count(f.Read(Neighbour), 7) == ImageWords);
    }
    SECTION("from them, and the image has the copy's words already") {
        // Words that only the GPU has: 4 in the copy's pages, and 1 between them
        f.Write(Other, 3);
        f.Write(Other + 0x4000, 3);
        for (const GPUVAddr page : {Other, Other + 0x1000, Other + 0x4000}) {
            f.Dispatch(page);
        }
        f.Write(Copies, 4);
        f.Blit(Copies, Storage + ImageBytes);
        // Whether the buffer has the image's words before the copy too
        const bool dispatched = GENERATE(false, true);
        CAPTURE(dispatched);
        if (dispatched) {
            f.Write(Copies, 3);
            f.Blit(Copies, Storage + ImageBytes);
            f.Dispatch(Storage + ImageBytes);
        }
        f.Copy(Split, Storage, 2 * ImageBytes);
        f.Dispatch(Storage + ImageBytes);
        CHECK(Count(f.Read(Storage + ImageBytes), 5) == ImageWords);
    }
}

TEST_CASE("A GPU write over split pages doesn't keep a dispatch from an image's contents",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    // Two pages that follow each other to the GPU, with another between them in device memory. The
    // image starts inside the page between them.
    constexpr GPUVAddr Split = GpuBase + 0x100000;
    constexpr GPUVAddr Neighbour = Other + 0x1800;
    constexpr DAddr First = DeviceBase + (Other - GpuBase);
    f.memory->Map(Split, First, 0x1000, Tegra::PTEKind::PITCH, false);
    f.memory->Map(Split + 0x1000, First + 0x4000, 0x1000, Tegra::PTEKind::PITCH, false);
    f.Write(Copies, 5);
    f.Blit(Copies, Neighbour);
    f.Dispatch(Neighbour); // The buffer and the image hold the same words
    u32 written = 1;       // In place of zeros
    SECTION("by a dispatch") {
        f.Dispatch(Split, 2 * ImageWords);
    }
    SECTION("by a draw") {
        f.Draw(Split, 2 * ImageWords);
    }
    SECTION("by a DMA copy from an image") {
        written = 9;
        f.layout = Fermi2D::MemoryLayout::BlockLinear;
        f.Write(Copies, 9);
        for (int copy = 0; copy < 2; ++copy) {
            // The first one goes through guest memory, and leaves the image as if only read
            f.Blit(Copies, Storage);
            f.CopyToLines(Storage, Split, 2 * ImagePitch);
        }
    }
    f.Dispatch(Neighbour);
    CHECK(Count(f.Read(Neighbour), 7) == ImageWords);
    // It went on past the first page instead of to the second one's place. Where storage buffers
    // bind sparse memory, only the DMA copy does.
    CHECK(f.Read(Other)[0] == written);
    if (written == 9) {
        CHECK(f.Read(Other + 0x1000)[0] == 9);
    }
}

/// Whether the draws to the split pages strayed. Says so if they didn't: what follows them then
/// passes whatever becomes of stray writes.
static bool DrawsStray(const Fixture::SplitDraw& draw) {
    REQUIRE(draw.drew);
    if (!draw.strayed) {
        WARN("Storage buffers bind sparse memory here: a draw over split pages doesn't stray");
    }
    return draw.strayed;
}

TEST_CASE("A dispatch adds to what a DMA fill or copy left after a GPU write over split pages",
          "[video_core][vulkan][compute_storage_images]") {
    const SplitWrite write = GENERATE(SplitWrite::Draw, SplitWrite::ImageCopy);
    CAPTURE(static_cast<int>(write));
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    f.MapSplit();
    f.Write(Copies, 5);
    f.Blit(Copies, Between);
    f.Dispatch(Between); // The buffer and the image hold the same words
    u32 expected = 4;
    bool fill_is_last = true;
    SECTION("a fill") {
        REQUIRE(f.TryWriteSplit(write));
        f.Fill(3, Between);
    }
    SECTION("a copy") {
        // Guest memory doesn't have the words, so the copy leaves the image as it is
        f.Write(Storage, 2);
        f.Dispatch(Storage);
        REQUIRE(f.TryWriteSplit(write));
        f.Copy(Storage, Between);
    }
    SECTION("the write is after the dispatch that took the fill") {
        REQUIRE(f.TryWriteSplit(write));
        f.Fill(3, Between);
        f.Dispatch(Between);
        REQUIRE(f.TryWriteSplit(write));
        expected = 5;
    }
    SECTION("the fill is elsewhere") {
        REQUIRE(f.TryWriteSplit(write));
        f.Fill(3, Storage);
        expected = 7;
    }
    SECTION("the write is after the fill") {
        f.Fill(3, Between);
        REQUIRE(f.TryWriteSplit(write));
        fill_is_last = false;
    }
    f.Dispatch(Between);
    const std::vector<u32> words = f.Read(Between);
    const bool strays = write != SplitWrite::Draw || DrawsStray(f.ReadSplitDraw());
    if (!fill_is_last && strays) {
        // The buffer may have lost the fill, which the image never got: its old words are left
        expected = 7;
    }
    CHECK(Count(words, expected) == ImageWords);
}

TEST_CASE("Transform feedback over split pages doesn't keep a dispatch from an image's contents",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    if (!f.vulkan.device->IsExtTransformFeedbackSupported()) {
        SKIP("The device has no VK_EXT_transform_feedback");
    }
    // As in the case above
    constexpr GPUVAddr Split = GpuBase + 0x100000;
    constexpr GPUVAddr Neighbour = Other + 0x1800;
    constexpr DAddr First = DeviceBase + (Other - GpuBase);
    f.memory->Map(Split, First, 0x1000, Tegra::PTEKind::PITCH, false);
    f.memory->Map(Split + 0x1000, First + 0x4000, 0x1000, Tegra::PTEKind::PITCH, false);
    f.Write(Copies, 5);
    f.Blit(Copies, Neighbour);
    f.Dispatch(Neighbour); // The buffer and the image hold the same words
    auto& regs = f.channel.payload->maxwell_3d.regs;
    regs.transform_feedback_enabled = 1;
    auto& target = regs.transform_feedback.buffers[0];
    target.enable = 1;
    target.address_high = static_cast<u32>(Split >> 32);
    target.address_low = static_cast<u32>(Split);
    target.size = 2 * ImageBytes;
    regs.transform_feedback.controls[0].varying_count.Assign(1); // The first generic output's x
    regs.transform_feedback.controls[0].stride = sizeof(u32);
    regs.stream_out_layout[0][0].attribute0.Assign(0x80 / sizeof(u32));
    f.Draw(Storage, 2 * ImageWords);
    regs.transform_feedback_enabled = 0;
    // A fill after it is what the dispatch finds
    const bool filled = GENERATE(false, true);
    CAPTURE(filled);
    if (filled) {
        f.Fill(3, Neighbour);
    }
    f.Dispatch(Neighbour);
    CHECK(Count(f.Read(Neighbour), filled ? 4 : 7) == ImageWords);
    CHECK(Count(f.Read(Other), std::bit_cast<u32>(9.0f)) == ImageWords);
}

/// Has the GPU take an image from a software write under it, and checks what a dispatch finds.
/// Returns whether the split is set to have its back post such writes to the render thread.
static bool CheckRefreshedImage(Fixture& f) {
    // The same page as block linear memory: copies to it are done in software
    constexpr GPUVAddr Tiled = GpuBase + 0x100000;
    f.memory->Map(Tiled, DeviceBase + (Storage - GpuBase), 0x1000, Tegra::PTEKind::GENERIC_16BX2,
                  false);
    std::vector<u32> refreshed;
    std::vector<u32> stored;
    bool blitted = true;
    bool posts = false;
    auto& split = VideoCommon::GpuSplit::Get();
    split.Run([&] {
        posts = VideoCommon::GpuSplit::InvalidatesOnBack() &&
                split.Posts(VideoCommon::GpuSplit::PostedOp::Invalidation);
        f.Write(Copies, 5);
        blitted &= f.TryBlit(Copies, Storage);
        f.Dispatch(); // The buffer and the image hold the same words
        // Command lists read back only the buffers. The back of the split keeps the write below
        // to itself only if they have nothing left to read back there.
        f.rasterizer->FlushRegion(DeviceBase + (Storage - GpuBase), ImageBytes,
                                  VideoCommon::CacheType::BufferCache);
        f.Write(Other, 20);
        f.Copy(Other, Tiled);
        f.memory->FlushCaching(); // As the engines do before their work
        blitted &= f.TryBlit(Storage, Copies);
        refreshed = f.Read(Copies);
        f.Dispatch();
        stored = f.Read(Storage);
    });
    REQUIRE(blitted);
    CHECK(Count(refreshed, 20) == ImageWords);
    CHECK(Count(stored, 21) == ImageWords);
    return posts;
}

TEST_CASE("A dispatch takes what an image was refreshed with if the buffers weren't told",
          "[video_core][vulkan][compute_storage_images]") {
    const ScopedSkipInvalidation skip{GENERATE(false, true)};
    CAPTURE(Settings::values.skip_cpu_inner_invalidation.GetValue());
    const auto fixture = std::make_unique<Fixture>();
    CHECK_FALSE(CheckRefreshedImage(*fixture));
}

TEST_CASE("A dispatch takes what the render thread refreshed an image with",
          "[video_core][vulkan][compute_storage_images][gpu_split][render_follower]") {
    const ScopedSkipInvalidation skip{GENERATE(false, true)};
    CAPTURE(Settings::values.skip_cpu_inner_invalidation.GetValue());
    const ScopedRenderThread render_thread;
    const auto fixture = std::make_unique<Fixture>();
    if (!fixture->scheduler.RenderRecordersEnabled()) {
        SKIP("The render thread is off in the environment or for this driver");
    }
    // The split only runs for Switch 2 games. Set before, it had the channel read the programs
    // here as that console's.
    Tegra::g_nx2_ampere.store(true);
    auto& split = VideoCommon::GpuSplit::Get();
    split.MaybeStart(fixture->system);
    SCOPE_EXIT {
        split.Stop();
    };
    if (!split.Active() || !CheckRefreshedImage(*fixture)) {
        SKIP("The split, or its posting of these writes, is off in the environment");
    }
}

/// Runs a dispatch with the render thread held back. Returns whether it was only recorded: one
/// that is handed over whole waits for that thread, which goes on by itself after a while. The
/// time is long for busy machines: a dispatch that is recorded never waits for it.
static bool DispatchRecorded(Fixture& f, GPUVAddr address) {
    struct Hold {
        std::binary_semaphore go{0};
        std::binary_semaphore done{0};
        bool timed_out{};
    };
    f.SetStorage(address, ImageWords); // Can wait for the render thread too
    const auto hold = std::make_shared<Hold>();
    VideoCommon::GpuSplit::Get().PostOp(VideoCommon::GpuSplit::PostedOp::IdleHook, [hold] {
        hold->timed_out = !hold->go.try_acquire_for(std::chrono::seconds{10});
        hold->done.release();
    });
    f.LaunchCompute();
    hold->go.release();
    hold->done.acquire();
    return !hold->timed_out;
}

TEST_CASE("A dispatch recorded for the render thread adds to what a DMA fill or copy left",
          "[video_core][vulkan][compute_storage_images][gpu_split][render_follower]") {
    // A dispatch takes the stray writes when the back of the split records it, and the render
    // thread tells the images when it plays it. The last one here is recorded before it plays.
    enum class Order {
        WriteFill,
        WriteCopy,
        /// Another dispatch takes the write: the fill has to wait until that one was played
        WriteDispatchFill,
        /// The last dispatch takes the write
        FillWrite,
    };
    const Order order =
        GENERATE(Order::WriteFill, Order::WriteCopy, Order::WriteDispatchFill, Order::FillWrite);
    const SplitWrite write = GENERATE(SplitWrite::Draw, SplitWrite::ImageCopy);
    CAPTURE(static_cast<int>(order), static_cast<int>(write));
    const ScopedRenderThread render_thread;
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    if (!f.scheduler.RenderRecordersEnabled()) {
        SKIP("The render thread is off in the environment or for this driver");
    }
    // As in the case above
    Tegra::g_nx2_ampere.store(true);
    auto& split = VideoCommon::GpuSplit::Get();
    split.MaybeStart(f.system);
    SCOPE_EXIT {
        split.Stop();
    };
    if (!split.Active()) {
        SKIP("The split is off in the environment");
    }
    f.MapSplit();
    bool records = false;
    bool written = true;
    bool recorded = true;
    std::vector<u32> words;
    split.Run([&] {
        records = split.CanPostRenderCallback() && VideoCommon::GpuSplit::UnlendsDispatch();
        if (!records) {
            return;
        }
        f.Write(Copies, 5);
        written &= f.TryBlit(Copies, Between);
        f.Dispatch(Between); // The buffer and the image hold the same words
        // Dispatches are handed over whole until their pipeline, which a worker builds, is there
        split.LendRender([&] { f.scheduler.Finish(); });
        if (order == Order::WriteCopy) {
            // Guest memory doesn't have the words, so the copy leaves the image as it is
            f.Write(Storage, 2);
            f.Dispatch(Storage);
        }
        if (order == Order::FillWrite) {
            f.Fill(3, Between);
        }
        written &= f.TryWriteSplit(write);
        if (order == Order::WriteDispatchFill) {
            recorded &= DispatchRecorded(f, Storage);
        }
        if (order == Order::WriteCopy) {
            f.Copy(Storage, Between);
        } else if (order != Order::FillWrite) {
            f.Fill(3, Between);
        }
        recorded &= DispatchRecorded(f, Between);
        words = f.Read(Between);
    });
    if (!records) {
        SKIP("Dispatches aren't recorded for the render thread in this environment");
    }
    REQUIRE(written);
    CHECK(recorded);
    bool strays = true;
    if (write == SplitWrite::Draw) {
        Fixture::SplitDraw draw{};
        split.Run([&] { draw = f.ReadSplitDraw(); });
        strays = DrawsStray(draw);
    }
    // The buffer may have lost a fill before the write: the image's old words are left
    CHECK(Count(words, order == Order::FillWrite && strays ? 7 : 4) == ImageWords);
}

TEST_CASE("A Switch 2 clear of a colour target to zero reaches the buffers under it",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    // The host can't fill from inside a word: the guest write tells the buffers then
    const u32 offset = GENERATE(0u, 2u);
    f.Dispatch(Other);
    {
        // Only for the clear: a Switch 2 dispatch takes another kind of program
        const bool ampere = Tegra::g_nx2_ampere.exchange(true);
        SCOPE_EXIT {
            Tegra::g_nx2_ampere = ampere;
            Tegra::Nx2ClearGpuWrittenPages();
        };
        Tegra::Nx2MarkGpuWritten(DeviceBase + (Other - GpuBase), ImageBytes); // As the dispatch
        f.ClearColour(Other + offset);
    }
    f.Dispatch(Other);
    const std::vector<u32> words = f.Read(Other);
    CAPTURE(offset);
    CHECK(words[0] == (offset == 0 ? 1 : 2));
    CHECK(Count(words, 1) == (offset == 0 ? ImageWords : ImageWords - 1));
}

TEST_CASE("A dispatch over an image that takes a depth target's contents isn't in a render pass",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    f.layout = Fermi2D::MemoryLayout::BlockLinear;
    f.format = Tegra::RenderTargetFormat::R32_FLOAT;
    f.Blit(Other, Storage);
    SECTION("a DMA fill replaced both") {
        f.ClearDepth(1.0f);
        f.Fill(0);
        f.Dispatch();
        CHECK(Count(f.Read(Storage), 1) == ImageWords);
    }
    SECTION("the last dispatch wrote the colour image") {
        f.ClearDepth(1.0f);
        f.Dispatch();
        f.Dispatch();
        CHECK(Count(f.Read(Storage), 0x3f800002) == ImageWords);
    }
    f.scheduler.Finish();
    CHECK(f.watch.dispatches != 0);
    CHECK(f.watch.dispatches_in_pass == 0);
}

TEST_CASE("A dispatch leaves a target it can't take scaled",
          "[video_core][vulkan][compute_storage_images]") {
    const auto fixture = std::make_unique<Fixture>(Settings::ResolutionSetup::Res2X);
    auto& f = *fixture;
    // Multisampled images aren't copied to buffers. Scaling this one down would draw it.
    f.ClearDepth(1.0f, 32, 32, Tegra::Texture::MsaaMode::Msaa2x2);
    f.scheduler.Finish();
    const std::vector<u32> cleared = f.watch.pass_widths;
    REQUIRE_FALSE(cleared.empty());
    REQUIRE(cleared.back() == 32); // 16 pixels at 2x
    f.Dispatch();
    f.scheduler.Finish();
    CHECK(f.watch.pass_widths == cleared);
    CHECK(f.watch.dispatches != 0);
    CHECK(f.watch.dispatches_in_pass == 0);
}
