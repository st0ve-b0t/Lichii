// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/core.h"
#include "core/hle/ipc.h"
#include "core/hle/service/nx2_gsv.h"
#include "core/hle/service/server_manager.h"
#include "core/hle/service/service.h"
#include "tests/audio_core/sysmix_test_context.h"
#include "video_core/textures/decoders.h"

namespace {

using Words = std::array<u32, IPC::COMMAND_BUFFER_LENGTH>;

/// A game thread that sends TIPC requests to the graphics services.
class Client {
public:
    Client() {
        Kernel::KAutoObject::Create(&thread);
        REQUIRE(Kernel::KThread::InitializeDummyThread(context.system, &thread, &*context.process)
                    .IsSuccess());
        server.SkipLoop();
    }

    ~Client() {
        context.process->UnregisterThread(kernel, &thread);
        context.process->Close(kernel);
        kernel.UnregisterKernelObject(&thread);
    }

    /// The reply's data, after its result.
    Words Call(Service::ServiceFrameworkBase& service, u32 command,
               std::initializer_list<u32> data) {
        std::array<u32_le, IPC::COMMAND_BUFFER_LENGTH> words{};
        IPC::CommandHeader header{};
        header.raw_low = static_cast<u32>(IPC::CommandType::TIPC_CommandRegion) + command;
        header.data_size.Assign(static_cast<u32>(data.size()));
        std::memcpy(words.data(), &header, sizeof(header));
        std::copy(data.begin(), data.end(), words.begin() + 2);
        Service::HLERequestContext request{kernel, context.Memory(), nullptr, &thread};
        request.SetSessionRequestManager(manager);
        REQUIRE(request.PopulateFromIncomingCommandBuffer(words.data()).IsSuccess());
        service.InvokeRequestTipc(request);
        REQUIRE(request.CommandBuffer()[2] == ResultSuccess.raw);
        Words reply{};
        std::copy_n(request.CommandBuffer() + 3, reply.size() - 3, reply.begin());
        return reply;
    }

    SysmixTests::Context context;

private:
    Kernel::KernelCore& kernel{context.system.Kernel()};
    Kernel::KThread thread{kernel};
    Service::ServerManager server{context.system};
    std::shared_ptr<Service::SessionRequestManager> manager{
        std::make_shared<Service::SessionRequestManager>(kernel, server)};
};

constexpr u32 Extent(u32 width, u32 height) {
    return (width - 1) | ((height - 1) << 16);
}

/// Where a block-linear CpuUserImageDescriptor puts a 4-byte pixel: blocks of 64-byte wide, 8 rows
/// high GOBs, with the Switch 2's order of the 16-byte units in a GOB.
u64 PixelOffset(const Words& descriptor, u32 x, u32 y) {
    const u32 blocks_per_row = descriptor[4] & 0xffff;
    const u32 block_width = descriptor[5] & 0xffff;
    const u32 block_height = descriptor[5] >> 16;
    const u64 block = u64{y / block_height} * blocks_per_row + x / block_width;
    const u32 row = y % block_height;
    const u32 byte = x % block_width * 4;
    return descriptor[2] + block * block_width * block_height * 4 + (row / 8) * 512 +
           ((byte >> 5) & 1) * 256 + ((row >> 2) & 1) * 128 + ((byte >> 4) & 1) * 64 +
           (row & 3) * 16 + (byte & 15);
}

constexpr u32 CalculatePool = 391;
constexpr u32 CreatePool = 321;
constexpr u32 DescribePoolImage = 361;

} // Anonymous namespace

TEST_CASE("The SDK can write both pictures of a copyright pool", "[core][nx2_gsv]") {
    Client client;
    Service::INx2GraphicsSystemSession gsv{client.context.system};
    // nn::vi's copyright pool: two RGBA8 images with an alpha mode (format 2, mode 1).
    constexpr u32 Width = 200, Height = 150, Count = 2;
    constexpr u32 Size = Extent(Width, Height);
    const Words pool =
        client.Call(gsv, CalculatePool, {0, 2, Size, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, Count});
    const u32 id = client.Call(gsv, CreatePool,
                               {0, 2, Size, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, Count, 1})[0];

    std::vector<u8> memory(pool[0], 0xff);
    for (u32 index = 0; index < Count; ++index) {
        const Words descriptor = client.Call(gsv, DescribePoolImage, {id, index});
        REQUIRE((descriptor[0] & 0xff) == 11); // RGBA8, block-linear
        const u64 offset = descriptor[2], size = descriptor[3];
        REQUIRE(size == memory.size() / Count);
        REQUIRE(offset == index * size);

        // What nn::vi does: blank the picture, then write it.
        std::fill_n(memory.begin() + offset, size, u8{});
        std::vector<u8> picture(Width * Height * 4);
        for (u32 y = 0; y < Height; ++y) {
            for (u32 x = 0; x < Width; ++x) {
                const u32 pixel = (index + 1) << 24 | y << 12 | x;
                const u64 at = PixelOffset(descriptor, x, y);
                REQUIRE(at + sizeof(pixel) <= offset + size);
                std::memcpy(memory.data() + at, &pixel, sizeof(pixel));
                std::memcpy(picture.data() + (y * Width + x) * 4, &pixel, sizeof(pixel));
            }
        }
        // Presents read the image in blocks of 16 GOBs, in the native GOB order.
        std::vector<u8> shown(picture.size());
        Tegra::Texture::UnswizzleTexture(shown, std::span{memory}.subspan(offset, size), 4, Width,
                                         Height, 1, 4, 0, 1, true);
        CHECK(shown == picture);
    }
    // The second picture left the first alone.
    CHECK(memory[PixelOffset(client.Call(gsv, DescribePoolImage, {id, 0}), 0, 0) + 3] == 1);
    // There is no third picture.
    CHECK(client.Call(gsv, DescribePoolImage, {id, Count})[0] == 0);
}

TEST_CASE("The SDK only gets pictures made of whole GOBs", "[core][nx2_gsv]") {
    Client client;
    Service::INx2GraphicsSystemSession gsv{client.context.system};
    const auto kind = [&](u32 block_height_log2) {
        const u32 id = client.Call(gsv, CreatePool,
                                   {0, 2, Extent(16, 1), 1, block_height_log2, 1, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 2, 1})[0];
        return client.Call(gsv, DescribePoolImage, {id, 0})[0];
    };
    CHECK(kind(0) == 0);
    CHECK(kind(2) == 0);
    CHECK(kind(3) == 11);
}

TEST_CASE("A movie's pictures keep their description", "[core][nx2_gsv]") {
    Client client;
    Service::INx2GraphicsSystemSession gsv{client.context.system};
    constexpr u32 ImageSize = 1920 * 1152 + 1920 * 640;
    const u32 memory = client.Call(gsv, 111, {3, 2 * ImageSize, 0})[0];
    const u32 first = client.Call(gsv, 911, {0, 4, Extent(1920, 1080), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                             0, 0, 0, 2, memory})[0];
    for (u32 i = 0; i < 2; ++i) {
        const Words descriptor = client.Call(gsv, 961, {first + i});
        CHECK(descriptor[0] == 10); // NV12, pitch-linear
        CHECK(descriptor[2] == i * ImageSize);
        CHECK(descriptor[4] == 1920);
        CHECK(descriptor[6] == i * ImageSize + 1920 * 1152);
        CHECK(descriptor[8] == 1920);
    }
}

TEST_CASE("The copyright picture's display is not shown as a game frame", "[core][nx2_gsv]") {
    Client client;
    auto objects = std::make_shared<Service::Nx2NativeObjects>();
    Service::INx2Vi2Session vi2{client.context.system, objects};
    constexpr u32 AttachLayer = 251, Present = 229;
    constexpr u32 GameLayer = 0x1000, CopyrightLayer = 0x2000;
    client.Call(vi2, AttachLayer, {GameLayer, 0, 0x61666564, 0x00746c75});      // "default"
    client.Call(vi2, AttachLayer, {CopyrightLayer, 0, 0x72797063, 0x00746867}); // "cpyrght"
    const auto present = [&](u32 layer) {
        const u64 before = Core::ReadGuestPresents().count;
        const Words reply = client.Call(vi2, Present, {layer, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                                                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
        CHECK(reply[0] == 0x7fff); // every buffer slot is free again
        return Core::ReadGuestPresents().count - before;
    };
    // One present each: a second one would wait for its vblank.
    SECTION("The game's own layer") {
        CHECK(present(GameLayer) == 1);
    }
    SECTION("The copyright picture's layer") {
        CHECK(present(CopyrightLayer) == 0);
    }
    SECTION("A new layer of the game at the same address") {
        client.Call(vi2, AttachLayer, {CopyrightLayer, 0, 0x61666564, 0x00746c75});
        CHECK(present(CopyrightLayer) == 1);
    }
}
