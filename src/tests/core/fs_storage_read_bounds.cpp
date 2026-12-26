// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "core/file_sys/errors.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "core/hle/service/filesystem/fsp/fs_i_storage.h"
#include "core/hle/service/server_manager.h"
#include "tests/audio_core/sysmix_test_context.h"

// The length and the output buffer are separate arguments of the request.
TEST_CASE("IStorage reads no more than the output buffer holds", "[core][fs][ipc]") {
    SysmixTests::Context context;
    auto& kernel = context.system.Kernel();
    Kernel::KThread client{kernel};
    Kernel::KAutoObject::Create(&client);
    REQUIRE(Kernel::KThread::InitializeDummyThread(context.system, &client, &*context.process)
                .IsSuccess());
    SCOPE_EXIT {
        context.process->UnregisterThread(kernel, &client);
        context.process->Close(kernel);
        kernel.UnregisterKernelObject(&client);
    };
    std::optional<std::jthread> server_thread;
    Service::ServerManager server{context.system};
    server_thread.emplace(
        kernel.RunOnHostCoreProcess("fs-storage-bounds-test", [&] { server.LoopProcess(); }));
    auto manager = std::make_shared<Service::SessionRequestManager>(kernel, server);

    constexpr u32 BufferSize = 64;
    constexpr u64 BufferOffset = 0x100;
    Service::FileSystem::IStorage storage{
        context.system,
        std::make_shared<FileSys::VectorVfsFile>(std::vector<u8>(0x100, 0x11), "romfs.bin")};
    std::fill_n(context.backing, SysmixTests::Context::Size, u8{0xa5});

    const auto read = [&](s64 length) {
        std::array<u32_le, IPC::COMMAND_BUFFER_LENGTH> words{};
        IPC::CommandHeader header{};
        header.type.Assign(IPC::CommandType::Request);
        header.num_buf_b_descriptors.Assign(1);
        // B descriptor at words 2-4, three padding words, CMIF at word 8, raw data at word 12.
        header.data_size.Assign(3 + 4 + 4);
        std::memcpy(words.data(), &header, sizeof(header));
        IPC::BufferDescriptorABW buffer{};
        buffer.size_bits_0_31 = BufferSize;
        buffer.address_bits_0_31 =
            static_cast<u32>(SysmixTests::Context::Base + BufferOffset);
        std::memcpy(words.data() + 2, &buffer, sizeof(buffer));
        words[8] = 0x49434653; // SFCI
        words[10] = 0;         // IStorage::Read, from offset 0
        std::memcpy(words.data() + 14, &length, sizeof(length));

        Service::HLERequestContext request{kernel, context.Memory(), nullptr, &client};
        request.SetSessionRequestManager(manager);
        REQUIRE(request.PopulateFromIncomingCommandBuffer(words.data()).IsSuccess());
        storage.InvokeRequest(request);
        REQUIRE(request.CommandBuffer()[4] == 0x4f434653); // SFCO
        return Result{request.CommandBuffer()[6]};
    };
    const u8* const out = context.backing + BufferOffset;
    const auto filled = [&](u32 begin, u32 end, u8 expected) {
        return std::all_of(out + begin, out + end, [=](u8 value) { return value == expected; });
    };

    SECTION("a longer read is refused and writes nothing") {
        CHECK(read(BufferSize + 1) == FileSys::ResultInvalidSize);
        CHECK(filled(0, BufferSize * 2, 0xa5));
    }
    SECTION("a read of the whole buffer works") {
        CHECK(read(BufferSize) == ResultSuccess);
        CHECK(filled(0, BufferSize, 0x11));
        CHECK(filled(BufferSize, BufferSize * 2, 0xa5));
    }
    SECTION("a shorter read leaves the rest of the buffer alone") {
        CHECK(read(BufferSize / 2) == ResultSuccess);
        CHECK(filled(0, BufferSize / 2, 0x11));
        CHECK(filled(BufferSize / 2, BufferSize * 2, 0xa5));
    }
}
