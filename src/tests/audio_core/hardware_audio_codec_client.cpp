// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/file_sys/program_metadata.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_readable_event.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/k_transfer_memory.h"
#include "core/hle/service/audio/errors.h"
#include "core/hle/service/audio/hardware_audio_codec.h"
#include "core/hle/service/server_manager.h"
#include "core/memory.h"
#include "tests/core/system_test_context.h"

namespace {
using namespace Service;
using namespace Service::Audio;

class HwacodWindow final : public Core::Frontend::EmuWindow {
public:
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<Core::Frontend::GraphicsContext>();
    }
    bool IsShown() const override {
        return false;
    }
};

std::array<u8, 0x120> OpusParameter() {
    std::array<u8, 0x120> bytes{};
    const u64 kind = 1;
    const std::array<s32, 2> format{48000, 2};
    const s64 duration = 20000000;
    std::memcpy(bytes.data(), &kind, sizeof(kind));
    std::memcpy(bytes.data() + 8, format.data(), sizeof(format));
    std::memcpy(bytes.data() + 16, &duration, sizeof(duration));
    return bytes;
}

Hwacod::SharedMemoryWire SharedMemory(u32 instance_size) {
    Hwacod::SharedMemoryWire l{};
    l.version = 1;
    l.manager_size = 128;
    l.instances_offset = 128;
    l.instance_stride = (instance_size + 63) & ~63u;
    l.instance_count = 1;
    l.instances_size = l.instance_stride;
    l.transfer_queue_offset = (l.instances_offset + l.instances_size + 4095) & ~4095u;
    l.transfer_queue_size = 4096;
    l.transfer_size = l.transfer_queue_offset + l.transfer_queue_size;
    l.io_count = 2;
    l.input_stride = 0x600;
    l.output_stride = 3840;
    l.io_size = l.io_count * (l.input_stride + l.output_stride);
    l.completion_offset = 12288;
    l.completion_size = 4096;
    l.process_size = 16384;
    return l;
}
} // namespace

TEST_CASE("hwacod serves the versioned client session requests", "[hwacod]") {
    ScopedSystemTestContext environment;
    const auto backend = Settings::values.renderer_backend.GetValue();
    SCOPE_EXIT { Settings::values.renderer_backend.SetValue(backend); };
    Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Null);
    HwacodWindow window;
    Core::System system;
    REQUIRE(system.Initialize());
    auto& kernel = system.Kernel();
    Kernel::KThread bootstrap{kernel};
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &bootstrap, nullptr).IsSuccess());
    kernel.SetCurrentEmuThread(&bootstrap);
    REQUIRE(system.InitializeForGpuReplay(window, 0) == Core::SystemResultStatus::Success);
    SCOPE_EXIT {
        system.ShutdownMainProcess();
        kernel.SetCurrentEmuThread(nullptr);
        kernel.UnregisterKernelObject(&bootstrap);
    };
    auto* process = Kernel::KProcess::Create(kernel);
    REQUIRE(process);
    REQUIRE(process->LoadFromMetadata(kernel, FileSys::ProgramMetadata::GetDefault(), 0x1000, {}, 0)
                .IsSuccess());
    Kernel::KProcess::Register(kernel, process);
    SCOPE_EXIT { process->Close(kernel); };
    REQUIRE(process->GetHandleTable().Initialize(kernel, 16).IsSuccess());
    SCOPE_EXIT { process->GetHandleTable().Finalize(kernel); };
    Kernel::KThread client{kernel};
    Kernel::KAutoObject::Create(&client);
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &client, process).IsSuccess());
    kernel.SetCurrentEmuThread(&client);
    SCOPE_EXIT {
        kernel.SetCurrentEmuThread(&bootstrap);
        process->UnregisterThread(kernel, &client);
        process->Close(kernel);
        kernel.UnregisterKernelObject(&client);
    };

    const auto parameter = OpusParameter();
    AudioCore::OpusDecoder::CodecConfig config{};
    REQUIRE(Hwacod::ParseParameters(parameter, config).IsSuccess());
    u32 decoder_size{};
    REQUIRE(AudioCore::OpusDecoder::HostDecoder::RequiredBytes(config, decoder_size).IsSuccess());
    const auto layout = SharedMemory(decoder_size);
    const u32 heap_size = 0x1000 + layout.process_size + layout.transfer_size;
    Kernel::KProcessAddress heap{};
    REQUIRE(process->GetPageTable().SetMaxHeapSize(heap_size).IsSuccess());
    REQUIRE(process->GetPageTable().SetHeapSize(&heap, heap_size).IsSuccess());
    auto& memory = process->GetMemory();
    const u64 parameter_address = GetInteger(heap);
    const u64 process_address = parameter_address + 0x1000;
    REQUIRE(memory.WriteBlock(parameter_address, parameter.data(), parameter.size()));

    std::optional<std::jthread> server_thread;
    ServerManager server{system};
    server_thread.emplace(
        kernel.RunOnHostCoreProcess("hwacod-test", [&] { server.LoopProcess(); }));
    auto manager = std::make_shared<SessionRequestManager>(kernel, server);
    const auto session =
        std::make_shared<IClientSession>(system, std::make_shared<HardwareAudioCodecTags>());
    manager->SetSessionHandler(SessionRequestHandlerPtr{session});
    manager->ConvertToDomain();

    using Words = std::array<u32_le, IPC::COMMAND_BUFFER_LENGTH>;
    const auto invoke = [&](Words words) {
        HLERequestContext ctx{kernel, memory, nullptr, &client};
        ctx.SetSessionRequestManager(manager);
        REQUIRE(ctx.PopulateFromIncomingCommandBuffer(words.data()).IsSuccess());
        session->InvokeRequest(ctx);
        REQUIRE(ctx.WriteToOutgoingCommandBuffer().IsSuccess());
        Words reply{};
        std::copy_n(ctx.CommandBuffer(), reply.size(), reply.begin());
        REQUIRE(reply[8] == 0x4f434653);
        return reply;
    };
    // Laid out as the SDK sends them: header, descriptors, domain header, SFCI and the arguments.
    const auto manager_size = [](u32 command, u32 io_count) {
        if (command == 1) {
            return Words{0x6, 0xd, 0, 0, 0x140001, 1, 0, 0, 0x49434653, 1, 1, 0, io_count};
        }
        return Words{0x6, 0xe, 0, 0, 0x180001, 1, 0, 0, 0x49434653, 1, 3, 0, io_count, 1};
    };
    const auto instance_size = [&](u32 command) {
        IPC::BufferDescriptorX x{};
        x.address_bits_0_31 = static_cast<u32>(parameter_address);
        x.address_bits_32_35.Assign(static_cast<u32>(parameter_address >> 32));
        x.address_bits_36_38.Assign(static_cast<u32>(parameter_address >> 36));
        x.size.Assign(0x120);
        Words words = command == 0
                          ? Words{0x10006, 0xc, 0, 0, 0x100001, 1, 0, 0, 0x49434653, 1, 0, 0}
                          : Words{0x10006, 0xd, 0, 0, 0x140001, 1, 0, 0, 0x49434653, 1, 2, 0, 1};
        std::memcpy(words.data() + 2, &x, sizeof(x));
        return words;
    };

    SECTION("command 3 sizes the manager like command 1") {
        const auto old_reply = invoke(manager_size(1, 2));
        const auto reply = invoke(manager_size(3, 2));
        REQUIRE(old_reply[10] == ResultSuccess.raw);
        REQUIRE(reply[10] == ResultSuccess.raw);
        REQUIRE(reply[12] == 128);
        REQUIRE(reply[12] == old_reply[12]);
        REQUIRE(invoke(manager_size(3, 0))[10] == ResultInvalidArgument.raw);
        auto wrong_size = manager_size(3, 2);
        wrong_size[4] = 0x140001;
        REQUIRE(invoke(wrong_size)[10] == ResultInvalidArgument.raw);
    }
    SECTION("command 2 sizes an instance like command 0") {
        const auto old_reply = invoke(instance_size(0));
        const auto reply = invoke(instance_size(2));
        REQUIRE(old_reply[10] == ResultSuccess.raw);
        REQUIRE(reply[10] == ResultSuccess.raw);
        REQUIRE(reply[12] == decoder_size);
        REQUIRE(reply[12] == old_reply[12]);
        auto wrong_size = instance_size(2);
        wrong_size[4] = 0x100001;
        REQUIRE(invoke(wrong_size)[10] == ResultInvalidArgument.raw);
    }
    SECTION("command 11 opens a manager that can create an instance") {
        auto* transfer = Kernel::KTransferMemory::Create(kernel);
        REQUIRE(transfer);
        REQUIRE(transfer
                    ->Initialize(kernel, process_address + layout.process_size,
                                 layout.transfer_size, Kernel::Svc::MemoryPermission::None)
                    .IsSuccess());
        Kernel::KTransferMemory::Register(kernel, transfer);
        Handle transfer_handle{};
        REQUIRE(process->GetHandleTable().Add(kernel, &transfer_handle, transfer).IsSuccess());
        transfer->Close(kernel);

        constexpr u32 CurrentProcess = 0xffff8001;
        Words words{0x6,      0x80000030, 0x5, 0, 1,          transfer_handle, CurrentProcess, 0,
                    0xa00001, 1,          0,   0, 0x49434653, 1,               11,             0};
        std::memcpy(words.data() + 16, &layout, sizeof(layout));
        words[40] = 1;
        const std::array<u64, 4> scalars{layout.transfer_size, process_address, layout.process_size,
                                         7};
        std::memcpy(words.data() + 42, scalars.data(), sizeof(scalars));

        const auto reply = invoke(words);
        REQUIRE(reply[10] == ResultSuccess.raw);
        REQUIRE(process->GetHandleTable()
                    .GetObject<Kernel::KReadableEvent>(kernel, reply[3])
                    .IsNotNull());
        REQUIRE(reply[12] != 0);
        REQUIRE(reply[13] == 2);
        const auto child = std::static_pointer_cast<IHardwareAudioCodecManagerSession>(
            manager->DomainHandler(reply[13] - 1).lock());
        REQUIRE(child);
        REQUIRE(child->GetTag() == reply[12]);
        REQUIRE(child->InitializeInstance(0, std::span<const u8>{parameter}).IsSuccess());

        auto no_pid = words;
        no_pid[2] = 0x4;
        no_pid[3] = transfer_handle;
        no_pid[4] = CurrentProcess;
        REQUIRE(invoke(no_pid)[10] == ResultInvalidHandle.raw);
    }
}
