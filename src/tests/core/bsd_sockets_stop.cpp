// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/fs/path_util.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/cpu_manager.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/service/am/applet_manager.h"
#include "core/hle/service/ldn/lan_protocol.h"
#include "core/hle/service/server_manager.h"
#include "core/hle/service/sm/sm.h"
#include "core/hle/service/sockets/bsd.h"
#include "core/internal_network/network.h"
#include "core/internal_network/network_interface.h"
#include "core/internal_network/sockets.h"
#include "tests/audio_core/sysmix_test_context.h"
#include "tests/core/system_test_context.h"
#include "video_core/gpu.h"

namespace {

class HeadlessWindow final : public Core::Frontend::EmuWindow {
public:
    HeadlessWindow() {
        UpdateCurrentFramebufferLayout(1280, 720);
    }
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<Core::Frontend::GraphicsContext>();
    }
    bool IsShown() const override {
        return true;
    }
};

/// An NRO that starts Wireless Play through ldn:u and binds a UDP socket to the port on 127.0.0.1
/// through bsd:u, then sleeps in a loop without ever leaving Wireless Play or closing the socket.
std::vector<u8> BindingNro(u16 port) {
    std::vector<u8> nro(0x3000);
    const auto put = [&nro](size_t offset, u32 value) {
        std::memcpy(nro.data() + offset, &value, sizeof(value));
    };
    put(0x00, 0x14000020); // b #0x80
    std::memcpy(nro.data() + 0x10, "NRO0", 4);
    put(0x18, 0x3000);
    for (u32 segment = 0; segment < 3; ++segment) {
        put(0x20 + segment * 8, segment * 0x1000);
        put(0x24 + segment * 8, 0x1000);
    }
    constexpr std::array<u32, 45> code{
        0x1000fc13, // adr x19, #0x2000
        0xd53bd074, // mrs x20, tpidrro_el0
        0xaa1303e1, // mov x1, x19
        0xd40003e1, // svc #0x1f (ConnectToNamedPort)
        0x2a0103f5, // mov w21, w1
        0x2a0103f6, // mov w22, w1
        0x91040269, // add x9, x19, #0x100
        0x9400001d, // bl send
        0x91140269, // add x9, x19, #0x500
        0x9400001b, // bl send
        0xb9400e95, // ldr w21, [x20, #0xc] (the ldn:u session)
        0x91180269, // add x9, x19, #0x600
        0x94000018, // bl send
        0xb9400e95, // ldr w21, [x20, #0xc] (the IUserLocalCommunicationService session)
        0x911c0269, // add x9, x19, #0x700
        0x94000015, // bl send
        0x2a1603f5, // mov w21, w22 (the sm: session)
        0x91080269, // add x9, x19, #0x200
        0x94000012, // bl send
        0xb9400e95, // ldr w21, [x20, #0xc] (the bsd:u session)
        0x910c0269, // add x9, x19, #0x300
        0x9400000f, // bl send
        0xb940228a, // ldr w10, [x20, #0x20] (the new socket)
        0x91100269, // add x9, x19, #0x400
        0xb900312a, // str w10, [x9, #0x30]
        0x9100426a, // add x10, x19, #0x10 (the address to bind)
        0xb9000d2a, // str w10, [x9, #0xc]
        0xd360fd4b, // lsr x11, x10, #32
        0x53040d6c, // lsl w12, w11, #28
        0x5304196b, // ubfx w11, w11, #4, #3
        0x2a0b098c, // orr w12, w12, w11, lsl #2
        0xb900112c, // str w12, [x9, #0x10]
        0x94000004, // bl send
        0xd2807d00, // mov x0, #1000
        0xd4000161, // svc #0xb (SleepThread)
        0x17fffffe, // b #-8
        // send: copies the message at x9 to the command buffer and sends it to session w21
        0xaa1403ea, // mov x10, x20
        0x5280040b, // mov w11, #32
        0xf840852c, // ldr x12, [x9], #8
        0xf800854c, // str x12, [x10], #8
        0x7100056b, // subs w11, w11, #1
        0x54ffffa1, // b.ne #-12
        0x2a1503e0, // mov w0, w21
        0xd4000421, // svc #0x21 (SendSyncRequest)
        0xd65f03c0, // ret
    };
    std::memcpy(nro.data() + 0x80, code.data(), sizeof(code));

    constexpr u32 Request = 4;
    constexpr u32 Sfci = 0x49434653;
    const auto message = [&put](size_t offset, std::initializer_list<u32> words) {
        for (const u32 word : words) {
            put(offset, word);
            offset += sizeof(u32);
        }
    };
    std::memcpy(nro.data() + 0x2000, "sm:", 4);
    // sockaddr_in: length, family, port and address in network order.
    const std::array<u8, 16> address{
        16, 2, static_cast<u8>(port >> 8), static_cast<u8>(port), 127, 0, 0, 1};
    std::ranges::copy(address, nro.begin() + 0x2010);
    // sm: RegisterClient, which sends the process id
    message(0x2100, {Request, 0x8000000a, 1, 0, 0, 0, 0, 0, Sfci, 0, 0, 0});
    // sm: GetService "bsd:u"
    message(0x2200, {Request, 10, 0, 0, Sfci, 0, 1, 0, 0x3a647362, 0x75});
    // bsd:u Socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP)
    message(0x2300, {Request, 11, 0, 0, Sfci, 0, 2, 0, 2, 2, 17});
    // bsd:u Bind(fd, address), whose fd and buffer address the code fills in
    message(0x2400, {Request | 1 << 20, 9, 16, 0, 0, 0, 0, 0, Sfci, 0, 13, 0, 0});
    // sm: GetService "ldn:u"
    message(0x2500, {Request, 10, 0, 0, Sfci, 0, 1, 0, 0x3a6e646c, 0x75});
    // ldn:u CreateUserLocalCommunicationService
    message(0x2600, {Request, 8, 0, 0, Sfci, 0, 0, 0});
    // IUserLocalCommunicationService Initialize, which sends the process id
    message(0x2700, {Request, 0x8000000a, 1, 0, 0, 0, 0, 0, Sfci, 0, 400, 0});
    return nro;
}

/// The port the game bound its first socket to, or 0 if it did not in time.
u16 WaitForBoundPort(Core::System& system) {
    for (int i = 0; i < 1000; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds{10});
        const auto bsd = system.ServiceManager().GetService<Service::Sockets::BSD_USA>("bsd:u");
        const auto socket = bsd ? bsd->GetSocket(0) : std::nullopt;
        if (!socket) {
            continue;
        }
        if (const auto [address, error] = (*socket)->GetSockName();
            error == Network::Errno::SUCCESS && address.portno != 0) {
            return address.portno;
        }
    }
    return 0;
}

/// Whether this PC can take the port Wireless Play listens on.
bool HostCanListenForLan(Network::IPv4Address ip) {
    Network::Socket socket;
    return socket.Initialize(Network::Domain::INET, Network::Type::STREAM,
                             Network::Protocol::TCP) == Network::Errno::SUCCESS &&
           socket.Bind({Network::Domain::INET, ip, Service::LDN::LanPort}) ==
               Network::Errno::SUCCESS;
}

bool HostCanBind(u16 port) {
    Network::Socket socket;
    return socket.Initialize(Network::Domain::INET, Network::Type::DGRAM, Network::Protocol::UDP) ==
               Network::Errno::SUCCESS &&
           socket.Bind({Network::Domain::INET, {127, 0, 0, 1}, port}) == Network::Errno::SUCCESS;
}

} // namespace

TEST_CASE("Stopping a game in Wireless Play closes the sockets it left open", "[core][sockets]") {
    ScopedSystemTestContext environment;
    const bool airplane_mode = Settings::values.airplane_mode.GetValue();
    const bool lan_play = Settings::values.lan_play.GetValue();
    SCOPE_EXIT {
        Settings::values.airplane_mode.SetValue(airplane_mode);
        Settings::values.lan_play.SetValue(lan_play);
    };
    Settings::values.airplane_mode.SetValue(false);
    Settings::values.lan_play.SetValue(true);
    Settings::values.use_multi_core.SetValue(true);
    Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Null);
    Settings::values.sink_id.SetValue(Settings::AudioEngine::Null);

    Core::System system;
    REQUIRE(system.Initialize());
    HeadlessWindow window;
    Service::AM::FrontendAppletParameters params{
        .applet_id = Service::AM::AppletId::Application,
        .applet_type = Service::AM::AppletType::Application,
    };
    // Without a network adapter there is no Wireless Play.
    const auto adapter = Network::GetSelectedNetworkInterface();
    if (adapter && !HostCanListenForLan(Network::TranslateIPv4(adapter->ip_address))) {
        SKIP("Port " << Service::LDN::LanPort << " is in use");
    }
    const auto play = [&](u16 port) {
        const auto path = environment.Directory() / "bind.nro";
        const auto nro = BindingNro(port);
        std::ofstream{path, std::ios::binary}.write(reinterpret_cast<const char*>(nro.data()),
                                                    static_cast<std::streamsize>(nro.size()));
        REQUIRE(system.Load(window, Common::FS::PathToUTF8String(path), params) ==
                Core::SystemResultStatus::Success);
        system.GPU().Start();
        system.GetCpuManager().OnGpuReady();
        system.Run();
        const u16 bound = WaitForBoundPort(system);
        const bool taken = bound != 0 && !HostCanBind(bound);
        const bool in_wireless_play = Network::IsDirectLanActive();
        system.ShutdownMainProcess();
        REQUIRE(bound != 0);
        CHECK(taken);
        CHECK(in_wireless_play == adapter.has_value());
        CHECK_FALSE(Network::IsDirectLanActive());
        if (adapter) {
            CHECK(HostCanListenForLan(Network::TranslateIPv4(adapter->ip_address)));
        }
        return bound;
    };

    const u16 port = play(0);
    CHECK(HostCanBind(port));
    // The same game again, in the same process.
    CHECK(play(port) == port);
    CHECK(HostCanBind(port));
}

TEST_CASE("Stopping a game does not wait for a socket's SO_LINGER", "[sockets][ipc]") {
    const bool airplane_mode = Settings::values.airplane_mode.GetValue();
    Settings::values.airplane_mode.SetValue(false);
    SCOPE_EXIT {
        Settings::values.airplane_mode.SetValue(airplane_mode);
    };

    Network::NetworkInstance network_instance;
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
    std::optional<Service::Sockets::BSD_USA> service;
    kernel
        .RunOnHostCoreProcess("bsd-linger-notifier",
                              [&] {
                                  service.emplace(context.system, "bsd:s", false,
                                                  Service::Sockets::BSD_USA::CreateSelectNotifier(
                                                      context.system, server));
                              })
        .join();
    server_thread.emplace(
        kernel.RunOnHostCoreProcess("bsd-linger-test", [&] { server.LoopProcess(); }));
    auto manager = std::make_shared<Service::SessionRequestManager>(kernel, server);

    const auto call = [&](u32 command, std::span<const u32> raw, std::span<const u8> in) {
        std::copy(in.begin(), in.end(), context.backing);
        std::array<u32_le, IPC::COMMAND_BUFFER_LENGTH> words{};
        IPC::CommandHeader header{};
        header.type.Assign(IPC::CommandType::Request);
        header.enable_handle_descriptor.Assign(1);
        header.num_buf_a_descriptors.Assign(1);
        // The descriptor ends at word 8; CMIF starts at word 8, raw at 12.
        header.data_size.Assign(4 + static_cast<u32>(raw.size()));
        std::memcpy(words.data(), &header, sizeof(header));
        IPC::HandleDescriptorHeader handles{};
        handles.send_current_pid.Assign(1);
        std::memcpy(words.data() + 2, &handles, sizeof(handles));
        IPC::BufferDescriptorABW descriptor{};
        descriptor.size_bits_0_31 = static_cast<u32>(in.size());
        descriptor.address_bits_0_31 = static_cast<u32>(SysmixTests::Context::Base);
        std::memcpy(words.data() + 5, &descriptor, sizeof(descriptor));
        words[8] = 0x49434653;
        words[10] = command;
        std::copy(raw.begin(), raw.end(), words.begin() + 12);

        Service::HLERequestContext request{kernel, context.Memory(), nullptr, &client};
        request.SetSessionRequestManager(manager);
        REQUIRE(request.PopulateFromIncomingCommandBuffer(words.data()).IsSuccess());
        service->InvokeRequest(request);
        REQUIRE(request.CommandBuffer()[6] == ResultSuccess.raw);
        return static_cast<s32>(request.CommandBuffer()[8]);
    };

    // A peer that never reads.
    Network::Socket listener;
    REQUIRE(listener.Initialize(Network::Domain::INET, Network::Type::STREAM,
                                Network::Protocol::TCP) == Network::Errno::SUCCESS);
    REQUIRE(listener.Bind({Network::Domain::INET, {127, 0, 0, 1}, 0}) == Network::Errno::SUCCESS);
    REQUIRE(listener.Listen(1) == Network::Errno::SUCCESS);
    const u16 port = listener.GetSockName().first.portno;

    const s32 fd = call(2, std::array{2u, 1u, 6u}, {});
    REQUIRE(fd >= 0);
    const auto guest_fd = static_cast<u32>(fd);
    const std::array<u8, 16> peer{16, 2, static_cast<u8>(port >> 8), static_cast<u8>(port), 127, 0,
                                  0,  1};
    REQUIRE(call(14, std::array{guest_fd}, peer) == 0);
    // SOL_SOCKET, SO_LINGER: on, 10 seconds
    REQUIRE(call(21, std::array{guest_fd, 0xffffu, 0x80u},
                 std::array<u8, 8>{1, 0, 0, 0, 10, 0, 0, 0}) == 0);
    // MSG_DONTWAIT, until neither side takes more
    const std::vector<u8> data(0xf00);
    int sent = 0;
    while (sent < 100000 && call(10, std::array{guest_fd, 0x80u}, data) > 0) {
        ++sent;
    }
    REQUIRE(sent < 100000);

    const auto start = std::chrono::steady_clock::now();
    service.reset();
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds{5});
}
