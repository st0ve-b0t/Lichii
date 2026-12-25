// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include <catch2/catch_test_macros.hpp>

#include "common/common_funcs.h"
#include "common/scope_exit.h"
#include "core/hle/ipc.h"
#include "core/hle/service/friend/friend.h"
#include "core/hle/service/friend/friend_interface.h"
#include "core/hle/service/server_manager.h"
#include "core/hle/service/service.h"
#include "tests/audio_core/sysmix_test_context.h"

// Worms W.M.D aborted in nnSdk's CMIF domain client on command 11000's reply until it carried the
// Url and declared a size that fits the message buffer (#3327).
TEST_CASE("friend GetProfileImageUrl answers with a sized Url", "[core][friend]") {
    SysmixTests::Context context;
    auto& kernel = context.system.Kernel();
    auto& handles = context.process->GetHandleTable();
    REQUIRE(handles.Initialize(kernel, 16).IsSuccess());
    SCOPE_EXIT {
        handles.Finalize(kernel);
    };
    Kernel::KThread client{kernel};
    Kernel::KAutoObject::Create(&client);
    REQUIRE(Kernel::KThread::InitializeDummyThread(context.system, &client, &*context.process)
                .IsSuccess());
    SCOPE_EXIT {
        context.process->UnregisterThread(kernel, &client);
        context.process->Close(kernel);
        kernel.UnregisterKernelObject(&client);
    };

    Service::ServerManager server{context.system};
    server.SkipLoop();
    const auto manager = std::make_shared<Service::SessionRequestManager>(kernel, server);
    auto friends = std::make_shared<Service::Friend::Friend>(
        std::make_shared<Service::Friend::Module>(), context.system, "friend:u");
    manager->SetSessionHandler(std::shared_ptr<Service::ServiceFrameworkBase>{friends});
    manager->ConvertToDomain();

    constexpr std::size_t UrlWords = 0xA0 / sizeof(u32);
    using Words = std::array<u32_le, IPC::COMMAND_BUFFER_LENGTH>;
    const auto call = [&](u32 command, std::span<const u32> raw, const auto& invoke) {
        Words words{};
        IPC::CommandHeader header{};
        header.type.Assign(IPC::CommandType::Request);
        header.data_size.Assign(12 + static_cast<u32>(raw.size()));
        std::memcpy(words.data(), &header, sizeof(header));
        IPC::DomainMessageHeader domain{};
        domain.command.Assign(IPC::DomainMessageHeader::CommandType::SendMessage);
        domain.size.Assign(16 + static_cast<u32>(raw.size() * sizeof(u32)));
        domain.object_id = command == 0 ? 1 : 2;
        std::memcpy(words.data() + 4, &domain, sizeof(domain));
        words[8] = Common::MakeMagic('S', 'F', 'C', 'I');
        words[10] = command;
        std::copy(raw.begin(), raw.end(), words.begin() + 12);

        Service::HLERequestContext request{kernel, context.Memory(), nullptr, &client};
        request.SetSessionRequestManager(manager);
        REQUIRE(request.PopulateFromIncomingCommandBuffer(words.data()).IsSuccess());
        invoke(request);
        REQUIRE(request.WriteToOutgoingCommandBuffer().IsSuccess());
        Words reply{};
        std::copy_n(request.CommandBuffer(), reply.size(), reply.begin());
        REQUIRE(reply[8] == Common::MakeMagic('S', 'F', 'C', 'O'));
        REQUIRE(reply[10] == ResultSuccess.raw);
        return reply;
    };
    call(0, {}, [&](Service::HLERequestContext& request) { friends->CreateFriendService(request); });
    REQUIRE(manager->DomainHandlerCount() == 2);
    const auto service =
        std::static_pointer_cast<Service::ServiceFrameworkBase>(manager->DomainHandler(1).lock());

    const auto image_url = [&](u32 command, std::string_view url, s32 image_size) {
        std::array<u32, UrlWords + 1> raw{};
        std::memcpy(raw.data(), url.data(), url.size());
        raw[UrlWords] = static_cast<u32>(image_size);
        const Words reply = call(command, raw, [&](Service::HLERequestContext& request) {
            service->InvokeRequest(request);
        });
        IPC::CommandHeader header{};
        std::memcpy(&header, reply.data(), sizeof(header));
        // Padding, domain header, CMIF header and the Url, within the message buffer.
        REQUIRE(header.data_size == 12 + UrlWords);
        std::array<char, 0xA0> out{};
        std::memcpy(out.data(), reply.data() + 12, out.size());
        CHECK(out.back() == '\0');
        return std::string{out.data()};
    };

    const std::string profile =
        "https://cdn-image-e0d67c509fb203858ebcb2fe3f88c2aa.baas.nintendo.com/1/"
        "fr_0123456789abcdef?pid=42";
    CHECK(image_url(11000, profile, 128) == profile + "&size=128");
    CHECK(image_url(11001, profile, 64) == profile + "&size=64");
    CHECK(image_url(11000, "https://example.com/1/a", 256) == "https://example.com/1/a?size=256");
    CHECK(image_url(11000, "", 256).empty());
    const std::string full(0x9A, 'a');
    CHECK(image_url(11000, full, 256) == full);
}
