// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <memory>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/hle/kernel/k_event.h"
#include "core/hle/kernel/k_readable_event.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/svc_common.h"
#include "core/hle/service/os/multi_wait.h"
#include "core/hle/service/os/multi_wait_holder.h"
#include "tests/audio_core/sysmix_test_context.h"

// A guest's wait takes at most 64 objects. A server waits on all of its sessions.
TEST_CASE("MultiWait serves more holders than a guest's wait may take", "[core][os]") {
    SysmixTests::Context context;
    auto& kernel = context.system.Kernel();

    constexpr size_t NumHolders = Kernel::Svc::ArgumentHandleCountMax + 6;
    Service::MultiWait multi_wait;
    std::vector<Kernel::KEvent*> events;
    std::vector<std::unique_ptr<Service::MultiWaitHolder>> holders;
    for (size_t i = 0; i < NumHolders; i++) {
        auto* event = Kernel::KEvent::Create(kernel);
        event->Initialize(kernel, nullptr);
        Kernel::KEvent::Register(kernel, event);
        events.push_back(event);
        holders.push_back(
            std::make_unique<Service::MultiWaitHolder>(std::addressof(event->GetReadableEvent())));
        holders.back()->LinkToMultiWait(std::addressof(multi_wait));
    }

    CHECK(multi_wait.TryWaitAny(kernel) == nullptr);

    for (const size_t index : {size_t{0}, size_t{63}, size_t{64}, NumHolders - 1}) {
        INFO("index " << index);
        events[index]->Signal(kernel);
        CHECK(multi_wait.TryWaitAny(kernel) == holders[index].get());
        events[index]->Clear(kernel);
    }

    SECTION("a sleeping wait wakes for the last holder") {
        std::jthread signaller = kernel.RunOnHostCoreProcess("multi-wait-test", [&] {
            std::this_thread::sleep_for(std::chrono::milliseconds{20});
            events.back()->Signal(kernel);
        });
        CHECK(multi_wait.WaitAny(kernel) == holders.back().get());
        signaller.join();
        // Every object let go of the wait, so none points at its stack.
        for (auto* event : events) {
            CHECK(event->GetReadableEvent().GetWaitingThreadsForDebugging(kernel).empty());
        }
    }

    for (size_t i = 0; i < NumHolders; i++) {
        holders[i]->UnlinkFromMultiWait();
        events[i]->GetReadableEvent().Close(kernel);
        events[i]->Close(kernel);
    }
}
