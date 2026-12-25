// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include <boost/asio.hpp>
#include <catch2/catch_test_macros.hpp>

#include "common/page_table.h"
#include "common/scope_exit.h"
#include "core/core.h"
#include "core/debugger/nx2_debug_server.h"
#include "core/debugger/nx2_debug_tools.h"
#include "core/device_memory.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"
#include "tests/common/committed_guest_memory.h"
#include "tests/core/system_test_context.h"
#include "video_core/nx2_debug_control.h"

namespace {

using namespace std::chrono_literals;
using Core::Nx2Debug::ClientGone;
using Core::Nx2Debug::Handlers;
using nlohmann::json;

Handlers EchoHandlers() {
    return {
        {"echo", [](const json& params, const ClientGone&) { return params; }},
        {"fail", [](const json&, const ClientGone&) -> json { throw std::runtime_error{"broken"}; }},
    };
}

void MapPage(Common::PageTable& table, u64 page, u8* host, Common::PageType type) {
    auto& entry = table.entries.GetAndFault(page);
    entry.Store(false, Common::PageType::Memory, 1, reinterpret_cast<uintptr_t>(host) - (page << 12));
    if (type == Common::PageType::RasterizerCachedMemory) {
        entry.MarkRasterizerCached();
    }
}

/// Guest pages 4, 5, 7 (rasterizer cached) and 8 over host pages 1, 0, 2 and 3 of a zeroed
/// backing; page 6 and everything else are unmapped.
struct GuestPages {
    GuestPages() {
        system.Initialize();
        auto& table = process.GetPageTable().GetImpl();
        table.Resize(20, 12);
        Tests::CommitFixtureMemory(system.DeviceMemory());
        backing = system.DeviceMemory().buffer.BackingBasePointer() + 0x10000;
        std::memset(backing, 0, 0x4000);
        MapPage(table, 4, backing + 0x1000, Common::PageType::Memory);
        MapPage(table, 5, backing, Common::PageType::Memory);
        MapPage(table, 7, backing + 0x2000, Common::PageType::RasterizerCachedMemory);
        MapPage(table, 8, backing + 0x3000, Common::PageType::Memory);
        process.GetMemory().SetCurrentPageTable(process);
    }
    ~GuestPages() {
        system.Kernel().UnregisterKernelObject(&process);
    }

    ScopedSystemTestContext context;
    Core::System system;
    Kernel::KProcess process{system.Kernel()};
    u8* backing{};
};

} // Anonymous namespace

TEST_CASE("Debug server endpoints are loopback only", "[core][nx2_debug_server]") {
    std::string error;
    const auto port_only = Core::Nx2Debug::ParseEndpoint("7777", error);
    REQUIRE(port_only);
    REQUIRE(port_only->host == "127.0.0.1");
    REQUIRE(port_only->port == 7777);
    const auto localhost = Core::Nx2Debug::ParseEndpoint("localhost:1234", error);
    REQUIRE(localhost);
    REQUIRE(localhost->host == "127.0.0.1");
    const auto ipv6 = Core::Nx2Debug::ParseEndpoint("[::1]:80", error);
    REQUIRE(ipv6);
    REQUIRE(ipv6->host == "::1");
    REQUIRE_FALSE(Core::Nx2Debug::ParseEndpoint("0.0.0.0:7777", error));
    REQUIRE(error.find("loopback") != std::string::npos);
    REQUIRE_FALSE(Core::Nx2Debug::ParseEndpoint("192.168.1.2:7777", error));
    REQUIRE_FALSE(Core::Nx2Debug::ParseEndpoint("127.0.0.1:", error));
    REQUIRE_FALSE(Core::Nx2Debug::ParseEndpoint("127.0.0.1:70000", error));
    REQUIRE_FALSE(Core::Nx2Debug::ParseEndpoint("12ab", error));
}

TEST_CASE("Guest presents advance debug input across the timestamp ring boundary",
          "[core][nx2_debug_server]") {
    auto& count = Core::g_nx2_present_count;
    auto& ring = Core::g_nx2_present_times_ns;
    const u64 previous_count = count.load();
    const u64 previous_zero = ring[0].load();
    const u64 previous_one = ring[1].load();
    SCOPE_EXIT {
        count.store(previous_count);
        ring[0].store(previous_zero);
        ring[1].store(previous_one);
    };
    const u64 start = ring.size();
    count.store(start - 1);
    ring[0].store(0);
    ring[1].store(0);
    const std::vector<Core::Nx2Debug::InputStep> steps{
        Core::Nx2Debug::ParseInputStep(json{{"buttons", {"L", "R"}}, {"frames", 1}})};
    REQUIRE_FALSE(Core::Nx2Debug::InputAt(steps, start, count.load()));
    Core::RecordGuestPresent();
    const auto input = Core::Nx2Debug::InputAt(steps, start, count.load());
    REQUIRE(input);
    REQUIRE(input->buttons == (Core::HID::NpadButton::L | Core::HID::NpadButton::R));
    REQUIRE(ring[0].load() > 0);
    Core::RecordGuestPresent();
    REQUIRE_FALSE(Core::Nx2Debug::InputAt(steps, start, count.load()));
    REQUIRE(ring[1].load() >= ring[0].load());
}

TEST_CASE("Guest presents call the present hook after their count", "[core][nx2_debug_server]") {
    // The hook stands in for the npad sync: an npad update in it must see the new present's step.
    static const std::vector<Core::Nx2Debug::InputStep> steps{
        Core::Nx2Debug::ParseInputStep(json{{"buttons", {"A"}}, {"frames", 1}}),
        Core::Nx2Debug::ParseInputStep(json{{"buttons", {"B"}}, {"frames", 1}})};
    static std::atomic<u64> calls;
    static std::atomic<u64> hooked;
    static std::atomic<Core::HID::NpadButton> seen;
    calls = 0;
    hooked = 0;
    seen = Core::HID::NpadButton::None;
    auto& count = Core::g_nx2_present_count;
    auto& ring = Core::g_nx2_present_times_ns;
    const u64 previous_count = count.load();
    const u64 previous_11 = ring[11].load();
    const u64 previous_12 = ring[12].load();
    SCOPE_EXIT {
        Core::g_nx2_present_hook.store(nullptr);
        count.store(previous_count);
        ring[11].store(previous_11);
        ring[12].store(previous_12);
    };
    count.store(10);
    Core::g_nx2_present_hook.store(+[](Core::GuestPresents present) {
        ++calls;
        hooked = present.count;
        const auto input = Core::Nx2Debug::InputAt(steps, 10, Core::g_nx2_present_count.load());
        seen = input ? input->buttons : Core::HID::NpadButton::None;
    });
    Core::RecordGuestPresent();
    REQUIRE(calls.load() == 1);
    REQUIRE(hooked.load() == 11);
    REQUIRE(seen.load() == Core::HID::NpadButton::B);
    Core::g_nx2_present_hook.store(nullptr);
    Core::RecordGuestPresent();
    REQUIRE(calls.load() == 1);
}

TEST_CASE("Debug frame times measure intervals and retain the ring tail", "[core][nx2_debug_server]") {
    auto& ring = Core::g_nx2_present_times_ns;
    SCOPE_EXIT {
        for (auto& timestamp : ring) {
            timestamp.store(0);
        }
    };
    const auto read = [](u64 after, u64 end_ns) {
        return Core::Nx2Debug::ReadFrameTimes(0, after, 1, end_ns, 60.0);
    };
    REQUIRE(read(0, 1)["frames"] == 0);
    ring[1] = 1;
    REQUIRE(read(1, 1)["mean_ms"] == 0.0);
    ring[2] = 16'666'668;
    ring[3] = 50'000'001;
    const auto mixed = read(3, 50'000'001);
    REQUIRE(mixed["frames"] == 2);
    REQUIRE(mixed["mean_ms"] == 25.0);
    REQUIRE(mixed["p50_ms"] == 25.0);
    REQUIRE(mixed["fps"] == 40.0);
    REQUIRE(mixed["vsync_buckets"]["1"] == 0.5);
    REQUIRE(mixed["vsync_buckets"]["2"] == 0.5);
    REQUIRE(mixed["intervals_ms"] == json::array({16.7, 33.3}));
    REQUIRE(mixed["stutters"] == 0);
    REQUIRE(mixed["truncated"] == false);
    std::vector<s64> presents;
    void(Core::Nx2Debug::ReadFrameTimes(0, 3, 1, 50'000'001, 60.0, 120, &presents));
    REQUIRE(presents == std::vector<s64>{1, 16'666'668, 50'000'001});
    ring[4] = 150'000'001;
    REQUIRE(read(4, 150'000'001)["stutters"] == 1);
    // An overwritten slot must not make an interval across the missing sample.
    ring[2] = 200'000'001;
    REQUIRE(read(3, 50'000'001)["frames"] == 0);
    REQUIRE(read(3, 50'000'001)["truncated"] == true);
    for (u64 frame = 1; frame <= 5000; ++frame) {
        ring[frame % ring.size()] = frame * 1'000'000;
    }
    const auto overflow = read(5000, 5'000'000'000);
    REQUIRE(overflow["frames"] == ring.size() - 1);
    REQUIRE(overflow["mean_ms"] == 1.0);
    REQUIRE(overflow["truncated"] == true);
    REQUIRE(overflow["intervals_ms"].size() == 120);
    // A counted present whose timestamp store is pending still holds the previous lap's value.
    ring[5000 % ring.size()] = (5000 - ring.size()) * 1'000'000;
    const auto pending = read(5000, 5'000'000'000);
    REQUIRE(pending["frames"] == ring.size() - 2);
    REQUIRE(pending["max_ms"] == 1.0);
}

TEST_CASE("Debug frame history returns the exact time of each present",
          "[core][nx2_debug_server]") {
    auto& count = Core::g_nx2_present_count;
    auto& ring = Core::g_nx2_present_times_ns;
    const u64 previous_count = count.load();
    SCOPE_EXIT {
        count.store(previous_count);
        for (auto& timestamp : ring) {
            timestamp.store(0);
        }
    };
    for (auto& timestamp : ring) {
        timestamp.store(0);
    }
    using Core::Nx2Debug::ReadFrameHistory;
    count = 0;
    const auto none = ReadFrameHistory({}, {});
    REQUIRE(none["times_ns"].empty());
    REQUIRE(none["truncated"] == false);
    REQUIRE(ReadFrameHistory(u64{1}, {})["truncated"] == true);
    ring[1] = 1'000;
    ring[2] = 16'667'667;
    ring[3] = 50'000'001;
    count = 3;
    const auto all = ReadFrameHistory({}, {});
    REQUIRE(all["first_present"] == 1);
    REQUIRE(all["last_present"] == 3);
    REQUIRE(all["times_ns"] == json::array({1'000, 16'667'667, 50'000'001}));
    REQUIRE(all["truncated"] == false);
    const auto part = ReadFrameHistory(u64{2}, u64{2});
    REQUIRE(part["times_ns"] == json::array({16'667'667}));
    REQUIRE(part["truncated"] == false);
    // Present 4 is asked for before it happens.
    const auto early = ReadFrameHistory(u64{2}, u64{4});
    REQUIRE(early["last_present"] == 3);
    REQUIRE(early["truncated"] == true);
    // Nothing to return: neither present has happened.
    for (const u64 missing : {u64{4}, u64{9}}) {
        const auto future = ReadFrameHistory(missing, {});
        REQUIRE(future["times_ns"].empty());
        REQUIRE(future["truncated"] == true);
    }

    for (u64 present = 1; present <= 5000; ++present) {
        ring[present % ring.size()] = present * 1'000'000;
    }
    count = 5000;
    const u64 kept = ring.size() - 32;
    const auto newest = ReadFrameHistory({}, {});
    REQUIRE(newest["first_present"] == 5001 - kept);
    REQUIRE(newest["last_present"] == 5000);
    REQUIRE(newest["times_ns"].size() == kept);
    REQUIRE(newest["times_ns"].front() == (5001 - kept) * 1'000'000);
    REQUIRE(newest["truncated"] == false);
    const auto overwritten = ReadFrameHistory(u64{1}, {});
    REQUIRE(overwritten["first_present"] == 5001 - kept);
    REQUIRE(overwritten["truncated"] == true);
    const auto gone = ReadFrameHistory({}, u64{100});
    REQUIRE(gone["times_ns"].empty());
    REQUIRE(gone["truncated"] == true);
}

TEST_CASE("A new game session starts the present times over", "[core][nx2_debug_server]") {
    SCOPE_EXIT {
        Core::ResetGuestPresents();
    };
    using Core::Nx2Debug::ReadFrameHistory;
    Core::ResetGuestPresents();
    for (int present = 0; present < 3; ++present) {
        Core::RecordGuestPresent();
    }
    const auto old = ReadFrameHistory({}, {});
    const u64 session = old["session"].get<u64>();
    REQUIRE(old["times_ns"].size() == 3);
    REQUIRE(ReadFrameHistory(u64{1}, u64{3}, session) == old);
    const auto last = Core::ReadGuestPresents();

    Core::ResetGuestPresents();
    // The old times are still in the ring, but no present of the new session has them.
    REQUIRE(ReadFrameHistory({}, {})["times_ns"].empty());
    Core::RecordGuestPresent();
    const auto fresh = ReadFrameHistory({}, {});
    REQUIRE(fresh["session"].get<u64>() > session);
    REQUIRE(fresh["last_present"] == 1);
    // Present 1 of the new game is later than present 3 of the old one.
    REQUIRE(last.count == 3);
    REQUIRE(Core::ReadGuestPresents() > last);
    REQUIRE(fresh["times_ns"].size() == 1);
    REQUIRE(fresh["times_ns"].front().get<u64>() >= old["times_ns"].back().get<u64>());
    REQUIRE(ReadFrameHistory({}, {}, fresh["session"].get<u64>()) == fresh);
    REQUIRE_THROWS_AS(ReadFrameHistory(u64{1}, u64{1}, session), std::runtime_error);
}

TEST_CASE("Presents from two threads have their times in order", "[core][nx2_debug_server]") {
    SCOPE_EXIT {
        Core::ResetGuestPresents();
    };
    Core::ResetGuestPresents();
    const auto present = [] {
        for (int i = 0; i < 2000; ++i) {
            Core::RecordGuestPresent();
        }
    };
    std::thread other{present};
    present();
    other.join();
    const auto history = Core::Nx2Debug::ReadFrameHistory({}, {});
    const auto times = history["times_ns"].get<std::vector<u64>>();
    REQUIRE(times.size() == 4000);
    REQUIRE(std::ranges::is_sorted(times));
    REQUIRE(history["truncated"] == false);
}

TEST_CASE("A replay's presents are those from its start up to its end",
          "[core][nx2_debug_server]") {
    auto& count = Core::g_nx2_present_count;
    auto& ring = Core::g_nx2_present_times_ns;
    SCOPE_EXIT {
        Core::ResetGuestPresents();
        for (auto& timestamp : ring) {
            timestamp.store(0);
        }
    };
    Core::ResetGuestPresents();
    const auto before = [](u64 time_ns) { return Core::ReadGuestPresents(time_ns).count; };
    REQUIRE(before(1'000) == 0);
    ring[1] = 1'000;
    ring[2] = 2'000;
    ring[3] = 3'000;
    count = 3;
    REQUIRE(Core::ReadGuestPresents().count == 3);
    // input_replay reports before(start) + 1 to before(end). From 1000 to 3000: presents 1 and 2,
    // as the input is held at its start and no longer at its end.
    REQUIRE(before(1'000) + 1 == 1);
    REQUIRE(before(3'000) == 2);
    // From 2001 to 2999: none, so the last is one below the first.
    REQUIRE(before(2'001) + 1 == 3);
    REQUIRE(before(2'999) == 2);
    // A ring that is exactly full still has every present of the session. One more present and the
    // first one is gone.
    for (u64 present = 1; present <= ring.size(); ++present) {
        ring[present % ring.size()] = present * 1'000;
    }
    count = ring.size();
    REQUIRE(before(1'000) == 0);
    REQUIRE(before(1'001) == 1);
    ring[1] = (ring.size() + 1) * 1'000;
    count = ring.size() + 1;
    REQUIRE(before(2'001) == 2);
    REQUIRE_THROWS_AS(before(2'000), std::runtime_error);
    // The end is found after the ring was filled again, as long as it is still in there.
    for (u64 present = 1; present <= 5000; ++present) {
        ring[present % ring.size()] = present * 1'000;
    }
    count = 5000;
    REQUIRE(before(4'000'000) == 3999);
    REQUIRE(before((5000 - ring.size() + 1) * 1'000 + 1) == 5000 - ring.size() + 1);
    REQUIRE_THROWS_AS(before(1'000), std::runtime_error);
}

TEST_CASE("The first hooked present after a replay's end sees its input released",
          "[core][nx2_debug_server]") {
    // The hook stands in for the npad sync. input_replay waits until it ran for a present above the
    // replay's last one.
    static const auto steps = Core::Nx2Debug::ParseTimedInputSteps(
        json::array({json{{"buttons", {"A"}}, {"seconds", 1}}}));
    static std::chrono::steady_clock::time_point start;
    static std::atomic<u64> synced;
    static std::atomic<u64> session;
    static std::atomic<bool> held;
    SCOPE_EXIT {
        Core::g_nx2_present_hook.store(nullptr);
        Core::ResetGuestPresents();
    };
    Core::ResetGuestPresents();
    synced = 0;
    session = 0;
    held = true;
    Core::RecordGuestPresent();
    // The replay ends after present 1 and not after present 2.
    std::chrono::steady_clock::time_point end;
    u64 end_ns{};
    do {
        end = std::chrono::steady_clock::now();
        end_ns = std::chrono::nanoseconds{end.time_since_epoch()}.count();
    } while (end_ns <= Core::g_nx2_present_times_ns[1].load());
    start = end - steps.back().end;
    Core::RecordGuestPresent();
    const u64 last = Core::ReadGuestPresents(end_ns).count;
    REQUIRE(last == 1);
    REQUIRE(Core::Nx2Debug::TimedInputAt(steps, end - start - 1ns));
    Core::g_nx2_present_hook.store(+[](Core::GuestPresents present) {
        held = Core::Nx2Debug::TimedInputAt(steps, std::chrono::steady_clock::now() - start)
                   .has_value();
        synced = present.count;
        session = present.session;
    });
    // Present 2 came before the hook, so it wrote no release.
    REQUIRE(synced.load() <= last);
    Core::RecordGuestPresent();
    REQUIRE(synced.load() > last);
    REQUIRE(session.load() == Core::ReadGuestPresents().session);
    REQUIRE_FALSE(held.load());
}

TEST_CASE("Debug server requests map to handlers", "[core][nx2_debug_server]") {
    const Handlers handlers = EchoHandlers();
    REQUIRE(json::parse(Core::Nx2Debug::HandleRequest(
                handlers, R"({"id":7,"method":"echo","params":{"a":1}})")) ==
            json{{"id", 7}, {"result", {{"a", 1}}}});
    REQUIRE(json::parse(Core::Nx2Debug::HandleRequest(handlers, R"({"id":"x","method":"echo"})")) ==
            json{{"id", "x"}, {"result", json::object()}});
    REQUIRE(json::parse(Core::Nx2Debug::HandleRequest(handlers, R"({"id":1,"method":"fail"})")) ==
            json{{"id", 1}, {"error", "broken"}});
    const json unknown = json::parse(Core::Nx2Debug::HandleRequest(handlers, R"({"id":2,"method":"nope"})"));
    REQUIRE(unknown["id"] == 2);
    REQUIRE(unknown["error"].get<std::string>().find("unknown method") != std::string::npos);
    const json garbage = json::parse(Core::Nx2Debug::HandleRequest(handlers, "{not json"));
    REQUIRE(garbage["id"].is_null());
    REQUIRE(garbage.contains("error"));
    const json bad_params =
        json::parse(Core::Nx2Debug::HandleRequest(handlers, R"({"id":3,"method":"echo","params":[1]})"));
    REQUIRE(bad_params.contains("error"));
}

TEST_CASE("Debug server shader hashes need all 16 hex digits", "[core][nx2_debug_server]") {
    REQUIRE(Core::Nx2Debug::ParseShaderHash("00000000621c4755") == 0x621c4755);
    REQUIRE(Core::Nx2Debug::ParseShaderHash("3DDFB1D7621C4755") == 0x3ddfb1d7621c4755);
    REQUIRE(Core::Nx2Debug::ParseShaderHash("0x3ddfb1d7621c4755") == 0x3ddfb1d7621c4755);
    for (const char* bad : {"621c4755", "3ddfb1d7", "0x621c4755", "", "0x", "3ddfb1d7621c47551",
                            "3ddfb1d7621c475g", "-ddfb1d7621c4755", " 3ddfb1d7621c475"}) {
        try {
            (void)Core::Nx2Debug::ParseShaderHash(bad);
            FAIL("accepted " << bad);
        } catch (const std::runtime_error& error) {
            REQUIRE(std::string_view{error.what()}.find("16 hex digits") != std::string_view::npos);
        }
    }
}

TEST_CASE("Debug server base64 pads like RFC 4648", "[core][nx2_debug_server]") {
    const auto encode = [](std::string_view text) {
        return Core::Nx2Debug::Base64(
            {reinterpret_cast<const u8*>(text.data()), text.size()});
    };
    REQUIRE(encode("") == "");
    REQUIRE(encode("f") == "Zg==");
    REQUIRE(encode("fo") == "Zm8=");
    REQUIRE(encode("foo") == "Zm9v");
    REQUIRE(encode("foobar") == "Zm9vYmFy");
}

TEST_CASE("Debug server answers over loopback TCP", "[core][nx2_debug_server]") {
    Core::Nx2Debug::Server server{{"127.0.0.1", 0}, EchoHandlers()};
    REQUIRE(server.Port() != 0);
    boost::asio::io_context io;
    boost::asio::ip::tcp::socket socket{io};
    socket.connect({boost::asio::ip::make_address("127.0.0.1"), server.Port()});
    const std::string requests =
        "{\"id\":1,\"method\":\"echo\",\"params\":{\"n\":1}}\n\r\n{\"id\":2,\"method\":\"fail\"}\r\n";
    boost::asio::write(socket, boost::asio::buffer(requests));
    std::string input;
    for (int line = 0; line < 2; ++line) {
        const size_t length = boost::asio::read_until(socket, boost::asio::dynamic_buffer(input), '\n');
        const json response = json::parse(input.substr(0, length - 1));
        input.erase(0, length);
        if (line == 0) {
            REQUIRE(response == json{{"id", 1}, {"result", {{"n", 1}}}});
        } else {
            REQUIRE(response == json{{"id", 2}, {"error", "broken"}});
        }
    }
}

TEST_CASE("Debug control hands captures to the rasterizer once", "[core][nx2_debug_server]") {
    VideoCore::Nx2Debug::BeginSession();
    REQUIRE_FALSE(VideoCore::Nx2Debug::HasRequests());
    VideoCore::Nx2Debug::RequestCapture({.id = 5, .directory = "dir", .sampled = true, .buffers = true});
    REQUIRE(VideoCore::Nx2Debug::HasRequests());
    const auto request = VideoCore::Nx2Debug::TakeCapture();
    REQUIRE(request);
    REQUIRE(request->id == 5);
    REQUIRE(request->sampled);
    REQUIRE(request->buffers);
    REQUIRE_FALSE(VideoCore::Nx2Debug::HasRequests());
    REQUIRE_FALSE(VideoCore::Nx2Debug::TakeCapture());
    REQUIRE_FALSE(VideoCore::Nx2Debug::WaitCapture(5, 1ms));
    std::thread writer{[] { VideoCore::Nx2Debug::FinishCapture(5, {.error = "disk full"}); }};
    const auto result = VideoCore::Nx2Debug::WaitCapture(5, 10s);
    writer.join();
    REQUIRE(result);
    REQUIRE(result->error == "disk full");

    VideoCore::Nx2Debug::RequestCapture({.id = 6, .directory = "dir", .sampled = false, .buffers = false});
    VideoCore::Nx2Debug::CancelCapture(6);
    REQUIRE_FALSE(VideoCore::Nx2Debug::HasRequests());

    // Ending the session wakes a waiter instead of leaving it to its timeout.
    std::thread stopper{[] {
        std::this_thread::sleep_for(20ms);
        VideoCore::Nx2Debug::EndSession();
    }};
    const auto begin = std::chrono::steady_clock::now();
    REQUIRE_FALSE(VideoCore::Nx2Debug::WaitCapture(7, 30s));
    stopper.join();
    REQUIRE(std::chrono::steady_clock::now() - begin < 10s);
}

TEST_CASE("Debug control counts reject generations", "[core][nx2_debug_server]") {
    VideoCore::Nx2Debug::BeginSession();
    REQUIRE_FALSE(VideoCore::Nx2Debug::AnyRejected());
    REQUIRE_FALSE(VideoCore::Nx2Debug::IsRejected(0x1234));
    const std::array<u64, 2> hashes{0x1234, 0x5678};
    const u64 generation = VideoCore::Nx2Debug::SetRejected(hashes, true);
    REQUIRE(VideoCore::Nx2Debug::IsRejected(0x1234));
    REQUIRE(VideoCore::Nx2Debug::SetRejected(hashes, true) == generation);
    REQUIRE_FALSE(VideoCore::Nx2Debug::WaitRejectApplied(generation, 1ms));
    const auto change = VideoCore::Nx2Debug::TakeRejectChange();
    REQUIRE(change);
    REQUIRE_FALSE(VideoCore::Nx2Debug::TakeRejectChange());
    VideoCore::Nx2Debug::NoteRejectApplied(change->generation);
    REQUIRE(VideoCore::Nx2Debug::WaitRejectApplied(generation, 1ms));
    const std::array<u64, 2> both{0x1234, 0x5678};
    VideoCore::Nx2Debug::SetRejected(both, false);
    REQUIRE_FALSE(VideoCore::Nx2Debug::AnyRejected());
    REQUIRE(VideoCore::Nx2Debug::TakeRejectChange()->unrejected);
    VideoCore::Nx2Debug::EndSession();
}

TEST_CASE("Debug memory reads guest pages and names the first unmapped byte", "[core][nx2_debug_server]") {
    GuestPages guest;
    for (u32 i = 0; i < 0x4000; ++i) {
        guest.backing[i] = static_cast<u8>(i * 7 + (i >> 12));
    }
    auto& memory = guest.process.GetMemory();
    std::array<u8, 0x20> out{};
    REQUIRE_FALSE(Core::Nx2Debug::ReadGuestMemory(memory, 0x4ff0, out));
    REQUIRE(std::memcmp(out.data(), guest.backing + 0x1ff0, 0x10) == 0);
    REQUIRE(std::memcmp(out.data() + 0x10, guest.backing, 0x10) == 0);
    REQUIRE_FALSE(Core::Nx2Debug::ReadGuestMemory(memory, 0x7000, out));
    REQUIRE(std::memcmp(out.data(), guest.backing + 0x2000, out.size()) == 0);
    REQUIRE(Core::Nx2Debug::ReadGuestMemory(memory, 0x5ff0, out) == u64{0x6000});
    REQUIRE(Core::Nx2Debug::ReadGuestMemory(memory, 0x6800, out) == u64{0x6800});
    REQUIRE(Core::Nx2Debug::ReadGuestMemory(memory, 0x100000, out) == u64{0x100000});
    // The top 16 bits would alias page 4 through GetPointerSilent's mask.
    REQUIRE(Core::Nx2Debug::ReadGuestMemory(memory, (1ULL << 48) | 0x4000, out) ==
            ((1ULL << 48) | 0x4000));
}

TEST_CASE("Debug memory search spans mapped pages, stops at limits and resumes", "[core][nx2_debug_server]") {
    GuestPages guest;
    constexpr std::array<u8, 5> pattern{0xde, 0xad, 0xbe, 0xef, 0x11};
    const auto plant = [&](u8* host, size_t first, size_t count) {
        std::memcpy(host, pattern.data() + first, count);
    };
    plant(guest.backing + 0x1ffe, 0, 2); // 0x4ffe, continued on page 5
    plant(guest.backing, 2, 3);
    plant(guest.backing + 0x0ffe, 0, 2); // 0x5ffe, cut off by unmapped page 6
    plant(guest.backing + 0x2010, 0, 5); // 0x7010
    plant(guest.backing + 0x3000, 0, 5); // 0x8000
    plant(guest.backing + 0x3100, 0, 5); // 0x8100
    auto& memory = guest.process.GetMemory();
    const auto later = std::chrono::steady_clock::now() + 60s;

    const auto all = Core::Nx2Debug::SearchGuestMemory(memory, pattern, 0x1000, 0x20000, 256, later);
    REQUIRE(all.hits == std::vector<u64>{0x4ffe, 0x7010, 0x8000, 0x8100});
    REQUIRE(all.complete);
    REQUIRE(all.scanned == 0x4000);

    const auto first = Core::Nx2Debug::SearchGuestMemory(memory, pattern, 0x1000, 0x20000, 2, later);
    REQUIRE(first.hits == std::vector<u64>{0x4ffe, 0x7010});
    REQUIRE_FALSE(first.complete);
    REQUIRE(first.next == 0x7011);
    const auto rest = Core::Nx2Debug::SearchGuestMemory(memory, pattern, first.next, 0x20000, 2, later);
    REQUIRE(rest.hits == std::vector<u64>{0x8000, 0x8100});

    const auto inside = Core::Nx2Debug::SearchGuestMemory(memory, pattern, 0x4fff, 0x8004, 256, later);
    REQUIRE(inside.hits == std::vector<u64>{0x7010});

    const auto expired = Core::Nx2Debug::SearchGuestMemory(memory, pattern, 0x4000, 0x9000, 256,
                                                           std::chrono::steady_clock::now());
    REQUIRE(expired.hits.empty());
    REQUIRE_FALSE(expired.complete);
    REQUIRE(expired.next == 0x4000);
}

TEST_CASE("Debug memory patterns are hex byte pairs", "[core][nx2_debug_server]") {
    const std::vector<u8> one{0x00, 0x00, 0x80, 0x3f};
    REQUIRE(Core::Nx2Debug::ParseHexBytes("0000803f") == one);
    REQUIRE(Core::Nx2Debug::ParseHexBytes("0x00 00 80 3F") == one);
    for (const char* bad : {"", "0x", "abc", "zz", "0x-1"}) {
        CAPTURE(bad);
        REQUIRE_THROWS_AS(Core::Nx2Debug::ParseHexBytes(bad), std::runtime_error);
    }
}

TEST_CASE("Debug memory formats as hex, words and floats", "[core][nx2_debug_server]") {
    std::array<u8, 16> bytes{};
    const std::array<float, 4> floats{1.0f, std::numeric_limits<float>::quiet_NaN(),
                                      -std::numeric_limits<float>::infinity(), -2.5f};
    std::memcpy(bytes.data(), floats.data(), bytes.size());
    REQUIRE(Core::Nx2Debug::FormatMemory(std::span{bytes}.first(4), "hex") ==
            json{{"hex", "0000803f"}});
    REQUIRE(Core::Nx2Debug::FormatMemory(bytes, "f32") ==
            json{{"f32", {1.0, "nan", "-inf", -2.5}}});
    REQUIRE(Core::Nx2Debug::FormatMemory(std::span{bytes}.first(4), "u32") ==
            json{{"u32", {0x3f800000u}}});
    REQUIRE(Core::Nx2Debug::FormatMemory(std::span{bytes}.first(8), "u64") ==
            json{{"u64", {"0x7fc000003f800000"}}});
    REQUIRE_THROWS_AS(Core::Nx2Debug::FormatMemory(std::span{bytes}.first(12), "u64"),
                      std::runtime_error);
    REQUIRE_THROWS_AS(Core::Nx2Debug::FormatMemory(bytes, "f16"), std::runtime_error);
}

TEST_CASE("Debug control hands GPU reads to the rasterizer once", "[core][nx2_debug_server]") {
    VideoCore::Nx2Debug::BeginSession();
    VideoCore::Nx2Debug::RequestGpuRead({.id = 3, .gpu_address = 0x1000, .size = 8});
    REQUIRE(VideoCore::Nx2Debug::HasRequests());
    const auto request = VideoCore::Nx2Debug::TakeGpuRead();
    REQUIRE(request);
    REQUIRE(request->gpu_address == 0x1000);
    REQUIRE(request->size == 8);
    REQUIRE_FALSE(VideoCore::Nx2Debug::HasRequests());
    REQUIRE_FALSE(VideoCore::Nx2Debug::TakeGpuRead());
    std::thread rasterizer{[] {
        VideoCore::Nx2Debug::GpuReadResult result{};
        result.bytes = {1, 2, 3};
        result.address_space = 9;
        VideoCore::Nx2Debug::FinishGpuRead(3, std::move(result));
    }};
    const auto result = VideoCore::Nx2Debug::WaitGpuRead(3, 10s);
    rasterizer.join();
    REQUIRE(result);
    REQUIRE(result->bytes == std::vector<u8>{1, 2, 3});
    REQUIRE(result->address_space == 9);

    VideoCore::Nx2Debug::RequestGpuRead({.id = 4, .gpu_address = 0, .size = 4});
    VideoCore::Nx2Debug::CancelGpuRead(4);
    REQUIRE_FALSE(VideoCore::Nx2Debug::HasRequests());
    REQUIRE_FALSE(VideoCore::Nx2Debug::WaitGpuRead(4, 1ms));
    VideoCore::Nx2Debug::EndSession();
}

TEST_CASE("Debug server tells a waiting handler that its client left", "[core][nx2_debug_server]") {
    std::atomic<bool> noticed{};
    Handlers handlers{{"wait", [&noticed](const json&, const ClientGone& client_gone) -> json {
                           const auto deadline = std::chrono::steady_clock::now() + 10s;
                           while (!client_gone()) {
                               if (std::chrono::steady_clock::now() >= deadline) {
                                   return {};
                               }
                               std::this_thread::sleep_for(2ms);
                           }
                           noticed = true;
                           return {};
                       }}};
    Core::Nx2Debug::Server server{{"127.0.0.1", 0}, std::move(handlers)};
    {
        boost::asio::io_context io;
        boost::asio::ip::tcp::socket socket{io};
        socket.connect({boost::asio::ip::make_address("127.0.0.1"), server.Port()});
        boost::asio::write(socket, boost::asio::buffer(std::string{"{\"id\":1,\"method\":\"wait\"}\n"}));
        std::this_thread::sleep_for(50ms);
    }
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!noticed && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(5ms);
    }
    REQUIRE(noticed);
}

TEST_CASE("Debug input steps parse buttons, sticks and frames", "[core][nx2_debug_server]") {
    const auto step = Core::Nx2Debug::ParseInputStep(
        json{{"buttons", {"A", "ZL"}}, {"left_stick", {1.0, -0.5}}, {"frames", 3}});
    REQUIRE(step.frames == 3);
    REQUIRE(step.input.buttons == (Core::HID::NpadButton::A | Core::HID::NpadButton::ZL));
    REQUIRE(step.input.left->x == Core::HID::HID_JOYSTICK_MAX);
    REQUIRE(step.input.left->y == -16384);
    REQUIRE_FALSE(step.input.right);
    const auto idle = Core::Nx2Debug::ParseInputStep(json{{"frames", 1}});
    REQUIRE(idle.input.buttons == Core::HID::NpadButton::None);
    const auto null = Core::Nx2Debug::ParseInputStep(json{{"frames", 1}, {"buttons", nullptr}});
    REQUIRE(null.input.buttons == Core::HID::NpadButton::None);
    for (const json& bad : {json{{"buttons", {"A"}}}, json{{"frames", 0}}, json{{"frames", 36001}},
                            json{{"frames", 1}, {"buttons", {"Home"}}},
                            json{{"frames", 1}, {"buttons", "A"}},
                            json{{"frames", 1}, {"buttons", json::object({{"first", "A"}})}},
                            json{{"frames", 1}, {"stick_l", {0, 0}}},
                            json{{"frames", 1}, {"left_stick", {1.5, 0}}},
                            json{{"frames", 1}, {"right_stick", {0}}}, json::array()}) {
        CAPTURE(bad.dump());
        REQUIRE_THROWS_AS(Core::Nx2Debug::ParseInputStep(bad), std::exception);
    }
}

TEST_CASE("Debug input steps follow the present count exactly", "[core][nx2_debug_server]") {
    std::vector<Core::Nx2Debug::InputStep> steps(3);
    steps[0] = {.input = {.buttons = Core::HID::NpadButton::A, .left = {}, .right = {}}, .frames = 2};
    steps[1] = {.input = {}, .frames = 1};
    steps[2] = {.input = {.buttons = Core::HID::NpadButton::B, .left = {}, .right = {}}, .frames = 1};
    REQUIRE_FALSE(Core::Nx2Debug::InputAt(steps, 10, 9));
    REQUIRE(Core::Nx2Debug::InputAt(steps, 10, 10)->buttons == Core::HID::NpadButton::A);
    REQUIRE(Core::Nx2Debug::InputAt(steps, 10, 11)->buttons == Core::HID::NpadButton::A);
    REQUIRE(Core::Nx2Debug::InputAt(steps, 10, 12)->buttons == Core::HID::NpadButton::None);
    REQUIRE(Core::Nx2Debug::InputAt(steps, 10, 13)->buttons == Core::HID::NpadButton::B);
    REQUIRE_FALSE(Core::Nx2Debug::InputAt(steps, 10, 14));
}

TEST_CASE("Debug replay steps follow the clock", "[core][nx2_debug_server]") {
    const auto steps = Core::Nx2Debug::ParseTimedInputSteps(
        json::array({json{{"buttons", {"A"}}, {"left_stick", {0.0, 1.0}}, {"seconds", 0.5}},
                     json{{"seconds", 0.25}}, json{{"buttons", {"B"}}, {"seconds", 1}}}));
    REQUIRE(steps.size() == 3);
    REQUIRE(steps[0].end == 500ms);
    REQUIRE(steps[1].end == 750ms);
    REQUIRE(steps[2].end == 1750ms);
    REQUIRE(steps[0].input.left->y == Core::HID::HID_JOYSTICK_MAX);
    const auto buttons = [&steps](std::chrono::nanoseconds elapsed) {
        const auto input = Core::Nx2Debug::TimedInputAt(steps, elapsed);
        REQUIRE(input);
        return input->buttons;
    };
    REQUIRE(buttons(0ns) == Core::HID::NpadButton::A);
    REQUIRE(buttons(500ms - 1ns) == Core::HID::NpadButton::A);
    REQUIRE(buttons(500ms) == Core::HID::NpadButton::None);
    REQUIRE(buttons(750ms) == Core::HID::NpadButton::B);
    REQUIRE(buttons(1750ms - 1ns) == Core::HID::NpadButton::B);
    REQUIRE_FALSE(Core::Nx2Debug::TimedInputAt(steps, 1750ms));
    REQUIRE_FALSE(Core::Nx2Debug::TimedInputAt(steps, 1h));
    const auto null = Core::Nx2Debug::ParseTimedInputSteps(
        json::array({json{{"seconds", 1}, {"buttons", nullptr}}}));
    REQUIRE(null.size() == 1);
    REQUIRE(null[0].input.buttons == Core::HID::NpadButton::None);
}

TEST_CASE("Debug replay steps refuse bad input", "[core][nx2_debug_server]") {
    const auto one = [](json step) { return json::array({std::move(step)}); };
    for (const json& bad :
         {json::array(), json::object(), one(json::array()), one(json::object()),
          one(json{{"frames", 1}}), one(json{{"seconds", 0}}), one(json{{"seconds", -1}}),
          one(json{{"seconds", 0.0005}}), one(json{{"seconds", "1"}}),
          one(json{{"seconds", 600.5}}), one(json{{"seconds", 1}, {"buttons", {"Home"}}}),
          one(json{{"seconds", 1}, {"buttons", "A"}}),
          one(json{{"seconds", 1}, {"buttons", json::object({{"first", "A"}})}}),
          one(json{{"seconds", 1}, {"left_stick", {1.5, 0}}}),
          json::array({json{{"seconds", 400}}, json{{"seconds", 400}}})}) {
        CAPTURE(bad.dump());
        REQUIRE_THROWS_AS(Core::Nx2Debug::ParseTimedInputSteps(bad), std::runtime_error);
    }
    json many = json::array();
    for (int step = 0; step < 1000; ++step) {
        many.push_back(json{{"seconds", 0.1}});
    }
    REQUIRE(Core::Nx2Debug::ParseTimedInputSteps(many).size() == 1000);
    many.push_back(json{{"seconds", 0.1}});
    REQUIRE_THROWS_AS(Core::Nx2Debug::ParseTimedInputSteps(many), std::runtime_error);
}

TEST_CASE("Injected input merges buttons and replaces sticks while installed", "[core][nx2_debug_server]") {
    Core::HID::EmulatedController controller{Core::HID::NpadIdType::Player1};
    REQUIRE(controller.GetNpadButtons().raw == Core::HID::NpadButton::None);
    Core::HID::InjectedInput input{.buttons = Core::HID::NpadButton::A | Core::HID::NpadButton::ZR,
                                   .left = Core::HID::AnalogStickState{.x = -30000, .y = 20000},
                                   .right = {}};
    bool active = true;
    controller.SetInputInjector([&]() -> std::optional<Core::HID::InjectedInput> {
        return active ? std::optional{input} : std::nullopt;
    });
    using enum Core::HID::NpadButton;
    REQUIRE(controller.GetNpadButtons().raw == (A | ZR | StickLLeft | StickLUp));
    REQUIRE(controller.GetSticks().left.x == -30000);
    REQUIRE(controller.GetSticks().left.y == 20000);
    REQUIRE(controller.GetSticks().right.x == 0);
    active = false;
    REQUIRE(controller.GetNpadButtons().raw == None);
    active = true;
    controller.SetInputInjector({});
    REQUIRE(controller.GetNpadButtons().raw == None);
    REQUIRE(controller.GetSticks().left.x == 0);
}
