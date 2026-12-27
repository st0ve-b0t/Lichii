// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/ab_switches.h"

using namespace VideoCommon::AbCycle;
using Catch::Approx;

namespace {

u64 Bit(std::string_view name) {
    for (size_t index = 0; index < Vulkan::ab_switches.size(); ++index) {
        if (Vulkan::ab_switches[index].name == name) {
            return u64{1} << index;
        }
    }
    FAIL("no switch " << name);
    return 0;
}

Plan Parse(std::string_view text, u64 base = 0) {
    return ParsePlan(text, Vulkan::ab_switches, Vulkan::ab_launch_only, base);
}

/// Puts the process-wide switches back.
struct RestoreSwitches {
    RestoreSwitches() {
        for (size_t index = 0; index < before.size(); ++index) {
            before[index] = Vulkan::ab_switches[index].get().On();
        }
    }
    ~RestoreSwitches() {
        for (size_t index = 0; index < before.size(); ++index) {
            Vulkan::ab_switches[index].get().Set(before[index]);
        }
    }
    std::array<bool, Vulkan::ab_switches.size()> before{};
};

/// What a draw ends up with on the host.
struct Bound {
    std::array<int, 3> uniforms{};
    u32 stride{};
    bool operator==(const Bound&) const = default;
};

/// The back's and GPURender's halves of an unlent draw as far as the switches go, with the same
/// decisions as BufferCache::BindHostGraphicsUniformBuffers, BufferCacheRuntime::
/// ResolveDeferredUniforms and RasterizerVulkan::UpdateVertexInput, on the real keeps.
struct Machine {
    static constexpr int Garbage = -1;

    /// With EDEN_NX2_GPU_PROFILE both keeps are kept up while the switches are off as well.
    explicit Machine(bool profile_) : profile{profile_} {
        SwitchesFlipped();
    }

    void SwitchesFlipped() {
        track = VideoCommon::BackDrawCosts::BackUniformKeep() || profile;
    }

    void Write(DAddr address, int value) {
        memory[address] = value;
        uniforms.Written(address, address + 0x100);
    }

    void Draw(const std::array<DAddr, 3>& addresses, u32 stride, u64 epoch) {
        Packet packet{.stride = stride, .epoch = epoch};
        for (u32 slot = 0; slot < addresses.size(); ++slot) {
            const DAddr address = addresses[slot];
            if (track && uniforms.Holds(0, slot, address, 0x100) &&
                VideoCommon::BackDrawCosts::BackUniformKeep()) {
                packet.kept[slot] = true;
                continue;
            }
            packet.bytes[slot] = memory[address];
            if (track) {
                uniforms.Copied(0, slot, address, 0x100);
            }
        }
        packets.push_back(packet);
    }

    void Play() {
        for (; !packets.empty(); packets.pop_front()) {
            const Packet& packet = packets.front();
            Bound bound{};
            const bool keep = VideoCommon::BackDrawCosts::BackUniformKeep();
            for (size_t slot = 0; slot < bound.uniforms.size(); ++slot) {
                if (packet.kept[slot]) {
                    bound.uniforms[slot] = keep ? stored[slot] : Garbage;
                    continue;
                }
                bound.uniforms[slot] = packet.bytes[slot];
                if (keep) {
                    stored[slot] = packet.bytes[slot];
                }
            }
            if (packet.epoch != host_epoch) {
                host_epoch = packet.epoch;
                host_stride = 0;
            }
            VideoCommon::VertexInputKey key{};
            key.strides[0] = packet.stride;
            const bool dedup = Vulkan::UnlentInputDedup();
            const bool repeats =
                (dedup || profile) && vertex_input.Holds(key, packet.epoch);
            if (dedup || profile) {
                vertex_input.Record(key, packet.epoch);
            }
            if (!repeats || !dedup) {
                host_stride = packet.stride;
            }
            bound.stride = host_stride;
            draws.push_back(bound);
        }
    }

    struct Packet {
        std::array<bool, 3> kept{};
        std::array<int, 3> bytes{};
        u32 stride{};
        u64 epoch{};
    };

    bool profile;
    bool track{};
    std::map<DAddr, int> memory;
    VideoCommon::DeferredUniformKeep uniforms;
    std::deque<Packet> packets;
    std::array<int, 3> stored{Garbage, Garbage, Garbage};
    VideoCommon::RecordedVertexInput vertex_input;
    u32 host_stride{};
    u64 host_epoch{};
    std::vector<Bound> draws;
};

enum class Flip { Never, Real, WithoutDropping, WithoutPlaying };

/// The same 20000 draws and writes for every `flip`, with the switches flipped every few draws.
std::vector<Bound> RunDraws(Flip flip, bool profile) {
    const RestoreSwitches restore;
    std::mt19937 random{7};
    const auto set = [](u64 on) {
        for (size_t index = 0; index < Vulkan::ab_switches.size(); ++index) {
            Vulkan::ab_switches[index].get().Set(((on >> index) & 1) != 0);
        }
    };
    set(0);
    Machine machine{profile};
    u64 epoch = 1;
    for (int draw = 0; draw < 20000; ++draw) {
        const u32 what = random();
        const u64 on = ((u64{random()} << 32) | random()) & ((u64{1} << Vulkan::ab_switches.size()) - 1);
        if (what % 13 == 0 && flip != Flip::Never) {
            if (flip != Flip::WithoutPlaying) {
                machine.Play();
            }
            if (flip == Flip::WithoutDropping) {
                set(on);
            } else {
                Vulkan::FlipSwitches(Vulkan::ab_switches, on,
                                     {.uniforms = machine.uniforms,
                                      .vertex_input = machine.vertex_input});
            }
            machine.SwitchesFlipped();
        }
        if ((what >> 8) % 5 == 0) {
            machine.Write(((what >> 12) % 6) * 0x100, draw);
        }
        epoch += (what >> 16) % 40 == 0 ? 1 : 0;
        std::array<DAddr, 3> addresses{};
        for (size_t slot = 0; slot < addresses.size(); ++slot) {
            addresses[slot] = ((what >> (20 + slot)) % 2 + slot * 2) * 0x100;
        }
        machine.Draw(addresses, 16 + (what >> 24) % 2, epoch);
        if ((what >> 26) % 4 == 0) {
            machine.Play();
        }
    }
    machine.Play();
    return machine.draws;
}

/// A game that presents at a fixed cost a frame, less what each switch saves.
struct Game {
    explicit Game(std::string_view plan, Options options = {.delay = 5.0, .minutes = 6.0})
        : cycle{Parse(plan), Vulkan::ab_switches, options,
                [this](const std::string& line) { log.push_back(line); }} {}

    void Run(double seconds) {
        for (const double end = now + seconds; now < end;) {
            const double back = 20.0 + drift * now + Noise() - Saved();
            double frame = back + 5.0;
            if ((on & hitching) != 0 && random() % 400 == 0) {
                frame += 150.0;
            }
            now += frame / 1000.0;
            sample.present_ns = static_cast<u64>(now * 1e9) + 1;
            sample.ticks = sample.present_ns * 3;
            sample.idle_ticks += static_cast<u64>(5.0 * 3e6);
            sample.draws += draws;
            ++frames_by_setting[on];
            if (const auto flip = cycle.Frame(sample)) {
                on = *flip;
                ++flips;
                cycle.Flipped();
            }
        }
    }

    /// Close to normal, 1 ms wide, and the same with every standard library.
    [[nodiscard]] double Noise() {
        double sum = -6.0;
        for (int i = 0; i < 12; ++i) {
            sum += static_cast<double>(random()) / 4294967296.0;
        }
        return sum;
    }

    /// Whether a line before the first one with `until` has `text`.
    [[nodiscard]] bool Before(std::string_view until, std::string_view text) const {
        for (const std::string& line : log) {
            if (line.find(until) != std::string::npos) {
                return false;
            }
            if (line.find(text) != std::string::npos) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] double Saved() const {
        double saved = 0.0;
        for (const auto& [bit, ms] : savings) {
            saved += (on & bit) != 0 ? ms : 0.0;
        }
        return saved;
    }

    [[nodiscard]] size_t Lines(std::string_view text) const {
        return static_cast<size_t>(std::ranges::count_if(
            log, [&](const std::string& line) { return line.find(text) != std::string::npos; }));
    }

    /// The last table's line of a setting.
    [[nodiscard]] std::string Row(std::string_view setting) const {
        for (auto line = log.rbegin(); line != log.rend(); ++line) {
            if (line->starts_with(std::string{setting} + " ")) {
                return *line;
            }
        }
        return {};
    }

    std::vector<std::string> log;
    std::mt19937 random{11};
    std::map<u32, double> savings;
    std::map<u32, u64> frames_by_setting;
    u32 hitching{}; ///< switches with a rare long frame
    double drift{};
    double now{1.0};
    u64 draws{2220};
    u64 on{};
    u32 flips{};
    Sample sample{};
    Cycle cycle;
};

} // Anonymous namespace

TEST_CASE("AbCycle: flipping between draws binds what never flipping binds", "[video_core]") {
    for (const bool profile : {false, true}) {
        const auto never = RunDraws(Flip::Never, profile);
        CHECK(RunDraws(Flip::Real, profile) == never);
    }
}

TEST_CASE("AbCycle: a flip that drops nothing or waits for nothing binds something else",
          "[video_core]") {
    // The control of the test above: it sees what FlipSwitches and the lent call around it do.
    // The back's uniform keep is only wrong when it is kept up while the switch is off.
    const auto uniforms_differ = [](const Bound& a, const Bound& b) {
        return a.uniforms != b.uniforms;
    };
    const auto inputs_differ = [](const Bound& a, const Bound& b) { return a.stride != b.stride; };
    const auto count = [](const std::vector<Bound>& a, const std::vector<Bound>& b, auto differ) {
        REQUIRE(a.size() == b.size());
        size_t differences = 0;
        for (size_t index = 0; index < a.size(); ++index) {
            differences += differ(a[index], b[index]) ? 1 : 0;
        }
        return differences;
    };
    CHECK(count(RunDraws(Flip::WithoutDropping, true), RunDraws(Flip::Never, true),
                uniforms_differ) > 0);
    CHECK(count(RunDraws(Flip::WithoutDropping, false), RunDraws(Flip::Never, false),
                inputs_differ) > 0);
    CHECK(count(RunDraws(Flip::WithoutPlaying, false), RunDraws(Flip::Never, false),
                uniforms_differ) > 0);
}

TEST_CASE("AbCycle: a flip sets every switch and ends the keeps", "[video_core]") {
    const RestoreSwitches restore;
    VideoCommon::DeferredUniformKeep uniforms;
    VideoCommon::RecordedVertexInput vertex_input;
    const u64 every = (u64{1} << Vulkan::ab_switches.size()) - 1;
    // None, each alone, all but each, and all: every subset would be millions.
    std::vector<u64> sets{0};
    for (size_t index = 0; index < Vulkan::ab_switches.size(); ++index) {
        sets.push_back(u64{1} << index);
        sets.push_back(every & ~(u64{1} << index));
    }
    sets.push_back(every);
    for (const u64 on : sets) {
        uniforms.Copied(1, 2, 0x1000, 0x100);
        vertex_input.Record({}, 5);
        const u64 syncs = VideoCommon::Nx2FastDraw::SyncSerial();
        Vulkan::FlipSwitches(Vulkan::ab_switches, on,
                             {.uniforms = uniforms, .vertex_input = vertex_input});
        CHECK_FALSE(uniforms.Holds(1, 2, 0x1000, 0x100));
        CHECK_FALSE(vertex_input.Holds({}, 5));
        CHECK(VideoCommon::Nx2FastDraw::SyncSerial() != syncs);
        for (size_t index = 0; index < Vulkan::ab_switches.size(); ++index) {
            CHECK(Vulkan::ab_switches[index].get().On() == (((on >> index) & 1) != 0));
        }
    }
}

TEST_CASE("AbCycle: the plan names switches and leaves out what can't flip", "[video_core]") {
    const u64 zpass = Bit("EDEN_NX2_ZPASS_KEEPS");
    const u64 uniform = Bit("EDEN_NX2_BACK_UNIFORM_KEEP");
    const u64 uploads = Bit("EDEN_NX2_UPLOAD_RUNS");

    const Plan plan = Parse(" ZPASS_KEEPS , both: EDEN_NX2_ZPASS_KEEPS+UPLOAD_RUNS,"
                            "BACK_UNIFORM_KEEP,,SUBMIT_THREAD,NO_SUCH,again:ZPASS_KEEPS");
    REQUIRE(plan.configurations.size() == 4);
    CHECK(plan.configurations[0].name == "off");
    CHECK(plan.configurations[0].on == 0);
    CHECK(plan.configurations[1].name == "ZPASS_KEEPS");
    CHECK(plan.configurations[1].on == zpass);
    CHECK(plan.configurations[2].name == "both");
    CHECK(plan.configurations[2].on == (zpass | uploads));
    CHECK(plan.configurations[3].on == (zpass | uniform));
    CHECK(plan.notes.size() == 4);

    // Flipped, it could leave a channel waiting for good.
    const Plan stream = Parse("ACQUIRE_STREAM");
    CHECK(stream.configurations.size() == 1);
    CHECK(stream.notes.size() == 1);

    // A switch set at launch is on in the baseline, and alone it is no setting of its own.
    const Plan based = Parse("ZPASS_KEEPS,UPLOAD_RUNS", zpass);
    REQUIRE(based.configurations.size() == 2);
    CHECK(based.configurations[0].name == "baseline");
    CHECK(based.configurations[0].on == zpass);
    CHECK(based.configurations[1].on == (zpass | uploads));

    // The default list: "all" has every group before it, and none of the switches
    // measured to help nothing.
    const Plan every = Parse(Vulkan::default_ab_plan);
    CHECK(every.notes.empty());
    REQUIRE(every.configurations.size() == 4);
    const u64 all = every.configurations.back().on;
    CHECK(every.configurations.back().name == "all");
    for (size_t index = 1; index < 3; ++index) {
        CHECK((all & every.configurations[index].on) == every.configurations[index].on);
    }
    for (const char* const name :
         {"EDEN_NX2_KEEP_GPU_PINS", "EDEN_NX2_PIN_BACK_ONLY", "EDEN_NX2_READBACK_EXACT",
          "EDEN_NX2_READBACK_SUBMIT"}) {
        CHECK((all & Bit(name)) == 0);
    }
    // What takes work off GPURender: "all" has every group before it.
    const Plan render = Parse(Vulkan::render_ab_plan);
    CHECK(render.notes.empty());
    REQUIRE(render.configurations.size() == 7);
    u64 groups = 0;
    for (size_t index = 1; index + 1 < render.configurations.size(); ++index) {
        groups |= render.configurations[index].on;
    }
    CHECK(render.configurations.back().on == groups);
    // The next round, on top of a launch that has the first one on: one switch each, then all.
    const Plan next = Parse(Vulkan::render2_ab_plan, groups);
    CHECK(next.notes.empty());
    REQUIRE(next.configurations.size() == 5);
    CHECK(next.configurations[0].on == groups);
    u64 further = groups;
    for (size_t index = 1; index < 4; ++index) {
        const u64 on = next.configurations[index].on;
        CHECK((on & groups) == groups);
        CHECK(std::popcount(on ^ groups) == 1);
        further |= on;
    }
    CHECK(next.configurations.back().on == further);
    // What lands releases sooner: one switch.
    const Plan shorter = Parse(Vulkan::short_ab_plan);
    CHECK(shorter.notes.empty());
    REQUIRE(shorter.configurations.size() == 2);
    CHECK(shorter.configurations[1].on == Bit("EDEN_NX2_LATE_CLEANUP"));
    // What makes a draw cheaper on GPUBack: one switch each, then all.
    const Plan draw = Parse(Vulkan::draw_ab_plan, groups);
    CHECK(draw.notes.empty());
    REQUIRE(draw.configurations.size() == 5);
    for (size_t index = 1; index < 4; ++index) {
        CHECK(std::popcount(draw.configurations[index].on ^ groups) == 1);
    }
    CHECK(draw.configurations.back().on ==
          (groups | Bit("EDEN_NX2_BANK_GUARD") | Bit("EDEN_NX2_HANDLE_PLANS") |
           Bit("EDEN_NX2_BACK_PREFETCH")));
    // What lets a channel whose semaphore landed go on sooner: one switch.
    const Plan resume = Parse(Vulkan::resume_ab_plan, groups);
    CHECK(resume.notes.empty());
    REQUIRE(resume.configurations.size() == 2);
    CHECK(resume.configurations[1].on == (groups | Bit("EDEN_NX2_VALVE_YIELD")));
    // What takes work off the host GPU: "batch" is every switch.
    const Plan gpu = Parse(Vulkan::gpu_ab_plan);
    CHECK(gpu.notes.empty());
    REQUIRE(gpu.configurations.size() == 3);
    CHECK(gpu.configurations[1].on == Bit("EDEN_NX2_MESH_HOIST"));
    CHECK(gpu.configurations[2].on ==
          (Bit("EDEN_NX2_MESH_HOIST") | Bit("EDEN_NX2_MESH_BATCH")));
    const Plan joined = Parse(Vulkan::groups_ab_plan, groups);
    CHECK(joined.notes.empty());
    REQUIRE(joined.configurations.size() == 2);
    CHECK(joined.configurations[0].on == groups);
    CHECK(joined.configurations[1].on == (groups | Bit("EDEN_NX2_DRAW_GROUPS")));
    CHECK(Parse("pins-back: PIN_BACK_ONLY, readback: READBACK_EXACT + READBACK_SUBMIT")
              .configurations.size() == 3);
}

TEST_CASE("AbCycle: every third slice is the baseline and rounds are complete", "[video_core]") {
    Schedule schedule{8};
    Schedule twin{8};
    std::vector<size_t> others;
    for (int slice = 0; slice < 21 * 5; ++slice) {
        const size_t next = schedule.Next();
        CHECK(next == twin.Next());
        if (slice % 3 == 0) {
            CHECK(next == 0);
        } else {
            others.push_back(next);
        }
    }
    std::vector<std::vector<size_t>> rounds;
    for (size_t begin = 0; begin < others.size(); begin += 7) {
        rounds.emplace_back(others.begin() + begin, others.begin() + begin + 7);
        auto sorted = rounds.back();
        std::ranges::sort(sorted);
        CHECK(sorted == std::vector<size_t>{1, 2, 3, 4, 5, 6, 7});
    }
    CHECK(rounds[0] != rounds[1]);

    // A slice that did not count comes again once, behind a baseline.
    CHECK(schedule.Next() == 0);
    const size_t lost = schedule.Next();
    schedule.Again(lost);
    CHECK(schedule.Next() == 0);
    CHECK(schedule.Next() == lost);
    schedule.Again(lost);
    CHECK(schedule.Next() == 0);
    CHECK(schedule.Next() != lost);
}

TEST_CASE("AbCycle: Student's t", "[video_core]") {
    CHECK(StudentT(0.05, 1) == Approx(12.7062).epsilon(1e-4));
    CHECK(StudentT(0.05, 7) == Approx(2.36462).epsilon(1e-4));
    CHECK(StudentT(0.01, 30) == Approx(2.75).epsilon(1e-4));
    CHECK(StudentP(2.0, 10) == Approx(0.0733880).epsilon(1e-4));
    CHECK(StudentP(0.0, 5) == Approx(1.0));
    CHECK(StudentP(-2.0, 10) == Approx(StudentP(2.0, 10)));

    // Fewer than five: nothing to cut.
    const std::array differences{-1.0, -2.0, -3.0, -2.0};
    const Difference difference = TrimmedDifference(differences);
    CHECK(difference.pairs == 4);
    CHECK(difference.mean == Approx(-2.0));
    // sd 0.8165, error 0.40825, t(3) 3.18245
    CHECK(difference.half95 == Approx(1.29923).epsilon(1e-4));
    CHECK(difference.p == Approx(0.0163).epsilon(0.01));
    CHECK(std::isinf(TrimmedDifference(std::array{1.0}).half95));
}

TEST_CASE("AbCycle: a slow moment does not decide a trimmed difference", "[video_core]") {
    std::vector<double> differences{-0.6, -0.4, -0.5, -0.7, -0.3, -0.5, -0.6, -0.4, -0.5, -0.5};
    const Difference calm = TrimmedDifference(differences);
    CHECK(calm.mean == Approx(-0.5));
    // Winsorized: three of -0.6, four of -0.5 and three of -0.4, so a squared sum of 0.06.
    // sqrt(0.06 / 9 * 10) / 6 = 0.04303, t(5) 2.57058
    CHECK(calm.half95 == Approx(0.11062).epsilon(1e-3));
    differences[3] = 12.0;
    const Difference slow = TrimmedDifference(differences);
    CHECK(slow.mean == Approx(-0.46667).epsilon(1e-3));
    CHECK(slow.p < 0.01);
    CHECK(slow.plain > 0.0);
}

TEST_CASE("AbCycle: pairs cancel a drift and spoiled slices don't count", "[video_core]") {
    const auto slice = [](size_t configuration, double at, double ms, double draws = 2220.0) {
        return Slice{.configuration = configuration,
                     .start = at,
                     .end = at + 4.0,
                     .draws = draws,
                     .busy_ms = ms - 5.0,
                     .idle_ms = 5.0,
                     .frame_ms = std::vector<float>(100, static_cast<float>(ms))};
    };
    // 0.1 ms slower every second, setting 1 saves 0.5 ms.
    std::vector<Slice> slices;
    for (int index = 0; index < 30; ++index) {
        const double at = index * 5.0;
        const size_t configuration = index % 3 == 0 ? 0 : 1;
        slices.push_back(slice(configuration, at, 25.0 + 0.1 * at - (configuration ? 0.5 : 0.0)));
    }
    // The last two have no baseline slice after them and are not compared.
    slices[4] = slice(1, 20.0, 40.0, 1500.0); // looked elsewhere
    CheckScenes(slices);
    CHECK(slices[4].spoiled == Spoiled::Scene);
    CHECK(std::ranges::count(slices, Spoiled::No, &Slice::spoiled) == 29);
    const auto results = Analyse(slices, 2, 24.0);
    REQUIRE(results[1].frame);
    CHECK(results[1].spoiled == 1);
    // 9 gaps between baseline slices, each with one or two slices of the setting.
    CHECK(results[1].frame->pairs == 9);
    CHECK(results[1].frame->mean == Approx(-0.5).epsilon(1e-3));
    CHECK(results[1].frame->half95 < 0.001);
    CHECK(results[1].busy->mean == Approx(-0.5).epsilon(1e-3));

    // A usual spread in draws is not a changed view.
    for (size_t index = 0; index < slices.size(); ++index) {
        slices[index].spoiled = Spoiled::No;
        slices[index].draws = 2220.0 + (index % 2 == 0 ? 60.0 : -60.0);
    }
    CheckScenes(slices);
    CHECK(std::ranges::count(slices, Spoiled::No, &Slice::spoiled) == 30);
}

TEST_CASE("AbCycle: hitches, pauses and a camera that moved and came back", "[video_core]") {
    const std::array even{2220.0, 2230.0, 2190.0, 2240.0};
    Slice slice{.draws = 2220.0, .frame_ms = std::vector<float>(100, 25.0f)};
    CheckSlice(slice, even);
    CHECK(slice.spoiled == Spoiled::No);
    const std::array moved{2220.0, 1700.0, 2700.0, 2260.0};
    CheckSlice(slice, moved);
    CHECK(slice.spoiled == Spoiled::Scene);

    slice = {.draws = 2220.0, .frame_ms = std::vector<float>(100, 25.0f)};
    slice.frame_ms[50] = 90.0f; // an ordinary stutter counts
    CheckSlice(slice, even);
    CHECK(slice.spoiled == Spoiled::No);
    slice.frame_ms[50] = 400.0f;
    CheckSlice(slice, even);
    CHECK(slice.spoiled == Spoiled::Hitch);
    CHECK(slice.hitch_ms == Approx(375.0));
    // Loading while walking is no setting's hitch.
    slice.spoiled = Spoiled::No;
    CheckSlice(slice, moved);
    CHECK(slice.spoiled == Spoiled::Scene);

    slice = {.draws = 2220.0, .frame_ms = std::vector<float>(3, 25.0f)};
    CheckSlice(slice, even);
    CHECK(slice.spoiled == Spoiled::Short);
}

TEST_CASE("AbCycle: a run finds what saves time and what doesn't", "[video_core]") {
    Game game{Vulkan::default_ab_plan};
    game.drift = 0.002; // 2 ms slower after 1000 s
    game.savings = {{Bit("EDEN_NX2_UPLOAD_RUNS"), 1.0}, {Bit("EDEN_NX2_UNLENT_INPUT_DEDUP"), -1.0}};
    game.Run(600.0);
    CHECK(game.Lines("STARTED") == 1);
    CHECK(game.Lines("FINISHED") == 1);
    // Verdicts only at the end.
    CHECK_FALSE(game.Before("FINISHED", "FASTER"));
    CHECK_FALSE(game.Before("FINISHED", "SLOWER"));
    CHECK_FALSE(game.Before("FINISHED", "no clear difference"));
    CHECK(game.Before("FINISHED", "no verdict yet"));
    game.cycle.Report("RESULTS at the end", true);
    CHECK(game.Lines("RESULTS so far") >= 4);
    CHECK(game.Lines("Slices (") >= 6);
    CHECK(game.Row("work").find("FASTER") != std::string::npos);
    CHECK(game.Row("draws").find("SLOWER") != std::string::npos);
    // A "probably" comes up by chance now and then, a plain verdict hardly ever.
    CHECK(game.Row("off").find("compared with") != std::string::npos);
    // Every setting got its turn, for about as long.
    CHECK(game.frames_by_setting.size() == 4);
}

TEST_CASE("AbCycle: it waits for the spot and starts over in another", "[video_core]") {
    Game game{"UPLOAD_RUNS,UNLENT_DYNAMIC_SKIP"};
    // A menu: steady, but next to no draws.
    game.draws = 40;
    game.Run(30.0);
    CHECK(game.Lines("STARTED") == 0);
    CHECK(game.flips == 0);
    game.draws = 2220;
    game.Run(60.0);
    CHECK(game.Lines("STARTED") == 1);
    // The camera turned away and back: every switch off meanwhile, then on in the same results.
    game.draws = 3300;
    game.Run(8.0);
    CHECK(game.Lines("PAUSED") == 1);
    CHECK(game.on == 0);
    game.draws = 2220;
    game.Run(60.0);
    CHECK(game.Lines("STARTED") == 2);
    CHECK(game.Lines("starting over") == 0);
    // Another place for good.
    game.draws = 1500;
    game.Run(60.0);
    CHECK(game.Lines("starting over") == 1);
    CHECK(game.Lines("RESULTS of the place before") == 1);
    game.cycle.Report("RESULTS at the end", true);
    CHECK(game.Row("UPLOAD_RUNS").find("slices") == std::string::npos);
    CHECK(game.Lines("END of results") >= 2);
}

TEST_CASE("AbCycle: a setting that stutters is not called faster", "[video_core]") {
    Game game{"UPLOAD_RUNS,UNLENT_DYNAMIC_SKIP"};
    const u64 uploads = Bit("EDEN_NX2_UPLOAD_RUNS");
    game.savings = {{uploads, 0.4}, {Bit("EDEN_NX2_UNLENT_DYNAMIC_SKIP"), 0.4}};
    game.hitching = uploads;
    game.Run(420.0);
    game.cycle.Report("RESULTS at the end", true);
    CHECK(game.Row("UPLOAD_RUNS").find("stuttered more") != std::string::npos);
    CHECK(game.Row("UPLOAD_RUNS").find("FASTER") == std::string::npos);
    CHECK(game.Row("UNLENT_DYNAMIC_SKIP").find("| FASTER") != std::string::npos);
}

TEST_CASE("AbCycle: pairs that share a baseline slice are not independent", "[video_core]") {
    const auto slice = [](size_t configuration, double at) {
        return Slice{.configuration = configuration,
                     .start = at,
                     .end = at + 4.0,
                     .draws = 2220.0,
                     .frame_ms = std::vector<float>(
                         100, 25.0f + static_cast<float>(static_cast<int>(at * 7.0) % 11) * 0.1f)};
    };
    // B 1 1 B 1 1 ... : pairs of two slices and half of each neighbour, so a variance of 1/2 + 1/2
    // each and 1/4 in common with the next.
    std::vector<Slice> slices;
    for (int index = 0; index < 31; ++index) {
        slices.push_back(slice(index % 3 == 0 ? 0 : 1, index * 5.0));
    }
    const auto results = Analyse(slices, 2, 24.0);
    REQUIRE(results[1].frame);
    REQUIRE(results[1].frame->pairs == 10);
    std::vector<double> differences;
    for (size_t at = 0; at + 3 < slices.size(); at += 3) {
        differences.push_back((slices[at + 1].MeanMs() + slices[at + 2].MeanMs()) / 2.0 -
                              (slices[at].MeanMs() + slices[at + 3].MeanMs()) / 2.0);
    }
    const Difference expected = TrimmedDifference(differences, 1.0 + 2.0 * 9 * 0.25 / 10);
    CHECK(results[1].frame->mean == Approx(expected.mean));
    CHECK(results[1].frame->half95 == Approx(expected.half95));
    CHECK(expected.half95 > TrimmedDifference(differences).half95);
}

namespace {

/// What a keeper sees that puts the masks in place 0.3 s after a flip.
struct FakePins {
    static inline Placement seen{};
    static inline bool pinned{};
    static inline double flipped{};

    static void Check(double now, bool asked) {
        if (asked != pinned && now - flipped > 0.3) {
            pinned = asked;
        }
        ++seen.checks;
        seen.off += pinned ? 0 : 1;
        ++seen.running;
        seen.shared += pinned ? 0 : seen.checks % 4 == 0;
    }
};

} // Anonymous namespace

TEST_CASE("AbCycle: slices differ in length", "[video_core]") {
    Schedule schedule{5};
    double sum = 0.0;
    double low = 2.0;
    double high = 0.0;
    for (int slice = 0; slice < 1000; ++slice) {
        const double length = schedule.Length();
        sum += length;
        low = std::min(low, length);
        high = std::max(high, length);
    }
    CHECK(low >= 0.75);
    CHECK(low < 0.8);
    CHECK(high <= 1.25);
    CHECK(high > 1.2);
    CHECK(sum / 1000.0 == Approx(1.0).epsilon(0.02));
}

TEST_CASE("AbCycle: closing the game does not count", "[video_core]") {
    const auto count = [](const Game& game) {
        const auto line = std::ranges::find_if(game.log.rbegin(), game.log.rend(), [](const auto& text) {
            return text.find("slices count") != std::string::npos;
        });
        REQUIRE(line != game.log.rend());
        return std::stoi(*line);
    };
    SECTION("Before the test is done, the last 15 seconds") {
        Game game{"UPLOAD_RUNS"};
        game.Run(120.0);
        game.cycle.Report("RESULTS so far", false);
        const int before = count(game);
        const std::string row = game.Row("UPLOAD_RUNS");
        game.drift = 0.2; // the menu: 26 ms slower
        game.Run(10.0);
        game.cycle.Close();
        CHECK(game.Lines("RESULTS at the end") == 1);
        CHECK(count(game) < before);
        CHECK(count(game) > before - 6);
    }
    SECTION("Once it is done, nothing since then") {
        Game game{"UPLOAD_RUNS", {.delay = 5.0, .minutes = 2.0}};
        while (game.Lines("FINISHED") == 0) {
            game.Run(1.0);
        }
        const int finished = count(game);
        const std::string row = game.Row("UPLOAD_RUNS");
        game.drift = 0.2;
        game.Run(20.0);
        game.cycle.Close();
        CHECK(count(game) == finished);
        CHECK(game.Row("UPLOAD_RUNS") == row);
    }
    SECTION("...unless it went on for a while") {
        Game game{"UPLOAD_RUNS", {.delay = 5.0, .minutes = 2.0}};
        while (game.Lines("FINISHED") == 0) {
            game.Run(1.0);
        }
        const int finished = count(game);
        game.Run(120.0);
        game.cycle.Close();
        CHECK(count(game) > finished + 40);
    }
}

TEST_CASE("AbCycle: where the back ran is counted by setting, without the warm-up",
          "[video_core]") {
    std::vector<std::string> log;
    Cycle cycle{Parse("pins:KEEP_GPU_PINS"), Vulkan::ab_switches, {.delay = 0.0, .minutes = 2.0},
                [&](const std::string& line) { log.push_back(line); }, [] { return FakePins::seen; }};
    CHECK(cycle.Uses("EDEN_NX2_KEEP_GPU_PINS"));
    CHECK_FALSE(cycle.Uses("EDEN_NX2_UPLOAD_RUNS"));
    bool asked = false;
    Sample sample{};
    for (int frame = 0; frame < 6000; ++frame) {
        const double now = 1.0 + frame * 0.025;
        sample.present_ns = static_cast<u64>(now * 1e9);
        sample.ticks = sample.present_ns;
        sample.draws += 2220;
        if (frame % 4 == 0) {
            FakePins::Check(now, asked);
        }
        if (const auto on = cycle.Frame(sample)) {
            asked = *on != 0;
            FakePins::flipped = now;
            cycle.Flipped();
        }
    }
    const auto line = std::ranges::find_if(
        log, [](const std::string& text) { return text.starts_with("GPUBack not held"); });
    REQUIRE(line != log.end());
    CHECK(line->find("off 100% / 2") != std::string::npos);
    CHECK(line->find("pins 0% / 0%") != std::string::npos);
}

TEST_CASE("AbCycle: the end of a cycle puts the switches back", "[video_core]") {
    const RestoreSwitches restore;
    const u64 base = Bit("EDEN_NX2_UPLOAD_RUNS");
    {
        const Cycle cycle{Parse("ZPASS_KEEPS", base), Vulkan::ab_switches, {},
                          [](const std::string&) {}};
        for (const Switch& entry : Vulkan::ab_switches) {
            entry.get().Set(true);
        }
    }
    for (size_t index = 0; index < Vulkan::ab_switches.size(); ++index) {
        CHECK(Vulkan::ab_switches[index].get().On() == (((base >> index) & 1) != 0));
    }
}
