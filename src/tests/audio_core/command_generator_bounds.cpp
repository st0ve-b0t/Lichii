// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "audio_core/common/audio_renderer_parameter.h"
#include "audio_core/common/workbuffer_allocator.h"
#include "audio_core/renderer/behavior/behavior_info.h"
#include "audio_core/renderer/command/command_buffer.h"
#include "audio_core/renderer/command/command_generator.h"
#include "audio_core/renderer/command/command_list_header.h"
#include "audio_core/renderer/command/command_processing_time_estimator.h"
#include "audio_core/renderer/effect/effect_context.h"
#include "audio_core/renderer/memory/memory_pool_info.h"
#include "audio_core/renderer/mix/mix_context.h"
#include "audio_core/renderer/sink/sink_context.h"
#include "audio_core/renderer/splitter/splitter_context.h"
#include "audio_core/renderer/voice/voice_context.h"
#include "audio_core/renderer/voice/voice_info.h"
#include "audio_core/renderer/voice/voice_state.h"

namespace AudioCore::Renderer {
namespace {

constexpr s32 MixCount = 2;
// Mixes the context isn't told about on both sides, so an id out of range finds one and shows up
// as a command.
constexpr s32 Spare = 2;

struct Generator {
    Generator() {
        behavior.SetUserLibRevision(7);
        mixes.reserve(MixCount + 2 * Spare);
        for (s32 i = 0; i < MixCount + 2 * Spare; ++i) {
            auto& mix = mixes.emplace_back(std::span<s32>{}, 0, behavior);
            mix.buffer_count = 1;
        }
        mix_context.Initialize(sorted, std::span{mixes}.subspan(Spare, MixCount), MixCount, {}, 0,
                               node_states, node_states.size(), edges, edges.size());

        AudioRendererParameterInternal params{};
        params.splitter_infos = 1;
        params.splitter_destinations = 1;
        REQUIRE(splitters.Initialize(behavior, params, allocator));
        splitters.GetInfo(0).SetDestinations(&splitters.GetData(0));
        splitters.GetInfo(0).SetDestinationCount(1);

        commands.command_list = command_list;
        commands.time_estimator = &time_estimator;
        commands.memory_pool = &memory_pool;
        render_context.behavior = &behavior;
        render_context.depop_buffer = depop_buffer;
    }

    void SetDestination(s32 mix_id) {
        SplitterDestinationData::InParameter params{};
        params.magic = GetSplitterSendDataMagic();
        params.mix_volumes.fill(1.0f);
        params.mix_id = static_cast<u32>(mix_id);
        params.in_use = true;
        splitters.GetData(0).Update(params);
    }

    template <typename Func>
    u32 Count(Func&& generate) {
        CommandGenerator generator{commands,       list_header,  render_context,
                                   voices,         mix_context,  effects,
                                   sinks,          splitters,    nullptr};
        const u32 before = commands.count;
        generate(generator);
        return commands.count - before;
    }

    u32 VoiceCommands(s32 mix_id, s32 splitter_id) {
        VoiceInfo voice{};
        voice.mix_id = static_cast<u32>(mix_id);
        voice.splitter_id = splitter_id;
        voice.was_playing = true;
        voice.channel_count = 1;
        const VoiceState state{};
        return Count([&](auto& generator) { generator.GenerateDataSourceCommand(voice, state, 0); });
    }

    u32 MixCommands(s32 mix_id, s32 splitter_id) {
        MixInfo mix{{}, 0, behavior};
        mix.volume = 1.0f;
        mix.buffer_count = 1;
        mix.mix_volumes[0].fill(1.0f);
        mix.dst_mix_id = mix_id;
        mix.dst_splitter_id = splitter_id;
        return Count([&](auto& generator) { generator.GenerateMixCommands(mix); });
    }

    BehaviorInfo behavior;
    std::vector<MixInfo> mixes;
    std::array<MixInfo*, MixCount> sorted{};
    std::array<u8, 0x100> node_states{};
    std::array<u8, 0x100> edges{};
    MixContext mix_context;
    alignas(0x40) std::array<u8, 0x2000> workbuffer{};
    WorkbufferAllocator allocator{workbuffer, workbuffer.size()};
    SplitterContext splitters;
    alignas(0x40) std::array<u8, 0x2000> command_list{};
    CommandProcessingTimeEstimatorVersion1 time_estimator{240, 2};
    MemoryPoolInfo memory_pool;
    CommandBuffer commands;
    CommandListHeader list_header{};
    std::array<s32, 0x40> depop_buffer{};
    AudioRendererSystemContext render_context{};
    VoiceContext voices;
    EffectContext effects;
    SinkContext sinks;
};

} // namespace

TEST_CASE("Audio commands are made for the mixes and splitters that exist",
          "[audio_core][command_generator]") {
    Generator generator;

    SECTION("mix ids in range") {
        const s32 mix_id = GENERATE(0, MixCount - 1);
        generator.SetDestination(mix_id);
        CHECK(generator.VoiceCommands(mix_id, UnusedSplitterId) == 1);
        CHECK(generator.VoiceCommands(UnusedMixId, 0) == 1);
        CHECK(generator.MixCommands(mix_id, UnusedSplitterId) == 1);
        CHECK(generator.MixCommands(UnusedMixId, 0) == 1);
    }
    SECTION("mix ids out of range") {
        const s32 mix_id = GENERATE(-2, -1, MixCount, MixCount + 1);
        INFO("mix id " << mix_id);
        generator.SetDestination(mix_id);
        CHECK(generator.VoiceCommands(mix_id, UnusedSplitterId) == 0);
        CHECK(generator.VoiceCommands(UnusedMixId, 0) == 0);
        CHECK(generator.MixCommands(mix_id, UnusedSplitterId) == 0);
        CHECK(generator.MixCommands(UnusedMixId, 0) == 0);
    }
    SECTION("no destination") {
        CHECK(generator.VoiceCommands(UnusedMixId, UnusedSplitterId) == 0);
        CHECK(generator.MixCommands(UnusedMixId, UnusedSplitterId) == 0);
    }
    SECTION("splitter ids out of range") {
        const s32 splitter_id = GENERATE(-0x1000000, 1, 0x1000000);
        generator.SetDestination(0);
        CHECK(generator.VoiceCommands(UnusedMixId, splitter_id) == 0);
        CHECK(generator.MixCommands(UnusedMixId, splitter_id) == 0);
    }
}

} // namespace AudioCore::Renderer
