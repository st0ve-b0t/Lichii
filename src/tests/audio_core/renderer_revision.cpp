// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <span>
#include <utility>
#include <vector>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include "audio_core/adsp/apps/audio_renderer/command_list_processor.h"
#include "audio_core/common/audio_renderer_parameter.h"
#include "audio_core/common/feature_support.h"
#include "audio_core/renderer/behavior/behavior_info.h"
#include "audio_core/renderer/behavior/info_updater.h"
#include "audio_core/renderer/command/command_buffer.h"
#include "audio_core/renderer/command/command_generator.h"
#include "audio_core/renderer/command/command_list_header.h"
#include "audio_core/renderer/command/command_processing_time_estimator.h"
#include "audio_core/renderer/effect/effect_context.h"
#include "audio_core/renderer/mix/mix_context.h"
#include "audio_core/renderer/sink/sink_context.h"
#include "audio_core/renderer/splitter/splitter_context.h"
#include "audio_core/renderer/system.h"
#include "audio_core/renderer/voice/voice_context.h"

namespace {
using namespace AudioCore;
using namespace AudioCore::Renderer;

constexpr u32 SampleCount = 240;
constexpr u32 VoiceCount = 2;
constexpr s16 MixBufferCount = 2;
constexpr s32 InputLevel = 1 << 16;

constexpr u32 Switch1Revision(u32 number) {
    return EncodeRevision(number, false);
}

constexpr u32 Switch2Revision(u32 number) {
    return EncodeRevision(number, true);
}

struct Filter {
    bool enabled{};
    std::array<f32, 3> b{};
    std::array<f32, 2> a{};
};

/// What a program sends for one stereo voice. The fade fields are written for every revision, as
/// older ones must not react to them.
struct Voice {
    u32 id{};
    bool is_new{};
    std::array<Filter, 2> filters{};
    bool fade_enabled{};
    u8 fade_curve{};
};

/// Sends voice updates through InfoUpdater, turns them into a command list and runs the filters of
/// that list on a constant signal.
struct VoiceRenderer {
    explicit VoiceRenderer(u32 revision_) : revision{revision_} {
        behavior.SetUserLibRevision(revision);
        for (u32 i = 0; i < VoiceCount * 2; i++) {
            channel_resources[i].in_use = true;
            channel_resources[i].mix_volumes[0] = 1.0f;
        }
        voice_context.Initialize(sorted_voices, voices, channel_resources, cpu_states, dsp_states,
                                 VoiceCount);
        mixes[0].in_use = true;
        mixes[0].buffer_count = MixBufferCount;
        mix_context.Initialize(sorted_mixes, mixes, 1, {}, 0, {}, 0, {}, 0);
        pool.SetCpuAddress(reinterpret_cast<CpuAddr>(this), sizeof(*this));
        pool.SetDspAddress(reinterpret_cast<CpuAddr>(this));
    }

    static void WriteVoice(std::span<u8> record, u32 number, const Voice& voice) {
        const auto put{[&](size_t offset, auto value) {
            std::memcpy(record.data() + offset, &value, sizeof(value));
        }};
        // From revision 15 on, the float filters move everything behind them by 0x18 bytes.
        const bool float_filters{number >= 15};
        const size_t moved{float_filters ? 0x18u : 0u};
        put(0x00, voice.id);
        put(0x08, voice.is_new);
        put(0x09, true);
        put(0x0A, PlayState::Started);
        put(0x0B, SampleFormat::PcmInt16);
        put(0x0C, u32{48000});
        put(0x18, u32{2});
        put(0x1C, 1.0f);
        put(0x20, 1.0f);
        for (size_t i = 0; i < voice.filters.size(); i++) {
            const Filter& filter{voice.filters[i]};
            const size_t base{0x24 + i * (float_filters ? 0x18 : 0xC)};
            put(base, filter.enabled);
            if (float_filters) {
                put(base + 0x04, filter.b);
                put(base + 0x10, filter.a);
            } else {
                for (size_t j = 0; j < 3; j++) {
                    put(base + 0x02 + j * 2, static_cast<s16>(filter.b[j] * 16384.0f));
                }
                for (size_t j = 0; j < 2; j++) {
                    put(base + 0x08 + j * 2, static_cast<s16>(filter.a[j] * 16384.0f));
                }
            }
        }
        put(0x3C + moved, u32{1});
        put(0x58 + moved, u32{0});
        put(0x5C + moved, UnusedSplitterId);
        for (size_t i = 0; i < MaxWaveBuffers; i++) {
            put(0x60 + moved + i * 0x38 + 0x1A, true);
        }
        put(0x140 + moved, voice.id * 2);
        put(0x144 + moved, voice.id * 2 + 1);
        put(0x15C + moved, static_cast<u8>(voice.fade_enabled ? 0b100 : 0));
        put(0x15F + moved, voice.fade_curve);
    }

    Result Update(std::span<const Voice> updates) {
        const u32 number{GetRevisionNum(revision)};
        const u32 stride{number >= 15 ? 0x188u : 0x170u};
        const u32 voices_size{stride * VoiceCount};
        update_in.fill(0);
        update_out.fill(0);
        std::memcpy(update_in.data() + 0x0C, &voices_size, sizeof(voices_size));
        for (size_t i = 0; i < updates.size(); i++) {
            WriteVoice(std::span{update_in}.subspan(0x40 + i * stride, stride), number, updates[i]);
        }
        InfoUpdater updater{std::span{update_in}.first(0x40 + voices_size),
                            std::span{update_out}.first(0x40 + VoiceCount * 0x10), nullptr,
                            behavior};
        return updater.UpdateVoices(voice_context, {}, 0);
    }

    /// Generates one frame and returns the filter commands in it.
    std::vector<CommandId> RenderFrame() {
        command_list.fill(0);
        auto& header{*std::construct_at(reinterpret_cast<CommandListHeader*>(command_list.data()))};
        AudioRendererSystemContext context{
            .session_id{0},
            .channels{2},
            .mix_buffer_count{MixBufferCount},
            .behavior{&behavior},
            .depop_buffer{depop},
            .upsampler_manager{nullptr},
            .memory_pool_info{&pool},
        };
        commands = CommandBuffer{
            .command_list{command_list},
            .size{sizeof(CommandListHeader)},
            .count{0},
            .estimated_process_time{0},
            .memory_pool{&pool},
            .time_estimator{&estimator},
            .behavior{&behavior},
        };
        CommandGenerator generator{commands, header, context,   voice_context, mix_context,
                                   effects,  sinks,  splitters, nullptr};
        for (auto& voice : voices) {
            // A voice only plays with a wave buffer.
            voice.wavebuffers[0].sent_to_DSP = false;
            if (voice.in_use && voice.UpdateForCommandGeneration(voice_context)) {
                generator.GenerateVoiceCommand(voice);
            }
        }

        mix_buffers.fill(InputLevel);
        ::AudioCore::ADSP::AudioRenderer::CommandListProcessor processor{};
        processor.sample_count = SampleCount;
        processor.mix_buffers = mix_buffers;

        std::vector<CommandId> filters{};
        size_t offset{sizeof(CommandListHeader)};
        for (u32 i = 0; i < commands.count; i++) {
            auto& command{*reinterpret_cast<ICommand*>(&command_list[offset])};
            offset += static_cast<size_t>(command.size);
            if (command.type == CommandId::BiquadFilter ||
                command.type == CommandId::MultiTapBiquadFilter ||
                command.type == CommandId::BiquadFilterCrossFade) {
                command.Process(processor);
                filters.push_back(command.type);
            }
        }
        return filters;
    }

    std::span<const s32> Output(u32 channel) const {
        return std::span{mix_buffers}.subspan((MixBufferCount + channel) * SampleCount,
                                              SampleCount);
    }

    u32 revision;
    BehaviorInfo behavior{};
    MemoryPoolInfo pool{MemoryPoolInfo::Location::DSP};
    std::array<VoiceInfo, VoiceCount> voices{};
    std::array<VoiceInfo*, VoiceCount> sorted_voices{};
    std::array<VoiceChannelResource, VoiceCount * 2> channel_resources{
        VoiceChannelResource{0}, VoiceChannelResource{1}, VoiceChannelResource{2},
        VoiceChannelResource{3}};
    std::array<VoiceState, VoiceCount * 2> cpu_states{};
    std::array<VoiceState, VoiceCount * 2> dsp_states{};
    std::array<MixInfo, 1> mixes{MixInfo{{}, 0, behavior}};
    std::array<MixInfo*, 1> sorted_mixes{};
    VoiceContext voice_context{};
    MixContext mix_context{};
    EffectContext effects{};
    SinkContext sinks{};
    SplitterContext splitters{};
    CommandProcessingTimeEstimatorVersion5 estimator{SampleCount, MixBufferCount};
    CommandBuffer commands{};
    std::array<s32, 0x40> depop{};
    std::array<s32, (MixBufferCount + 2) * SampleCount> mix_buffers{};
    alignas(16) std::array<u8, 0x40 + VoiceCount * 0x188> update_in{};
    alignas(16) std::array<u8, 0x40 + VoiceCount * 0x10> update_out{};
    alignas(64) std::array<u8, 0x4000> command_list{};
};

/// A filter that only scales its input
constexpr Filter Gain(f32 gain) {
    return {.enabled = true, .b = {gain, 0.0f, 0.0f}};
}

constexpr u8 Linear = 1;
constexpr u8 SquareRoot = 2;

using Commands = std::vector<CommandId>;
const Commands TwoFilters{CommandId::BiquadFilter, CommandId::BiquadFilter};
const Commands TwoFades{CommandId::BiquadFilterCrossFade, CommandId::BiquadFilterCrossFade};

/// Renders a frame with one gain and then a frame with another, and returns the second.
struct GainChange {
    Commands commands{};
    std::vector<s32> output{};
};

GainChange ChangeGain(u32 revision, bool fade_enabled, u8 curve) {
    const auto renderer{std::make_unique<VoiceRenderer>(revision)};
    Voice voice{
        .is_new = true,
        .filters{Gain(1.0f)},
        .fade_enabled = fade_enabled,
        .fade_curve = curve,
    };
    REQUIRE(renderer->Update({&voice, 1}).IsSuccess());
    REQUIRE(renderer->RenderFrame() == TwoFilters);
    CHECK(renderer->Output(0)[0] == InputLevel);

    voice.is_new = false;
    voice.filters[0] = Gain(0.5f);
    REQUIRE(renderer->Update({&voice, 1}).IsSuccess());
    GainChange change{.commands = renderer->RenderFrame()};
    change.output.assign(renderer->Output(0).begin(), renderer->Output(0).end());
    CHECK(std::ranges::equal(renderer->Output(1), change.output));
    return change;
}
} // namespace

TEST_CASE("Audio renderer accepts revisions 1 to 16 from Switch 1 and Switch 2 programs",
          "[audio]") {
    for (u32 number = 1; number <= 16; number++) {
        CAPTURE(number);
        CHECK(CheckValidRevision(Switch1Revision(number)));
        CHECK(CheckValidRevision(Switch2Revision(number)));
    }
    CHECK(Switch1Revision(16) == 0x40564552);
    CHECK_FALSE(CheckValidRevision(Switch1Revision(17)));
    CHECK_FALSE(CheckValidRevision(Switch2Revision(17)));
    CHECK_FALSE(CheckValidRevision(0x40414141));
}

TEST_CASE("Audio renderer replies to older Switch 1 programs with revision 15", "[audio]") {
    BehaviorInfo behavior{};
    for (u32 number = 1; number <= 15; number++) {
        CAPTURE(number);
        behavior.SetUserLibRevision(Switch1Revision(number));
        CHECK(behavior.GetProcessRevision() == Switch1Revision(15));
        CHECK(behavior.GetUserRevision() == Switch1Revision(number));
        CHECK_FALSE(behavior.IsVoiceBiquadFilterCrossFadeCurveSupported());
    }
    behavior.SetUserLibRevision(Switch1Revision(16));
    CHECK(behavior.GetProcessRevision() == Switch1Revision(16));
    CHECK(behavior.IsVoiceBiquadFilterCrossFadeCurveSupported());

    behavior.SetUserLibRevision(Switch2Revision(15));
    CHECK(behavior.GetProcessRevision() == Switch2Revision(16));
}

TEST_CASE("Audio renderer revision 16 needs the same work buffer as 15", "[audio]") {
    AudioRendererParameterInternal params{};
    params.sample_rate = 48000;
    params.sample_count = 240;
    params.mixes = 24;
    params.sub_mixes = 8;
    params.voices = 96;
    params.sinks = 1;
    params.effects = 16;
    params.perf_frames = 1;
    params.splitter_infos = 8;
    params.splitter_destinations = 32;
    params.revision = Switch1Revision(15);
    const u64 size{System::GetWorkBufferSize(params)};
    params.revision = Switch1Revision(16);
    CHECK(System::GetWorkBufferSize(params) == size);
}

TEST_CASE("Audio renderer revisions up to 15 never fade between voice filters", "[audio]") {
    for (u32 number = 1; number <= 15; number++) {
        CAPTURE(number);
        const GainChange plain{ChangeGain(Switch1Revision(number), false, 0)};
        CHECK(plain.commands == TwoFilters);
        CHECK(plain.output == std::vector<s32>(SampleCount, InputLevel / 2));

        // The same bytes mean nothing to these revisions.
        for (const u8 curve : {Linear, SquareRoot, u8{0xFF}}) {
            const GainChange marked{ChangeGain(Switch1Revision(number), true, curve)};
            CHECK(marked.commands == plain.commands);
            CHECK(marked.output == plain.output);
        }
    }
}

TEST_CASE("Audio renderer revision 16 fades between voice filters as asked", "[audio]") {
    for (const u32 revision : {Switch1Revision(16), Switch2Revision(16)}) {
        CAPTURE(revision);
        const std::vector<s32> at_once(SampleCount, InputLevel / 2);

        // Without a curve or without the voice's flag, it is revision 15.
        for (const auto& [enabled, curve] :
             {std::pair{false, u8{0}}, {true, u8{0}}, {false, Linear}, {true, u8{3}}}) {
            CAPTURE(enabled, curve);
            const GainChange change{ChangeGain(revision, enabled, curve)};
            CHECK(change.commands == TwoFilters);
            CHECK(change.output == at_once);
        }

        const GainChange linear{ChangeGain(revision, true, Linear)};
        const GainChange root{ChangeGain(revision, true, SquareRoot)};
        CHECK(linear.commands == TwoFades);
        CHECK(root.commands == TwoFades);
        for (u32 i = 0; i < SampleCount; i++) {
            CAPTURE(i);
            const f64 weight{static_cast<f64>(i) / SampleCount};
            CHECK(linear.output[i] == Catch::Approx(InputLevel * (1.0 - 0.5 * weight)).margin(1.0));
            CHECK(root.output[i] ==
                  Catch::Approx(InputLevel * (std::sqrt(1.0 - weight) + 0.5 * std::sqrt(weight)))
                      .margin(1.0));
        }
    }
}

TEST_CASE("Audio renderer fades a voice filter change once", "[audio]") {
    const auto renderer{std::make_unique<VoiceRenderer>(Switch1Revision(16))};
    Voice voice{
        .is_new = true,
        .filters{Gain(1.0f)},
        .fade_enabled = true,
        .fade_curve = Linear,
    };
    REQUIRE(renderer->Update({&voice, 1}).IsSuccess());
    CHECK(renderer->RenderFrame() == TwoFilters);

    voice.is_new = false;
    voice.filters[0] = Gain(0.5f);
    REQUIRE(renderer->Update({&voice, 1}).IsSuccess());
    CHECK(renderer->RenderFrame() == TwoFades);
    // The next frame may come without an update, or with one that changes nothing.
    CHECK(renderer->RenderFrame() == TwoFilters);
    CHECK(renderer->Output(0)[0] == InputLevel / 2);
    REQUIRE(renderer->Update({&voice, 1}).IsSuccess());
    CHECK(renderer->RenderFrame() == TwoFilters);

    // Turning a filter off and on again starts it afresh.
    voice.filters[0].enabled = false;
    REQUIRE(renderer->Update({&voice, 1}).IsSuccess());
    CHECK(renderer->RenderFrame().empty());
    voice.filters[0] = Gain(0.25f);
    REQUIRE(renderer->Update({&voice, 1}).IsSuccess());
    CHECK(renderer->RenderFrame() == TwoFilters);

    // So does a new voice in the place of an old one.
    voice.is_new = true;
    voice.filters[0] = Gain(1.0f);
    REQUIRE(renderer->Update({&voice, 1}).IsSuccess());
    CHECK(renderer->RenderFrame() == TwoFilters);
}

TEST_CASE("Audio renderer fades each of a voice's two filters on its own", "[audio]") {
    const auto renderer{std::make_unique<VoiceRenderer>(Switch1Revision(16))};
    Voice voice{
        .id = 1,
        .is_new = true,
        .filters{Gain(1.0f), Gain(1.0f)},
        .fade_enabled = true,
        .fade_curve = Linear,
    };
    REQUIRE(renderer->Update({&voice, 1}).IsSuccess());
    CHECK(renderer->RenderFrame() ==
          Commands{CommandId::MultiTapBiquadFilter, CommandId::MultiTapBiquadFilter});

    voice.is_new = false;
    voice.filters[1] = Gain(0.5f);
    REQUIRE(renderer->Update({&voice, 1}).IsSuccess());
    CHECK(renderer->RenderFrame() ==
          Commands{CommandId::BiquadFilter, CommandId::BiquadFilterCrossFade,
                   CommandId::BiquadFilter, CommandId::BiquadFilterCrossFade});
    CHECK(renderer->Output(0)[SampleCount / 2] == InputLevel * 3 / 4);
    CHECK(renderer->Output(1)[SampleCount / 2] == InputLevel * 3 / 4);

    voice.filters = {Gain(0.5f), Gain(1.0f)};
    REQUIRE(renderer->Update({&voice, 1}).IsSuccess());
    CHECK(renderer->RenderFrame() == Commands(4, CommandId::BiquadFilterCrossFade));
    CHECK(renderer->Output(0)[SampleCount / 2] == InputLevel * 9 / 16);
}

TEST_CASE("Biquad filter fade continues the old filter and leaves the new one's state", "[audio]") {
    const BiquadFilterCrossFadeCommand::Coefficients old_biquad{{0.25f, 0.5f, 0.125f},
                                                                {0.5f, -0.25f}};
    const BiquadFilterCrossFadeCommand::Coefficients new_biquad{{0.5f, 0.25f, 0.0f},
                                                                {0.25f, 0.125f}};
    std::array<s32, 64> input{};
    for (size_t i = 0; i < input.size(); i++) {
        input[i] = static_cast<s32>((i * 7919) % 4096) - 2048;
    }
    const auto run{[&](BiquadFilterCrossFadeCommand::Coefficients biquad,
                       VoiceState::BiquadFilterState& state) {
        std::array<s32, 64> output{};
        ApplyBiquadFilterFloat2(output, input, biquad.numerator, biquad.denominator, state, 64);
        return output;
    }};

    VoiceState::BiquadFilterState old_state{};
    run(old_biquad, old_state);
    VoiceState::BiquadFilterState state{old_state};
    VoiceState::BiquadFilterState new_state{};
    const auto old_output{run(old_biquad, old_state)};
    const auto new_output{run(new_biquad, new_state)};

    std::array<s32, 64> samples{input};
    ApplyBiquadFilterCrossFade(samples, samples, old_biquad, new_biquad, BiquadFadeCurve::Linear,
                               state, 64);
    for (size_t i = 0; i < samples.size(); i++) {
        CAPTURE(i);
        const f64 weight{static_cast<f64>(i) / 64.0};
        CHECK(samples[i] ==
              Catch::Approx(old_output[i] * (1.0 - weight) + new_output[i] * weight).margin(2.0));
    }
    CHECK(std::memcmp(&state, &new_state, sizeof(state)) == 0);
}
