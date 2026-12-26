// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "audio_core/adsp/apps/audio_renderer/command_list_processor.h"
#include "audio_core/renderer/command/command_buffer.h"
#include "audio_core/renderer/command/command_processing_time_estimator.h"
#include "audio_core/renderer/command/data_source/decode.h"
#include "audio_core/renderer/memory/memory_pool_info.h"
#include "audio_core/renderer/memory/pool_mapper.h"
#include "audio_core/renderer/sink/circular_buffer_sink_info.h"
#include "audio_core/renderer/sink/device_sink_info.h"
#include "audio_core/sink/sink_stream.h"
#include "core/core.h"
#include "core/memory.h"
#include "tests/audio_core/sysmix_test_context.h"

using namespace AudioCore::Renderer;

namespace {

constexpr u32 SampleCount = AudioCore::TargetSampleCount;
constexpr u32 MixCount = 2;

/// Every sample of the two mix buffers has its own value.
constexpr s16 Sample(u32 channel, u32 index) {
    return static_cast<s16>(1000 * (channel + 1) + index);
}

/// Turns sink parameters into a command and runs it, as the audio renderer does.
struct CommandRunner {
    CommandRunner() : mix(MixCount * SampleCount) {
        for (u32 i = 0; i < mix.size(); ++i) {
            mix[i] = Sample(i / SampleCount, i % SampleCount);
        }
        pool.SetCpuAddress(0x1000, (std::numeric_limits<u64>::max)() / 2);
        pool.SetDspAddress(0x1000);
        buffer.command_list = std::span{reinterpret_cast<u8*>(list.data()), sizeof(list)};
        buffer.memory_pool = &pool;
        buffer.time_estimator = &estimator;
        processor.sample_count = SampleCount;
        processor.target_sample_rate = AudioCore::TargetSampleRate;
        processor.mix_buffers = mix;
        processor.buffer_count = MixCount;
    }

    /// The first command in the list. The next one made replaces it.
    template <typename T>
    T& Take() {
        buffer.size = 0;
        return *reinterpret_cast<T*>(list.data());
    }

    std::vector<s32> mix;
    MemoryPoolInfo pool{MemoryPoolInfo::Location::DSP};
    CommandProcessingTimeEstimatorVersion5 estimator{SampleCount, MixCount};
    CommandBuffer buffer{};
    alignas(16) std::array<u64, 256> list{};
    AudioCore::ADSP::AudioRenderer::CommandListProcessor processor{};
};

SinkInfoBase::InParameter Recording(u64 address, u32 size) {
    SinkInfoBase::InParameter in{};
    in.type = SinkInfoBase::Type::CircularBufferSink;
    in.in_use = true;
    in.circular_buffer.cpu_address = address;
    in.circular_buffer.size = size;
    in.circular_buffer.input_count = MixCount;
    in.circular_buffer.sample_count = SampleCount;
    in.circular_buffer.inputs = {0, 1};
    return in;
}

/// The real stream, which also keeps a copy of the last block it was given.
class RenderStream final : public AudioCore::Sink::SinkStream {
public:
    explicit RenderStream(Core::System& system_)
        : SinkStream{system_, AudioCore::Sink::StreamType::Render} {}

    void AppendBuffer(AudioCore::Sink::SinkBuffer& buffer, std::span<s16> samples) override {
        last_block.assign(samples.begin(), samples.end());
        SinkStream::AppendBuffer(buffer, samples);
    }

    std::vector<s16> last_block;
};

} // namespace

TEST_CASE("Audio renderer recording stays inside the game's buffer", "[audio_core]") {
    SysmixTests::Context context;
    constexpr u64 Offset = 0x1000;
    constexpr u64 Address = SysmixTests::Context::Base + Offset;
    constexpr u8 Untouched = 0xCC;
    constexpr u32 OldSize = 20'480;
    constexpr u32 Rounds = 6;

    // Whole blocks (a block is 480 bytes), no whole number of blocks, and less than one block.
    for (const u32 size : {1920u, 1000u, 300u}) {
        for (const bool restarted : {false, true}) {
            CAPTURE(size, restarted);
            std::memset(context.backing, Untouched, SysmixTests::Context::Size);
            CommandRunner renderer;
            renderer.processor.memory = &context.Memory();
            const PoolMapper pool_mapper{nullptr, true};
            CircularBufferSinkInfo sink;
            BehaviorInfo::ErrorInfo error{};
            SinkInfoBase::OutStatus status{};
            const auto& state =
                *reinterpret_cast<const SinkInfoBase::CircularBufferState*>(sink.GetState());

            if (restarted) {
                // The game fills most of a larger buffer, then stops recording.
                auto in = Recording(Address, OldSize);
                sink.Update(error, status, in, pool_mapper);
                for (int round = 0; round < 19; ++round) {
                    sink.UpdateForCommandGeneration();
                }
                REQUIRE(state.current_pos == 18'240);
                in.in_use = false;
                sink.Update(error, status, in, pool_mapper);
            }

            std::vector<u8> expected(size, Untouched);
            u32 expected_pos = restarted ? 18'240 % size : 0;
            const auto in = Recording(Address, size);
            for (u32 round = 0; round < Rounds; ++round) {
                CAPTURE(round);
                sink.Update(error, status, in, pool_mapper);
                // The game reads its buffer at this position.
                CHECK(status.writeOffset < size);

                renderer.buffer.GenerateCircularBufferSinkCommand(1, sink, 0);
                auto& command = renderer.Take<CircularBufferSinkCommand>();
                CHECK(command.pos == expected_pos);
                command.Process(renderer.processor);
                sink.UpdateForCommandGeneration();

                for (u32 i = 0; i < MixCount * SampleCount; ++i) {
                    const s16 sample = Sample(i / SampleCount, i % SampleCount);
                    std::array<u8, sizeof(s16)> bytes;
                    std::memcpy(bytes.data(), &sample, sizeof(sample));
                    for (const u8 byte : bytes) {
                        expected[expected_pos] = byte;
                        expected_pos = (expected_pos + 1) % size;
                    }
                }
                // The command and the sink's own count agree on where the next block goes.
                CHECK(command.pos == expected_pos);
                CHECK(static_cast<u32>(state.current_pos) == expected_pos);
            }

            const std::span all{context.backing,
                                static_cast<std::size_t>(SysmixTests::Context::Size)};
            const auto untouched = [](u8 value) { return value == Untouched; };
            CHECK(std::ranges::equal(all.subspan(Offset, size), expected));
            CHECK(std::ranges::all_of(all.first(Offset), untouched));
            CHECK(std::ranges::all_of(all.subspan(Offset + size), untouched));
        }
    }
}

TEST_CASE("Audio renderer output without channels plays silence", "[audio_core]") {
    Core::System system;
    // The stream holds a queue of 2 MiB, more than a Windows test program has as stack.
    const auto owner = std::make_unique<RenderStream>(system);
    RenderStream& stream = *owner;
    CommandRunner renderer;
    renderer.processor.stream = &stream;
    const PoolMapper pool_mapper{nullptr, true};
    BehaviorInfo::ErrorInfo error{};
    SinkInfoBase::OutStatus status{};
    SinkInfoBase::InParameter in{};
    in.type = SinkInfoBase::Type::DeviceSink;
    in.in_use = true;
    in.device.inputs = {0, 1};

    const auto play = [&](u32 channels) {
        in.device.input_count = channels;
        DeviceSinkInfo sink;
        sink.Update(error, status, in, pool_mapper);
        renderer.buffer.GenerateDeviceSinkCommand(1, 0, sink, 0, renderer.mix);
        renderer.Take<DeviceSinkCommand>().Process(renderer.processor);
    };

    play(2);
    REQUIRE(stream.last_block.size() == SampleCount * 2);
    CHECK(stream.last_block[0] == Sample(0, 0));
    CHECK(stream.last_block[1] == Sample(1, 0));
    CHECK(stream.GetQueueSize() == 1);

    // A block is still queued: the renderer waits for the queue, so the queue sets its pace.
    play(0);
    REQUIRE(stream.last_block.size() == SampleCount);
    CHECK(std::ranges::all_of(stream.last_block, [](s16 value) { return value == 0; }));
    CHECK(stream.GetQueueSize() == 2);
    CHECK(stream.GetSystemChannels() != 0);
}

TEST_CASE("Audio renderer voice with a negative or zero pitch is silent", "[audio_core]") {
    using AudioCore::SrcQuality;
    Core::System system;
    Core::Memory::Memory memory{system};
    for (const auto quality : {SrcQuality::Low, SrcQuality::Medium, SrcQuality::High}) {
        // 0.00001 is not zero, but in the 1/32768 steps of the ratio it is.
        for (const f32 pitch : {0.001f, 0.00001f, 0.0f, -0.00001f, -0.001f, -1.0f}) {
            CAPTURE(static_cast<u32>(quality), pitch);
            VoiceState voice{};
            voice.wave_buffer_valid[0] = true;
            voice.sample_history.fill(1000);
            voice.fraction = 0.25f;
            std::array<AudioCore::WaveBufferVersion2, AudioCore::MaxWaveBuffers> wave_buffers{};
            // What the voice decoded before this one left in the shared mix buffer.
            std::array<s32, SampleCount> output;
            output.fill(123);
            const DecodeFromWaveBuffersArgs args{
                .sample_format{AudioCore::SampleFormat::PcmInt16},
                .output{output},
                .voice_state{&voice},
                .wave_buffers{wave_buffers},
                .channel{0},
                .channel_count{1},
                .src_quality{quality},
                .pitch{pitch},
                .source_sample_rate{AudioCore::TargetSampleRate},
                .target_sample_rate{AudioCore::TargetSampleRate},
                .sample_count{SampleCount},
                .data_address{0},
                .data_size{0},
                .IsVoicePlayedSampleCountResetAtLoopPointSupported{false},
                .IsVoicePitchAndSrcSkippedSupported{false},
            };
            DecodeFromWaveBuffers(memory, args);
            if (pitch > 0.0001f) {
                // Too slow to reach a new sample in this block: it plays its last ones.
                CHECK(std::ranges::all_of(output,
                                          [](s32 value) { return value > 900 && value < 1100; }));
            } else {
                CHECK(std::ranges::all_of(output, [](s32 value) { return value == 0; }));
                // The voice did not move.
                CHECK(voice.fraction.to_float() == 0.25f);
            }
            CHECK(voice.wave_buffer_valid[0]);
            CHECK(voice.wave_buffers_consumed == 0);
            CHECK(voice.played_sample_count == 0);
            CHECK(voice.offset == 0);
        }
    }
}
