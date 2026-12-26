// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "audio_core/adsp/apps/audio_renderer/command_list_processor.h"
#include "audio_core/renderer/command/mix/copy_mix.h"
#include "audio_core/renderer/command/mix/mix.h"
#include "audio_core/renderer/command/mix/volume.h"

namespace {

using AudioCore::ADSP::AudioRenderer::CommandListProcessor;
using namespace AudioCore::Renderer;

constexpr u32 SampleCount = 16;
constexpr u32 BufferCount = 4;
constexpr s32 Fill = 100;

// The mix buffers are exact size heap storage, so a command that indexes past the last buffer
// touches memory ASan reports. The indices come from guest renderer parameters.
struct Fixture {
    std::vector<s32> storage = std::vector<s32>(size_t{SampleCount} * BufferCount, Fill);
    CommandListProcessor processor;

    Fixture() {
        processor.sample_count = SampleCount;
        processor.buffer_count = BufferCount;
        processor.mix_buffers = storage;
    }

    bool Untouched() const {
        return std::all_of(storage.begin(), storage.end(), [](s32 v) { return v == Fill; });
    }
};

} // namespace

TEST_CASE("Mix commands apply to in range buffers", "[audio_core]") {
    Fixture f;
    MixCommand command{};
    command.precision = 15;
    command.input_index = 0;
    command.output_index = 1;
    command.volume = 0.5f;
    command.Process(f.processor);
    REQUIRE(f.storage[SampleCount] == Fill + Fill / 2);
    REQUIRE(f.storage[0] == Fill);
}

TEST_CASE("Mix commands with out of range buffer indices leave the buffers alone", "[audio_core]") {
    const s16 bad_indices[] = {static_cast<s16>(BufferCount), 7, 0x7FFF, -1, -0x8000};

    for (const s16 bad : bad_indices) {
        Fixture f;
        MixCommand mix{};
        mix.precision = 15;
        mix.volume = 0.5f;
        mix.input_index = 0;
        mix.output_index = bad;
        mix.Process(f.processor);
        mix.input_index = bad;
        mix.output_index = 1;
        mix.Process(f.processor);
        // Reading a bad input mixes silence, which changes nothing.
        REQUIRE(f.Untouched());

        VolumeCommand volume{};
        volume.precision = 15;
        volume.volume = 0.25f;
        volume.input_index = 0;
        volume.output_index = bad;
        volume.Process(f.processor);
        REQUIRE(f.Untouched());

        CopyMixBufferCommand copy{};
        copy.input_index = 0;
        copy.output_index = bad;
        copy.Process(f.processor);
        REQUIRE(f.Untouched());
    }
}
