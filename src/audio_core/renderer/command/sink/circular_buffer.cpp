// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

#include "audio_core/adsp/apps/audio_renderer/command_list_processor.h"
#include "audio_core/renderer/command/sink/circular_buffer.h"
#include "core/memory.h"

namespace AudioCore::Renderer {

void CircularBufferSinkCommand::Dump(
    [[maybe_unused]] const AudioRenderer::CommandListProcessor& processor, std::string& string) {
    string += fmt::format(
        "CircularBufferSinkCommand\n\tinput_count {} ring size {:04X} ring pos {:04X}\n\tinputs: ",
        input_count, size, pos);
    for (u32 i = 0; i < input_count; i++) {
        string += fmt::format("{:02X}, ", inputs[i]);
    }
    string += "\n";
}

void CircularBufferSinkCommand::Process(const AudioRenderer::CommandListProcessor& processor) {
    constexpr s32 min{(std::numeric_limits<s16>::min)()};
    constexpr s32 max{(std::numeric_limits<s16>::max)()};

    if (size == 0) {
        return;
    }
    pos %= size;

    std::array<s16, TargetSampleCount * MaxChannels> output{};
    for (u32 channel = 0; channel < input_count; channel++) {
        auto input{processor.GetMixBuffer(inputs[channel])};
        for (u32 sample_index = 0; sample_index < processor.sample_count; sample_index++) {
            output[sample_index] = static_cast<s16>(std::clamp(input[sample_index], min, max));
        }

        // The game chooses the size, which need not be a whole number of blocks: go on at the start
        // of the buffer when its end comes in the middle of one.
        auto block{std::as_bytes(std::span{output}.first(processor.sample_count))};
        while (!block.empty()) {
            const auto part{(std::min)(block.size(), static_cast<std::size_t>(size - pos))};
            processor.memory->WriteBlockUnsafe(address + pos, block.data(), part);
            block = block.subspan(part);
            pos = (pos + static_cast<u32>(part)) % size;
        }
    }
}

bool CircularBufferSinkCommand::Verify(const AudioRenderer::CommandListProcessor& processor) {
    return true;
}

} // namespace AudioCore::Renderer
