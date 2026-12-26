// SPDX-License-Identifier: GPL-2.0-or-later

// System::DropVoices maps a command's node id back to a voice index and calls
// VoiceContext::GetInfo with it. That getter only logs on overflow, and the node id
// originates from the guest's voice update parameters, so a crafted id indexed the
// voice array unchecked. These tests drive the real DropVoices with a hostile id.
//
// Renderer::System cannot be cheaply constructed here (its ctor needs Core::System
// and the ADSP), so the test placement-constructs just the two members DropVoices
// touches into raw storage. Member access stays layout-compatible with system.cpp,
// which is compiled separately without the macro.

#include <array>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "audio_core/common/common.h"
#include "audio_core/renderer/command/command_buffer.h"
#include "audio_core/renderer/command/command_list_header.h"
#include "audio_core/renderer/command/icommand.h"
#include "audio_core/renderer/voice/voice_context.h"
#include "audio_core/renderer/voice/voice_info.h"
#include "audio_core/renderer/voice/voice_state.h"
#include "common/common_types.h"

#define private public
#include "audio_core/renderer/system.h"
#undef private

namespace {

using AudioCore::Renderer::CommandBuffer;
using AudioCore::Renderer::CommandId;
using AudioCore::Renderer::CommandListHeader;
using AudioCore::Renderer::ICommand;
using AudioCore::Renderer::System;
using AudioCore::Renderer::VoiceChannelResource;
using AudioCore::Renderer::VoiceContext;
using AudioCore::Renderer::VoiceInfo;
using AudioCore::Renderer::VoiceState;

constexpr u32 VoiceCount{2};

// Minimal concrete command; DropVoices only reads the base fields.
struct FakeCommand final : ICommand {
    void Dump(const AudioCore::ADSP::AudioRenderer::CommandListProcessor&,
              std::string&) override {}
    void Process(const AudioCore::ADSP::AudioRenderer::CommandListProcessor&) override {}
    bool Verify(const AudioCore::ADSP::AudioRenderer::CommandListProcessor&) override {
        return true;
    }
};

struct DropVoicesFixture {
    DropVoicesFixture() {
        static_assert(sizeof(FakeCommand) >= sizeof(ICommand));

        system = reinterpret_cast<System*>(storage.data());
        new (&system->voice_context) VoiceContext();
        system->drop_voice_param = 1.0f;

        for (u32 i = 0; i < VoiceCount; i++) {
            sorted_voices[i] = &voices[i];
        }
        system->voice_context.Initialize(sorted_voices, voices, channel_resources, cpu_states,
                                         dsp_states, VoiceCount);
    }

    ~DropVoicesFixture() {
        std::destroy_at(&system->voice_context);
    }

    // Run DropVoices over one data-source command for each of the given node ids.
    u32 Run(std::initializer_list<u32> node_ids) {
        command_storage = {};
        auto* header{reinterpret_cast<CommandListHeader*>(command_storage.data())};
        header->buffer_size = command_storage.size();
        header->command_count = static_cast<u32>(node_ids.size());

        u8* next{command_storage.data() + sizeof(CommandListHeader)};
        for (const u32 node_id : node_ids) {
            auto* cmd{new (next) FakeCommand()};
            cmd->magic = AudioCore::Renderer::CommandMagic;
            cmd->enabled = true;
            cmd->type = CommandId::DataSourcePcmInt16Version1;
            cmd->size = sizeof(FakeCommand);
            cmd->estimated_process_time = 100;
            cmd->node_id = node_id;
            next += sizeof(FakeCommand);
        }

        CommandBuffer command_buffer{};
        command_buffer.command_list = std::span<u8>{command_storage};
        command_buffer.count = static_cast<u32>(node_ids.size());

        return system->DropVoices(command_buffer, 100, 1);
    }

    alignas(System) std::array<std::byte, sizeof(System)> storage{};
    System* system{};
    std::array<VoiceInfo, VoiceCount> voices{};
    std::array<VoiceInfo*, VoiceCount> sorted_voices{};
    std::array<VoiceChannelResource, VoiceCount> channel_resources{
        VoiceChannelResource{0}, VoiceChannelResource{1}};
    std::array<VoiceState, VoiceCount> cpu_states{};
    std::array<VoiceState, VoiceCount> dsp_states{};
    alignas(8) std::array<u8, sizeof(CommandListHeader) + 4 * sizeof(FakeCommand)>
        command_storage{};
};

// Node id encoding: type nibble in bits 28-31 (1 == voice), index in bits 16-27.
constexpr u32 VoiceNodeId(const u32 index) {
    return (1U << 28) | (index << 16);
}

} // namespace

TEST_CASE("DropVoices ignores a command with an out-of-range voice node id", "[audio_core]") {
    DropVoicesFixture fixture;

    // 0xFFF is the largest index the node id field can hold, far past the voice array.
    // Without the bounds check this reads and writes far out of bounds.
    REQUIRE(fixture.Run({VoiceNodeId(0xFFF)}) == 0);

    // One past the end must not index either.
    REQUIRE(fixture.Run({VoiceNodeId(VoiceCount)}) == 0);
}

TEST_CASE("DropVoices still drops an in-range voice", "[audio_core]") {
    DropVoicesFixture fixture;
    fixture.voices[1].priority = 100;

    REQUIRE(fixture.Run({VoiceNodeId(1)}) == 1);
    REQUIRE(fixture.voices[1].voice_dropped);
}

TEST_CASE("DropVoices still drops the voices after an out-of-range one", "[audio_core]") {
    DropVoicesFixture fixture;
    fixture.voices[1].priority = 100;

    REQUIRE(fixture.Run({VoiceNodeId(VoiceCount), VoiceNodeId(VoiceCount), VoiceNodeId(1)}) == 1);
    REQUIRE(fixture.voices[1].voice_dropped);
}
