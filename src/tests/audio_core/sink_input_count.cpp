// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>

#include <catch2/catch_test_macros.hpp>

#include "audio_core/renderer/memory/pool_mapper.h"
#include "audio_core/renderer/sink/circular_buffer_sink_info.h"
#include "audio_core/renderer/sink/device_sink_info.h"

// The guest sets a sink's input_count, and it indexes the six-entry inputs array when
// commands are generated. Both sink Update paths must clamp it to MaxChannels.

namespace {

class TestDeviceSinkInfo : public AudioCore::Renderer::DeviceSinkInfo {
public:
    u32 StoredInputCount() const {
        const auto* params =
            reinterpret_cast<const DeviceInParameter*>(parameter.data());
        return params->input_count;
    }
};

class TestCircularBufferSinkInfo : public AudioCore::Renderer::CircularBufferSinkInfo {
public:
    u32 StoredInputCount() const {
        const auto* params =
            reinterpret_cast<const CircularBufferInParameter*>(parameter.data());
        return params->input_count;
    }
};

} // namespace

TEST_CASE("Audio renderer device sink clamps the guest input_count", "[audio_core]") {
    using namespace AudioCore::Renderer;
    PoolMapper pool_mapper{nullptr, false};

    TestDeviceSinkInfo sink;
    BehaviorInfo::ErrorInfo error_info{};
    SinkInfoBase::OutStatus out_status{};
    SinkInfoBase::InParameter in_params{};
    in_params.type = SinkInfoBase::Type::DeviceSink;
    in_params.in_use = true;
    in_params.device.input_count = 0xFF;
    sink.Update(error_info, out_status, in_params, pool_mapper);
    REQUIRE(sink.StoredInputCount() == AudioCore::MaxChannels);

    // A valid count is untouched.
    TestDeviceSinkInfo sink2;
    in_params.device.input_count = 2;
    sink2.Update(error_info, out_status, in_params, pool_mapper);
    REQUIRE(sink2.StoredInputCount() == 2);
}

TEST_CASE("Audio renderer circular buffer sink clamps the guest input_count", "[audio_core]") {
    using namespace AudioCore::Renderer;
    PoolMapper pool_mapper{nullptr, false};

    TestCircularBufferSinkInfo sink;
    BehaviorInfo::ErrorInfo error_info{};
    SinkInfoBase::OutStatus out_status{};
    SinkInfoBase::InParameter in_params{};
    in_params.type = SinkInfoBase::Type::CircularBufferSink;
    in_params.in_use = true;
    in_params.circular_buffer.input_count = 0xFF;
    sink.Update(error_info, out_status, in_params, pool_mapper);
    REQUIRE(sink.StoredInputCount() == AudioCore::MaxChannels);
}
