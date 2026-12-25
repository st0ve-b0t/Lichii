// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <opus.h>

#include "common/common_types.h"

namespace AudioCore::ADSP::OpusDecoder {
using LibOpusDecoder = ::OpusDecoder;
static constexpr u32 DecodeObjectMagic = 0xDEADBEEF;

/// libopus takes the capacity of its PCM output in samples per channel, while the guest hands over
/// a byte region. Passing the byte count lets a long packet write past the region.
constexpr u64 OutputFrameCapacity(u64 output_bytes, u32 channel_count) {
    return channel_count == 0 ? 0 : output_bytes / (u64{channel_count} * sizeof(s16));
}

class OpusDecodeObject {
public:
    static u32 GetWorkBufferSize(u32 channel_count);
    static OpusDecodeObject& Initialize(u64 buffer, u64 buffer2);
    /// Frees the host decoder state of every object.
    static void ReleaseAll();

    s32 InitializeDecoder(u32 sample_rate, u32 channel_count);
    s32 Shutdown();
    s32 ResetDecoder();
    s32 Decode(u32& out_sample_count, u64 output_data, u64 output_data_size, u64 input_data,
               u64 input_data_size);
    u32 GetFinalRange() const noexcept {
        return final_range;
    }

private:
    LibOpusDecoder* GetDecoder() const;

    u32 magic;
    bool initialized;
    bool state_valid;
    OpusDecodeObject* self;
    u32 final_range;
};
static_assert(std::is_trivially_constructible_v<OpusDecodeObject>);

} // namespace AudioCore::ADSP::OpusDecoder
