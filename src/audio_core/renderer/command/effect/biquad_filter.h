// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <span>
#include <string>

#include "audio_core/renderer/command/icommand.h"
#include "audio_core/renderer/voice/voice_info.h"
#include "audio_core/renderer/voice/voice_state.h"
#include "common/common_types.h"

namespace AudioCore::ADSP::AudioRenderer {
class CommandListProcessor;
}

namespace AudioCore::Renderer {

/**
 * AudioRenderer command for applying a biquad filter to the input mix buffer, saving the results to
 * the output mix buffer.
 */
struct BiquadFilterCommand : ICommand {
    /**
     * Print this command's information to a string.
     *
     * @param processor - The CommandListProcessor processing this command.
     * @param string    - The string to print into.
     */
    void Dump(const AudioRenderer::CommandListProcessor& processor, std::string& string) override;

    /**
     * Process this command.
     *
     * @param processor - The CommandListProcessor processing this command.
     */
    void Process(const AudioRenderer::CommandListProcessor& processor) override;

    /**
     * Verify this command's data is valid.
     *
     * @param processor - The CommandListProcessor processing this command.
     * @return True if the command is valid, otherwise false.
     */
    bool Verify(const AudioRenderer::CommandListProcessor& processor) override;

    /// Input mix buffer index
    s16 input;
    /// Output mix buffer index
    s16 output;
    /// Input parameters for biquad
    VoiceInfo::BiquadFilterParameter biquad;
    /// Input parameters for biquad (REV15+ native float)
    VoiceInfo::BiquadFilterParameter2 biquad_float;
    /// Biquad state, updated each call
    CpuAddr state;
    /// If true, reset the state
    bool needs_init;
    /// If true, use float processing rather than int
    bool use_float_processing;
    /// If true, use native float coefficients (REV15+)
    bool use_float_coefficients;
};

/**
 * AudioRenderer command for applying a voice's new biquad filter to the input mix buffer while
 * fading out its old one, saving the results to the output mix buffer.
 */
struct BiquadFilterCrossFadeCommand : ICommand {
    struct Coefficients {
        std::array<f32, 3> numerator;
        std::array<f32, 2> denominator;
    };

    /**
     * Print this command's information to a string.
     *
     * @param processor - The CommandListProcessor processing this command.
     * @param string    - The string to print into.
     */
    void Dump(const AudioRenderer::CommandListProcessor& processor, std::string& string) override;

    /**
     * Process this command.
     *
     * @param processor - The CommandListProcessor processing this command.
     */
    void Process(const AudioRenderer::CommandListProcessor& processor) override;

    /**
     * Verify this command's data is valid.
     *
     * @param processor - The CommandListProcessor processing this command.
     * @return True if the command is valid, otherwise false.
     */
    bool Verify(const AudioRenderer::CommandListProcessor& processor) override;

    /// Input mix buffer index
    s16 input;
    /// Output mix buffer index
    s16 output;
    /// Filter to fade out, continuing from the state
    Coefficients old_biquad;
    /// Filter to fade in, starting from silence
    Coefficients new_biquad;
    /// How to fade
    BiquadFadeCurve curve;
    /// Biquad state, left as the new filter's
    CpuAddr state;
};
static_assert(sizeof(BiquadFilterCrossFadeCommand) <= sizeof(BiquadFilterCommand),
              "The command buffer only has room for a BiquadFilterCommand per filter!");

/**
 * Biquad filter float implementation.
 *
 * @param output       - Output container for filtered samples.
 * @param input        - Input container for samples to be filtered.
 * @param b            - Feedforward coefficients.
 * @param a            - Feedback coefficients.
 * @param state        - State to track previous samples.
 * @param sample_count - Number of samples to process.
 */
void ApplyBiquadFilterFloat(std::span<s32> output, std::span<const s32> input,
                            std::array<s16, 3>& b, std::array<s16, 2>& a,
                            VoiceState::BiquadFilterState& state, const u32 sample_count);

/**
 * Biquad filter float implementation with native float coefficients (SDK REV15+).
 *
 * @param output       - Output container for filtered samples.
 * @param input        - Input container for samples to be filtered.
 * @param b            - Feedforward coefficients (float).
 * @param a            - Feedback coefficients (float).
 * @param state        - State to track previous samples.
 * @param sample_count - Number of samples to process.
 */
void ApplyBiquadFilterFloat2(std::span<s32> output, std::span<const s32> input,
                             std::array<f32, 3>& b, std::array<f32, 2>& a,
                             VoiceState::BiquadFilterState& state, const u32 sample_count);

/**
 * Fade from one biquad filter to another over the given samples.
 *
 * @param output       - Output container for filtered samples.
 * @param input        - Input container for samples to be filtered.
 * @param old_biquad   - Filter to fade out, continuing from the state.
 * @param new_biquad   - Filter to fade in, starting from silence.
 * @param curve        - How to fade.
 * @param state        - State of the old filter, replaced by the new filter's.
 * @param sample_count - Number of samples to process.
 */
void ApplyBiquadFilterCrossFade(std::span<s32> output, std::span<const s32> input,
                                const BiquadFilterCrossFadeCommand::Coefficients& old_biquad,
                                const BiquadFilterCrossFadeCommand::Coefficients& new_biquad,
                                BiquadFadeCurve curve, VoiceState::BiquadFilterState& state,
                                u32 sample_count);

} // namespace AudioCore::Renderer
