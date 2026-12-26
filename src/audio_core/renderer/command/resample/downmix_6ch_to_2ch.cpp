// SPDX-License-Identifier: GPL-2.0-or-later

#include "audio_core/adsp/apps/audio_renderer/command_list_processor.h"
#include "audio_core/renderer/command/resample/downmix_6ch_to_2ch.h"

namespace AudioCore::Renderer {

void DownMix6chTo2chCommand::Dump(
    [[maybe_unused]] const AudioRenderer::CommandListProcessor& processor, std::string& string) {
    string += fmt::format("DownMix6chTo2chCommand\n\tinputs:  ");
    for (u32 i = 0; i < MaxChannels; i++) {
        string += fmt::format("{:02X}, ", inputs[i]);
    }
    string += "\n\toutputs: ";
    for (u32 i = 0; i < MaxChannels; i++) {
        string += fmt::format("{:02X}, ", outputs[i]);
    }
    string += "\n";
}

void DownMix6chTo2chCommand::Process(const AudioRenderer::CommandListProcessor& processor) {
    auto in_front_left{
        processor.GetMixBuffer(inputs[0])};
    auto in_front_right{
        processor.GetMixBuffer(inputs[1])};
    auto in_center{
        processor.GetMixBuffer(inputs[2])};
    auto in_lfe{
        processor.GetMixBuffer(inputs[3])};
    auto in_back_left{
        processor.GetMixBuffer(inputs[4])};
    auto in_back_right{
        processor.GetMixBuffer(inputs[5])};

    auto out_front_left{
        processor.GetMixBuffer(outputs[0])};
    auto out_front_right{
        processor.GetMixBuffer(outputs[1])};
    auto out_center{
        processor.GetMixBuffer(outputs[2])};
    auto out_lfe{
        processor.GetMixBuffer(outputs[3])};
    auto out_back_left{
        processor.GetMixBuffer(outputs[4])};
    auto out_back_right{
        processor.GetMixBuffer(outputs[5])};

    for (u32 i = 0; i < processor.sample_count; i++) {
        const auto left_sample{(in_front_left[i] * down_mix_coeff[0] +
                                in_center[i] * down_mix_coeff[1] + in_lfe[i] * down_mix_coeff[2] +
                                in_back_left[i] * down_mix_coeff[3])
                                   .to_int()};

        const auto right_sample{(in_front_right[i] * down_mix_coeff[0] +
                                 in_center[i] * down_mix_coeff[1] + in_lfe[i] * down_mix_coeff[2] +
                                 in_back_right[i] * down_mix_coeff[3])
                                    .to_int()};

        out_front_left[i] = left_sample;
        out_front_right[i] = right_sample;
    }

    std::memset(out_center.data(), 0, out_center.size_bytes());
    std::memset(out_lfe.data(), 0, out_lfe.size_bytes());
    std::memset(out_back_left.data(), 0, out_back_left.size_bytes());
    std::memset(out_back_right.data(), 0, out_back_right.size_bytes());
}

bool DownMix6chTo2chCommand::Verify(const AudioRenderer::CommandListProcessor& processor) {
    return true;
}

} // namespace AudioCore::Renderer
