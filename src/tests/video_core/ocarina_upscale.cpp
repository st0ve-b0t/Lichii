// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>
#include "video_core/ocarina_upscale.h"
#include "video_core/fsr.h"
#include "video_core/oot_network.h"

TEST_CASE("OoT temporal backend selection is opt-in and vendor neutral", "[video_core][ocarina]") {
    using enum VideoCommon::OcarinaUpscaleBackend;
    using VideoCommon::SelectOcarinaUpscaler;
    CHECK(SelectOcarinaUpscaler(false, false, false, false, "") == Native);
    CHECK(SelectOcarinaUpscaler(false, false, true, false, "") == Native);
    CHECK(SelectOcarinaUpscaler(true, false, false, false, "") == Fsr);
    CHECK(SelectOcarinaUpscaler(true, false, true, false, "") == Fsr);
    CHECK(SelectOcarinaUpscaler(false, true, false, false, "") == Native);
    CHECK(SelectOcarinaUpscaler(false, true, true, false, "") == Dlss);
    CHECK(SelectOcarinaUpscaler(true, true, false, false, "") == Fsr);
    CHECK(SelectOcarinaUpscaler(true, true, true, false, "") == Dlss);
    CHECK(SelectOcarinaUpscaler(true, true, true, false, "native") == Native);
    CHECK(SelectOcarinaUpscaler(false, true, true, false, "fsr") == Fsr);
    CHECK(SelectOcarinaUpscaler(false, false, false, false, "fsr") == Fsr);
    CHECK(SelectOcarinaUpscaler(false, false, false, false, "dlss") == Native);
    CHECK(SelectOcarinaUpscaler(false, false, true, false, "dlss") == Dlss);
    CHECK(SelectOcarinaUpscaler(false, true, true, false, "dlss") == Dlss);
    CHECK(SelectOcarinaUpscaler(false, false, false, false, "garbage") == Native);
    // The DLSS render scale shrank the scene: FSR 3.1 reconstructs it when DLSS can't run.
    CHECK(SelectOcarinaUpscaler(false, true, false, true, "") == Fsr);
    CHECK(SelectOcarinaUpscaler(false, true, true, true, "") == Dlss);
    CHECK(SelectOcarinaUpscaler(false, true, false, true, "native") == Native);
}

TEST_CASE("OoT keeps No sharpening on every frame at a resolution other than 1x",
          "[video_core][ocarina]") {
    using enum VideoCommon::OcarinaUpscaleBackend;
    using VideoCommon::SelectOcarinaUpscaler;
    // The upscaler refuses a rescaled scene: four tries, then a pause of 30 frames.
    const auto bypassed_frames = [](VideoCommon::OcarinaUpscaleBackend backend) {
        u64 retry_frame = 0;
        u32 declines = 0;
        u32 bypassed = 0;
        for (u64 frame = 1; frame <= 330; ++frame) {
            if (VideoCommon::OotNetwork::BypassOotNetworkNow(backend != Native, retry_frame,
                                                             frame)) {
                ++bypassed;
            } else if (++declines % 4 == 0) {
                retry_frame = frame + 30;
            }
        }
        return bypassed;
    };
    CHECK(bypassed_frames(SelectOcarinaUpscaler(false, true, true, false, "", true)) == 330);
    CHECK(bypassed_frames(SelectOcarinaUpscaler(true, false, false, false, "", true)) == 330);
    CHECK(bypassed_frames(SelectOcarinaUpscaler(false, true, true, true, "dlss", true)) == 330);
    // Off, it is bypassed on every frame at any resolution.
    CHECK(bypassed_frames(SelectOcarinaUpscaler(false, false, true, false, "", true)) == 330);
}

TEST_CASE("OoT FSR texture LOD bias follows the upscaler, the console mode and failure",
          "[video_core][ocarina]") {
    using enum VideoCommon::OcarinaUpscaleBackend;
    using VideoCommon::KeepOcarinaFsrLodBias;
    using VideoCommon::OcarinaFsrLodBias;
    CHECK(OcarinaFsrLodBias(Fsr) == -1.58f);
    CHECK(OcarinaFsrLodBias(Dlss) == 0.0f);
    CHECK(OcarinaFsrLodBias(Native) == 0.0f);
    CHECK(KeepOcarinaFsrLodBias(true, false, false));
    CHECK_FALSE(KeepOcarinaFsrLodBias(false, false, false));
    CHECK_FALSE(KeepOcarinaFsrLodBias(true, false, true));
    CHECK_FALSE(KeepOcarinaFsrLodBias(true, true, false));
    CHECK_FALSE(KeepOcarinaFsrLodBias(true, true, true));
}

TEST_CASE("FSR temporal sharpness uses the existing stops slider", "[video_core][fsr][ocarina]") {
    CHECK(FSR::RcasSharpnessFromStops(0.0f) == 1.0f);
    CHECK(FSR::RcasSharpnessFromStops(0.81f) == 0.595f);
    CHECK(FSR::RcasSharpnessFromStops(1.0f) == 0.5f);
    CHECK(FSR::RcasSharpnessFromStops(2.0f) == 0.0f);
    CHECK(FSR::RcasSharpnessFromStops(3.0f) == 0.0f);
    CHECK(FSR::RcasSharpnessFromStops(-1.0f) == 1.0f);
}

TEST_CASE("OoT upscale passes are recognised by native program key", "[video_core][ocarina]") {
    using enum VideoCommon::OcarinaUpscalePass;
    using VideoCommon::FindOcarinaUpscalePass;
    // Each key with the shader hash its program lowers to at nx2 f2c6d533ef, and with another one.
    CHECK(FindOcarinaUpscalePass(0x6f9367bd41dc0b58ULL, 0xe40f5efb5480e692ULL) == ThreeQuarter);
    CHECK(FindOcarinaUpscalePass(0x6f9367bd41dc0b58ULL, 0x0123456789abcdefULL) == ThreeQuarter);
    CHECK(FindOcarinaUpscalePass(0xda6df3e54c716df2ULL, 0x6bd913e1f34e83ebULL) == OneToOne);
    CHECK(FindOcarinaUpscalePass(0xda6df3e54c716df2ULL, 0x0123456789abcdefULL) == OneToOne);
    CHECK(FindOcarinaUpscalePass(0xe4cda162ff6009e2ULL, 0x9302bc0d6d1d9bc1ULL) == Scaled);
    CHECK(FindOcarinaUpscalePass(0xe4cda162ff6009e2ULL, 0x0123456789abcdefULL) == Scaled);
    CHECK(FindOcarinaUpscalePass(0xd8efd9f0c95abd80ULL, 0x03bf0ffc7d2d0bedULL) == Scaled);
    CHECK(FindOcarinaUpscalePass(0xd8efd9f0c95abd80ULL, 0x0123456789abcdefULL) == Scaled);
    CHECK(FindOcarinaUpscalePass(0x6093c9143ba0904dULL, 0x4fc573c197e2879cULL) == Scaled);
    CHECK(FindOcarinaUpscalePass(0x6093c9143ba0904dULL, 0x0123456789abcdefULL) == Scaled);
    CHECK(VideoCommon::OcarinaDepthReaderKey == 0x20ab4117f4db5bdbULL);
    // A shader hash alone no longer identifies a pass whose native key is known.
    CHECK(FindOcarinaUpscalePass(0x0123456789abcdefULL, 0xe40f5efb5480e692ULL) == None);
    CHECK(FindOcarinaUpscalePass(0x0123456789abcdefULL, 0x6bd913e1f34e83ebULL) == None);
    CHECK(FindOcarinaUpscalePass(0x0123456789abcdefULL, 0x9302bc0d6d1d9bc1ULL) == None);
    CHECK(FindOcarinaUpscalePass(0x0123456789abcdefULL, 0x03bf0ffc7d2d0bedULL) == None);
    // Passes without a captured native key yet.
    CHECK(FindOcarinaUpscalePass(0, 0xef542df87cacfe9eULL) == ThreeQuarter);
    CHECK(FindOcarinaUpscalePass(0, 0x4c1ae2fe58f30a97ULL) == Scaled);
    CHECK(FindOcarinaUpscalePass(0, 0xc033c3ddc9f0897bULL) == OneToOne);
}

TEST_CASE("OoT's 1440p program at 1:1 is the full-size pass", "[video_core][ocarina]") {
    using enum VideoCommon::OcarinaUpscalePass;
    using VideoCommon::FindOcarinaUpscalePass;
    CHECK(FindOcarinaUpscalePass(0xda6df3e54c716df2ULL, 0x6bd913e1f34e83ebULL) == OneToOne);
    CHECK(FindOcarinaUpscalePass(0xda6df3e54c716df2ULL, 0) == OneToOne);
    CHECK(FindOcarinaUpscalePass(0xd8efd9f0c95abd80ULL, 0) == Scaled);
    CHECK(FindOcarinaUpscalePass(0xe4cda162ff6009e2ULL, 0) == Scaled);
    CHECK(FindOcarinaUpscalePass(0x6f9367bd41dc0b58ULL, 0) == ThreeQuarter);
    CHECK(FindOcarinaUpscalePass(0, 0xc033c3ddc9f0897bULL) == OneToOne);
    CHECK(FindOcarinaUpscalePass(0, 0) == None);
}

TEST_CASE("OoT upscale passes take a scene with their target's shape", "[video_core][ocarina]") {
    using enum VideoCommon::OcarinaUpscalePass;
    using VideoCommon::OcarinaUpscaleSizesMatch;
    // The scaled pass with an ultrawide mod's scene (#1665).
    CHECK(OcarinaUpscaleSizesMatch(Scaled, false, 3440, 1440, 3440, 1440));
    CHECK(OcarinaUpscaleSizesMatch(Scaled, false, 2560, 1080, 2560, 1080));
    CHECK(OcarinaUpscaleSizesMatch(Scaled, false, 3416, 1440, 3416, 1440));
    CHECK(OcarinaUpscaleSizesMatch(Scaled, false, 2580, 1080, 3440, 1440));
    CHECK(OcarinaUpscaleSizesMatch(Scaled, false, 2560, 1440, 3440, 1440));
    CHECK_FALSE(OcarinaUpscaleSizesMatch(Scaled, false, 1920, 1440, 3440, 1440));
    CHECK_FALSE(OcarinaUpscaleSizesMatch(Scaled, false, 3440, 1440, 2580, 1080));
    // The full-size pass is 1:1, whatever its shape.
    CHECK(OcarinaUpscaleSizesMatch(OneToOne, false, 3440, 1440, 3440, 1440));
    CHECK(OcarinaUpscaleSizesMatch(OneToOne, false, 1920, 1080, 1920, 1080));
    CHECK_FALSE(OcarinaUpscaleSizesMatch(OneToOne, false, 1280, 720, 1920, 1080));
    // The 3/4 pass.
    CHECK(OcarinaUpscaleSizesMatch(ThreeQuarter, false, 1920, 1080, 2560, 1440));
    CHECK(OcarinaUpscaleSizesMatch(ThreeQuarter, false, 1440, 810, 1920, 1080));
    CHECK_FALSE(OcarinaUpscaleSizesMatch(ThreeQuarter, false, 2560, 1440, 2560, 1440));
}

TEST_CASE("OoT upscale passes to a 16:9 target take the same scenes as before",
          "[video_core][ocarina]") {
    using enum VideoCommon::OcarinaUpscalePass;
    // The rule of nx2 ee09ba2e04, for every scene size around 16:9.
    const auto before = [](u32 w, u32 h, u32 target_w, u32 target_h) {
        const s64 skew = s64{w} * 9 - s64{h} * 16;
        return w <= target_w && h <= target_h && (skew < 0 ? -skew : skew) <= 32;
    };
    struct Target {
        VideoCommon::OcarinaUpscalePass pass;
        bool full_size;
        u32 width;
        u32 height;
    };
    for (const auto& target : {Target{OneToOne, true, 2560, 1440}, Target{Scaled, true, 2560, 1440},
                               Target{ThreeQuarter, true, 2560, 1440},
                               Target{Scaled, false, 1920, 1080},
                               Target{Scaled, false, 1280, 720}}) {
        u32 taken = 0;
        u32 different = 0;
        for (u32 h = 1; h <= target.height + 8; ++h) {
            for (u32 w = h * 16 / 9 > 40 ? h * 16 / 9 - 40 : 1; w <= h * 16 / 9 + 40; ++w) {
                const bool now = VideoCommon::OcarinaUpscaleSizesMatch(
                    target.pass, target.full_size, w, h, target.width, target.height);
                taken += now;
                different += now != before(w, h, target.width, target.height);
            }
        }
        CHECK(taken > 0);
        CHECK(different == 0);
    }
}
