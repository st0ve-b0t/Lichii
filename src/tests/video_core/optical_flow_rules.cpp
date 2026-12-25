// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "video_core/optical_flow_rules.h"

namespace {

using namespace VideoCore::OpticalFlow;

// A size x size luma image, built pixel by pixel.
struct Image {
    explicit Image(s32 size_) : size{size_}, pixels(static_cast<size_t>(size_ * size_), 0.5f) {}
    float& At(s32 x, s32 y) {
        return pixels[static_cast<size_t>(y * size + x)];
    }
    Luma View() const {
        return Luma{size, size, pixels};
    }
    s32 size;
    std::vector<float> pixels;
};

// A deterministic texture with no repeats: every 5x5 block differs from every other.
float Texture(s32 x, s32 y) {
    const u32 h = static_cast<u32>(x) * 73856093u ^ static_cast<u32>(y) * 19349663u;
    return 0.2f + 0.6f * static_cast<float>((h >> 8) % 1000) / 1000.0f;
}

// The forward search at (x, y) checked against the reverse search at the block it matched, as the
// coarsest level does: the forward vector, its confidence, and whether it survives.
struct Checked {
    Match forward;
    bool consistent;
    float confidence;
};
Checked Check(const Image& current, const Image& previous, s32 x, s32 y, s32 radius) {
    const Match forward = FullSearch(current.View(), previous.View(), x, y, radius);
    const Match back =
        FullSearch(previous.View(), current.View(), x + forward.dx, y + forward.dy, radius);
    const bool consistent = Consistent(forward.dx, forward.dy, static_cast<float>(back.dx),
                                       static_cast<float>(back.dy));
    const Block here = BlockAt(current.View(), x, y);
    const float zero = Cost(here, BlockAt(previous.View(), x, y));
    const bool moving = forward.dx != 0 || forward.dy != 0;
    return {forward, consistent,
            Confidence(moving, zero, forward.cost, Energy(here), 1.0f, consistent)};
}

} // Anonymous namespace

TEST_CASE("Optical flow: true motion survives the reverse check and is trusted",
          "[video_core][optical_flow]") {
    // A unique texture moved by (3, -2) between the frames.
    Image previous(32);
    Image current(32);
    for (s32 y = 0; y < 32; ++y) {
        for (s32 x = 0; x < 32; ++x) {
            previous.At(x, y) = Texture(x, y);
            current.At(x, y) = Texture(x + 3, y - 2);
        }
    }
    const Checked checked = Check(current, previous, 16, 16, 6);
    CHECK(checked.forward.dx == 3);
    CHECK(checked.forward.dy == -2);
    CHECK(checked.consistent);
    CHECK(checked.confidence == Catch::Approx(1.0f));
    // Trusted: the warped value is what is shown.
    CHECK(Generated(0.2f, 0.8f, checked.confidence) == Catch::Approx(0.8f));
}

TEST_CASE("Optical flow: a highlight changing in place is not shown as motion from elsewhere",
          "[video_core][optical_flow]") {
    // A static scene with a unique texture. In the newer frame a button's highlight at the centre
    // changes shape in place; a patch 5 px away, unchanged between the frames, happens to look
    // like the new highlight. The one-way search takes it; the reverse search from there finds
    // that patch where it was, standing still, so the vector does not come back.
    Image previous(32);
    Image current(32);
    for (s32 y = 0; y < 32; ++y) {
        for (s32 x = 0; x < 32; ++x) {
            previous.At(x, y) = Texture(x, y);
            current.At(x, y) = Texture(x, y);
        }
    }
    for (s32 dy = -2; dy <= 2; ++dy) {
        for (s32 dx = -2; dx <= 2; ++dx) {
            const float glow = 0.3f + 0.1f * static_cast<float>((dx * dx + dy * dy) % 5);
            current.At(16 + dx, 16 + dy) = glow;
            // The look-alike, in both frames.
            previous.At(21 + dx, 16 + dy) = glow;
            current.At(21 + dx, 16 + dy) = glow;
        }
    }
    const Checked checked = Check(current, previous, 16, 16, 6);
    // The one-way match is the look-alike...
    CHECK(checked.forward.dx == 5);
    CHECK(checked.forward.dy == 0);
    // ...which the reverse check rejects: nothing is trusted, the nearer real frame is shown.
    CHECK_FALSE(checked.consistent);
    CHECK(checked.confidence == Catch::Approx(0.0f));
    CHECK(Generated(0.2f, 0.8f, checked.confidence) == Catch::Approx(0.2f));
}

TEST_CASE("Optical flow: an exactly repeated pattern passes both ways, and its edge falls back",
          "[video_core][optical_flow]") {
    // Evenly spaced steps (a period of 6 px) moving by -4 px, beside a unique texture. This pins
    // the check's known limit and why it is harmless.
    Image previous(48);
    Image current(48);
    const auto stairs = [](s32 x, s32 y) {
        return ((((x % 6) + 6) % 6) < 2 ? 0.8f : 0.3f) + 0.002f * static_cast<float>(y);
    };
    for (s32 y = 0; y < 48; ++y) {
        for (s32 x = 0; x < 48; ++x) {
            previous.At(x, y) = x < 30 ? stairs(x, y) : Texture(x, y);
            current.At(x, y) = x < 30 ? stairs(x - 4, y) : Texture(x, y);
        }
    }
    // Inside the steps the one-way search takes the alias a period away (+2, shorter than -4),
    // and so does the reverse one (-2): the pattern fools both directions alike, and the vector
    // passes. Shifting an exact pattern by a period shows the same picture, so nothing is
    // invented there.
    const Checked inside = Check(current, previous, 20, 24, 6);
    CHECK(inside.forward.dx == 2);
    CHECK(inside.consistent);
    // At the pattern's edge the forward search finds the true -4, while the reverse one, from a
    // block that is still all steps, takes the alias: the true vector is rejected, and that pixel
    // falls back to the nearer real frame, which is safe.
    const Checked edge = Check(current, previous, 27, 24, 6);
    CHECK(edge.forward.dx == -4);
    CHECK_FALSE(edge.consistent);
    CHECK(edge.confidence == Catch::Approx(0.0f));
}

TEST_CASE("Optical flow: a perfectly matched high-contrast edge stays under full trust",
          "[video_core][optical_flow]") {
    // A black/white step edge moved by 1 px. The cost caps each tap at TAP_LIMIT, so standing still
    // costs at most 25 * TAP_LIMIT, while the energy is not capped (12 here): the perfect match is
    // trusted 0.42, and held partly toward the nearer real frame. Documented, and the conservative
    // side (see Energy).
    Image previous(32);
    Image current(32);
    for (s32 y = 0; y < 32; ++y) {
        for (s32 x = 0; x < 32; ++x) {
            previous.At(x, y) = x < 16 ? 0.0f : 1.0f;
            current.At(x, y) = x < 17 ? 0.0f : 1.0f;
        }
    }
    const Checked checked = Check(current, previous, 16, 16, 6);
    CHECK(checked.forward.dx == -1);
    CHECK(checked.forward.dy == 0);
    CHECK(checked.consistent);
    CHECK(checked.confidence == Catch::Approx(0.42f).margin(0.01f));
}

TEST_CASE("Optical flow: an untrusted pixel shows the nearer real frame, not a blend",
          "[video_core][optical_flow]") {
    // Before the midpoint the older frame is the nearer one, from it the newer.
    CHECK(NearerFrame(0.2f, 0.8f, 0.25f) == Catch::Approx(0.2f));
    CHECK(NearerFrame(0.2f, 0.8f, 0.5f) == Catch::Approx(0.8f));
    CHECK(NearerFrame(0.2f, 0.8f, 0.75f) == Catch::Approx(0.8f));
    // Untrusted: that frame exactly, no mix of the two (which would double what moved).
    CHECK(Generated(NearerFrame(0.2f, 0.8f, 0.5f), 0.4f, 0.0f) == Catch::Approx(0.8f));
}

TEST_CASE("Optical flow: confidence follows the advantage over standing still",
          "[video_core][optical_flow]") {
    // No motion is fully trusted (there is nothing to bring from elsewhere).
    CHECK(Confidence(false, 0.4f, 0.4f, 1.0f, 1.0f, true) == Catch::Approx(1.0f));
    // A vector that explains the block no better than standing still is not trusted at all.
    CHECK(Confidence(true, 0.4f, 0.4f, 1.0f, 1.0f, true) == Catch::Approx(0.0f));
    // Half the trust advantage: half the trust.
    CHECK(Confidence(true, 0.65f, 0.4f, 1.0f, 1.0f, true) == Catch::Approx(0.5f));
    // Never more trusted than the coarser level was, and never when the reverse check failed.
    CHECK(Confidence(true, 1.4f, 0.4f, 1.0f, 0.25f, true) == Catch::Approx(0.25f));
    CHECK(Confidence(true, 1.4f, 0.4f, 1.0f, 1.0f, false) == Catch::Approx(0.0f));
}

TEST_CASE("Optical flow: the reverse check's tolerance is one coarse pixel, and no motion passes",
          "[video_core][optical_flow]") {
    CHECK(Consistent(4, -3, -4.0f, 3.0f));
    CHECK(Consistent(4, -3, -3.4f, 3.4f));
    CHECK_FALSE(Consistent(4, -3, -2.0f, 3.0f));
    CHECK_FALSE(Consistent(4, -3, 0.0f, 0.0f));
    // The boundary: a miss of exactly one coarse pixel (an axis neighbour) passes, one of a
    // diagonal neighbour (1.414) does not.
    CHECK(Consistent(4, -3, -3.0f, 3.0f));
    CHECK_FALSE(Consistent(4, -3, -3.0f, 2.0f));
    CHECK(Consistent(0, 0, 0.5f, 0.0f));
    // No motion is never rejected, whatever the reverse search found there.
    CHECK(Consistent(0, 0, 5.0f, -3.0f));
}
