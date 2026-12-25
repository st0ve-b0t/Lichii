// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <span>

#include "common/common_types.h"

// The rules of the optical flow frame generation's matcher, as plain functions of small inputs, so
// that they can be tested without a GPU. GLSL cannot include this header, and nothing ties the
// shaders to it but this comment: a change here is a change there, by hand.
//
// host_shaders/frame_gen_flow_search.comp mirrors TAP_LIMIT and Cost, Energy, MOTION_COST and the
// coarsest level's FullSearch, Consistent and its tolerance (the shader also takes no motion and
// the cost of no motion for a rejected vector), and Confidence. It does not mirror the finer
// levels' search around the coarser vectors, nor its clamp of the reverse lookup's position
// (BlockAt clamps the block's reads instead). frame_gen_interpolation.comp applies NearerFrame
// and Generated to all four channels, with the confidence of the nearest motion cell.
//
// Not mirrored here, beyond the above:
// - the interpolation's static-pixel shortcut: a pixel whose two frames differ by less than
//   STATIC_THRESHOLD is a blend of the two, and never reaches these rules;
// - "moving" in Confidence is the integer vector, before the shader's sub-pixel step;
// - the shader stores the confidence as a half float (the motion images are RGBA16F).
namespace VideoCore::OpticalFlow {

/// Per-tap difference cap, so a few mismatched taps (a static HUD edge in the block) cannot
/// outweigh the rest of the block.
constexpr float TAP_LIMIT = 0.1f;

/// In the coarsest level's full search, ties go to the smaller motion.
constexpr float MOTION_COST = 0.002f;

/// How far, in the coarsest level's pixels, the reverse vector may miss the way back. One pixel of
/// that level is 32 of the frame: the test separates a correspondence from a match elsewhere, and
/// the finer levels refine within it.
constexpr float CONSISTENCY_TOLERANCE = 1.0f;

/// The share of the block's structure (its zero-mean energy) by which the chosen motion must beat
/// no motion to be fully trusted. Half: a vector that explains the block only somewhat better
/// than standing still is moved toward the nearer real frame in proportion.
constexpr float TRUST_ADVANTAGE = 0.5f;

/// A luma image of one pyramid level, row-major, read clamped to its edges.
struct Luma {
    s32 width;
    s32 height;
    std::span<const float> pixels;

    [[nodiscard]] float At(s32 x, s32 y) const {
        x = std::clamp(x, 0, width - 1);
        y = std::clamp(y, 0, height - 1);
        return pixels[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)];
    }
};

using Block = std::array<float, 25>;

/// The 5x5 block centred on (x, y).
[[nodiscard]] inline Block BlockAt(const Luma& luma, s32 x, s32 y) {
    Block block{};
    size_t i = 0;
    for (s32 dy = -2; dy <= 2; ++dy) {
        for (s32 dx = -2; dx <= 2; ++dx) {
            block[i++] = luma.At(x + dx, y + dy);
        }
    }
    return block;
}

[[nodiscard]] inline float Mean(const Block& block) {
    float sum = 0.0f;
    for (const float value : block) {
        sum += value;
    }
    return sum / 25.0f;
}

/// The block's structure: the sum of its taps' distances from its mean, not capped. The cost's taps
/// are capped at TAP_LIMIT, so on a high-contrast block the advantage over standing still cannot
/// reach the energy: a perfect match there stays under full trust (a 0/1 step edge: 0.42) and is
/// held partly toward the nearer real frame. That is the conservative side. Capping the energy as
/// the cost is capped was measured and rejected: it also fully trusts false matches on
/// high-contrast blocks, and on the Steam Deck raised the out-of-range pixels by 14 % on a pan
/// and 60 % in a menu.
[[nodiscard]] inline float Energy(const Block& block) {
    const float mean = Mean(block);
    float energy = 0.0f;
    for (const float value : block) {
        energy += std::abs(value - mean);
    }
    return energy;
}

/// The matching cost of two blocks: each compared without its mean (so a fade does not move the
/// match), each tap's difference capped at TAP_LIMIT.
[[nodiscard]] inline float Cost(const Block& current, const Block& previous) {
    const float current_mean = Mean(current);
    const float previous_mean = Mean(previous);
    float sum = 0.0f;
    for (size_t i = 0; i < current.size(); ++i) {
        sum += std::min(std::abs((current[i] - current_mean) - (previous[i] - previous_mean)),
                        TAP_LIMIT);
    }
    return sum;
}

struct Match {
    s32 dx;
    s32 dy;
    /// The cost of that offset, without the motion penalty.
    float cost;
};

/// The coarsest level's full search: the offset within `radius` where `previous` around
/// (x, y) + d best matches `current` around (x, y), ties going to the smaller motion.
[[nodiscard]] inline Match FullSearch(const Luma& current, const Luma& previous, s32 x, s32 y,
                                      s32 radius) {
    const Block here = BlockAt(current, x, y);
    Match best{0, 0, Cost(here, BlockAt(previous, x, y))};
    float best_cost = best.cost;
    for (s32 dy = -radius; dy <= radius; ++dy) {
        for (s32 dx = -radius; dx <= radius; ++dx) {
            const float raw = Cost(here, BlockAt(previous, x + dx, y + dy));
            const float cost = raw + MOTION_COST * std::sqrt(static_cast<float>(dx * dx + dy * dy));
            if (cost < best_cost) {
                best_cost = cost;
                best = Match{dx, dy, raw};
            }
        }
    }
    return best;
}

/// Forward-backward consistency: the forward vector (dx, dy) found at a block, and the reverse
/// search's vector (back_x, back_y) found at the block it matched. A correspondence comes back to
/// where it started; a match elsewhere that only looked good one way does not. No motion is never
/// rejected (there is nothing brought from elsewhere).
[[nodiscard]] inline bool Consistent(s32 dx, s32 dy, float back_x, float back_y) {
    if (dx == 0 && dy == 0) {
        return true;
    }
    const float miss_x = static_cast<float>(dx) + back_x;
    const float miss_y = static_cast<float>(dy) + back_y;
    return std::sqrt(miss_x * miss_x + miss_y * miss_y) <= CONSISTENCY_TOLERANCE;
}

/// How much the chosen motion is to be trusted, from 0 (show the nearer real frame) to 1 (use
/// the warp). `zero_cost` and `best_cost` are the costs of no motion and of the chosen motion,
/// `energy` the block's structure, `coarser` the confidence of the coarser level here (1 at the
/// coarsest), `consistent` the coarsest level's consistency (true on the finer levels).
[[nodiscard]] inline float Confidence(bool moving, float zero_cost, float best_cost, float energy,
                                      float coarser, bool consistent) {
    if (!consistent) {
        return 0.0f;
    }
    float confidence = 1.0f;
    if (moving) {
        const float advantage = zero_cost - best_cost;
        confidence = std::clamp(advantage / std::max(TRUST_ADVANTAGE * energy, 1e-4f), 0.0f, 1.0f);
    }
    return std::min(confidence, coarser);
}

/// The real frame shown where the motion is not trusted: the nearer one to the generated frame's
/// time (`blend` from 0, the older frame, to 1, the newer). A blend of the two would show both
/// versions of whatever moved.
[[nodiscard]] inline float NearerFrame(float older, float newer, float blend) {
    return blend < 0.5f ? older : newer;
}

/// The generated value from the warped one and the nearer real frame, weighted by the
/// confidence: where the match is not trusted, the real frame is shown.
[[nodiscard]] inline float Generated(float nearer_frame, float warped, float confidence) {
    return nearer_frame + (warped - nearer_frame) * confidence;
}

} // namespace VideoCore::OpticalFlow
