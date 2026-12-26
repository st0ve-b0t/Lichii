// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/vertex_input_cache.h"

// Ported from jpkto/Lichii e7581fa9f6 (src/tests/video_core/draw_reuse.cpp).

TEST_CASE("Vertex input states are found by every register they are built from",
          "[video_core][vertex_input_cache]") {
    struct State {
        u32 built_from;
    };
    VideoCommon::VertexInputCache<State> cache;
    VideoCommon::VertexInputKey key{.num_attributes = 32, .num_bindings = 32};
    key.attributes[0] = 0x3e400000;
    key.strides[0] = 16;
    CHECK(cache.Find(key, key.Hash()) == nullptr);
    cache.Insert(key, key.Hash(), std::make_shared<const State>(State{1}));
    const auto found = cache.Find(key, key.Hash());
    REQUIRE(found != nullptr);
    CHECK(found->built_from == 1);

    const auto differs = [&](auto&& change) {
        VideoCommon::VertexInputKey other = key;
        change(other);
        return !(other == key) && cache.Find(other, other.Hash()) == nullptr;
    };
    CHECK(differs([](auto& k) { k.attributes[31] = 1; }));
    CHECK(differs([](auto& k) { k.strides[5] = 4; }));
    CHECK(differs([](auto& k) { k.divisors[0] = 2; }));
    CHECK(differs([](auto& k) { k.instanced = 1U << 7; }));
    CHECK(differs([](auto& k) { k.repacked = 1U; }));
    CHECK(differs([](auto& k) { k.num_attributes = 16; }));
    CHECK(differs([](auto& k) { k.num_bindings = 16; }));

    SECTION("a replaced entry stays alive for the commands that recorded it") {
        // Colliding keys: same slot, different registers.
        VideoCommon::VertexInputKey other = key;
        for (u32 value = 1;; ++value) {
            other.attributes[1] = value;
            if (other.Hash() % VideoCommon::VertexInputCache<State>::NumEntries ==
                key.Hash() % VideoCommon::VertexInputCache<State>::NumEntries) {
                break;
            }
        }
        cache.Insert(other, other.Hash(), std::make_shared<const State>(State{2}));
        CHECK(cache.Find(key, key.Hash()) == nullptr);
        CHECK(found->built_from == 1);
        CHECK(cache.Find(other, other.Hash())->built_from == 2);
    }
}

TEST_CASE("Dynamic vertex input detects active stream stride changes",
          "[video_core][vertex_input_cache]") {
    std::array<u32, VideoCommon::VertexInputKey::MaxEntries> recorded{};
    recorded[0] = 12;
    recorded[3] = 48;
    recorded[4] = 48;
    const u32 active_streams = (1U << 0) | (1U << 3) | (1U << 4);

    std::array<u32, VideoCommon::VertexInputKey::MaxEntries> current = recorded;
    const auto get_stride = [&current](u32 stream) { return current[stream]; };

    CHECK_FALSE(VideoCommon::VertexInputStrideChanged(active_streams, recorded, get_stride));

    // Changing an unused stream's stride does not require re-recording.
    current[5] = 64;
    CHECK_FALSE(VideoCommon::VertexInputStrideChanged(active_streams, recorded, get_stride));

    // Changing an active stream's stride (e.g. 48 -> 52 with identical attribute formats) does.
    current[3] = 52;
    CHECK(VideoCommon::VertexInputStrideChanged(active_streams, recorded, get_stride));
}

TEST_CASE("A recorded vertex input holds for the same registers in the same command buffer",
          "[video_core][vertex_input_cache]") {
    VideoCommon::RecordedVertexInput recorded;
    VideoCommon::VertexInputKey key{.num_attributes = 32, .num_bindings = 32};
    CHECK_FALSE(recorded.Holds(key, 0));

    key.attributes[0] = 0x3e400000;
    key.strides[0] = 16;
    recorded.Record(key, 7);
    CHECK(recorded.Holds(key, 7));
    // A submit or a blit since: the command buffer may not have it.
    CHECK_FALSE(recorded.Holds(key, 8));

    // Strides raise only the vertex buffer flags, so the key has to tell them apart.
    VideoCommon::VertexInputKey other = key;
    other.strides[0] = 20;
    CHECK_FALSE(recorded.Holds(other, 7));
    other = key;
    other.attributes[3] = 1;
    CHECK_FALSE(recorded.Holds(other, 7));

    // A lent draw recorded its own.
    recorded.Forget();
    CHECK_FALSE(recorded.Holds(key, 7));
}

TEST_CASE("Built vertex inputs keep their address", "[video_core][vertex_input_cache]") {
    struct State {
        u32 built_from;
    };
    using Inputs = VideoCommon::BuiltVertexInputs<State>;
    Inputs inputs;
    std::vector<const Inputs::Input*> made;
    const auto key_of = [](u32 index) {
        VideoCommon::VertexInputKey key{.num_attributes = 32, .num_bindings = 32};
        key.strides[index % 32] = index + 1;
        return key;
    };
    for (u32 index = 0; index < Inputs::MaxInputs; ++index) {
        made.push_back(inputs.Get(key_of(index), [&](auto& input) { input.state.built_from = index; }));
        REQUIRE(made.back() != nullptr);
    }
    // Those before are found, not built again. There is no room for another.
    const auto never = [](auto&) { FAIL("built again"); };
    bool same = true;
    for (u32 index = 0; index < Inputs::MaxInputs; ++index) {
        const auto* const input = inputs.Get(key_of(index), never);
        same &= input == made[index] && input->state.built_from == index &&
                input->key == key_of(index);
    }
    CHECK(same);
    CHECK(inputs.Get(key_of(Inputs::MaxInputs), never) == nullptr);
}
