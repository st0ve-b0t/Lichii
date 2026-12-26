// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "audio_core/common/feature_support.h"
#include "audio_core/renderer/behavior/behavior_info.h"
#include "audio_core/renderer/behavior/info_updater.h"
#include "audio_core/renderer/effect/effect_context.h"
#include "audio_core/renderer/effect/effect_info_base.h"
#include "audio_core/renderer/mix/mix_context.h"
#include "audio_core/renderer/splitter/splitter_context.h"

namespace AudioCore::Renderer {
namespace {

constexpr s32 MixCount = 2;
constexpr s32 EffectCount = 3;
// Room past what the context is told about, so an id out of range lands where the test can see it.
constexpr size_t Spare = 2;
constexpr s32 Canary = 0x5a5a;
constexpr size_t HeaderSize = 0x40;

struct Effect : EffectInfoBase {
    void Set(s32 mix, s32 order) {
        mix_id = mix;
        process_order = order;
    }
};
static_assert(sizeof(Effect) == sizeof(EffectInfoBase));

struct MixUpdate {
    explicit MixUpdate(u32 revision) {
        behavior.SetUserLibRevision(EncodeRevision(revision, false));
        orders.fill(Canary);
        const std::span mix_orders = std::span{orders}.subspan(1);
        mixes.reserve(MixCount + Spare);
        for (size_t i = 0; i < MixCount + Spare; ++i) {
            mixes.emplace_back(i == 1 ? mix_orders.first(EffectCount) : std::span<s32>{},
                               i == 1 ? EffectCount : 0, behavior);
        }
        context.Initialize(sorted, std::span{mixes}.first(MixCount), MixCount, mix_orders,
                           EffectCount, node_states, node_states.size(), edges, edges.size());
        effect_context.Initialize(
            std::span<EffectInfoBase>{static_cast<EffectInfoBase*>(effects.data()), effects.size()},
            EffectCount, {}, {}, 0);

        records[0].in_use = true;
        records[0].buffer_count = 2;
        records[0].mix_id = FinalMixId;
        records[0].dest_mix_id = UnusedMixId;
        records[0].dest_splitter_id = UnusedSplitterId;
        records[1] = records[0];
        records[1].mix_id = 1;
        records[1].dest_mix_id = FinalMixId;
    }

    Result Run() {
        const bool dirty_only = behavior.IsMixInParameterDirtyOnlyUpdateSupported();
        const size_t prefix = dirty_only ? sizeof(MixInfo::InDirtyParameter) : 0;
        std::vector<u8> input(HeaderSize + prefix + sizeof(records));
        std::vector<u8> output(HeaderSize);
        const auto mix_size = static_cast<u32>(prefix + sizeof(records));
        std::memcpy(input.data() + 0x18, &mix_size, sizeof(mix_size));
        if (dirty_only) {
            MixInfo::InDirtyParameter dirty{};
            dirty.count = MixCount;
            std::memcpy(input.data() + HeaderSize, &dirty, sizeof(dirty));
        }
        std::memcpy(input.data() + HeaderSize + prefix, records.data(), sizeof(records));
        InfoUpdater updater{input, output, nullptr, behavior};
        return updater.UpdateMixes(context, 48, effect_context, splitters);
    }

    bool SpareUntouched() const {
        return std::none_of(mixes.begin() + MixCount, mixes.end(),
                            [](const MixInfo& mix) { return mix.in_use; });
    }

    BehaviorInfo behavior;
    std::array<s32, EffectCount + 2> orders{};
    std::vector<MixInfo> mixes;
    std::array<MixInfo*, MixCount> sorted{};
    std::array<u8, 0x100> node_states{};
    std::array<u8, 0x100> edges{};
    MixContext context;
    std::array<Effect, EffectCount> effects{};
    EffectContext effect_context;
    SplitterContext splitters;
    std::array<MixInfo::InParameter, MixCount> records{};
};

} // namespace

TEST_CASE("Mix updates keep ids and counts inside the mixes", "[audio_core][mix_update]") {
    // Revision 1 has no splitters, 6 sends every mix and 7 only the changed ones.
    const u32 revision = GENERATE(1u, 6u, 7u);
    INFO("revision " << revision);
    MixUpdate update{revision};
    auto& record = update.records[1];

    SECTION("valid mixes") {
        CHECK(update.Run() == ResultSuccess);
        CHECK(update.mixes[1].in_use);
        CHECK(update.mixes[1].dst_mix_id == FinalMixId);
        CHECK(update.mixes[1].distance_from_final_mix == 1);
    }
    SECTION("mix id outside the mixes") {
        record.mix_id = GENERATE(-1, MixCount, MixCount + 1);
        CHECK(update.Run() == Service::Audio::ResultInvalidUpdateInfo);
        CHECK(update.SpareUntouched());
    }
    SECTION("destination outside the mixes") {
        record.dest_mix_id = GENERATE(-1, MixCount, MixCount + 1);
        CHECK(update.Run() == Service::Audio::ResultInvalidUpdateInfo);
        CHECK_FALSE(update.mixes[1].in_use);
    }
    SECTION("more buffers than a mix has volumes for") {
        record.buffer_count = MaxMixBuffers + 1;
        CHECK(update.Run() == Service::Audio::ResultInvalidUpdateInfo);
        CHECK_FALSE(update.mixes[1].in_use);
    }
    SECTION("every buffer a mix has volumes for") {
        record.buffer_count = MaxMixBuffers;
        CHECK(update.Run() == ResultSuccess);
        CHECK(update.mixes[1].buffer_count == MaxMixBuffers);
    }
    SECTION("a splitter that does not exist is no destination") {
        record.dest_mix_id = UnusedMixId;
        record.dest_splitter_id = GENERATE(-2, 0, 0x100000);
        CHECK(update.Run() == ResultSuccess);
        CHECK(update.Run() == ResultSuccess);
        CHECK(update.mixes[1].in_use);
    }
}

TEST_CASE("A mix keeps its other effects when one has an order it has no slot for",
          "[audio_core][mix_update]") {
    MixUpdate update{7};
    update.effects[0].Set(1, GENERATE(-1, EffectCount, EffectCount + 1));
    update.effects[1].Set(1, 0);
    update.effects[2].Set(1, EffectCount - 1);
    CHECK(update.Run() == ResultSuccess);
    CHECK(update.orders == std::array<s32, EffectCount + 2>{Canary, 1, -1, 2, Canary});
}

} // namespace AudioCore::Renderer
