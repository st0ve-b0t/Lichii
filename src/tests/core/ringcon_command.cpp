// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstring>
#include <span>

#include <catch2/catch_test_macros.hpp>

#include "core/hle/service/kernel_helpers.h"
#include "hid_core/hidbus/ringcon.h"
#include "tests/audio_core/sysmix_test_context.h"

TEST_CASE("Ring-Con calibration commands shorter than the calibration are refused",
          "[core][hid]") {
    SysmixTests::Context context;
    Service::KernelHelpers::ServiceContext service_context{context.system, "ringcon-test"};
    {
        Service::HID::RingController ring{context.system, service_context};

        // The command id, then the calibration.
        std::array<u8, 0x14> command{};
        constexpr u32 SaveCalData = 0x10011A04;
        std::memcpy(command.data(), &SaveCalData, sizeof(SaveCalData));

        CHECK_FALSE(ring.SetCommand(std::span{command}.first(8)));
        CHECK_FALSE(ring.SetCommand(std::span{command}.first(0x13)));
        CHECK(ring.SetCommand(command));
    }
}
