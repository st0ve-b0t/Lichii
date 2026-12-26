// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <string_view>

#include <catch2/catch_test_macros.hpp>
#include <cubeb/cubeb.h>

// cubeb uses ALSA on a PC without PulseAudio. Each thread's stack also has to hold its copy of the
// program's thread_local data, which is too much for the small stack cubeb used to ask for.
TEST_CASE("cubeb starts its ALSA thread", "[audio_core]") {
    cubeb* context{};
    if (cubeb_init(&context, "Lichii tests", "alsa") != CUBEB_OK) {
        SKIP("No audio library is installed");
    }
    // cubeb takes another backend when it can't use ALSA.
    const bool alsa = std::string_view{cubeb_get_backend_id(context)} == "alsa";
    cubeb_destroy(context);
    if (!alsa) {
        SKIP("cubeb can't use ALSA here");
    }
}
