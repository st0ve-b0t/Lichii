// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "video_core/nx2_refused_shaders.h"

namespace VideoCore {

Nx2RefusedShaders& Nx2RefusedShaders::Get() {
    static Nx2RefusedShaders instance;
    return instance;
}

void Nx2RefusedShaders::Note(const Key& key, std::string_view reason) {
    std::scoped_lock lock{mutex};
    if (shaders.contains(key)) {
        return;
    }
    if (shaders.size() >= MaxShaders) {
        complete = false;
        return;
    }
    shaders.emplace(key, reason);
}

void Nx2RefusedShaders::Clear() {
    std::scoped_lock lock{mutex};
    shaders.clear();
    complete = true;
}

Nx2RefusedShaders::List Nx2RefusedShaders::Snapshot() const {
    std::scoped_lock lock{mutex};
    return {{shaders.begin(), shaders.end()}, complete};
}

} // namespace VideoCore
