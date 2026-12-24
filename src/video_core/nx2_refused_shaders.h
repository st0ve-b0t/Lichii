// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <compare>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/stage.h"

namespace VideoCore {

/// The current game's shaders that Lichii could not translate, for bug reports: which and why,
/// never their code.
class Nx2RefusedShaders {
public:
    static constexpr size_t MaxShaders = 4096;

    /// The hash of a shader, by how far its translation came. The other one is 0.
    struct Key {
        u64 native_key{};  ///< Of the native program, as shader dumps name it
        u64 shader_hash{}; ///< Of the lowered program, once there is one
        Shader::Stage stage{};

        auto operator<=>(const Key&) const = default;
    };
    struct List {
        std::vector<std::pair<Key, std::string>> shaders; ///< With the first reason of each
        bool complete;
    };

    static Nx2RefusedShaders& Get();

    void Note(const Key& key, std::string_view reason);
    void Clear();
    [[nodiscard]] List Snapshot() const;

private:
    mutable std::mutex mutex;
    std::map<Key, std::string> shaders;
    bool complete{true};
};

} // namespace VideoCore
