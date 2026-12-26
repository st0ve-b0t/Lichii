// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>

#include "common/common_types.h"

namespace VideoCommon::GpuTrace {

/// Writes a small synthetic trace that needs no game: one Switch 2 channel whose frames are
/// CPU-written images and 3D engine clears (whole and scissored), each presented.
/// Returns false if the file can't be written.
bool WriteSampleTrace(const std::filesystem::path& path);

/// Writes a synthetic trace of 3D draws on the same channel: four frames of a few hundred
/// overlapping quads (indexed and not) from Switch 2 programs, with constant buffer updates,
/// scissor, blend, color mask and viewport changes and clears between them, each presented.
/// With `with_mesh` a mesh program draws half of the quads, and the frames are the same.
bool WriteDrawSampleTrace(const std::filesystem::path& path, bool with_mesh = false);

/// The draw trace with new vertex and index data written before every eighth of a frame, so the
/// buffer cache uploads between draws.
bool WriteUploadSampleTrace(const std::filesystem::path& path);

/// A trace in guest order that works like a game: the guest waits for the frame two before the one
/// it builds, each of three buffers holds a frame's commands, data and target, and presents wait
/// for their frame's syncpoint. For the paces and the bench mode of the replay. With
/// `with_textures` most quads are textured: from textures that stay, that get new texels or
/// another header every frame, that were just cleared as a target, and one that isn't valid. The
/// texture cache deletes an image every frame.
bool WriteGameSampleTrace(const std::filesystem::path& path, u32 frames, u32 draws,
                          bool with_mesh = false, bool with_textures = false);

/// Writes a synthetic trace whose frames each make the texture cache read an image back while it
/// binds a draw's render target, so the host GPU gets a submission in the middle of that draw.
bool WriteReadbackSampleTrace(const std::filesystem::path& path);

} // namespace VideoCommon::GpuTrace
