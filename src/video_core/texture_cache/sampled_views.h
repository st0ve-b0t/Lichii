// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>

#include "common/common_funcs.h"
#include "video_core/texture_cache/image_base.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/texture_cache/types.h"

namespace VideoCommon {

/// Whether TextureCache::PrepareImageView prepares the view's image. Neither the null view, whose
/// image has no valid format and stays CpuModified (uploading it ends in UNREACHABLE, #904), nor a
/// buffer view, which has no image, is prepared.
template <typename ImageViews>
[[nodiscard]] bool PreparesImage(const ImageViews& image_views, ImageViewId id) noexcept {
    return id && id != NULL_IMAGE_VIEW_ID && !image_views[id].IsBuffer();
}

/// Whether TextureCache::PrepareImage would change a sampled image: upload it from guest memory
/// or copy a newer alias into it (SynchronizeAliases).
[[nodiscard]] inline bool SamplingChangesImage(const ImageBase& image) noexcept {
    return True(image.flags & (ImageFlagBits::CpuModified | ImageFlagBits::RefusedLayersDue)) ||
           (!image.aliased_images.empty() && image.newest_alias_tick > image.modification_tick);
}

/// Whether sampling any of the views now needs a resolve that prepares their images (fast draw
/// delta draws keep the previous resolve's views and prepare none).
template <typename Views, typename ImageViews, typename Images>
[[nodiscard]] bool SampledViewsChange(const Views& views, const ImageViews& image_views,
                                      const Images& images) noexcept {
    return std::ranges::any_of(views, [&](const auto& view) {
        return PreparesImage(image_views, view.id) &&
               SamplingChangesImage(images[image_views[view.id].image_id]);
    });
}

/// Whether views resolved in an earlier frame can be sampled as they are. If so, `touch` runs on
/// every image a new resolve would have prepared, which marks it used in this frame. The caller
/// checked that no view was removed since.
template <typename Views, typename ImageViews, typename Images, typename Touch>
[[nodiscard]] bool KeepSampledViews(const Views& views, const ImageViews& image_views,
                                    Images& images, Touch&& touch) {
    if (SampledViewsChange(views, image_views, images)) {
        return false;
    }
    for (const auto& view : views) {
        if (PreparesImage(image_views, view.id)) {
            touch(images[image_views[view.id].image_id]);
        }
    }
    return true;
}

} // namespace VideoCommon
