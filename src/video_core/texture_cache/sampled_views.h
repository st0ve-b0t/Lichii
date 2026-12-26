// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>

#include <boost/container/small_vector.hpp>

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

/// The views resolved for a draw, the generations of their slots and the header table they were read
/// through. While they stand, resolving the same header indices from unchanged headers returns
/// them again, whatever happened to other views.
struct ResolvedViews {
    boost::container::small_vector<u32, 32> generations;
    GPUVAddr table_address{};
    u32 table_limit{};
    u64 table_changes{};
    bool has_null{}; ///< one is the null view, which may stand for an image that failed to be made

    template <typename Views, typename ImageViews, typename Table>
    void Keep(const Views& views, const ImageViews& image_views, const Table& table) {
        generations.clear();
        has_null = false;
        for (const auto& view : views) {
            generations.push_back(image_views.Generation(view.id));
            has_null |= !view.id || view.id == NULL_IMAGE_VIEW_ID;
        }
        table_address = table.current_gpu_addr;
        table_limit = table.current_limit;
        table_changes = table.changes;
    }

    /// Every view is the one resolved then: deleting it, dropping it or scaling its image moves
    /// its slot's generation on. A table invalidated since is read again, and gives an unchanged
    /// header the view it had (TextureCache's image_views keeps it as long as the view lives),
    /// but tries again to make one that failed. The caller compares the headers.
    template <typename Views, typename ImageViews, typename Table>
    [[nodiscard]] bool Stand(const Views& views, const ImageViews& image_views,
                             const Table& table) const noexcept {
        if (table_address != table.current_gpu_addr || table_limit != table.current_limit ||
            (has_null && table_changes != table.changes) || generations.size() != views.size()) {
            return false;
        }
        size_t index = 0;
        return std::ranges::all_of(views, [&](const auto& view) {
            const u32 generation = generations[index++];
            return !view.id || view.id == NULL_IMAGE_VIEW_ID ||
                   (image_views.contains(view.id) &&
                    image_views.Generation(view.id) == generation);
        });
    }
};

} // namespace VideoCommon
