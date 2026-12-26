// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/slot_vector.h"
#include "video_core/texture_cache/image_base.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/texture_cache/image_view_info.h"
#include "video_core/texture_cache/image_view_slots.h"
#include "video_core/texture_cache/sampled_views.h"

namespace {

using VideoCommon::ImageBase;
using VideoCommon::ImageFlagBits;
using VideoCommon::ImageId;
using VideoCommon::ImageInfo;
using VideoCommon::ImageType;
using VideoCommon::ImageViewBase;
using VideoCommon::ImageViewId;
using VideoCommon::ImageViewInfo;
using VideoCommon::ImageViewType;
using VideoCore::Surface::PixelFormat;

ImageInfo Info() {
    ImageInfo info;
    info.format = PixelFormat::A8B8G8R8_UNORM;
    info.type = ImageType::e2D;
    info.size = {64, 64, 1};
    info.resources.levels = 1;
    info.resources.layers = 1;
    return info;
}

struct View {
    ImageViewId id;
};

/// Images and views laid out as TextureCache makes them: the null image and view first.
struct Cache {
    Cache() {
        REQUIRE(images.insert(VideoCommon::NullImageParams{}) == VideoCommon::NULL_IMAGE_ID);
        REQUIRE(views.insert(VideoCommon::NullImageViewParams{}) ==
                VideoCommon::NULL_IMAGE_VIEW_ID);
    }

    ImageId AddImage() {
        const ImageId id = images.insert(Info(), 0x10000, 0x10000);
        images[id].flags &= ~ImageFlagBits::CpuModified; // uploaded
        return id;
    }

    ImageViewId AddView(ImageId image) {
        const ImageViewInfo info{ImageViewType::e2D, PixelFormat::A8B8G8R8_UNORM};
        return views.insert(info, images[image].info, image, 0x10000);
    }

    bool Change(std::vector<View> sampled) const {
        return VideoCommon::SampledViewsChange(sampled, views, images);
    }

    Common::SlotVector<ImageBase> images;
    Common::SlotVector<ImageViewBase> views;
};

} // namespace

TEST_CASE("The null view is never prepared", "[video_core][texture_cache]") {
    Cache cache;
    // Its image has no valid format and stays CpuModified: preparing it uploads it (#904).
    REQUIRE(True(cache.images[VideoCommon::NULL_IMAGE_ID].flags & ImageFlagBits::CpuModified));
    CHECK_FALSE(VideoCommon::PreparesImage(cache.views, VideoCommon::NULL_IMAGE_VIEW_ID));
    CHECK_FALSE(cache.Change({{VideoCommon::NULL_IMAGE_VIEW_ID}}));

    // A draw sampling an uploaded texture beside a null one changes nothing.
    const ImageViewId view = cache.AddView(cache.AddImage());
    CHECK_FALSE(cache.Change({{VideoCommon::NULL_IMAGE_VIEW_ID}, {view}}));
}

TEST_CASE("Buffer views and empty ids are never prepared", "[video_core][texture_cache]") {
    Cache cache;
    ImageInfo info;
    info.type = ImageType::Buffer;
    info.format = PixelFormat::R32_UINT;
    info.size = {256, 1, 1};
    const ImageViewInfo view_info{ImageViewType::Buffer, PixelFormat::R32_UINT};
    const ImageViewId buffer = cache.views.insert(info, view_info, 0x20000);
    // A buffer view points at the null image.
    REQUIRE(cache.views[buffer].image_id == VideoCommon::NULL_IMAGE_ID);
    CHECK_FALSE(VideoCommon::PreparesImage(cache.views, buffer));
    CHECK_FALSE(VideoCommon::PreparesImage(cache.views, ImageViewId{}));
    CHECK_FALSE(cache.Change({{buffer}, {ImageViewId{}}}));
}

TEST_CASE("A sampled image with an upload pending changes", "[video_core][texture_cache]") {
    Cache cache;
    const ImageId image = cache.AddImage();
    const ImageViewId view = cache.AddView(image);
    CHECK(VideoCommon::PreparesImage(cache.views, view));
    CHECK_FALSE(cache.Change({{view}}));
    cache.images[image].flags |= ImageFlagBits::CpuModified;
    CHECK(cache.Change({{view}}));
}

TEST_CASE("A sampled image changes while a newer alias has not been copied in",
          "[video_core][texture_cache]") {
    Cache cache;
    const ImageId sampled = cache.AddImage();
    const ImageId target = cache.AddImage();
    const ImageViewId view = cache.AddView(sampled);
    REQUIRE(AddImageAlias(cache.images[sampled], cache.images[target], sampled, target));
    VideoCommon::SetModificationTick(cache.images, cache.images[sampled], 4);
    VideoCommon::SetModificationTick(cache.images, cache.images[target], 3);
    CHECK_FALSE(cache.Change({{view}}));

    // A draw renders into the alias (TextureCache::MarkModification): the next sample copies it.
    VideoCommon::SetModificationTick(cache.images, cache.images[target], 5);
    CHECK(cache.Change({{view}}));

    // As SynchronizeAliases leaves it after the copy.
    VideoCommon::SetModificationTick(cache.images, cache.images[sampled], 5);
    cache.images[sampled].newest_alias_tick = 5;
    CHECK_FALSE(cache.Change({{view}}));

    // A newer alias deleted before it was copied leaves nothing to copy.
    VideoCommon::SetModificationTick(cache.images, cache.images[target], 6);
    cache.images[sampled].aliased_images.clear();
    CHECK_FALSE(cache.Change({{view}}));
}

TEST_CASE("Views kept from an earlier frame mark their images used, or are resolved again",
          "[video_core][texture_cache]") {
    Cache cache;
    const ImageId image = cache.AddImage();
    const std::vector<View> sampled{
        {VideoCommon::NULL_IMAGE_VIEW_ID}, {cache.AddView(image)}, {ImageViewId{}}};
    std::vector<ImageBase*> touched;
    const auto keep = [&] {
        touched.clear();
        return VideoCommon::KeepSampledViews(sampled, cache.views, cache.images,
                                             [&](ImageBase& used) { touched.push_back(&used); });
    };
    CHECK(keep());
    CHECK(touched == std::vector<ImageBase*>{&cache.images[image]});

    // The guest wrote it between the frames.
    cache.images[image].flags |= ImageFlagBits::CpuModified;
    CHECK_FALSE(keep());
    CHECK(touched.empty());
    cache.images[image].flags &= ~ImageFlagBits::CpuModified;

    // Something rendered to an alias of it.
    const ImageId alias = cache.AddImage();
    cache.images[image].aliased_images.push_back({.copies = {}, .id = alias});
    cache.images[image].modification_tick = 1;
    cache.images[image].newest_alias_tick = 2;
    CHECK_FALSE(keep());
    CHECK(touched.empty());
    cache.images[image].modification_tick = 2;
    CHECK(keep());
}

TEST_CASE("Resolved views stand while the draw's own views and table do",
          "[video_core][texture_cache]") {
    struct Table {
        GPUVAddr current_gpu_addr{0x5000};
        u32 current_limit{255};
        u64 changes{3};
    } table;
    Cache cache;
    VideoCommon::ImageViewSlots<ImageViewBase> slots;
    REQUIRE(slots.insert(VideoCommon::NullImageViewParams{}) == VideoCommon::NULL_IMAGE_VIEW_ID);
    const ImageId image = cache.AddImage();
    const auto add = [&] {
        const ImageViewInfo info{ImageViewType::e2D, PixelFormat::A8B8G8R8_UNORM};
        return slots.insert(info, cache.images[image].info, image, u64{0x10000});
    };
    const ImageViewId first = add();
    const ImageViewId second = add();
    const ImageViewId other = add();
    const std::vector<View> views{{first}, {second}, {first}};
    VideoCommon::ResolvedViews resolved;
    resolved.Keep(views, slots, table);
    CHECK(resolved.Stand(views, slots, table));

    // Another view goes, and the table is invalidated for it: its headers are read again.
    slots.erase(other);
    ++table.changes;
    CHECK(resolved.Stand(views, slots, table));

    SECTION("a view that is deleted, or whose slot a new view took") {
        slots.erase(second);
        CHECK_FALSE(resolved.Stand(views, slots, table));
        // `other`'s slot is free too: take both.
        const ImageViewId a = add();
        const ImageViewId b = add();
        REQUIRE((a == second || b == second));
        CHECK_FALSE(resolved.Stand(views, slots, table));
    }
    SECTION("a view whose image changed its scale") {
        slots.BumpGeneration(first);
        CHECK_FALSE(resolved.Stand(views, slots, table));
    }
    SECTION("another table") {
        table.current_gpu_addr += 32;
        CHECK_FALSE(resolved.Stand(views, slots, table));
        table.current_gpu_addr -= 32;
        table.current_limit = 127;
        CHECK_FALSE(resolved.Stand(views, slots, table));
    }
    SECTION("the null view may be an image that could not be made: a new read tries again") {
        const std::vector<View> with_null{{first}, {VideoCommon::NULL_IMAGE_VIEW_ID}};
        resolved.Keep(with_null, slots, table);
        CHECK(resolved.Stand(with_null, slots, table));
        ++table.changes;
        CHECK_FALSE(resolved.Stand(with_null, slots, table));
        // Kept anew without it, nothing of it stays.
        resolved.Keep(views, slots, table);
        ++table.changes;
        CHECK(resolved.Stand(views, slots, table));
    }
}
