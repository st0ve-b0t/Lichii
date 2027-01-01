// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/texture_cache/types.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/texture_cache/accelerated_swizzle.h"

namespace VideoCommon {
struct SwizzleParameters;
}

namespace Vulkan {

using VideoCommon::Accelerated::BlockLinearSwizzle3DParams;

class Device;
class StagingBufferPool;
class Scheduler;
class Image;
struct StagingBufferRef;

class ComputePass {
public:
    explicit ComputePass(const Device& device, Scheduler& scheduler, DescriptorPool& descriptor_pool,
                         vk::Span<VkDescriptorSetLayoutBinding> bindings,
                         vk::Span<VkDescriptorUpdateTemplateEntry> templates,
                         const DescriptorBankInfo& bank_info,
                         vk::Span<VkPushConstantRange> push_constants, std::span<const u32> code,
                         std::optional<u32> optional_subgroup_size = std::nullopt,
                         bool defer_pipeline = false);
    ~ComputePass();

protected:
    vk::Pipeline CreatePipeline(const VkSpecializationInfo* specialization,
                                std::optional<u32> subgroup_size = std::nullopt);

    const Device& device;
    vk::DescriptorUpdateTemplate descriptor_template;
    vk::PipelineLayout layout;
    vk::Pipeline pipeline;
    vk::DescriptorSetLayout descriptor_set_layout;
    DescriptorAllocator descriptor_allocator;

private:
    vk::ShaderModule module;
};

class VertexRepackPass final : public ComputePass {
public:
    VertexRepackPass(const Device& device, Scheduler& scheduler, DescriptorPool& descriptor_pool,
                     StagingBufferPool& staging_pool, ComputePassDescriptorQueue& descriptor_queue);
    /// Returns nothing when the range exceeds the device limits or the source buffer; the binding
    /// is then left as is.
    std::optional<std::pair<VkBuffer, VkDeviceSize>> Assemble(VkBuffer source, u32 offset, u32 size,
                                                              u64 buffer_size);

private:
    Scheduler& scheduler;
    StagingBufferPool& staging_pool;
    ComputePassDescriptorQueue& descriptor_queue;
};

class DepthStencilPackPass final : public ComputePass {
public:
    DepthStencilPackPass(const Device& device, Scheduler& scheduler,
                         DescriptorPool& descriptor_pool, ComputePassDescriptorQueue& queue);
    /// Packs depth and stencil planes into the guest's D24S8 words, or unpacks them (unpack).
    void Convert(VkBuffer buffer, VkDeviceSize depth_offset, VkDeviceSize stencil_offset,
                 VkDeviceSize texels, bool float_depth, bool stencil_low, bool unpack);

private:
    Scheduler& scheduler;
    ComputePassDescriptorQueue& descriptor_queue;
};

/// Downloads a multisampled depth-stencil image into the guest's packed D24S8 words, sampling
/// depth and stencil directly so neither stencil export nor a scratch resolve is needed.
class DepthStencilMsaaDownloadPass final : public ComputePass {
public:
    DepthStencilMsaaDownloadPass(const Device& device, Scheduler& scheduler,
                                 DescriptorPool& descriptor_pool, ComputePassDescriptorQueue& queue);
    ~DepthStencilMsaaDownloadPass();
    void Download(VkImage image, VkFormat format, VkBuffer buffer, VkDeviceSize offset,
                  const VideoCommon::BufferImageCopy& copy, u32 samples_x, u32 samples_y,
                  bool stencil_low);

private:
    struct Views {
        u64 tick;
        vk::ImageView depth;
        vk::ImageView stencil;
    };

    Scheduler& scheduler;
    ComputePassDescriptorQueue& descriptor_queue;
    vk::Sampler sampler;
    std::deque<Views> views;
};

/// Expands a tightly packed 32-bit depth plane into 8-byte texels [depth, 0], or extracts the
/// depth words back out of 8-byte texels (ReinterpretImage staging of D32_FLOAT_S8_UINT).
class DepthStencilReinterpretPass final : public ComputePass {
public:
    DepthStencilReinterpretPass(const Device& device, Scheduler& scheduler,
                                DescriptorPool& descriptor_pool, ComputePassDescriptorQueue& queue);
    /// Stages `texels` texels between `input_offset` (4 bytes each when expanding, 8 when not)
    /// and `output_offset` (8 bytes each when expanding, 4 when not) of `buffer`.
    void Stage(VkBuffer buffer, VkDeviceSize input_offset, VkDeviceSize output_offset,
               VkDeviceSize texels, bool expand);

private:
    Scheduler& scheduler;
    ComputePassDescriptorQueue& compute_pass_descriptor_queue;
};

/// Joins the planes of a D32S8 image into the guest's 8-byte texels, or splits them.
class DepthStencilInterleavePass final : public ComputePass {
public:
    DepthStencilInterleavePass(const Device& device, Scheduler& scheduler,
                               DescriptorPool& descriptor_pool, ComputePassDescriptorQueue& queue);
    /// Takes as many dispatches as the device's limits need, or `max_texels` if that is less.
    void Convert(VkBuffer buffer, VkDeviceSize guest_offset, VkDeviceSize depth_offset,
                 VkDeviceSize stencil_offset, VkDeviceSize texels, bool split,
                 VkDeviceSize max_texels = VK_WHOLE_SIZE);

private:
    Scheduler& scheduler;
    ComputePassDescriptorQueue& descriptor_queue;
};

class RestartIndexPass final : public ComputePass {
public:
    RestartIndexPass(const Device& device, Scheduler& scheduler, DescriptorPool& descriptor_pool,
                     StagingBufferPool& staging_pool, ComputePassDescriptorQueue& queue);
    std::pair<VkBuffer, VkDeviceSize> Assemble(VkBuffer source, u32 offset, u32 size,
                                               u32 width, u32 marker);

private:
    Scheduler& scheduler;
    StagingBufferPool& staging_pool;
    ComputePassDescriptorQueue& descriptor_queue;
};

class Uint8Pass final : public ComputePass {
public:
    explicit Uint8Pass(const Device& device_, Scheduler& scheduler_,
                       DescriptorPool& descriptor_pool_, StagingBufferPool& staging_buffer_pool_,
                       ComputePassDescriptorQueue& compute_pass_descriptor_queue_);
    ~Uint8Pass();

    /// Assemble uint8 indices into an uint16 index buffer
    /// Returns a pair with the staging buffer, and the offset where the assembled data is
    std::pair<VkBuffer, VkDeviceSize> Assemble(u32 num_vertices, VkBuffer src_buffer,
                                               u32 src_offset);

private:
    Scheduler& scheduler;
    StagingBufferPool& staging_buffer_pool;
    ComputePassDescriptorQueue& compute_pass_descriptor_queue;
};

class QuadIndexedPass final : public ComputePass {
public:
    explicit QuadIndexedPass(const Device& device_, Scheduler& scheduler_,
                             DescriptorPool& descriptor_pool_,
                             StagingBufferPool& staging_buffer_pool_,
                             ComputePassDescriptorQueue& compute_pass_descriptor_queue_);
    ~QuadIndexedPass();

    std::pair<VkBuffer, VkDeviceSize> Assemble(
        Tegra::Engines::Maxwell3D::Regs::IndexFormat index_format, u32 num_vertices,
        u32 base_vertex, VkBuffer src_buffer, u32 src_offset, bool is_strip);

private:
    Scheduler& scheduler;
    StagingBufferPool& staging_buffer_pool;
    ComputePassDescriptorQueue& compute_pass_descriptor_queue;
};

class ConditionalRenderingResolvePass final : public ComputePass {
public:
    explicit ConditionalRenderingResolvePass(
        const Device& device_, Scheduler& scheduler_, DescriptorPool& descriptor_pool_,
        ComputePassDescriptorQueue& compute_pass_descriptor_queue_);

    void Resolve(VkBuffer dst_buffer, VkBuffer src_buffer, u32 src_offset, bool compare_to_zero);

private:
    Scheduler& scheduler;
    ComputePassDescriptorQueue& compute_pass_descriptor_queue;
};

class QueriesPrefixScanPass final : public ComputePass {
public:
    explicit QueriesPrefixScanPass(const Device& device_, Scheduler& scheduler_,
                                   DescriptorPool& descriptor_pool_,
                                   ComputePassDescriptorQueue& compute_pass_descriptor_queue_);

    void Run(VkBuffer accumulation_buffer, VkBuffer dst_buffer, VkBuffer src_buffer,
             size_t first_slot, size_t slot_count, bool read_carry);

private:
    Scheduler& scheduler;
    ComputePassDescriptorQueue& compute_pass_descriptor_queue;
};

class ASTCDecoderPass final : public ComputePass {
public:
    explicit ASTCDecoderPass(const Device& device_, Scheduler& scheduler_,
                             DescriptorPool& descriptor_pool_,
                             StagingBufferPool& staging_buffer_pool_,
                             ComputePassDescriptorQueue& compute_pass_descriptor_queue_,
                             MemoryAllocator& memory_allocator_);
    ~ASTCDecoderPass();

    void Assemble(Image& image, const StagingBufferRef& map,
                  std::span<const VideoCommon::SwizzleParameters> swizzles);

    /// Decodes only `layers` of `image` (an initialized array); `map` holds them in order.
    void AssembleLayers(Image& image, const StagingBufferRef& map,
                        std::span<const VideoCommon::SwizzleParameters> swizzles,
                        std::span<const u32> layers);

    /// Where a decode writes: an RGBA8 image with a storage view per (host) level.
    struct Target {
        VkImage image;
        VkImageAspectFlags aspect_mask;
        bool initialized;
        std::function<VkImageView(s32 host_level)> level_view;
        bool wait; ///< Wait for the GPU afterwards (the decoded image itself is sampled).
        /// When set, the input holds only these layers (in order), each decoded into
        /// layer_view(host level, layer).
        std::span<const u32> layers{};
        std::function<VkImageView(s32 host_level, u32 layer)> layer_view{};
        u32 levels{~u32{0}};
        /// When set, becomes true once the command that gives the image its layout is recorded.
        bool* recorded{};
    };

    /// Decodes `info`'s ASTC data in `map` into `target`. `skip` leading levels are absent on the
    /// host (TrimmedLevels) and `guest_size_bytes` is the full guest size.
    void AssembleInto(const VideoCommon::ImageInfo& info, u32 skip, size_t guest_size_bytes,
                      const Target& target, const StagingBufferRef& map,
                      std::span<const VideoCommon::SwizzleParameters> swizzles);

private:
    Scheduler& scheduler;
    StagingBufferPool& staging_buffer_pool;
    ComputePassDescriptorQueue& compute_pass_descriptor_queue;
    MemoryAllocator& memory_allocator;
};

/// Compresses an RGBA8 image level to BC1 or BC3 blocks in a buffer (bc_encoder.comp).
class BcEncoderPass final : public ComputePass {
public:
    explicit BcEncoderPass(const Device& device_, Scheduler& scheduler_,
                           DescriptorPool& descriptor_pool_,
                           ComputePassDescriptorQueue& compute_pass_descriptor_queue_);
    ~BcEncoderPass();

    /// Encodes every layer of one level (`source` is its RGBA8 storage view) into `buffer`,
    /// `out_offset` bytes past `buffer_offset`; blocks are row-major, layer after layer.
    void Encode(VkImageView source, u32 width, u32 height, u32 layers, bool bc3, VkBuffer buffer,
                VkDeviceSize buffer_offset, VkDeviceSize buffer_size, VkDeviceSize out_offset);

    /// Batched version of Encode across all mip levels of one layer batch, binding the compute
    /// pipeline once and recording a single command-buffer closure.
    void EncodeLevels(std::span<const vk::ImageView> level_views, u32 base_width, u32 base_height,
                      u32 levels, u32 layers, bool bc3, VkBuffer buffer, VkDeviceSize buffer_offset,
                      VkDeviceSize buffer_size, std::span<const u64> level_offsets,
                      std::span<const u64> layer_bytes, u32 base_layer);

private:
    Scheduler& scheduler;
    ComputePassDescriptorQueue& compute_pass_descriptor_queue;
};

class AstcBcPass final : public ComputePass {
public:
    explicit AstcBcPass(const Device& device, Scheduler& scheduler, DescriptorPool& descriptor_pool,
                        ComputePassDescriptorQueue& descriptor_queue);

    void Transcode(const VideoCommon::ImageInfo& info, size_t input_size,
                   const StagingBufferRef& input, const StagingBufferRef& output,
                   size_t output_size, std::span<const VideoCommon::SwizzleParameters> swizzles,
                   std::span<const VideoCommon::BufferImageCopy> copies, bool bc3);

private:
    Scheduler& scheduler;
    ComputePassDescriptorQueue& descriptor_queue;
    std::array<vk::Pipeline, 2> pipelines;
};

/// The BC blocks of `layer_count` layers from `base_layer` on, level by level: the copies that
/// upload them from one staging buffer, the level offsets the encoder writes them at, and the
/// blocks one layer holds in each level. A large array is encoded a decode batch at a time, so a
/// plan covers those layers and not the whole image (#3369).
struct BcBlockPlan {
    std::vector<VideoCommon::BufferImageCopy> copies;
    std::vector<u64> level_offsets;
    std::vector<u64> layer_bytes;
    u64 total{};
};

BcBlockPlan MakeBcBlockPlan(const VideoCommon::ImageInfo& info, u32 host_levels, u64 block_bytes,
                            u32 base_layer, u32 layer_count);

/// Decodes `layer_count` layers of the ASTC array `info` from `first_layer` on, in `map`, into
/// `decode` (RGBA8, one storage view per level) and encodes them into `output`, blocks row-major
/// per level from its start. A caller that writes every layer of a large array passes its decode
/// batch, copies the group's blocks out, and calls again from the next layer.
/// `decode_in_use`: commands use `decode` already, so it has a layout, and an encode in flight may
/// still read it: the decode waits for that too. Becomes true once this records a command that uses
/// it, also if this throws later. `flush`: submit and wait for the GPU afterwards, which the last
/// group does (`map` carries this tick: a group reading it after a submit could find it freed).
void TranscodeAstcLayers(ASTCDecoderPass& decoder, BcEncoderPass& encoder,
                         const VideoCommon::ImageInfo& info, size_t guest_size_bytes,
                         const StagingBufferRef& map,
                         std::span<const VideoCommon::SwizzleParameters> swizzles, VkImage decode,
                         std::span<const vk::ImageView> level_views, u32 first_layer,
                         u32 layer_count, bool bc3, VkBuffer output, VkDeviceSize output_offset,
                         VkDeviceSize output_size, std::span<const u64> level_offsets,
                         std::span<const u64> layer_bytes, bool& decode_in_use, bool flush);

class BlockLinearUnswizzle2DPass final : public ComputePass {
public:
    explicit BlockLinearUnswizzle2DPass(
        const Device& device_, Scheduler& scheduler_, DescriptorPool& descriptor_pool_,
        ComputePassDescriptorQueue& compute_pass_descriptor_queue_);
    ~BlockLinearUnswizzle2DPass();

    void UnswizzleFromBuffer(Image& image, VkBuffer src_buffer, VkDeviceSize src_offset,
                             VkDeviceSize src_size, VkFormat raw_storage_format);

private:
    Scheduler& scheduler;
    ComputePassDescriptorQueue& compute_pass_descriptor_queue;
};

class BlockLinearSwizzle2DPass final : public ComputePass {
public:
    explicit BlockLinearSwizzle2DPass(
        const Device& device_, Scheduler& scheduler_, DescriptorPool& descriptor_pool_,
        ComputePassDescriptorQueue& compute_pass_descriptor_queue_);
    ~BlockLinearSwizzle2DPass();

    void SwizzleToBuffer(Image& image, VkBuffer dst_buffer, VkDeviceSize dst_offset,
                         VkDeviceSize dst_size, VkFormat raw_storage_format);

private:
    Scheduler& scheduler;
    ComputePassDescriptorQueue& compute_pass_descriptor_queue;
    vk::Sampler sampler;
};

class BlockLinearUnswizzle3DPass final : public ComputePass {
public:
    explicit BlockLinearUnswizzle3DPass(const Device& device_, Scheduler& scheduler_,
                             DescriptorPool& descriptor_pool_,
                             StagingBufferPool& staging_buffer_pool_,
                             ComputePassDescriptorQueue& compute_pass_descriptor_queue_);
    ~BlockLinearUnswizzle3DPass();

    void Unswizzle(Image& image,
                   const StagingBufferRef& swizzled,
                   std::span<const VideoCommon::SwizzleParameters> swizzles,
                   u32 z_start, u32 z_count);

    void UnswizzleChunk(
        Image& image,
        const StagingBufferRef& swizzled,
        const VideoCommon::SwizzleParameters& sw,
        const BlockLinearSwizzle3DParams& params,
        u32 blocks_x, u32 blocks_y,
        u32 z_start, u32 z_count);

private:
    Scheduler& scheduler;
    StagingBufferPool& staging_buffer_pool;
    ComputePassDescriptorQueue& compute_pass_descriptor_queue;
};

} // namespace Vulkan
