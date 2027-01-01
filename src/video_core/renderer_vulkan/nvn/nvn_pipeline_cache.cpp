// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#include <algorithm>
#include <atomic>
#include <bit>
#include <bitset>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include <boost/container/small_vector.hpp>
#include <fmt/format.h>

#include "common/cityhash.h"
#include "common/frame_stats.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/diag_request.h"
#include "common/thread.h"
#include "common/thread_worker.h"
#include "shader_recompiler/vtx/backend/spirv/emit_spirv.h"
#include "shader_recompiler/vtx/exception.h"
#include "shader_recompiler/vtx/frontend/maxwell/translate_program.h"
#include "shader_recompiler/vtx/program_header.h"
#include "video_core/nvn/state_layouts.h"
#include "video_core/renderer_vulkan/nvn/nvn_debug.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_cache.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_disk.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_padding.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_state.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/buffer_cache/raw_global_table.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_impl.h"
#include "video_core/shader_notify.h"

namespace Vulkan::Nvn {

u64 HashProgramStage(std::span<const u8> control, std::span<const u8> code) {
    constexpr size_t HASHED_CONTROL_BYTES = 0x6c;
    constexpr size_t UNHASHED_BEGIN = 0x48;
    constexpr size_t UNHASHED_END = 0x50;
    constexpr size_t LENGTH_WORD_OFFSET = 0x30;
    std::array<u8, HASHED_CONTROL_BYTES> bytes{};
    const size_t count = std::min(control.size(), HASHED_CONTROL_BYTES);
    if (count != 0) {
        std::memcpy(bytes.data(), control.data(), count);
    }
    if (count > UNHASHED_BEGIN) {
        std::memset(bytes.data() + UNHASHED_BEGIN, 0, std::min(count, UNHASHED_END) - UNHASHED_BEGIN);
    }
    if (count > 0x4c) {
        bytes[0x4c] = control[0x4c];
    }
    if (count > LENGTH_WORD_OFFSET) {
        std::memset(bytes.data() + LENGTH_WORD_OFFSET, 0,
                    std::min<size_t>(sizeof(u32), count - LENGTH_WORD_OFFSET));
    }
    u64 control_hash = Common::CityHash64(reinterpret_cast<const char*>(bytes.data()), count);
    if (count > 0x56 && bytes[0x56] == STAGE_COMPUTE) {
        constexpr std::array<size_t, 9> COMPUTE_FIELDS{
            0xa9, 0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xba, 0xbb};
        std::array<u8, COMPUTE_FIELDS.size() + 1> layout{};
        layout.back() = control.size() >= VC::ComputeControlBytes;
        for (size_t i = 0; i < COMPUTE_FIELDS.size(); ++i) {
            if (COMPUTE_FIELDS[i] < control.size()) {
                layout[i] = control[COMPUTE_FIELDS[i]];
            }
        }
        control_hash = Common::CityHash64WithSeed(reinterpret_cast<const char*>(layout.data()),
                                                  layout.size(), control_hash);
    }
    const u64 hash = Common::CityHash64WithSeed(reinterpret_cast<const char*>(code.data()),
                                                code.size(), control_hash);
    return hash != 0 ? hash : 1;
}

bool StoresGlobalMemory(const GraphicsRequest& request) noexcept {
    for (const StageProgram& stage : request.stages) {
        if (stage.hash == 0 || stage.code == nullptr) {
            continue;
        }
        VtxShader::ProgramHeader header;
        if (stage.code->size() < sizeof(header.common0)) {
            continue;
        }
        std::memcpy(&header.common0, stage.code->data(), sizeof(header.common0));
        if (header.common0.does_global_store != 0) {
            return true;
        }
    }
    return false;
}

static bool TextureQueriesMatch(std::span<const TextureQuery> queries, const TextureOracle& oracle) {
    for (const TextureQuery& query : queries) {
        if (!query.Matches(oracle.Query(query.stage, query.record))) {
            return false;
        }
    }
    return true;
}

bool PipelineBase::QueriesMatch(const TextureOracle& oracle) const {
    return TextureQueriesMatch(queries, oracle);
}

namespace {
thread_local bool compiling_movie = false;


using VtxShader::Backend::SPIRV::EmitError;
using VtxShader::Backend::SPIRV::TryEmitSPIRV;
using VtxShader::Maxwell::ConvertLegacyToGeneric;
using VtxShader::Maxwell::DropUnreadGeometryOutputs;

u32 GeometryInputComponents(const VtxShader::IR::Program& program,
                            const VtxShader::RuntimeInfo& runtime_info) {
    const VtxShader::VaryingState loads{program.info.loads.mask | program.info.passthrough.mask};
    u32 locations = 0;
    for (u32 index = 0; index < VtxShader::IR::NUM_GENERICS; ++index) {
        if (loads.Generic(index) && runtime_info.previous_stage_stores.Generic(index) &&
            runtime_info.generic_input_types[index] != VtxShader::AttributeType::Disabled) {
            locations = index + 1;
        }
    }
    return locations * 4 + (loads.AnyComponent(VtxShader::IR::Attribute::PositionX) ? 4u : 0u);
}

u32 GeometryOutputComponents(const VtxShader::IR::Program& program) {
    const VtxShader::VaryingState& stores{program.info.stores};
    u32 components = 0;
    for (u32 index = 0; index < VtxShader::IR::NUM_GENERICS; ++index) {
        components += stores.Generic(index) ? 4u : 0u;
    }
    components += stores.AnyComponent(VtxShader::IR::Attribute::PositionX) ? 4u : 0u;
    components += stores[VtxShader::IR::Attribute::Layer] ? 1u : 0u;
    components += stores[VtxShader::IR::Attribute::ViewportIndex] ? 1u : 0u;
    components += stores[VtxShader::IR::Attribute::PointSize] ? 1u : 0u;
    components += stores.ClipDistances() ? 8u : 0u;
    return components;
}

class ByteBuffer {
public:
    [[nodiscard]] const std::vector<u8>& Bytes() const noexcept {
        return data;
    }

    template <typename T>
    void Add(T value) {
        static_assert(std::is_trivially_copyable_v<T>);
        const auto* const first = reinterpret_cast<const u8*>(&value);
        data.insert(data.end(), first, first + sizeof(T));
    }
    [[nodiscard]] u64 Hash() const {
        return Common::CityHash64(reinterpret_cast<const char*>(data.data()), data.size());
    }

private:
    std::vector<u8> data;
};

std::string MeshLimitExceeded(const Device& device, const VtxShader::IR::Program& program) {
    const bool task = program.stage == VtxShader::Stage::Task;
    if (!task && program.stage != VtxShader::Stage::Mesh) {
        return {};
    }
    if (!device.IsExtMeshShaderSupported()) {
        return "task/mesh programs need VK_EXT_mesh_shader with task and mesh shaders";
    }
    const VkPhysicalDeviceMeshShaderPropertiesEXT& limits = device.MeshShaderProperties();
    const u32 threads = program.workgroup_size[0];
    const u32 payload = program.mesh.payload_words * static_cast<u32>(sizeof(u32));
    if (payload > limits.maxTaskPayloadSize) {
        return fmt::format("task payload of {} bytes exceeds maxTaskPayloadSize {}", payload,
                           limits.maxTaskPayloadSize);
    }
    const u32 max_threads = task ? (std::min)(limits.maxTaskWorkGroupInvocations,
                                              limits.maxTaskWorkGroupSize[0])
                                 : (std::min)(limits.maxMeshWorkGroupInvocations,
                                              limits.maxMeshWorkGroupSize[0]);
    if (threads > max_threads) {
        return fmt::format("{} workgroup of {} threads exceeds the device's {}",
                           task ? "task" : "mesh", threads, max_threads);
    }
    if (!task && (program.mesh.max_vertices > limits.maxMeshOutputVertices ||
                  program.mesh.max_primitives > limits.maxMeshOutputPrimitives)) {
        return fmt::format("mesh outputs {} vertices / {} primitives exceed the device's {} / {}",
                           program.mesh.max_vertices, program.mesh.max_primitives,
                           limits.maxMeshOutputVertices, limits.maxMeshOutputPrimitives);
    }
    return {};
}

ByteBuffer RuntimeKey(u32 nvn_stage, const VtxShader::RuntimeInfo& info,
                const VtxShader::Backend::Bindings& bindings, u64 extra,
                const std::array<u32, 3>& mesh_registers) {
    ByteBuffer buf;
    buf.Add(extra);
    buf.Add(nvn_stage);
    if (nvn_stage == STAGE_TASK || nvn_stage == STAGE_MESH) {
        for (const u32 word : mesh_registers) {
            buf.Add(word);
        }
    }
    buf.Add(info.per_primitive_generics.to_ulong());
    buf.Add(info.mesh_has_task);
    buf.Add(bindings.unified);
    buf.Add(bindings.uniform_buffer);
    buf.Add(bindings.storage_buffer);
    buf.Add(bindings.texture);
    buf.Add(bindings.image);
    buf.Add(bindings.texture_scaling_index);
    buf.Add(bindings.image_scaling_index);
    for (const VtxShader::AttributeType type : info.generic_input_types) {
        buf.Add(static_cast<u8>(type));
    }
    for (size_t word = 0; word < 512 / 64; ++word) {
        u64 bits = 0;
        for (size_t bit = 0; bit < 64; ++bit) {
            bits |= u64{info.previous_stage_stores.mask[word * 64 + bit]} << bit;
        }
        buf.Add(bits);
    }
    for (const auto& [from, to] : info.previous_stage_legacy_stores_mapping) {
        buf.Add(static_cast<u64>(from));
        buf.Add(static_cast<u64>(to));
    }
    buf.Add(info.convert_depth_mode);
    buf.Add(info.force_early_z);
    buf.Add(static_cast<u32>(info.tess_primitive));
    buf.Add(static_cast<u32>(info.tess_spacing));
    buf.Add(info.tess_clockwise);
    buf.Add(static_cast<u32>(info.input_topology));
    buf.Add(info.fixed_state_point_size.has_value());
    buf.Add(std::bit_cast<u32>(info.fixed_state_point_size.value_or(0.0f)));
    buf.Add(info.alpha_test_func.has_value());
    buf.Add(static_cast<u32>(info.alpha_test_func.value_or(VtxShader::CompareFunction::Never)));
    buf.Add(std::bit_cast<u32>(info.alpha_test_reference));
    buf.Add(info.y_negate);
    for (const VtxShader::AttributeType type : info.color_output_types) {
        buf.Add(static_cast<u8>(type));
    }
    buf.Add(info.dual_source_blend);
    buf.Add(info.strict_fp_contraction);
    return buf;
}

u64 HashProfile(const VtxShader::Profile& profile, const VtxShader::HostTranslateInfo& host) {
    ByteBuffer buf;
    buf.Add(profile.supported_spirv);
    buf.Add(profile.support_descriptor_aliasing);
    buf.Add(profile.support_int8);
    buf.Add(profile.support_int16);
    buf.Add(profile.support_int64);
    buf.Add(profile.support_float_controls);
    buf.Add(profile.support_native_ndc);
    buf.Add(profile.support_scaled_attributes);
    buf.Add(profile.support_multi_viewport);
    buf.Add(profile.support_viewport_index_layer_non_geometry);
    buf.Add(profile.support_geometry_shader_passthrough);
    buf.Add(profile.support_demote_to_helper_invocation);
    buf.Add(profile.support_typeless_image_loads);
    buf.Add(profile.supported_subgroup_stages);
    if (profile.has_broken_spirv_fragment_shuffle) {
        buf.Add(profile.has_broken_spirv_fragment_shuffle);
    }
    buf.Add(profile.max_subgroup_size);
    buf.Add(profile.min_ssbo_alignment);
    buf.Add(profile.max_user_clip_distances);
    buf.Add(profile.support_raw_global_memory);
    if (profile.support_cooperative_hmma) {
        buf.Add(profile.support_cooperative_hmma);
    }
    if (profile.mesh_global_load_output_parameters) {
        buf.Add(profile.mesh_global_load_output_parameters);
    }
    buf.Add(VtxShader::Profile::RAW_GLOBAL_TABLE_ADDRESS_OFFSET);
    buf.Add(VtxShader::Profile::RAW_GLOBAL_TABLE_ENTRY_SIZE);
    buf.Add(host.nvn_raw_global_memory);
    buf.Add(host.support_float64);
    buf.Add(host.compute_storage64);
    buf.Add(host.support_float16);
    buf.Add(host.support_int64);
    buf.Add(host.support_handle_table_arrays);
    buf.Add(host.max_per_stage_descriptor_sampled_images);
    buf.Add(host.max_per_stage_resources);
    buf.Add(host.max_descriptor_set_samplers);
    buf.Add(host.max_descriptor_set_uniform_buffers);
    buf.Add(host.max_descriptor_set_storage_buffers);
    buf.Add(host.max_descriptor_set_sampled_images);
    buf.Add(host.max_descriptor_set_storage_images);
    return buf.Hash();
}

}



bool PipelineCache::Impl::NoteRow(const std::string& reason) {
    if (ShaderLog::Enabled()) {
        LastIssueSlot() = reason;
    }
    std::scoped_lock lock{rows_mutex};
    return ++rows[reason] == 1;
}

void PipelineCache::Impl::NoteIssue(const std::string& reason) {
    if (NoteRow(reason)) {
        LOG_WARNING(Render_Vulkan, "[nvn] {}", reason);
    }
}

void PipelineCache::Impl::Reject(u64 stage_hash, u32 nvn_stage, std::string_view phase,
                                 std::string_view message) {
    const std::string line = FirstLine(message);
    const std::string reason = fmt::format("{}: {}: {}", StageNameOf(nvn_stage), phase, line);
    ++stat_failures;
    NoteRow(reason);
    bool first = false;
    {
        std::scoped_lock lock{reject_mutex};
        first = rejected_stages.emplace(stage_hash, reason).second;
    }
    if (first) {
        ++stat_rejected_shaders;
        LOG_ERROR(Render_Vulkan, "[nvn] shader rejected: {} {:016x}: {}", StageNameOf(nvn_stage),
                  stage_hash, reason);
    }
}

bool PipelineCache::Impl::AnyStageRejected(std::span<const u64> hashes) {
    std::string reason;
    {
        std::scoped_lock lock{reject_mutex};
        if (rejected_stages.empty()) {
            return false;
        }
        for (const u64 hash : hashes) {
            if (hash == 0) {
                continue;
            }
            const auto it = rejected_stages.find(hash);
            if (it != rejected_stages.end()) {
                reason = it->second;
                break;
            }
        }
    }
    if (reason.empty()) {
        return false;
    }
    NoteRow(reason);
    return true;
}

void PipelineCache::Impl::LogCounts() const {
    const u64 loaded = stat_loaded.load();
    const u64 compiled = stat_compiled.load();
    logged_loaded = loaded;
    logged_compiled = compiled;
    LOG_INFO(Render_Vulkan, "[nvn] pipeline cache: {} loaded, {} compiled at run time", loaded,
             compiled);
    if (async_workers) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] pipeline cache async: {} compiles queued, {} failed, {} lookups answered "
                 "not ready",
                 stat_async_queued.load(), stat_async_failed.load(),
                 stat_async_not_ready.load());
    }
    if (const u64 waits = stat_wait_count.load(); waits != 0) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] pipeline cache: {} lookups waited {} ms in total (longest {} ms) for the "
                 "preload or a key in flight",
                 waits, stat_wait_ns.load() / 1'000'000, stat_wait_max_ns.load() / 1'000'000);
    }
    if (compiled != 0) {
        constexpr u64 MS = 1'000'000;
        LOG_INFO(Render_Vulkan,
                 "[nvn] pipeline compile time: {} compiles took {} ms in total (translate {} ms, "
                 "create {} ms, longest {} ms)",
                 compiled, stat_compile_ns.load() / MS, stat_translate_ns.load() / MS,
                 stat_create_ns.load() / MS, stat_compile_max_ns.load() / MS);
    }
    if (async_workers) {
        const u64 first = stat_async_first_ticks.load();
        const u64 last = stat_async_last_ticks.load();
        const u64 span_ms =
            last > first ? std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::duration{static_cast<s64>(last - first)})
                               .count()
                         : 0;
        LOG_INFO(Render_Vulkan,
                 "[nvn] pipeline cache async workers: {} threads, at most {} jobs queued or "
                 "running at once, first job queued to last job done {} ms",
                 async_worker_count, stat_async_peak.load(), span_ms);
    }
    if (options.prefetch_graphics) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] pipeline lookahead: {} compiles queued, {} pipelines used, {} saved "
                 "recipes promoted, {} stages reused",
                 stat_prefetch_queued.load(), stat_prefetch_used.load(), stat_preload_promoted.load(),
                 stat_stages_reused.load());
        LOG_INFO(Render_Vulkan,
                 "[nvn] whole-submission scans: {} over {} draws in {} us (longest {} us), {} cut "
                 "short",
                 stat_whole_scans.load(), stat_whole_scan_draws.load(),
                 stat_whole_scan_ns.load() / 1000, stat_whole_scan_max_ns.load() / 1000,
                 stat_whole_scan_cut.load());
        LOG_INFO(Render_Vulkan,
                 "[nvn] optimized compiles: longest wait from request to use {} ms",
                 stat_optimize_delay_max_ns.load() / 1'000'000);
    }
    if (GplEnabled()) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] pipeline libraries: {} fast links ({} from parts compiled already), {} "
                 "built from earlier translations, {} compiled whole; {} optimized compiles "
                 "swapped in ({} failed, {} over 50 ms, {} ms in total, background); {} program "
                 "stages lowered at creation; {} shader sets and {} compute programs warmed; {} "
                 "modules reused",
                 stat_gpl_fast_links.load(), stat_gpl_cached_links.load(), stat_gpl_reused.load(),
                 stat_gpl_whole.load(), stat_gpl_optimized.load(),
                 stat_gpl_optimize_failed.load(), stat_gpl_optimize_slow.load(),
                 stat_gpl_optimize_ns.load() / 1'000'000, stat_prepared.load(),
                 stat_gpl_warmed.load(), stat_compute_warmed.load(),
                 stat_gpl_modules_reused.load());
        const auto parts = library_cache->LinkedParts();
        LOG_INFO(Render_Vulkan,
                 "[nvn] pipeline library parts ready/compiled when a draw needed them: vertex "
                 "input {}/{}, geometry shaders {}/{}, fragment shader {}/{}, output {}/{}",
                 parts[0].ready, parts[0].compiled, parts[1].ready, parts[1].compiled,
                 parts[2].ready, parts[2].compiled, parts[3].ready, parts[3].compiled);
    }
}

void PipelineCache::Impl::LogCountsIfChanged() const {
    if (stat_loaded.load() != logged_loaded.load() ||
        stat_compiled.load() != logged_compiled.load()) {
        LogCounts();
    }
}

void PipelineCache::Impl::NoteCompileTime(std::string_view kind, u64 hash,
                                          std::chrono::steady_clock::time_point start,
                                          std::chrono::steady_clock::duration translate,
                                          std::chrono::steady_clock::duration create) {
    using Ms = std::chrono::duration<double, std::milli>;
    constexpr auto SLOW = std::chrono::milliseconds(50);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const auto ns = [](std::chrono::steady_clock::duration d) {
        return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
    };
    const u64 elapsed_ns = ns(elapsed);
    stat_compile_ns += elapsed_ns;
    stat_translate_ns += ns(translate);
    stat_create_ns += ns(create);
    u64 seen = stat_compile_max_ns.load();
    while (elapsed_ns > seen && !stat_compile_max_ns.compare_exchange_weak(seen, elapsed_ns)) {
    }
    const double total_ms = std::chrono::duration_cast<Ms>(elapsed).count();
    const double translate_ms = std::chrono::duration_cast<Ms>(translate).count();
    const double create_ms = std::chrono::duration_cast<Ms>(create).count();
    if (elapsed > SLOW) {
        LOG_WARNING(Render_Vulkan,
                    "[nvn] slow pipeline compile: {:.1f} ms (translate {:.1f}, create {:.1f}) "
                    "{} {:016x}",
                    total_ms, translate_ms, create_ms, kind, hash);
    } else {
        LOG_INFO(Render_Vulkan,
                 "[nvn] pipeline compile: {:.1f} ms (translate {:.1f}, create {:.1f}) {} {:016x}",
                 total_ms, translate_ms, create_ms, kind, hash);
    }
}


PipelineCache::Impl::Impl(const Device& device_, PipelineCacheOptions options_)
    : device{device_}, options{std::move(options_)}, profile{MakeProfile(device_)},
      host_info{MakeHostInfo(device_, profile)} {
    if (options.raw_miss_reporting && profile.support_raw_global_memory) {
        host_info.raw_coverage = true;
    }
    try_generation_at_init = Common::DiagRequest::TrySwitchGeneration();
    const VkPhysicalDeviceProperties props = device.GetPhysical().GetProperties();
    disk_header.revision = options.revision;
    disk_header.vendor_id = props.vendorID;
    disk_header.device_id = props.deviceID;
    disk_header.driver_version = props.driverVersion;
    disk_header.cache_uuid_hash = Common::CityHash64(
        reinterpret_cast<const char*>(props.pipelineCacheUUID), sizeof(props.pipelineCacheUUID));
    vertex_input_mode = options.allow_dynamic_vertex_input &&
                                device.IsExtVertexInputDynamicStateSupported()
                            ? VertexInputMode::Dynamic
                            : VertexInputMode::Static;
    feed_missing_inputs = options.feed_missing_inputs &&
                          vertex_input_mode == VertexInputMode::Dynamic &&
                          device.GetMaxVertexInputBindings() > MISSING_INPUT_BINDING;
    program_warmup = ProgramWarmup{feed_missing_inputs};
    allow_geometry = device.SupportsExperimentalGeometry();
    if (const char* forced = std::getenv("EDEN_NX2_EXPERIMENTAL_GEOMETRY");
        forced && (std::string_view{forced} == "1" || std::string_view{forced} == "0")) {
        allow_geometry = forced[0] == '1';
    }
    must_emulate_scaled_formats = device.MustEmulateScaledFormats();
    tensor_lowering = VideoCommon::NativeTensorLoweringFor(
        Settings::GetCurrentProgramID(),
        device.IsExtSubgroupSizeControlSupported() &&
            device.IsGuestWarpSizeSupported(VK_SHADER_STAGE_COMPUTE_BIT));
    if (tensor_lowering != VideoCommon::NativeTensorLowering::None) {
        LOG_INFO(Render_Vulkan, "[nvn] tensor programs: lowered ({} form)",
                 tensor_lowering == VideoCommon::NativeTensorLowering::Compact ? "compact"
                                                                               : "full");
    }
    if (options.dedup_dynamic_state) {
        dynamic_caps.fixed = device.IsExtExtendedDynamicStateSupported() &&
                             device.IsExtExtendedDynamicState2Supported();
        dynamic_caps.polygon_mode = device.SupportsDynamicState3PolygonMode();
        dynamic_caps.depth_clamp = device.SupportsDynamicState3DepthClampEnable();
        dynamic_caps.provoking_vertex = device.SupportsDynamicState3ProvokingVertexMode() &&
                                        device.SupportsProvokingVertexLastMode();
        dynamic_caps.patch_control_points = device.SupportsDynamicState2PatchControlPoints();
        dynamic_caps.blend = device.IsExtExtendedDynamicState3BlendingSupported() &&
                             device.SupportsDynamicState3LogicOpEnable() &&
                             device.IsExtExtendedDynamicState2ExtrasSupported();
        dynamic_caps.alpha_to_coverage = device.SupportsDynamicState3AlphaToCoverageEnable();
    }
    const u32 mode_word = static_cast<u32>(vertex_input_mode) |
                          (options.dedup_dynamic_state ? (1u << 8) : 0u) |
                          (dynamic_caps.fixed ? (1u << 9) : 0u) |
                          (dynamic_caps.polygon_mode ? (1u << 10) : 0u) |
                          (dynamic_caps.depth_clamp ? (1u << 11) : 0u) |
                          (dynamic_caps.provoking_vertex ? (1u << 12) : 0u) |
                          (dynamic_caps.patch_control_points ? (1u << 13) : 0u) |
                          (dynamic_caps.blend ? (1u << 14) : 0u) |
                          (dynamic_caps.alpha_to_coverage ? (1u << 15) : 0u) |
                          (allow_geometry ? 0u : (1u << 16));
    disk_header.profile_hash = Common::CityHash64WithSeed(
        reinterpret_cast<const char*>(&mode_word), sizeof(mode_word),
        HashProfile(profile, host_info));
    const std::string_view epoch = options.translation_epoch.empty()
                                       ? Disk::TranslationEpoch()
                                       : std::string_view{options.translation_epoch};
    TranslationSwitches switches = CurrentTranslationSwitches();
    if (options.raw_miss_reporting && profile.support_raw_global_memory) {
        switches.raw_coverage = true;
    }
    switches.tensor_lowering = static_cast<u8>(tensor_lowering);
    disk_header.translation_key = Disk::MakeTranslationKey({
        .epoch = epoch,
        .switches_hash = HashTranslationSwitches(switches),
        .vendor_id = disk_header.vendor_id,
        .device_id = disk_header.device_id,
        .driver_version = disk_header.driver_version,
        .cache_uuid_hash = disk_header.cache_uuid_hash,
        .profile_hash = disk_header.profile_hash,
    });

    bool disk = DiskEnabled();
    std::vector<u8> blob;
    if (disk) {
        std::error_code error;
        std::filesystem::create_directories(options.directory, error);
        if (error) {
            LOG_ERROR(Render_Vulkan, "[nvn] pipeline cache directory {} unusable: {}",
                      options.directory.string(), error.message());
            disk = false;
            options.directory.clear();
        }
    }
    if (disk) {
        disk_path = options.directory / Disk::FileNameForKey(disk_header.translation_key);
        LOG_INFO(Render_Vulkan, "[nvn] pipeline cache file {} for {}", disk_path.filename().string(),
                 disk_header.translation_key);
        if (options.driver_cache_file) {
            vk_cache_path = options.directory / VK_CACHE_FILE_NAME;
            blob = ReadVkCacheBlob();
        } else {
            LOG_INFO(Render_Vulkan,
                     "[nvn] driver pipeline cache file off (use_vulkan_driver_pipeline_cache): {} "
                     "is neither read nor written",
                     VK_CACHE_FILE_NAME);
        }
    }
    const auto create_cache = [this](const std::vector<u8>& data) {
        return device.GetLogical().CreatePipelineCache({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .initialDataSize = data.size(),
            .pInitialData = data.empty() ? nullptr : data.data(),
        });
    };
    try {
        vk_cache = create_cache(blob);
        has_driver_blob = !blob.empty();
    } catch (const vk::Exception&) {
        vk_cache = create_cache({});
    }
    last_vk_write_ticks = std::chrono::steady_clock::now().time_since_epoch().count();

    if (!disk) {
        writer.SetState(DiskWriter::State::Disabled);
        loader_done = true;
        loader_queued = true;
    } else {
        if (options.preload) {
            const s64 hw = static_cast<s64>(std::thread::hardware_concurrency());
            const size_t threads = static_cast<size_t>(std::clamp<s64>(hw / 2, 2, 4));
            workers.reset(new Common::ThreadWorker(threads, "NvnPipelineLoader", {},
                                                   Common::ThreadPlacement::Background));
        }
    }
    if (options.async_compile || options.prefetch_graphics) {
        const s64 hw = static_cast<s64>(std::thread::hardware_concurrency());
        const size_t threads = static_cast<size_t>(std::clamp<s64>(hw / 2, 2, 8));
        const s64 helpers = std::clamp<s64>(hw - static_cast<s64>(threads) - 2, 0, 4);
        async_worker_count = threads;
        LOG_INFO(Render_Vulkan,
                 "[nvn] pipeline compile workers: {} and {} helpers (hardware threads {})", threads,
                 helpers, hw);
        async_workers.reset(new Common::ThreadWorker(threads, "NvnPipelineAsync"));
        if (helpers > 0) {
            async_helpers.reset(new Common::ThreadWorker(static_cast<size_t>(helpers),
                                                         "NvnPipelineHelper", {},
                                                         Common::ThreadPlacement::Background));
        }
        movie_workers.reset(new Common::ThreadWorker(hw >= 8 ? 2 : 1, "NvnMoviePrograms", {},
                                                     Common::ThreadPlacement::Background));
    }
    constexpr size_t prepare_threads = 1;
    if (options.graphics_pipeline_library || options.prefetch_graphics) {
        prepare_workers.reset(new Common::ThreadWorker(prepare_threads, "NvnProgramPrepare", {},
                                                       Common::ThreadPlacement::Background));
    }
    if (options.graphics_pipeline_library) {
        if (device.IsExtGraphicsPipelineLibrarySupported()) {
            library_cache = std::make_shared<GraphicsPipelineLibraryCache>(device);
            gpl_dynamic_fixed = device.IsExtExtendedDynamicStateSupported() &&
                                device.IsExtExtendedDynamicState2Supported();
            const size_t hardware_threads = std::thread::hardware_concurrency();
            const size_t optimize_threads = std::clamp<size_t>(hardware_threads / 4, 1, 4);
            constexpr size_t part_threads = 2;
            part_workers.reset(new Common::ThreadWorker(part_threads, "NvnPipelineParts"));
            optimize_workers.reset(new Common::ThreadWorker(optimize_threads, "NvnPipelineOptimize",
                                                            {}, Common::ThreadPlacement::Background));
            warm_limits = ProgramWarmup::WorkerLimits::ForDevice(hardware_threads,
                                                                 device.IsNvidia(), options);
            warm_workers.reset(new Common::ThreadWorker(warm_limits.loading,
                                                        "NvnPipelineWarm", {},
                                                        Common::ThreadPlacement::Background));
            prompt_threads = warm_limits.play > 2 ? 2 : 1;
            prompt_workers.reset(new Common::ThreadWorker(prompt_threads, "NvnComputePrompt"));
            LOG_INFO(Render_Vulkan, "[nvn] program warmup workers: up to {} in play, {} in light "
                     "frames, {} while loading{}",
                     warm_limits.ForFrame(false, false, false), warm_limits.light,
                     warm_limits.loading,
                     warm_limits.defer_guesses ? " (paused while all requests hit the cache)" : "");
            LOG_INFO(Render_Vulkan,
                     "[nvn] nvn_pipeline_library on: graphics pipelines are fast-linked from "
                     "pipeline libraries when a draw needs them (cull, depth and stencil state {}), "
                     "then compiled whole on up to {} background thread(s) ({} prepare worker(s))",
                     gpl_dynamic_fixed ? "dynamic" : "in the parts", optimize_threads,
                     prepare_threads);
        } else {
            LOG_WARNING(Render_Vulkan,
                        "[nvn] nvn_pipeline_library is on, but the device has no "
                        "VK_EXT_graphics_pipeline_library with fast linking: pipelines are "
                        "compiled whole");
        }
    }
    if (disk) {
        loader = std::jthread([this](std::stop_token stop) { RunLoader(stop); });
    }
}

PipelineCache::Impl::~Impl() {
    stopping = true;
    {
        std::scoped_lock lock{async_mutex};
    }
    async_cv.notify_all();
    if (loader.joinable()) {
        loader.request_stop();
        loader.join();
    }
    workers.reset();
    async_helpers.reset();
    async_workers.reset();
    movie_workers.reset();
    if (options.shader_notify != nullptr) {
        std::scoped_lock lock{async_mutex};
        for (; async_outstanding != 0; --async_outstanding) {
            options.shader_notify->MarkShaderComplete();
        }
    }
    part_workers.reset();
    prompt_workers.reset();
    warm_workers.reset();
    optimize_workers.reset();
    prepare_workers.reset();
    {
        std::scoped_lock lock{gpl_mutex};
        deferred_optimizes.clear();
    }
    if (new_since_vk_write.load() != 0 && DiskEnabled() && !vk_cache_path.empty()) {
        writer.Post([this] { WriteVkCache(); });
    }
    writer.Shutdown();
    LogCounts();
}

void PipelineCache::Impl::Flush() {
    {
        std::unique_lock lock{loader_mutex};
        loader_cv.wait(lock, [this] { return loader_done || stopping.load(); });
    }
    {
        std::unique_lock lock{async_mutex};
        async_cv.wait(lock, [this] { return async_outstanding == 0 || stopping.load(); });
    }
    {
        std::unique_lock lock{gpl_mutex};
        gpl_cv.wait(lock, [this] { return gpl_outstanding == 0 || stopping.load(); });
    }
    writer.Flush();
}

void PipelineCache::Impl::ClearShaders() {
    {
        std::scoped_lock lock{gpl_mutex};
        warmups_paused = true;
    }
    SCOPE_EXIT {
        std::scoped_lock lock{gpl_mutex};
        warmups_paused = false;
    };
    Flush();
    auto fresh_cache = device.GetLogical().CreatePipelineCache({
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
    });
    auto fresh_libraries =
        library_cache ? std::make_shared<GraphicsPipelineLibraryCache>(device) : nullptr;
    const auto before = Stats();
    {
        std::scoped_lock lock{pipeline_mutex};
        graphics.clear();
        compute.clear();
        failed_graphics.clear();
        failed_compute.clear();
    }
    {
        std::scoped_lock lock{translation_mutex};
        translations.clear();
        shader_modules.clear();
    }
    {
        std::scoped_lock lock{gpl_mutex};
        deferred_optimizes.clear();
        prompt_seen.clear();
    }
    {
        std::scoped_lock lock{warmup_mutex};
        warmup_inbox.Clear();
        program_warmup = ProgramWarmup{feed_missing_inputs};
        warmup_ready = false;
    }
    library_cache = std::move(fresh_libraries);
    {
        std::scoped_lock lock{lowered_mutex};
        lowered.clear();
    }
    {
        std::scoped_lock lock{reject_mutex};
        rejected_stages.clear();
    }
    vk_cache = std::move(fresh_cache);
    const u64 generation = ++shader_generation;
    LOG_INFO(Render_Vulkan,
             "[nvn] shader cache refreshed: generation {} ({} graphics, {} compute, {} lowered); "
             "next use recompiles",
             generation, before.graphics_pipelines, before.compute_pipelines,
             before.lowered_programs);
}

PipelineCacheStats PipelineCache::Impl::Stats() const {
    PipelineCacheStats stats;
    stats.loaded = stat_loaded;
    stats.compiled_at_runtime = stat_compiled;
    stats.translation_failures = stat_failures;
    stats.rejected_shaders = stat_rejected_shaders;
    stats.disk_entries_written = stat_disk_written;
    stats.disk_rejected = stat_disk_rejected;
    stats.variants_retranslated = stat_retranslated;
    stats.async_queued = stat_async_queued;
    stats.async_failed = stat_async_failed;
    stats.async_not_ready = stat_async_not_ready;
    stats.preload_waits = stat_wait_count;
    stats.preload_promoted = stat_preload_promoted;
    stats.preload_wait_ns = stat_wait_ns;
    stats.prefetch_queued = stat_prefetch_queued;
    stats.prefetch_used = stat_prefetch_used;
    stats.gpl_fast_links = stat_gpl_fast_links;
    stats.gpl_cached_links = stat_gpl_cached_links;
    stats.draws_linked_ready = stat_draws_linked_ready;
    stats.gpl_translations_reused = stat_gpl_reused;
    stats.gpl_modules_reused = stat_gpl_modules_reused;
    stats.stages_reused = stat_stages_reused;
    stats.gpl_whole = stat_gpl_whole;
    stats.gpl_optimized = stat_gpl_optimized;
    stats.gpl_shader_sets_warmed = stat_gpl_warmed;
    stats.compute_programs_warmed = stat_compute_warmed;
    stats.programs_prepared = stat_prepared;
    {
        std::scoped_lock lock{pipeline_mutex};
        for (const auto& [key, pipelines] : graphics) {
            stats.graphics_pipelines += pipelines.size();
        }
        for (const auto& [key, pipelines] : compute) {
            stats.compute_pipelines += pipelines.size();
        }
    }
    {
        std::scoped_lock lock{lowered_mutex};
        stats.lowered_programs = lowered.size();
    }
    return stats;
}

void PipelineCache::Impl::CollectRows(std::vector<Row>& out) const {
    LogCountsIfChanged();
    std::scoped_lock lock{rows_mutex};
    for (const auto& [reason, count] : rows) {
        out.push_back({reason, count});
    }
}



LoweredEntry PipelineCache::Impl::GetLowered(const StageProgram& program, u32 nvn_stage,
                                             bool background) {
    std::shared_ptr<Lowering> job;
    {
        std::scoped_lock lock{lowered_mutex};
        if (const auto it = lowered.find(program.hash); it != lowered.end()) {
            if (it->second->result.program) {
                return it->second->result;
            }
            job = it->second;
        } else {
            job = std::make_shared<Lowering>();
            lowered.emplace(program.hash, job);
        }
    }
    std::call_once(job->once, [&] {
        auto entry = LowerProgram(program, nvn_stage);
        std::scoped_lock lock{lowered_mutex};
        job->result = std::move(entry);
        if (background) {
            ++stat_prepared;
        }
    });
    return job->result;
}

LoweredEntry PipelineCache::Impl::LowerProgram(const StageProgram& program, u32 nvn_stage) {
    LoweredEntry entry;
    try {
        entry.program = VC::PrepareNvnProgram(
            VC::NvnProgramBinary{
                static_cast<VC::ShaderStage>(nvn_stage),
                std::span<const u8>{program.control->data(), program.control->size()},
                std::span<const u8>{program.code->data(), program.code->size()}},
            tensor_lowering);
    } catch (const std::exception& e) {
        auto failed = std::make_shared<VC::LoweredNvnProgram>();
        failed->error = std::string{"exception: "} + e.what();
        entry.program = std::move(failed);
    }
    if (entry.program && entry.program->error.empty()) {
        entry.c1 = std::shared_ptr<const std::vector<u32>>(entry.program, &entry.program->c1);
        static const bool log_keys = [] {
            const char* value = std::getenv("EDEN_NX2_NVN_GPU_PROFILE");
            return value != nullptr && value[0] != '\0' && value[0] != '0';
        }();
        if (log_keys) {
            LOG_INFO(Render_Vulkan, "[shaderkey] nvn stage_hash={:016x} native={:016x} stage={}",
                     program.hash, entry.program->native_key, nvn_stage);
        }
    }
    return entry;
}

struct PipelineCache::Impl::StageOutputs {
    VtxShader::VaryingState stores;
    std::map<VtxShader::IR::Attribute, VtxShader::IR::Attribute> legacy;
    std::bitset<32> per_primitive{};

    void Set(const VtxShader::IR::Program& program) {
        stores = program.info.stores;
        legacy = program.info.legacy_stores_mapping;
        if (program.is_geometry_passthrough) {
            stores.mask |= program.info.passthrough.mask;
        }
        per_primitive.reset();
        if (program.stage == VtxShader::Stage::Mesh) {
            for (const u32 line : program.mesh.primitive_lines) {
                const auto attribute = static_cast<VtxShader::IR::Attribute>(line);
                if (VtxShader::IR::IsGeneric(attribute)) {
                    per_primitive.set(VtxShader::IR::GenericAttributeIndex(attribute));
                }
            }
        }
    }
};

struct PipelineCache::Impl::CachedStage {
    std::vector<u8> runtime;
    u64 switches{};
    StageArtifact artifact;
    VtxShader::Backend::Bindings bindings_after;
    StageOutputs outputs;
};

VtxShader::RuntimeInfo PipelineCache::Impl::MakeRuntimeInfo(
    u32 nvn_stage, const VtxShader::IR::Program& program, const StageOutputs& previous,
    const TranslationState* translation, bool has_geometry,
    const VC::TessellationMode* tessellation, bool has_task) {
    VtxShader::RuntimeInfo info;
    info.previous_stage_stores = previous.stores;
    info.previous_stage_legacy_stores_mapping = previous.legacy;
    info.per_primitive_generics = previous.per_primitive;
    info.mesh_has_task = program.stage == VtxShader::Stage::Mesh && has_task;
    if (translation == nullptr) {
        return info;
    }
    const TranslationState& ts = *translation;
    const auto topology = static_cast<VtxShader::InputTopology>(ts.input_topology);
    const float point_size = std::bit_cast<float>(ts.point_size_bits);
    const bool convert_depth = ts.convert_depth_mode != 0;
    switch (nvn_stage) {
    case STAGE_VERTEX:
        if (!has_geometry && !tessellation) {
            if (topology == VtxShader::InputTopology::Points) {
                info.fixed_state_point_size = point_size;
            }
            info.convert_depth_mode = convert_depth;
        }
        for (u32 location = 0; location < MAX_VERTEX_ATTRIBUTES; ++location) {
            info.generic_input_types[location] =
                static_cast<VtxShader::AttributeType>(ts.vertex_types[location]);
        }
        break;
    case STAGE_TESS_EVAL:
        info.tess_primitive = tessellation->primitive;
        info.tess_spacing = tessellation->spacing;
        info.tess_clockwise = tessellation->clockwise;
        info.convert_depth_mode = !has_geometry && convert_depth;
        break;
    case STAGE_GEOMETRY:
        if (program.output_topology == VtxShader::OutputTopology::PointList) {
            info.fixed_state_point_size = point_size;
        }
        info.convert_depth_mode = convert_depth && !program.is_geometry_passthrough;
        break;
    case STAGE_MESH:
        if (program.mesh.topology == 0) {
            info.fixed_state_point_size = point_size;
        }
        info.convert_depth_mode = convert_depth;
        break;
    case STAGE_FRAGMENT:
        if (ts.alpha_func != 0) {
            info.alpha_test_func = static_cast<VtxShader::CompareFunction>(ts.alpha_func - 1);
        }
        info.alpha_test_reference = std::bit_cast<float>(ts.alpha_ref_bits);
        info.dual_source_blend = ts.dual_source_blend != 0;
        for (u32 slot = 0; slot < MAX_COLOR_TARGETS; ++slot) {
            info.color_output_types[slot] =
                static_cast<VtxShader::AttributeType>(ts.color_output_types[slot]);
        }
        break;
    default:
        break;
    }
    info.input_topology = nvn_stage == STAGE_GEOMETRY && tessellation
                              ? VC::TessellatedTopology(tessellation->primitive)
                              : topology;
    info.force_early_z = false;
    info.y_negate = false;
    return info;
}

bool PipelineCache::Impl::Translate(const TranslateInput& in, TranslateOutput& out) {
    const auto reject = [&](u64 hash, u32 stage, std::string_view phase, std::string_view why) {
        if (in.purpose == TranslateInput::Purpose::Demand) {
            Reject(hash, stage, phase, why);
        }
    };
    const bool is_compute = in.translation == nullptr;
    struct PoolGuard {
        VC::NvnShaderPools& pools;
        ~PoolGuard() {
            pools.ReleaseContents();
        }
    } guard{ThreadPools()};
    VtxShader::HostTranslateInfo current_host_info = host_info;
    current_host_info.raw_global_last_hit = VideoCommon::RawGlobalFastEnabled();
    current_host_info.raw_global_store_alias =
        Common::DiagRequest::TrySwitchEnabled("TRY_RO_MIRROR_EXACT") ||
        Common::DiagRequest::TrySwitchEnabled("TRY_STORAGE_RAW_WRITE_THROUGH");
    const VtxShader::Profile& translation_profile = profile;

    boost::container::small_vector<u32, PIPELINE_ORDER.size()> order;
    if (is_compute) {
        order.push_back(STAGE_COMPUTE);
    } else {
        for (const u32 stage : PIPELINE_ORDER) {
            if (in.programs[stage] != nullptr) {
                order.push_back(stage);
            }
        }
    }

    std::array<LoweredEntry, STAGE_COUNT> lowered_programs;
    std::array<std::unique_ptr<VC::NvnEnvironment>, STAGE_COUNT> environments;
    std::array<VtxShader::IR::Program, STAGE_COUNT> programs;

    std::array<u32, 3> mesh_registers{};
    if (!is_compute && in.programs[STAGE_MESH] != nullptr) {
        std::string error;
        const auto mesh = VC::ParseControl(*in.programs[STAGE_MESH]->control, error);
        std::optional<VC::NvnControl> task;
        if (in.programs[STAGE_TASK] != nullptr) {
            task = VC::ParseControl(*in.programs[STAGE_TASK]->control, error);
        }
        if (mesh) {
            mesh_registers = VC::MeshRegisters(task ? &task->mesh : nullptr, mesh->mesh);
        }
    }

    const auto answer = [&in](u32 stage, const VC::NvnHandleRecord& record) -> TextureInfo {
        if (in.oracle != nullptr) {
            return in.oracle->Query(stage, record);
        }
        if (in.environment != nullptr && in.environment->texture_info) {
            return in.environment->texture_info(record);
        }
        return {};
    };

    InputUse input_use;
    const auto translate_stage = [&](u32 stage) {
        const StageProgram& source = *in.programs[stage];
        if (stage == STAGE_GEOMETRY && !allow_geometry) {
            reject(source.hash, stage, "driver",
                   "geometry shaders are off on this driver (EDEN_NX2_EXPERIMENTAL_GEOMETRY=1 "
                   "enables them)");
            return false;
        }
        lowered_programs[stage] = GetLowered(source, stage);
        const auto& lowered_program = lowered_programs[stage].program;
        if (!lowered_program || !lowered_program->error.empty()) {
            reject(source.hash, stage, "lower",
                   lowered_program ? lowered_program->error : std::string{"no result"});
            return false;
        }
        VC::NvnEnvironmentOptions env_options;
        if (in.environment != nullptr) {
            env_options = *in.environment;
        }
        env_options.texture_info = [&answer, stage](const VC::NvnHandleRecord& record) {
            return answer(stage, record);
        };
        env_options.mesh_registers = mesh_registers;
        environments[stage] = std::make_unique<VC::NvnEnvironment>(lowered_program, env_options);
        const char* phase = "translate";
        try {
            programs[stage] = VC::TranslateNvnStage(ThreadPools(), *environments[stage],
                                                    current_host_info);
            MaskLegendsZAPadding(programs[stage], Settings::GetCurrentProgramID(),
                                 lowered_program->native_key);
        } catch (const VtxShader::NotImplementedException& e) {
            reject(source.hash, stage, phase, std::string{"NotImplemented: "} + e.what());
            return false;
        } catch (const VtxShader::LogicError& e) {
            reject(source.hash, stage, phase, std::string{"Logic: "} + e.what());
            return false;
        } catch (const VtxShader::RuntimeError& e) {
            reject(source.hash, stage, phase, std::string{"Runtime: "} + e.what());
            return false;
        } catch (const VtxShader::InvalidArgument& e) {
            reject(source.hash, stage, phase, std::string{"InvalidArgument: "} + e.what());
            return false;
        } catch (const std::exception& e) {
            reject(source.hash, stage, phase, std::string{"Exception: "} + e.what());
            return false;
        }
        if (ShaderLog::Enabled()) {
            out.cbuf_used[stage] = programs[stage].info.constant_buffer_used_sizes;
            out.cbuf_known |= 1u << stage;
        }
        if (environments[stage]->HandleKeyOverflow()) {
            NoteIssue("texture handles: more distinct handle words than the synthetic key space");
        }
        if (programs[stage].info.requires_layer_emulation) {
            NoteIssue("layer emulation (geometry pass-through) is not supported by the NVN "
                      "replay");
        }
        if (stage == STAGE_VERTEX && in.purpose == TranslateInput::Purpose::ProgramHint) {
            input_use = InputUse::Of(programs[stage]);
        }
        if (stage == STAGE_TESS_CONTROL &&
            (programs[stage].invocations == 0 ||
             programs[stage].invocations > device.GetMaxTessellationPatchSize())) {
            reject(source.hash, stage, "limits", "tessellation output patch size is out of range");
            return false;
        }
        if (const std::string limit = MeshLimitExceeded(device, programs[stage]); !limit.empty()) {
            reject(source.hash, stage, "limits", limit);
            return false;
        }
        return true;
    };

    const bool reuse = order.size() == 2 && order[0] == STAGE_VERTEX &&
                       order[1] == STAGE_FRAGMENT && in.oracle &&
                       !ShaderLog::Enabled() &&
                       Debug::Get().dump_spirv.empty();
    const u64 switches = reuse ? TrySwitchesHash() : 0;
    if (!reuse) {
        for (const u32 stage : order) {
            if (!translate_stage(stage)) {
                return false;
            }
        }
    }
    const bool has_geometry = !is_compute && in.programs[STAGE_GEOMETRY] != nullptr &&
                              !programs[STAGE_GEOMETRY].is_geometry_passthrough;
    const auto& evaluation = lowered_programs[STAGE_TESS_EVAL].program;
    const auto* tessellation = evaluation ? &evaluation->control.tessellation : nullptr;
    VtxShader::Backend::Bindings bindings;
    StageOutputs previous;
    previous.stores.mask.set();
    for (const u32 stage : order) {
        const StageProgram& source = *in.programs[stage];
        VtxShader::IR::Program& program = programs[stage];
        const VtxShader::RuntimeInfo runtime_info =
            MakeRuntimeInfo(stage, program, previous, in.translation, has_geometry, tessellation,
                            !is_compute && in.programs[STAGE_TASK] != nullptr);
        auto runtime = RuntimeKey(stage, runtime_info, bindings, in.extra_key, mesh_registers);
        const bool emits_vertices =
            stage == STAGE_GEOMETRY && !(program.is_geometry_passthrough &&
                                         device.IsNvGeometryShaderPassthroughSupported());
        if (emits_vertices) {
            DropUnreadGeometryOutputs(program, in.programs[STAGE_FRAGMENT] != nullptr
                                                   ? &programs[STAGE_FRAGMENT]
                                                   : nullptr);
            u32 kept = 0;
            for (u32 index = 0; index < VtxShader::IR::NUM_GENERICS; ++index) {
                kept |= program.info.stores.Generic(index) ? 1u << index : 0u;
            }
            runtime.Add(kept);
        }
        if (reuse) {
            std::vector<std::shared_ptr<const CachedStage>> emitted;
            {
                std::scoped_lock lock{lowered_mutex};
                if (const auto it = lowered.find(source.hash); it != lowered.end()) {
                    emitted = it->second->emitted;
                }
            }
            const auto usable = [&](const std::shared_ptr<const CachedStage>& cached) {
                if (cached->switches != switches || cached->runtime != runtime.Bytes()) {
                    return false;
                }
                try {
                    return TextureQueriesMatch(cached->artifact.record->queries, *in.oracle);
                } catch (const UncapturedTextureQuery&) {
                    return false;
                }
            };
            if (const auto it = std::ranges::find_if(emitted, usable); it != emitted.end()) {
                const CachedStage& cached = **it;
                out.stages[stage] = cached.artifact;
                bindings = cached.bindings_after;
                previous = cached.outputs;
                ++stat_stages_reused;
                continue;
            }
            if (!translate_stage(stage)) {
                return false;
            }
        }

        VC::DescriptorLayout layout;
        try {
            const VC::StageInfo info{static_cast<VC::ShaderStage>(stage), program.info,
                                     is_compute ? &lowered_programs[stage].program->control.compute
                                                : nullptr};
            layout = VC::BuildDescriptorLayout(
                std::span{&info, 1}, {profile.support_descriptor_aliasing, bindings.unified});
        } catch (const std::exception& e) {
            reject(source.hash, stage, "layout", e.what());
            return false;
        }

        const u64 runtime_hash = runtime.Hash();
        std::vector<u32> spirv;
        const bool converts_inputs = program.info.loads.Legacy();
        try {
            ConvertLegacyToGeneric(program, runtime_info);
            if (ShaderLog::Enabled()) {
                try {
                    out.ir[stage] = VtxShader::IR::DumpProgram(program);
                } catch (const std::exception& e) {
                    static std::atomic<bool> warned{};
                    if (!warned.exchange(true, std::memory_order_relaxed)) {
                        LOG_WARNING(Render_Vulkan, "[nvn] shader log: IR dump of {:016x} failed: {}",
                                    source.hash, e.what());
                    }
                }
            }
            program.info.raw_coverage_program = program.info.raw_coverage ? source.hash : 0;
        } catch (const VtxShader::NotImplementedException& e) {
            reject(source.hash, stage, "emit", std::string{"NotImplemented: "} + e.what());
            return false;
        } catch (const VtxShader::LogicError& e) {
            reject(source.hash, stage, "emit", std::string{"Logic: "} + e.what());
            return false;
        } catch (const VtxShader::RuntimeError& e) {
            reject(source.hash, stage, "emit", std::string{"Runtime: "} + e.what());
            return false;
        } catch (const std::exception& e) {
            reject(source.hash, stage, "emit", std::string{"Exception: "} + e.what());
            return false;
        }
        if (const auto error =
                TryEmitSPIRV(translation_profile, runtime_info, program, bindings, spirv)) {
            std::string_view kind = "Exception";
            switch (error->kind) {
            case EmitError::Kind::NotImplemented:
                kind = "NotImplemented";
                break;
            case EmitError::Kind::Logic:
                kind = "Logic";
                break;
            case EmitError::Kind::Runtime:
                kind = "Runtime";
                break;
            case EmitError::Kind::Other:
                break;
            }
            reject(source.hash, stage, "emit", fmt::format("{}: {}", kind, error->message));
            return false;
        }
        if (stage == STAGE_GEOMETRY) {
            const u32 limit = device.GetPhysical().GetProperties().limits.maxGeometryInputComponents;
            const u32 components = GeometryInputComponents(program, runtime_info);
            if (components > limit) {
                reject(source.hash, stage, "limits",
                       fmt::format("geometry stage exceeds maxGeometryInputComponents ({} > {})",
                                   components, limit));
                return false;
            }
        }
        if (emits_vertices) {
            const auto& limits = device.GetPhysical().GetProperties().limits;
            const u32 components = GeometryOutputComponents(program);
            const u32 total = components * program.output_vertices;
            if (components > limits.maxGeometryOutputComponents ||
                total > limits.maxGeometryTotalOutputComponents) {
                reject(source.hash, stage, "limits",
                       fmt::format("geometry stage writes {} components per vertex, {} in total "
                                   "(limits {} and {})",
                                   components, total, limits.maxGeometryOutputComponents,
                                   limits.maxGeometryTotalOutputComponents));
                return false;
            }
        }
        if (const std::string& spirv_dir = Debug::Get().dump_spirv; !spirv_dir.empty()) {
            std::error_code error;
            std::filesystem::create_directories(spirv_dir, error);
            const std::string path = fmt::format("{}/s{}_{:016x}_{:016x}.spv", spirv_dir, stage,
                                                 source.hash, runtime_hash);
            if (std::FILE* file = std::fopen(path.c_str(), "wb")) {
                std::fwrite(spirv.data(), sizeof(u32), spirv.size(), file);
                std::fclose(file);
            }
        }
        if (bindings.unified != layout.binding_count) {
            ++stat_failures;
            NoteRow(fmt::format("layout: binding count mismatch (emit {} vs layout {})",
                                bindings.unified, layout.binding_count));
            return false;
        }
        if (stage != order.back()) {
            previous.Set(program);
        }

        auto record = std::make_shared<Disk::ShaderRecord>();
        record->stage = stage;
        record->program_hash = source.hash;
        const auto handles = environments[stage]->HandleRecords();
        const auto reads = environments[stage]->HandleReads();
        for (size_t index = 0; index < handles.size(); ++index) {
            if (reads[index] != 0) {
                record->queries.push_back(TextureQuery{
                    stage, handles[index],
                    VC::VisibleTextureInfo(answer(stage, handles[index]), reads[index]),
                    reads[index]});
            }
        }
        record->id = Disk::MakeContentId(stage, source.hash, runtime_hash,
                                         Disk::HashQueries(record->queries));
        if (program.info.stores[VtxShader::IR::Attribute::ViewportIndex]) {
            record->flags |= Disk::SHADER_STORES_VIEWPORT_INDEX;
        }
        if (stage == STAGE_VERTEX) {
            const u32 feedable = feed_missing_inputs && !converts_inputs
                                     ? device.GetMaxVertexInputAttributes()
                                     : 0U;
            for (u32 location = 0; location < MAX_VERTEX_ATTRIBUTES; ++location) {
                if (program.info.loads.Generic(location)) {
                    record->attributes_read |= 1u << location;
                    if (location < feedable) {
                        record->input_types |=
                            PackInputType(location, runtime_info.generic_input_types[location]);
                    }
                }
            }
        }
        if (stage == STAGE_FRAGMENT) {
            for (u32 slot = 0; slot < MAX_COLOR_TARGETS; ++slot) {
                if (program.info.stores_frag_color[slot]) {
                    record->outputs_written |= 1u << slot;
                }
            }
        }
        if (is_compute) {
            record->workgroup_size = program.workgroup_size;
            record->shared_memory_size = program.shared_memory_size;
        }
        record->spirv = std::move(spirv);
        record->layout = std::move(layout);
        // These observe the subgroup size, or lost a barrier in divergent code and rely on the warp
        // running in step. Asking for 32 lanes in other compute shaders makes Intel compile SIMD32,
        // which can take minutes for a large one.
        record->layout.requires_guest_warp = program.info.UsesWarpOps();
        record->layout.uses_cooperative_matrix = program.info.uses_cooperative_matrix;
        record->has_program_constants = std::ranges::any_of(
            record->layout.bindings, [](const VC::DescriptorBinding& binding) {
                return binding.role == VC::DescriptorRole::ProgramConstants;
            });
        if (record->has_program_constants) {
            record->program_constants = *lowered_programs[stage].c1;
            out.stages[stage].constants = lowered_programs[stage].c1;
        }
        if (stage == STAGE_VERTEX) {
            out.stages[stage].types_read = converts_inputs ? ~0U : record->attributes_read;
            out.stages[stage].input_use = input_use;
        } else if (stage == STAGE_FRAGMENT) {
            out.stages[stage].types_read =
                translation_profile.need_declared_frag_colors
                    ? ~0U
                    : record->outputs_written | (runtime_info.dual_source_blend ? 3U : 0U);
        }
        out.stages[stage].record = std::move(record);
        if (reuse) {
            auto cached = std::make_shared<CachedStage>();
            cached->runtime = runtime.Bytes();
            cached->switches = switches;
            cached->artifact = out.stages[stage];
            cached->bindings_after = bindings;
            if (stage == STAGE_VERTEX) {
                cached->outputs = previous;
            }
            std::scoped_lock lock{lowered_mutex};
            if (const auto it = lowered.find(source.hash); it != lowered.end()) {
                auto& emitted = it->second->emitted;
                if (emitted.size() < Lowering::MAX_EMITTED) {
                    emitted.push_back(std::move(cached));
                } else if (in.purpose != TranslateInput::Purpose::ProgramHint) {
                    std::rotate(emitted.begin(), emitted.begin() + 1, emitted.end());
                    emitted.back() = std::move(cached);
                }
            }
        }
    }
    if (is_compute) {
        out.compute_layout = lowered_programs[STAGE_COMPUTE].program->control.compute;
    }
    return true;
}



namespace {
template <typename Work>
auto HelperWork(Work task) {
    return [work = std::move(task)] {
        CompileThread thread;
        thread.Raise(Common::ThreadPriority::Normal);
        SCOPE_EXIT { thread.Restore(); };
        work();
    };
}
}

template <typename Work>
void PipelineCache::Impl::QueueCompile(Work work) {
    if (async_helpers && async_outstanding.load() > async_worker_count + movie_outstanding.load() &&
        async_helpers->TryQueueWork(HelperWork(work))) {
        return;
    }
    async_workers->QueueWork(std::move(work));
}

void PipelineCache::Impl::QueueAsync(const std::shared_ptr<PendingKey>& key,
                                    PendingKey::Build build) {
    AsyncQueued();
    std::scoped_lock lock{key->mutex};
    key->queued = std::move(build);
    try {
        QueueCompile([this, key] {
            RunMostUrgent();
            PendingKey::RunQueued(key);
        });
    } catch (...) {
        key->queued = {};
        AsyncDone();
        throw;
    }
}

void PipelineCache::Impl::QueueMovie(const std::shared_ptr<PendingKey>& key,
                                     PendingKey::Build movie) {
    ++movie_outstanding;
    AsyncQueued();
    std::scoped_lock lock{key->mutex};
    key->queued = [this, build = std::move(movie)](const auto& claimed) {
        const bool outer = std::exchange(compiling_movie, true);
        SCOPE_EXIT {
            compiling_movie = outer;
            --movie_outstanding;
        };
        build(claimed);
    };
    try {
        movie_workers->QueueWork([key] { PendingKey::RunQueued(key); });
    } catch (...) {
        key->queued = {};
        --movie_outstanding;
        AsyncDone();
        throw;
    }
}

void PipelineCache::Impl::WaitPending(const std::shared_ptr<PendingKey>& pending) {
    pending->WaitUntilUsable();
}

std::shared_ptr<PendingKey::SavedRecipe> PipelineCache::Impl::MatchSavedRecipe(
    std::shared_ptr<PendingKey>& pending, const TextureOracle& oracle) {
    if (!pending) {
        return {};
    }
    std::vector<std::shared_ptr<PendingKey::SavedRecipe>> recipes;
    {
        std::scoped_lock lock{pipeline_mutex};
        if (pending->saved_recipes.empty()) {
            return {};
        }
        recipes = pending->saved_recipes;
    }
    for (const auto& recipe : recipes) {
        if (TextureQueriesMatch(recipe->queries, oracle)) {
            return recipe;
        }
    }
    pending.reset();
    return {};
}

bool PipelineCache::Impl::WouldWait(const GraphicsRequest& source) {
    GraphicsRequest request = source;
    SetGraphicsKeyState(request);
    GraphicsKey key;
    for (size_t i = 0; i < GRAPHICS_STAGE_COUNT; ++i) {
        key.hashes[i] = request.stages[i].hash;
    }
    key.state = request.state;
    key.try_switch_hash = TrySwitchesHash();
    key.targets = request.targets;
    key.Finalize();
    if (HasGraphics(key, request.oracle != nullptr ? *request.oracle : DEFAULT_ORACLE)) {
        return false;
    }
    if (!GplEnabled()) {
        return true;
    }
    ReadyLink attempt{.probe = true};
    static_cast<void>(CompileGraphics(request, key, false, false, &attempt));
    return !attempt.parts_ready;
}

void PipelineCache::Impl::Hurry(const std::shared_ptr<PendingKey>& pending, u64 urgency) {
    if (!pending || pending->urgency.load(std::memory_order_relaxed) >= urgency) {
        return;
    }
    pending->urgency.store(urgency, std::memory_order_relaxed);
    {
        std::scoped_lock lock{urgent_mutex};
        urgent.Push(pending, urgency);
    }
    if (async_helpers) {
        async_helpers->QueueWork(HelperWork([this] { RunMostUrgent(); }));
    }
}

bool PipelineCache::Impl::RunMostUrgent() {
    for (;;) {
        std::optional<std::shared_ptr<PendingKey>> key;
        {
            std::scoped_lock lock{urgent_mutex};
            key = urgent.Pop();
        }
        if (!key) {
            return false;
        }
        if (PendingKey::RunQueued(*key)) {
            return true;
        }
    }
}

size_t PipelineCache::Impl::WaitForBatch(PipelineBatch& batch, std::chrono::nanoseconds limit) {
    const auto deadline =
        std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(limit);
    std::ranges::stable_sort(batch.entries, std::ranges::greater{}, &PipelineBatch::Entry::urgency);
    for (const auto& entry : batch.entries) {
        Hurry(entry.key, entry.urgency);
    }
    constexpr std::chrono::seconds LONG_ENOUGH_TO_BUILD{1};
    for (const auto& entry : batch.entries) {
        if (deadline - std::chrono::steady_clock::now() < LONG_ENOUGH_TO_BUILD) {
            break;
        }
        PendingKey::RunQueued(entry.key);
    }
    size_t unfinished = 0;
    for (const auto& entry : batch.entries) {
        unfinished += entry.key->WaitUntilUsable(deadline) ? 0 : 1;
    }
    return unfinished;
}

bool PipelineCache::Impl::PrefetchSavedRecipe(std::shared_ptr<PendingKey> pending,
                                              const TextureOracle& oracle) {
    const auto recipe = MatchSavedRecipe(pending, oracle);
    if (!recipe) {
        return pending != nullptr;
    }
    if (recipe->claimed.test_and_set(std::memory_order_relaxed)) {
        return true;
    }
    AsyncQueued();
    try {
        QueueCompile([this, pending, recipe] {
            SCOPE_EXIT { AsyncDone(); };
            if (RunSavedRecipe(*recipe, pending)) {
                ++stat_preload_promoted;
            }
        });
    } catch (...) {
        recipe->claimed.clear(std::memory_order_relaxed);
        AsyncDone();
        throw;
    }
    return true;
}

bool PipelineCache::Impl::WaitLoaderQueued() {
    if (!loader.joinable()) {
        return false;
    }
    std::unique_lock lock{loader_mutex};
    if (loader_queued) {
        return false;
    }
    loader_cv.wait(lock, [this] { return loader_queued || stopping.load(); });
    return true;
}

void PipelineCache::Impl::NoteWait(std::chrono::steady_clock::time_point start) {
    const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - start)
                                        .count());
    const u64 count = ++stat_wait_count;
    stat_wait_ns += ns;
    u64 previous = stat_wait_max_ns.load();
    while (ns > previous && !stat_wait_max_ns.compare_exchange_weak(previous, ns)) {
    }
    if (ns >= 5'000'000 && count <= 8) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] a pipeline lookup waited {} ms for the preload or a key in flight "
                 "(wait #{})",
                 ns / 1'000'000, count);
    }
}

void PipelineCache::Impl::NoteNotReady(std::string_view what, std::span<const u64> hashes,
                                       u64 key_hash, const ReadyLink* attempt) {
    const u64 count = ++stat_async_not_ready;
    if (count > 16) {
        return;
    }
    std::string stages;
    for (const u64 hash : hashes) {
        stages += fmt::format(" {:016x}", hash);
    }
    if (attempt != nullptr) {
        stages += fmt::format("; key {:016x}, {}, {}, missing parts {:#x}{}", key_hash,
                              attempt->state, attempt->miss, attempt->missing_parts,
                              attempt->waited ? ", waited" : "");
    }
    LOG_INFO(Render_Vulkan, "[nvn] {} skipped awaiting async pipeline (#{}): stages{}", what,
             count, stages);
}

void PipelineCache::Impl::AsyncQueued() {
    if (options.shader_notify != nullptr) {
        options.shader_notify->MarkShaderBuilding();
    }
    const u64 now = static_cast<u64>(std::chrono::steady_clock::now().time_since_epoch().count());
    u64 expected = 0;
    stat_async_first_ticks.compare_exchange_strong(expected, now);
    std::scoped_lock lock{async_mutex};
    ++async_outstanding;
    if (async_outstanding > stat_async_peak.load()) {
        stat_async_peak = async_outstanding.load();
    }
}

void PipelineCache::Impl::AsyncDone() {
    if (options.shader_notify != nullptr) {
        options.shader_notify->MarkShaderComplete();
    }
    stat_async_last_ticks = static_cast<u64>(std::chrono::steady_clock::now().time_since_epoch().count());
    {
        std::scoped_lock lock{async_mutex};
        --async_outstanding;
    }
    async_cv.notify_all();
}

bool PipelineCache::Impl::HasGraphics(const GraphicsKey& key, const TextureOracle& oracle) {
    std::scoped_lock lock{pipeline_mutex};
    const auto it = graphics.find(key);
    if (it == graphics.end()) {
        return false;
    }
    try {
        return std::ranges::any_of(it->second, [&](const auto& candidate) {
            return candidate->QueriesMatch(oracle);
        });
    } catch (const UncapturedTextureQuery&) {
        return false;
    }
}

std::shared_ptr<GraphicsPipeline> PipelineCache::Impl::LinkIfReady(
    const GraphicsRequest& request, const GraphicsKey& key, bool had_variants,
    const std::shared_ptr<PendingKey>& pending, ReadyLink& attempt) {
    constexpr auto LONGEST_WAIT = std::chrono::milliseconds{2};
    bool linked = false;
    SCOPE_EXIT {
        if (linked) {
            ++stat_draws_linked_ready;
        }
    };
    if (!pending) {
        auto result = CompileGraphics(request, key, had_variants, false, &attempt);
        linked = result != nullptr;
        return result;
    }
    {
        std::scoped_lock lock{pipeline_mutex};
        if (!pending->saved_recipes.empty()) {
            attempt.state = "saved";
            attempt.miss = "not tried";
            return nullptr;
        }
    }
    {
        std::scoped_lock lock{pending->mutex};
        if (pending->queued) {
            attempt.state = "queued";
            auto result = CompileGraphics(request, key, had_variants, false, &attempt);
            linked = result != nullptr;
            if (linked) {
                pending->linked_by_draw = true;
            }
            return result;
        }
    }
    attempt.state = "building";
    attempt.probe = true;
    static_cast<void>(CompileGraphics(request, key, had_variants, false, &attempt));
    if (!attempt.parts_ready || pending->link_wait_expired) {
        return nullptr;
    }
    std::unique_lock lock{pending->mutex};
    attempt.waited = true;
    if (!pending->cv.wait_for(lock, LONGEST_WAIT,
                              [&] { return pending->outstanding.load() == 0; })) {
        pending->link_wait_expired = true;
    }
    return nullptr;
}

void PipelineCache::Impl::RunAsyncGraphics(AsyncGraphicsJob& job,
                                           const std::shared_ptr<PendingKey>& key) {
    std::shared_ptr<GraphicsPipeline> pipeline;
    const bool built = key->linked_by_draw.load() && HasGraphics(job.key, *job.oracle);
    if (!stopping.load() && !built) {
        try {
            pipeline = CompileGraphics(job.request, job.key, job.had_variants, job.speculative);
        } catch (const UncapturedTextureQuery&) {
        } catch (const std::exception& e) {
            ++stat_failures;
            NoteRow(fmt::format("pipeline: async compile failed: {}", FirstLine(e.what())));
        } catch (...) {
            ++stat_failures;
            NoteRow("pipeline: async compile failed: unknown exception");
        }
        if (!pipeline && !job.speculative) {
            ++stat_async_failed;
            std::scoped_lock lock{pipeline_mutex};
            failed_graphics.insert(job.key);
        }
    }
    ReleasePending(pending_graphics, job.key, key);
    AsyncDone();
}

bool PipelineCache::Impl::PrefetchReady() const noexcept {
    return options.prefetch_graphics && async_workers &&
           loader_queued.load(std::memory_order_acquire);
}

bool PipelineCache::Impl::CanPrefetch() {
    if (!PrefetchReady()) {
        return false;
    }
    constexpr size_t WHOLE_SUBMISSION_JOBS = 512;
    const size_t limit = whole_reach.load(std::memory_order_relaxed) ? WHOLE_SUBMISSION_JOBS
                                                                     : 2 * async_worker_count;
    std::scoped_lock lock{async_mutex};
    return async_outstanding < limit + movie_outstanding.load();
}

bool PipelineCache::CanPrefetch() const {
    return impl->CanPrefetch();
}

bool PipelineCache::ScansWholeSubmissions() const {
    return impl->scan_whole.load(std::memory_order_relaxed) &&
           impl->PrefetchReady();
}

void PipelineCache::SetPrefetchReach(bool whole_submission) {
    impl->whole_reach.store(whole_submission, std::memory_order_relaxed);
}

void PipelineCache::NoteWholeScan(std::chrono::nanoseconds elapsed, size_t draws, bool complete) {
    const u64 ns = static_cast<u64>(elapsed.count());
    ++impl->stat_whole_scans;
    impl->stat_whole_scan_draws += draws;
    impl->stat_whole_scan_ns += ns;
    impl->stat_whole_scan_max_ns = (std::max)(impl->stat_whole_scan_max_ns.load(), ns);
    if (!complete) {
        ++impl->stat_whole_scan_cut;
    }
}

void PipelineCache::Impl::ScanAhead(const std::function<void(u64)>& look_ahead, u64 key_hash,
                                    bool miss) {
    if (!look_ahead || !(miss ? PrefetchReady() : CanPrefetch())) {
        return;
    }
    scan_whole.store(miss, std::memory_order_relaxed);
    SCOPE_EXIT { scan_whole.store(true, std::memory_order_relaxed); };
    try {
        look_ahead(key_hash);
    } catch (const std::exception& error) {
        NoteIssue(fmt::format("pipeline: lookahead failed: {}", FirstLine(error.what())));
    }
}

void PipelineCache::Impl::SetGraphicsKeyState(GraphicsRequest& request) {
    MakeKeyState(request.state, vertex_input_mode, must_emulate_scaled_formats);
    if (options.dedup_dynamic_state) {
        if (vertex_input_mode == VertexInputMode::Dynamic &&
            request.stages[STAGE_VERTEX].hash != 0 &&
            request.stages[STAGE_VERTEX].control != nullptr &&
            request.stages[STAGE_VERTEX].code != nullptr) {
            const LoweredEntry vertex_lowered =
                GetLowered(request.stages[STAGE_VERTEX], STAGE_VERTEX);
            if (vertex_lowered.program && vertex_lowered.program->error.empty()) {
                const u32 read_mask = vertex_lowered.program->attributes_read_mask;
                for (u32 loc = 0; loc < MAX_VERTEX_ATTRIBUTES; ++loc) {
                    if ((read_mask & (1u << loc)) == 0) {
                        request.state.vertex_types[loc] =
                            static_cast<u8>(VtxShader::AttributeType::Disabled);
                    }
                }
            }
        }
        const bool has_tess = request.stages[STAGE_TESS_CONTROL].hash != 0 ||
                              request.stages[STAGE_TESS_EVAL].hash != 0;
        StripDynamicKeyState(request.state, dynamic_caps, has_tess);
    }
}

std::shared_ptr<GraphicsPipeline> PipelineCache::Impl::GetGraphics(const GraphicsRequest& source,
    bool* not_ready, u64& key_hash, const std::function<void(u64)>& look_ahead,
    std::optional<u64> prefetch_skip, PipelineBatch* batch) {
    if (not_ready != nullptr) {
        *not_ready = false;
    }
    const bool prefetch = prefetch_skip.has_value();
    if (prefetch && !(batch != nullptr ? PrefetchReady() : CanPrefetch())) {
        return nullptr;
    }
    GraphicsRequest request = source;
    SetGraphicsKeyState(request);
    const TextureOracle& oracle = request.oracle != nullptr ? *request.oracle : DEFAULT_ORACLE;
    GraphicsKey key;
    for (size_t i = 0; i < GRAPHICS_STAGE_COUNT; ++i) {
        key.hashes[i] = request.stages[i].hash;
    }
    key.state = request.state;
    key.try_switch_hash = TrySwitchesHash();
    key.targets = request.targets;
    key.Finalize();
    key_hash = key.hash;

    if (prefetch && key_hash == *prefetch_skip) {
        return nullptr;
    }

    const bool gpl = GplEnabled();
    const bool async = prefetch || AsyncEnabled(not_ready);
    const bool preload_registered = loader_queued.load(std::memory_order_acquire);
    std::shared_ptr<PendingKey> pending;
    std::shared_ptr<PendingKey> claim;
    bool had_variants = false;
    bool failed = false;
    bool first_use = false;
    const auto search = [&]() -> std::shared_ptr<GraphicsPipeline> {
        pending.reset();
        std::scoped_lock lock{pipeline_mutex};
        if (const auto it = graphics.find(key); it != graphics.end()) {
            for (const auto& candidate : it->second) {
                if (candidate->QueriesMatch(oracle)) {
                    if (!prefetch && candidate->arrival != PipelineBase::Arrival::Live) {
                        first_use = true;
                        if (candidate->arrival == PipelineBase::Arrival::Prefetched) {
                            ++stat_prefetch_used;
                        }
                        candidate->arrival = PipelineBase::Arrival::Live;
                    }
                    return candidate;
                }
            }
            had_variants = !it->second.empty();
        }
        if (const auto it = pending_graphics.find(key); it != pending_graphics.end()) {
            pending = it->second;
        } else if (async && preload_registered) {
            if (failed_graphics.contains(key)) {
                failed = true;
            } else {
                claim = std::make_shared<PendingKey>();
                claim->speculative = prefetch;
                claim->outstanding = 1;
                pending_graphics.emplace(key, claim);
            }
        }
        if (gpl && failed_graphics.contains(key)) {
            failed = true;
        }
        return nullptr;
    };
    if (auto hit = search()) {
        if (first_use) {
            ScanAhead(look_ahead, key_hash, false);
        }
        if (!prefetch) {
            NoteGraphicsUsed(*hit);
        }
        return hit;
    }
    if (async) {
        SCOPE_EXIT {
            if (claim) {
                ReleasePending(pending_graphics, key, claim);
            }
        };
        ReadyLink attempt{.state = preload_registered ? "new" : "loading", .miss = "not tried"};
        if (gpl && !prefetch && !failed && preload_registered) {
            const bool foreseen = pending && pending->speculative;
            if (auto linked = LinkIfReady(request, key, had_variants, pending, attempt)) {
                if (foreseen) {
                    ScanAhead(look_ahead, key_hash, false);
                }
                NoteGraphicsUsed(*linked);
                return linked;
            }
            if (attempt.waited) {
                if (auto hit = search()) {
                    if (first_use) {
                        ScanAhead(look_ahead, key_hash, false);
                    }
                    NoteGraphicsUsed(*hit);
                    return hit;
                }
            }
        }
        if (!preload_registered || pending) {
            if (prefetch && pending) {
                if (PrefetchSavedRecipe(pending, oracle) && batch != nullptr) {
                    batch->entries.push_back({pending, request.urgency});
                }
            } else if (!prefetch) {
                *not_ready = true;
                Hurry(pending, request.urgency);
                NoteNotReady("draw", key.hashes, key_hash, &attempt);
            }
            return nullptr;
        }
        if (failed) {
            if (!prefetch) {
                NoteRow("pipeline: draw skipped, the pipeline was rejected earlier");
            }
            return nullptr;
        }
        if (AnyStageRejected(key.hashes)) {
            return nullptr;
        }
        u32 stage_mask = 0;
        for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
            if (request.stages[stage].hash != 0) {
                stage_mask |= 1u << stage;
            }
        }
        std::unique_ptr<TextureOracle> frozen = oracle.Freeze(stage_mask);
        if (!frozen) {
            if (prefetch) {
                return nullptr;
            }
            auto result = CompileGraphics(request, key, had_variants);
            if (result) {
                NoteGraphicsUsed(*result);
            }
            return result;
        }
        auto job = std::make_shared<AsyncGraphicsJob>();
        job->request.state = request.state;
        job->request.targets = request.targets;
        for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
            const StageProgram& program = request.stages[stage];
            if (program.hash == 0) {
                continue;
            }
            StageProgram& owned = job->request.stages[stage];
            owned.hash = program.hash;
            if (program.control != nullptr && program.code != nullptr) {
                job->programs[stage].control = *program.control;
                job->programs[stage].code = *program.code;
                owned.control = &job->programs[stage].control;
                owned.code = &job->programs[stage].code;
            }
        }
        job->oracle = std::move(frozen);
        job->request.oracle = job->oracle.get();
        job->key = key;
        job->had_variants = had_variants;
        job->speculative = prefetch;
        const std::shared_ptr<PendingKey> queued = claim;
        QueueAsync(claim, [this, job](const auto& claimed) { RunAsyncGraphics(*job, claimed); });
        claim.reset();
        if (batch != nullptr) {
            batch->entries.push_back({queued, request.urgency});
        } else if (!prefetch) {
            Hurry(queued, request.urgency);
        }
        ++stat_async_queued;
        if (prefetch) {
            ++stat_prefetch_queued;
        }
        if (!prefetch) {
            *not_ready = true;
            NoteNotReady("draw", key.hashes, key_hash, &attempt);
        }
        return nullptr;
    }
    const auto resolve_saved = [&]() -> std::shared_ptr<GraphicsPipeline> {
        const auto recipe = MatchSavedRecipe(pending, oracle);
        if (!recipe) {
            return nullptr;
        }
        ScanAhead(look_ahead, key_hash);
        const auto start = std::chrono::steady_clock::now();
        if (!RunSavedRecipe(*recipe, pending)) {
            NoteWait(start);
        }
        auto hit = search();
        pending.reset();
        return hit;
    };
    if (auto hit = resolve_saved()) {
        NoteGraphicsUsed(*hit);
        return hit;
    }
    if (!preload_registered) {
        if (const auto wait_start = std::chrono::steady_clock::now(); WaitLoaderQueued()) {
            NoteWait(wait_start);
        }
        if (auto hit = search()) {
            NoteGraphicsUsed(*hit);
            return hit;
        }
        if (auto hit = resolve_saved()) {
            NoteGraphicsUsed(*hit);
            return hit;
        }
    }
    if (!failed && (pending || !had_variants)) {
        ScanAhead(look_ahead, key_hash);
    }
    if (pending) {
        const auto wait_start = std::chrono::steady_clock::now();
        if (!PendingKey::RunQueued(pending)) {
            WaitPending(pending);
            NoteWait(wait_start);
        }
        if (auto hit = search()) {
            NoteGraphicsUsed(*hit);
            return hit;
        }
    }
    if (failed) {
        NoteRow("pipeline: draw skipped, the pipeline was rejected earlier");
        return nullptr;
    }
    auto result = CompileGraphics(request, key, had_variants);
    if (!result && gpl) {
        std::scoped_lock lock{pipeline_mutex};
        failed_graphics.insert(key);
    }
    if (result) {
        NoteGraphicsUsed(*result);
    }
    return result;
}

void PipelineCache::Impl::LogRuntimeCompile(const GraphicsKey& key, bool had_variants) {
    std::string diff;
    size_t same_programs = 0;
    {
        std::scoped_lock lock{pipeline_mutex};
        for (const auto& [other, candidates] : graphics) {
            if (other.hashes != key.hashes || other.targets != key.targets) {
                continue;
            }
            ++same_programs;
            if (!diff.empty()) {
                continue;
            }
            const auto* a = reinterpret_cast<const u32*>(&key.state);
            const auto* b = reinterpret_cast<const u32*>(&other.state);
            for (size_t i = 0; i < sizeof(GraphicsFixedState) / sizeof(u32); ++i) {
                if (a[i] != b[i]) {
                    diff += fmt::format(" w{}:{:#x}->{:#x}", i, b[i], a[i]);
                }
            }
        }
    }
    LOG_INFO(Render_Vulkan,
             "[nvn] run-time compile: stages {:x} {:x} {:x} {:x} {:x} variants_of_key={} "
             "same-program entries={} differing state words (cached->new):{}",
             key.hashes[0], key.hashes[1], key.hashes[2], key.hashes[3], key.hashes[4], had_variants,
             same_programs, diff.empty() ? " (none: program/target combination is new)" : diff);
}

std::shared_ptr<GraphicsPipeline> PipelineCache::Impl::CompileGraphics(
    const GraphicsRequest& request, const GraphicsKey& key, bool had_variants, bool speculative,
    ReadyLink* ready) {
    ++live_recipe_compiles;
    SCOPE_EXIT { --live_recipe_compiles; };
    const auto start = std::chrono::steady_clock::now();
    CompileFailureNote failure{*this, key.hash};
    if (ready != nullptr) {
        failure.armed = false;
        ready->miss = "not eligible";
        const bool complete = std::ranges::all_of(request.stages, [](const StageProgram& stage) {
            return stage.hash == 0 || (stage.control != nullptr && stage.code != nullptr);
        });
        if (!GplEnabled() || !complete ||
            (request.stages[STAGE_VERTEX].hash == 0 && request.stages[STAGE_MESH].hash == 0)) {
            return nullptr;
        }
    }
    if (AnyStageRejected(key.hashes)) {
        return nullptr;
    }
    if (ready == nullptr && Debug::Get().cache_log) {
        LogRuntimeCompile(key, had_variants);
    }
    if (request.stages[STAGE_VERTEX].hash == 0 && request.stages[STAGE_MESH].hash == 0) {
        ++stat_failures;
        NoteRow("pipeline: request without a vertex or mesh stage");
        return nullptr;
    }
    const TranslationState translation_state = MakeTranslationState(
        request.state, request.targets, vertex_input_mode, must_emulate_scaled_formats);
    TranslateInput input;
    input.purpose = speculative ? TranslateInput::Purpose::Prefetch
                                : TranslateInput::Purpose::Demand;
    input.translation = &translation_state;
    input.oracle = request.oracle != nullptr ? request.oracle : &DEFAULT_ORACLE;
    for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
        const StageProgram& program = request.stages[stage];
        if (program.hash == 0) {
            continue;
        }
        if (program.control == nullptr || program.code == nullptr) {
            ++stat_failures;
            NoteRow(fmt::format("pipeline: {} stage without program bytes", StageNameOf(stage)));
            return nullptr;
        }
        input.programs[stage] = &program;
    }
    std::shared_ptr<ShaderSet> gpl_set;
    TranslationKey translation_key;
    TranslateOutput fresh;
    bool reused = false;
    const auto translate_start = std::chrono::steady_clock::now();
    if (GplEnabled()) {
        translation_key.hashes = key.hashes;
        translation_key.state = translation_state;
        translation_key.try_switch_hash = key.try_switch_hash;
        translation_key.Finalize();
        gpl_set = FindShaderSet(translation_key, *input.oracle);
        reused = gpl_set != nullptr;
        if (ready != nullptr) {
            if (!gpl_set) {
                ready->miss = "not translated";
                return nullptr;
            }
            if (!gpl_set->objects_ready.load(std::memory_order_acquire)) {
                ready->miss = "no shader modules";
                return nullptr;
            }
        }
        if (!gpl_set) {
            const TranslationHold hold{*this, translation_key};
            gpl_set = FindShaderSet(translation_key, *input.oracle);
            reused = gpl_set != nullptr;
            if (!gpl_set) {
                NoteShaderSetMiss(translation_key);
                if (!Translate(input, fresh)) {
                    failure.ir = std::move(fresh.ir);
                    return nullptr;
                }
                gpl_set = AddShaderSet(translation_key, std::move(fresh));
            }
        }
    } else if (!Translate(input, fresh)) {
        failure.ir = std::move(fresh.ir);
        return nullptr;
    }
    const TranslateOutput& translated = gpl_set ? gpl_set->translated : fresh;
    std::array<const StageArtifact*, GRAPHICS_STAGE_COUNT> stages{};
    for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
        if (translated.stages[stage].record) {
            stages[stage] = &translated.stages[stage];
        }
    }
    const auto create_start = std::chrono::steady_clock::now();
    const Assembly mode = ready == nullptr ? Assembly::Live
                          : ready->probe   ? Assembly::ProbeReady
                                           : Assembly::LinkReady;
    auto pipeline = AssembleGraphics(request.state, request.targets, stages, gpl_set, mode,
                                     ready != nullptr ? &ready->missing_parts : nullptr);
    const auto create_end = std::chrono::steady_clock::now();
    if (ready != nullptr) {
        ready->parts_ready = pipeline != nullptr;
        ready->miss = pipeline != nullptr         ? "ready"
                      : ready->missing_parts != 0 ? "parts missing"
                                                  : "link failed";
        if (ready->probe) {
            return nullptr;
        }
    }
    if (!pipeline) {
        failure.ir = gpl_set ? gpl_set->translated.ir : std::move(fresh.ir);
        return nullptr;
    }
    {
        std::scoped_lock lock{pipeline_mutex};
        auto& variants = graphics[key];
        if (ShaderLog::Enabled()) {
            TranslateOutput shared_copy;
            if (gpl_set) {
                shared_copy = gpl_set->translated;
            }
            LogCompileDone(*pipeline, gpl_set ? shared_copy : fresh,
                           std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - start)
                               .count(),
                           static_cast<u32>(variants.size()));
        }
        if (speculative) {
            pipeline->arrival = PipelineBase::Arrival::Prefetched;
        }
        variants.push_back(pipeline);
    }
    failure.armed = false;
    ++stat_compiled;
    if (had_variants) {
        ++stat_retranslated;
    }
    if (reused) {
        ++stat_gpl_reused;
    }
    ObserveProgram(request);
    if (pipeline->fast_linked) {
        if (options.gpl_optimize_after_presents > 0) {
            DeferOptimize(pipeline, gpl_set, request.state, request.targets);
        } else {
            QueueOptimize(pipeline, gpl_set, request.state, request.targets);
        }
    }
    const std::string_view compile_kind = speculative             ? "graphics prefetch"
                                          : ready != nullptr       ? "graphics ready-linked"
                                          : !gpl_set               ? "graphics"
                                          : pipeline->fast_linked ? "graphics fast-linked"
                                                                  : "graphics whole (gpl)";
    NoteCompileTime(fmt::format("{} vs {:016x} fs {:016x}", compile_kind, key.hashes[0],
                                key.hashes[STAGE_FRAGMENT]),
                    key.hash, start, create_start - translate_start, create_end - create_start);
    if (DiskEnabled()) {
        Disk::GraphicsPipelineRecord record;
        for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
            if (stages[stage] != nullptr) {
                PostShader(*stages[stage]);
                record.shaders[stage] = stages[stage]->record->id;
            }
        }
        record.state = request.state;
        record.targets = request.targets;
        record.push_constant_size = pipeline->push_constant_size;
        record.viewport_count = pipeline->viewport_count;
        PostGraphicsRecord(record);
        ++new_since_vk_write;
        MaybeWriteVkCache();
    }
    return pipeline;
}

void PipelineCache::Impl::RunAsyncCompute(AsyncComputeJob& job,
                                           const std::shared_ptr<PendingKey>& key) {
    std::shared_ptr<ComputePipeline> pipeline;
    if (!stopping.load()) {
        try {
            pipeline = CompileCompute(job.request, job.key, job.had_variants, job.speculative);
        } catch (const UncapturedTextureQuery&) {
        } catch (const std::exception& e) {
            ++stat_failures;
            NoteRow(fmt::format("pipeline: async compile failed: {}", FirstLine(e.what())));
        } catch (...) {
            ++stat_failures;
            NoteRow("pipeline: async compile failed: unknown exception");
        }
        if (!pipeline && !job.speculative) {
            ++stat_async_failed;
            std::scoped_lock lock{pipeline_mutex};
            failed_compute.insert(job.key);
        }
    }
    ReleasePending(pending_compute, job.key, key);
    AsyncDone();
}

std::shared_ptr<ComputePipeline> PipelineCache::Impl::GetCompute(
    const ComputeRequest& request, bool* not_ready, const std::function<void(u64)>& look_ahead,
    std::optional<u64> prefetch_skip, bool movie) {
    if (not_ready != nullptr) {
        *not_ready = false;
    }
    const TextureOracle& oracle = request.oracle != nullptr ? *request.oracle : DEFAULT_ORACLE;
    ComputeKey key;
    key.try_switch_hash = TrySwitchesHash();
    key.hash = request.program.hash;
    if (request.environment.compute_local_memory_size) {
        key.environment_flags |= ENV_LOCAL_MEMORY;
        key.local_memory_size = *request.environment.compute_local_memory_size;
    }
    if (request.environment.compute_shared_memory_size) {
        key.environment_flags |= ENV_SHARED_MEMORY;
        key.shared_memory_size = *request.environment.compute_shared_memory_size;
    }
    const bool prefetch = prefetch_skip.has_value();
    if (prefetch && (key.hash == *prefetch_skip || !CanPrefetch())) {
        return nullptr;
    }
    const bool async = prefetch || AsyncEnabled(not_ready);
    const bool preload_registered = loader_queued.load(std::memory_order_acquire);
    std::shared_ptr<PendingKey> pending;
    std::shared_ptr<PendingKey> claim;
    bool had_variants = false;
    bool failed = false;
    bool first_use = false;
    const auto search = [&]() -> std::shared_ptr<ComputePipeline> {
        pending.reset();
        std::scoped_lock lock{pipeline_mutex};
        if (const auto it = compute.find(key); it != compute.end()) {
            for (const auto& candidate : it->second) {
                if (candidate->QueriesMatch(oracle)) {
                    if (!prefetch && candidate->arrival != PipelineBase::Arrival::Live) {
                        first_use = true;
                        if (candidate->arrival == PipelineBase::Arrival::Prefetched) {
                            ++stat_prefetch_used;
                        }
                        candidate->arrival = PipelineBase::Arrival::Live;
                    }
                    return candidate;
                }
            }
            had_variants = !it->second.empty();
        }
        if (const auto it = pending_compute.find(key); it != pending_compute.end()) {
            pending = it->second;
        } else if (async && preload_registered) {
            if (failed_compute.contains(key)) {
                failed = true;
            } else {
                claim = std::make_shared<PendingKey>();
                claim->speculative = prefetch;
                claim->outstanding = 1;
                pending_compute.emplace(key, claim);
            }
        }
        return nullptr;
    };
    if (auto hit = search()) {
        if (first_use) {
            ScanAhead(look_ahead, key.hash, false);
        }
        return hit;
    }
    if (async) {
        const u64 hashes[1]{key.hash};
        if (!preload_registered || pending) {
            if (prefetch && pending) {
                PrefetchSavedRecipe(pending, oracle);
            } else if (!prefetch) {
                *not_ready = true;
                NoteNotReady("dispatch", hashes);
            }
            return nullptr;
        }
        if (failed) {
            if (!prefetch) {
                NoteRow("pipeline: dispatch skipped, the pipeline was rejected earlier");
            }
            return nullptr;
        }
        SCOPE_EXIT {
            if (claim) {
                ReleasePending(pending_compute, key, claim);
            }
        };
        if (AnyStageRejected(hashes)) {
            return nullptr;
        }
        std::unique_ptr<TextureOracle> frozen = oracle.Freeze(1u << STAGE_COMPUTE);
        if (!frozen) {
            if (prefetch) {
                return nullptr;
            }
            return CompileCompute(request, key, had_variants, false);
        }
        auto job = std::make_shared<AsyncComputeJob>();
        job->request.program.hash = request.program.hash;
        if (request.program.control != nullptr && request.program.code != nullptr) {
            job->program.control = *request.program.control;
            job->program.code = *request.program.code;
            job->request.program.control = &job->program.control;
            job->request.program.code = &job->program.code;
        }
        job->request.environment = request.environment;
        job->request.environment.texture_info = nullptr;
        job->oracle = std::move(frozen);
        job->request.oracle = job->oracle.get();
        job->key = key;
        job->had_variants = had_variants;
        job->speculative = prefetch;
        const auto build = [this, job](const auto& claimed) { RunAsyncCompute(*job, claimed); };
        if (movie) {
            QueueMovie(claim, build);
        } else {
            QueueAsync(claim, build);
        }
        claim.reset();
        ++stat_async_queued;
        if (prefetch) {
            ++stat_prefetch_queued;
        }
        if (!prefetch) {
            *not_ready = true;
            NoteNotReady("dispatch", hashes);
        }
        return nullptr;
    }
    const auto resolve_saved = [&]() -> std::shared_ptr<ComputePipeline> {
        const auto recipe = MatchSavedRecipe(pending, oracle);
        if (!recipe) {
            return nullptr;
        }
        ScanAhead(look_ahead, key.hash);
        const auto start = std::chrono::steady_clock::now();
        if (!RunSavedRecipe(*recipe, pending)) {
            NoteWait(start);
        }
        auto hit = search();
        pending.reset();
        return hit;
    };
    if (auto hit = resolve_saved()) {
        return hit;
    }
    if (!preload_registered) {
        if (const auto wait_start = std::chrono::steady_clock::now(); WaitLoaderQueued()) {
            NoteWait(wait_start);
        }
        if (auto hit = search()) {
            return hit;
        }
        if (auto hit = resolve_saved()) {
            return hit;
        }
    }
    if (!failed && (pending || !had_variants)) {
        ScanAhead(look_ahead, key.hash);
    }
    if (pending) {
        const auto wait_start = std::chrono::steady_clock::now();
        if (!PendingKey::RunQueued(pending)) {
            WaitPending(pending);
            NoteWait(wait_start);
        }
        if (auto hit = search()) {
            return hit;
        }
    }
    return CompileCompute(request, key, had_variants, false);
}

std::shared_ptr<ComputePipeline> PipelineCache::Impl::CompileCompute(const ComputeRequest& request,
                                                                     const ComputeKey& key,
                                                                     bool had_variants,
                                                                     bool speculative) {
    const u32 live = compiling_movie ? 0 : 1;
    live_recipe_compiles += live;
    SCOPE_EXIT { live_recipe_compiles -= live; };
    const auto start = std::chrono::steady_clock::now();
    CompileFailureNote failure{*this, LogBaseKey(key)};
    const u64 hashes[1]{request.program.hash};
    if (AnyStageRejected(hashes)) {
        return nullptr;
    }
    if (request.program.hash == 0 || request.program.control == nullptr ||
        request.program.code == nullptr) {
        ++stat_failures;
        NoteRow("pipeline: compute request without a program");
        return nullptr;
    }
    TranslateInput input;
    input.programs[STAGE_COMPUTE] = &request.program;
    input.oracle = request.oracle != nullptr ? request.oracle : &DEFAULT_ORACLE;
    input.environment = &request.environment;
    input.extra_key = key.environment_flags | (u64{key.local_memory_size} << 8) |
                      (u64{key.shared_memory_size} << 40);
    TranslateOutput translated;
    const auto translate_start = std::chrono::steady_clock::now();
    if (!Translate(input, translated)) {
        failure.ir = std::move(translated.ir);
        return nullptr;
    }
    const StageArtifact& stage = translated.stages[STAGE_COMPUTE];
    const auto create_start = std::chrono::steady_clock::now();
    auto pipeline = AssembleCompute(stage, translated.compute_layout);
    const auto create_end = std::chrono::steady_clock::now();
    if (!pipeline) {
        failure.ir = std::move(translated.ir);
        return nullptr;
    }
    std::shared_ptr<PendingKey> waited_for;
    {
        std::scoped_lock lock{pipeline_mutex};
        if (const auto it = pending_compute.find(key);
            it != pending_compute.end() && it->second->saved_recipes.empty()) {
            waited_for = it->second;
            waited_for->published = true;
        }
        auto& variants = compute[key];
        if (ShaderLog::Enabled()) {
            LogCompileDone(*pipeline, translated,
                           std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - start)
                               .count(),
                           static_cast<u32>(variants.size()));
        }
        if (speculative) {
            pipeline->arrival = PipelineBase::Arrival::Prefetched;
        }
        variants.push_back(pipeline);
    }
    if (waited_for) {
        waited_for->NotifyPublished();
    }
    failure.armed = false;
    ++stat_compiled;
    if (had_variants) {
        ++stat_retranslated;
    }
    NoteCompileTime(speculative ? "compute prefetch" : "compute", request.program.hash, start,
                    create_start - translate_start, create_end - create_start);
    if (DiskEnabled()) {
        PostShader(stage);
        Disk::ComputePipelineRecord record;
        record.shader = stage.record->id;
        record.push_constant_size = pipeline->push_constant_size;
        record.environment_flags = key.environment_flags;
        record.local_memory_size = key.local_memory_size;
        record.shared_memory_size = key.shared_memory_size;
        record.compute_layout = translated.compute_layout;
        PostComputeRecord(record);
        ++new_since_vk_write;
        MaybeWriteVkCache();
    }
    return pipeline;
}



bool PipelineCache::RecordsPortableDiscovery() const {
    return impl->discovery_recording.load(std::memory_order_acquire);
}

PipelineCache::PipelineCache(const Device& device, PipelineCacheOptions options)
    : impl{std::make_unique<Impl>(device, std::move(options))} {}

PipelineCache::~PipelineCache() = default;

bool PipelineCache::WouldWait(const GraphicsRequest& request) {
    try {
        return impl->WouldWait(request);
    } catch (const UncapturedTextureQuery&) {
        return false;
    }
}

void PipelineCache::RequestGraphics(const GraphicsRequest& request, PipelineBatch& batch) {
    u64 key_hash{};
    try {
        (void)impl->GetGraphics(request, nullptr, key_hash, {}, 0, &batch);
    } catch (const UncapturedTextureQuery&) {
    }
}

size_t PipelineCache::WaitForBatch(PipelineBatch& batch, std::chrono::nanoseconds limit) {
    return impl->WaitForBatch(batch, limit);
}

void PipelineCache::PrefetchGraphics(const GraphicsRequest& request, u64 current_key) {
    u64 key_hash{};
    try {
        (void)impl->GetGraphics(request, nullptr, key_hash, {}, current_key);
    } catch (const UncapturedTextureQuery&) {
    }
}

std::shared_ptr<GraphicsPipeline> PipelineCache::GetGraphics(const GraphicsRequest& request,
    bool* not_ready, const std::function<void(u64)>& look_ahead) {
    const auto begin = Common::FrameStats::Enabled() ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point{};
    u64 key_hash{};
    auto result = impl->GetGraphics(request, not_ready, key_hash, look_ahead);
    if (Common::FrameStats::Enabled()) {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - begin)
                            .count();
        if (ns > 200'000) {
            Common::FrameStats::AddStall(Common::FrameStats::Cause::PipelineCompile, static_cast<u64>(ns));
        }
    }
    if (result && request.guest_targets && !result->observed.load(std::memory_order_relaxed) &&
        impl->discovery_recording.load(std::memory_order_acquire) && impl->DiskEnabled() &&
        !result->observed.exchange(true, std::memory_order_relaxed)) {
        impl->ObserveGraphics(request, *result);
    }
    if (ShaderLog::Enabled()) {
        impl->LogGraphicsUse(request, result.get(), key_hash, not_ready != nullptr && *not_ready);
    }
    return result;
}

bool PipelineCache::PrefetchCompute(const ComputeRequest& request, u64 skip_hash, bool movie) {
    try {
        return impl->GetCompute(request, nullptr, {}, skip_hash, movie) != nullptr;
    } catch (const UncapturedTextureQuery&) {
        return false;
    }
}

std::shared_ptr<ComputePipeline> PipelineCache::GetCompute(
    const ComputeRequest& request, bool* not_ready, const std::function<void(u64)>& look_ahead) {
    const auto begin = Common::FrameStats::Enabled() ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point{};
    auto result = impl->GetCompute(request, not_ready, look_ahead);
    if (Common::FrameStats::Enabled()) {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - begin)
                            .count();
        if (ns > 200'000) {
            Common::FrameStats::AddStall(Common::FrameStats::Cause::PipelineCompile, static_cast<u64>(ns));
        }
    }
    if (result && !result->observed.load(std::memory_order_relaxed) &&
        impl->discovery_recording.load(std::memory_order_acquire) && impl->DiskEnabled() &&
        !result->observed.exchange(true, std::memory_order_relaxed)) {
        impl->ObserveCompute(request, *result);
    }
    if (ShaderLog::Enabled()) {
        impl->LogComputeUse(request, result.get(), not_ready != nullptr && *not_ready);
    }
    return result;
}

void PipelineCache::LogComputeFallback(const ComputeRequest& request, std::string_view reason) {
    impl->LogComputeFallback(request, reason);
}

void PipelineCache::PrepareCompute(const StageProgram& program,
                                   const std::shared_ptr<const void>& owner, bool first) {
    impl->NoteLoadedPrograms({&program, 1});
    if (!impl->warm_workers || !impl->options.prefetch_graphics) {
        return;
    }
    if (first || !impl->WarmComputePromptly(program, owner)) {
        impl->warmup_inbox.EnqueueCompute(program, owner, first);
        impl->QueueProgramWarmup();
    }
}

void PipelineCache::PrepareProgram(const std::array<StageProgram, STAGE_COUNT>& stages,
                                   std::shared_ptr<const void> owner) {
    impl->NoteLoadedPrograms(stages);
    impl->PrepareProgram(stages, std::move(owner));
}

void PipelineCache::OnPresent() {
    impl->OnPresent();
}

void PipelineCache::NoteGraphicsUsed(GraphicsPipeline& pipeline) {
    impl->NoteGraphicsUsed(pipeline);
}

bool PipelineCache::UsesGraphicsPipelineLibrary() const noexcept {
    return impl->GplEnabled();
}

bool PipelineCache::SyncDiet() const noexcept {
    return impl->options.sync_diet;
}

VkRenderPass PipelineCache::GetRenderPass(const RenderPassKey& key, bool read_only_depth,
                                          u16 clear_mask) {
    return impl->GetRenderPass(key, read_only_depth, clear_mask);
}

const VtxShader::Profile& PipelineCache::Profile() const noexcept {
    return impl->profile;
}

VertexInputMode PipelineCache::VertexInput() const noexcept {
    return impl->vertex_input_mode;
}

void PipelineCache::NoteIssue(const std::string& reason) {
    impl->NoteIssue(reason);
}

void PipelineCache::Flush() {
    impl->Flush();
}

void PipelineCache::ClearShaders() {
    impl->ClearShaders();
}

u64 PipelineCache::ShaderGeneration() const noexcept {
    return impl->shader_generation.load(std::memory_order_relaxed);
}

PipelineCacheStats PipelineCache::Stats() const {
    return impl->Stats();
}

void PipelineCache::CollectRows(std::vector<Row>& out) const {
    impl->CollectRows(out);
}

}
