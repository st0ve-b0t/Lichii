// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include <cstdlib>
#include <memory>
#include <algorithm>
#include <vector>
#include <string_view>
#include <string>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

#ifdef __linux__
#include <sys/resource.h>
#endif

#include <boost/container/small_vector.hpp>
#include <fmt/format.h>

#include "video_core/renderer_vulkan/vk_query_cache.h"

#include "common/logging.h"
#include "common/settings.h"
#include "common/dkb_cpu_trace.h"
#include "common/nx2_activity.h"
#include "common/thread.h"
#include "common/thread_cpu_clock.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "video_core/gpu_pass_table.h"
#include "video_core/nx2_back_idle_trace.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2_release_times.h"
#include "video_core/nx2_release_trace.h"
#include "video_core/renderer_vulkan/color_compression.h"
#include "video_core/renderer_vulkan/upload_batch.h"
#include "video_core/renderer_vulkan/vk_command_pool.h"
#include "video_core/renderer_vulkan/vk_gpu_delay.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/texture_cache/formatter.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

namespace CriticalPath = Common::CriticalPath;

static_assert(VideoCommon::GpuPassTable::NoFormat == VideoCore::Surface::PixelFormat::Invalid);

namespace {
std::atomic<u64> g_profile_submits{};
std::atomic<u64> g_profile_renderpasses{};
std::atomic<u64> g_profile_finishes{};
std::atomic<u64> g_profile_skipped_flushes{};
std::atomic<u64> g_profile_finish_ns{};
std::atomic<u64> g_profile_window_start{};
std::mutex g_profile_end_mutex;
/// By kind (render pass ends, submits, in-frame copies), then by recording site.
std::map<std::string_view, std::map<std::string, u64>> g_profile_ends;

void CountProfileSite(std::string_view kind, const char* file, u32 line, u64 amount = 1) {
    if (!VideoCommon::Nx2Profile::Enabled()) {
        return;
    }
    std::string_view name{file};
    if (const auto slash = name.find_last_of('/'); slash != std::string_view::npos) {
        name.remove_prefix(slash + 1);
    }
    std::scoped_lock lock{g_profile_end_mutex};
    g_profile_ends[kind][fmt::format("{}:{}", name, line)] += amount;
}

void CountRenderPassEnd(const char* file, u32 line) {
    CountProfileSite("Render pass ends", file, line);
}

/// What a submission costs, part by part (GPU profile).
struct SubmitParts {
    std::atomic<u64> count{};
    std::atomic<u64> with_uploads{};
    std::atomic<u64> with_semaphores{}; ///< Signals or waits for a binary semaphore (presents)
    std::atomic<u64> end_ns{};          ///< Upload barrier and vkEndCommandBuffer
    std::atomic<u64> begin_ns{};        ///< Next command buffer: pool commit and begin
    std::atomic<u64> lock_ns{};         ///< Waiting for submit_mutex (presents, sparse binds)
    std::atomic<u64> lock_max_ns{};
    std::atomic<u64> driver_ns{};       ///< vkQueueSubmit2, wall time
    std::atomic<u64> driver_max_ns{};
    std::atomic<u64> driver_cpu_ns{};   ///< Of driver_ns: this thread ran, the rest it slept
    std::atomic<u64> driver_sleeps{};   ///< Voluntary context switches in vkQueueSubmit2
    std::atomic<u64> queued{};       ///< Submitted on the submit thread
    std::atomic<u64> queue_ns{};     ///< From the worker's push to the start of the submission
    std::atomic<u64> queue_max_ns{};
    std::atomic<u64> push_ns{};      ///< The worker pushing: a wake, or waiting for room
    std::atomic<u64> drain_ns{};     ///< The worker waiting to submit with binary semaphores
    std::array<std::atomic<u64>, 5> driver_calls{}; ///< By duration, see DriverCallLimitsUs
};
SubmitParts g_submit_parts;
constexpr std::array<u64, 4> DriverCallLimitsUs{50, 100, 200, 500};

void AddMax(std::atomic<u64>& total, std::atomic<u64>& maximum, u64 ns) {
    total.fetch_add(ns, std::memory_order_relaxed);
    u64 seen = maximum.load(std::memory_order_relaxed);
    while (seen < ns && !maximum.compare_exchange_weak(seen, ns, std::memory_order_relaxed)) {
    }
}

u64 ThreadSleeps() {
#ifdef __linux__
    rusage usage{};
    if (getrusage(RUSAGE_THREAD, &usage) == 0) {
        return static_cast<u64>(usage.ru_nvcsw);
    }
#endif
    return 0;
}

void CountDriverCall(u64 ns, u64 cpu_ns, u64 sleeps) {
    auto& parts = g_submit_parts;
    AddMax(parts.driver_ns, parts.driver_max_ns, ns);
    parts.driver_cpu_ns.fetch_add(cpu_ns, std::memory_order_relaxed);
    parts.driver_sleeps.fetch_add(sleeps, std::memory_order_relaxed);
    size_t bucket = 0;
    while (bucket < DriverCallLimitsUs.size() && ns >= DriverCallLimitsUs[bucket] * 1000) {
        ++bucket;
    }
    parts.driver_calls[bucket].fetch_add(1, std::memory_order_relaxed);
}

void ReportSubmitParts(double seconds) {
    auto& parts = g_submit_parts;
    const auto rate = [seconds](std::atomic<u64>& value) {
        return static_cast<double>(value.exchange(0, std::memory_order_relaxed)) / seconds;
    };
    const auto ms = [&rate](std::atomic<u64>& ns) { return rate(ns) / 1e6; };
    const auto max_ms = [](std::atomic<u64>& ns) {
        return static_cast<double>(ns.exchange(0, std::memory_order_relaxed)) / 1e6;
    };
    const double count = rate(parts.count);
    if (count == 0.0) {
        return;
    }
    const double driver_ms = ms(parts.driver_ns);
    LOG_INFO(Render_Vulkan,
             "Vulkan submit parts per second: {:.0f} submits ({:.0f} with uploads, {:.0f} with "
             "binary semaphores) | end {:.2f} ms | queue lock wait {:.2f} ms (max {:.2f}) | "
             "driver call {:.2f} ms (max {:.2f}), {:.0f} us each, {:.2f} ms on CPU, {:.0f} sleeps "
             "| calls <50us {:.0f}, <100us {:.0f}, <200us {:.0f}, <500us {:.0f}, longer {:.0f} | "
             "next command buffer {:.2f} ms | {} device memory blocks",
             count, rate(parts.with_uploads), rate(parts.with_semaphores), ms(parts.end_ns),
             ms(parts.lock_ns), max_ms(parts.lock_max_ns), driver_ms, max_ms(parts.driver_max_ns),
             driver_ms * 1000.0 / count, ms(parts.driver_cpu_ns), rate(parts.driver_sleeps),
             rate(parts.driver_calls[0]), rate(parts.driver_calls[1]), rate(parts.driver_calls[2]),
             rate(parts.driver_calls[3]), rate(parts.driver_calls[4]), ms(parts.begin_ns),
             Device::LiveMemoryBlocks());
    if (const double queued = rate(parts.queued); queued != 0.0) {
        LOG_INFO(Render_Vulkan,
                 "Vulkan submit thread per second: {:.0f} submits waiting {:.2f} ms to start (max "
                 "{:.2f}) | worker: push {:.2f} ms, drain before present submits {:.2f} ms",
                 queued, ms(parts.queue_ns), max_ms(parts.queue_max_ns), ms(parts.push_ns),
                 ms(parts.drain_ns));
    }
}

/// EDEN_NX2_SUBMIT_THREAD=1: the worker leaves vkQueueSubmit to a thread of its own.
bool SubmitThreadEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_SUBMIT_THREAD");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

/// Submissions the worker may be ahead of the queue by.
constexpr size_t MaxPendingSubmits = 16;

void ReportSubmitCounts() {
    const u64 now = VideoCommon::Nx2Profile::Now();
    u64 start = g_profile_window_start.load(std::memory_order_relaxed);
    if (start == 0) {
        g_profile_window_start.compare_exchange_strong(start, now);
        return;
    }
    if (now - start < 10'000'000'000ULL ||
        !g_profile_window_start.compare_exchange_strong(start, now)) {
        return;
    }
    const double seconds = static_cast<double>(now - start) / 1e9;
    LOG_INFO(Render_Vulkan,
             "Scheduler per second: {:.0f} submits, {:.0f} empty flushes skipped, {:.0f} render "
             "passes, {:.0f} finishes waiting {:.1f} ms",
             static_cast<double>(g_profile_submits.exchange(0)) / seconds,
             static_cast<double>(g_profile_skipped_flushes.exchange(0)) / seconds,
             static_cast<double>(g_profile_renderpasses.exchange(0)) / seconds,
             static_cast<double>(g_profile_finishes.exchange(0)) / seconds,
             static_cast<double>(g_profile_finish_ns.exchange(0)) / 1e6 / seconds);
    if (const u64 images = ColorCompression::g_images.load(std::memory_order_relaxed)) {
        LOG_INFO(Render_Vulkan, "EDEN_NX2_RADV_DCC: {} colour targets created without a list since "
                                "the start", images);
    }
    ReportSubmitParts(seconds);
    MasterSemaphore::ReportWaitSamples(seconds);
    std::map<std::string_view, std::map<std::string, u64>> kinds;
    {
        std::scoped_lock lock{g_profile_end_mutex};
        kinds.swap(g_profile_ends);
    }
    for (const auto& [kind, sites] : kinds) {
        std::vector<std::pair<u64, std::string_view>> ends;
        for (const auto& [site, count] : sites) {
            ends.emplace_back(count, site);
        }
        std::sort(ends.rbegin(), ends.rend());
        for (size_t i = 0; i < ends.size() && i < 16; ++i) {
            LOG_INFO(Render_Vulkan, "{} {:.0f}/s at {}", kind,
                     static_cast<double>(ends[i].first) / seconds, ends[i].second);
        }
    }
}
}

void Scheduler::CommandChunk::ExecuteAll(vk::CommandBuffer cmdbuf) {
    auto command = first;
    while (command != nullptr) {
        auto next = command->GetNext();
        command->Execute(cmdbuf);
        command->~Command();
        command = next;
    }
    submit = false;
    command_offset = 0;
    first = nullptr;
    last = nullptr;
}

bool Scheduler::DeviceSupportsRenderFollower(const Device& device) {
    return device.GetDriverID() != VK_DRIVER_ID_AMD_PROPRIETARY && !device.IsMoltenVK() &&
           device.IsHostQueryResetSupported();
}

Scheduler::Scheduler(const Device& device_, StateTracker& state_tracker_)
    : device{device_}, state_tracker{state_tracker_},
      render_recorders{VideoCommon::GpuSplit::RenderThreadOn() &&
                       DeviceSupportsRenderFollower(device_)},
      buffer_arena{render_recorders && VideoCommon::GpuSplit::RenderSwitch("EDEN_NX2_BUFFER_ARENA")},
      master_semaphore{std::make_unique<MasterSemaphore>(device)},
      command_pool{std::make_unique<CommandPool>(*master_semaphore, device)},
      upload_batch{std::make_unique<UploadBatch>()} {

    // The submission timestamps also feed the performance overlay's GPU %, so they exist
    // without EDEN_DKB_FRAME_TRACE; nothing is written to them until a sample is asked for.
    const auto physical = device.GetPhysical();
    trace_timestamp_bits =
        physical.GetQueueFamilyProperties()[device.GetGraphicsFamily()].timestampValidBits;
    trace_timestamp_period = physical.GetProperties().limits.timestampPeriod;
    if (VideoCommon::ReleaseTimes::Enabled() && trace_timestamp_bits != 0 &&
        trace_timestamp_period > 0) {
        release_time_pool = device.GetLogical().CreateQueryPool({
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = ReleaseTimeSlots,
            .pipelineStatistics = 0,
        });
    }
    if (trace_timestamp_bits != 0 && trace_timestamp_bits <= 64 && trace_timestamp_period > 0) {
        try {
            trace_query_pool = device.GetLogical().CreateQueryPool({
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .queryType = VK_QUERY_TYPE_TIMESTAMP,
                .queryCount = TraceMaxSubmissions * 2,
                .pipelineStatistics = 0,
            });
            trace_submissions.resize(TraceMaxSubmissions);
            if (Common::DkbFrameTrace::Enabled()) {
                trace_work_pool = device.GetLogical().CreateQueryPool({
                    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .queryType = VK_QUERY_TYPE_TIMESTAMP,
                    .queryCount = TraceMaxWork * 2,
                    .pipelineStatistics = 0,
                });
                trace_work_items.resize(TraceMaxWork);
                trace_pass_pool = device.GetLogical().CreateQueryPool({
                    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .queryType = VK_QUERY_TYPE_TIMESTAMP,
                    .queryCount = TraceMaxPasses,
                    .pipelineStatistics = 0,
                });
                trace_pass_items.resize(TraceMaxPasses);
                trace_pass_tails.resize(TraceMaxSubmissions);
            }
            if (Common::DkbFrameTrace::GpuSitesEnabled()) {
                trace_site_pool = device.GetLogical().CreateQueryPool({
                    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .queryType = VK_QUERY_TYPE_TIMESTAMP,
                    .queryCount = TraceMaxSites + 1,
                    .pipelineStatistics = 0,
                });
                trace_site_items.resize(TraceMaxSites + 1);
            }
            if (VideoCommon::GpuPassTable::Enabled()) {
                pass_table_pool = device.GetLogical().CreateQueryPool({
                    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .queryType = VK_QUERY_TYPE_TIMESTAMP,
                    .queryCount = PassTableMaxStamps,
                    .pipelineStatistics = 0,
                });
                pass_table_stamps.reserve(PassTableMaxStamps);
                pass_table_on = true;
                LOG_INFO(Render_Vulkan, "GPU pass table on: samples about 4 frames a second");
            }
        } catch (const vk::Exception& error) {
            LOG_WARNING(Render_Vulkan, "DKB gpu_timestamp unavailable: {}", error.what());
        }
    } else if (Common::DkbFrameTrace::Enabled()) {
        LOG_INFO(Render_Vulkan, "DKB gpu_timestamp unsupported: valid_bits={} period_ns={}",
                 trace_timestamp_bits, trace_timestamp_period);
    }

    AcquireNewChunk();
    AllocateWorkerCommandBuffer();
    StartSubmitThread();
    worker_thread = std::jthread([this](std::stop_token token) { WorkerThread(token); });
}

void Scheduler::JoinActiveRecorders(std::source_location site) {
    VideoCommon::GpuSplit::JoinRender(site);
    BufferArena::PlayPending();
}

Scheduler::~Scheduler() {
    if (trace_query_pool || gpu_delay) {
        WaitWorker();
        worker_thread.request_stop();
        worker_thread.join();
        if (trace_gpu_tick != 0) {
            master_semaphore->Wait(trace_gpu_tick);
        }
        if (gpu_delay && gpu_delay->LastTick() != 0) {
            master_semaphore->Wait(gpu_delay->LastTick());
        }
    }
}

void Scheduler::AddGpuDelay(MemoryAllocator& allocator) {
    WaitWorker(); // It looks for the delay at each submission.
    gpu_delay = std::make_unique<GpuDelay>(device, allocator);
    LOG_INFO(Render_Vulkan, "EDEN_NX2_DELAY_GPU counts only the time of its fills: its barriers and "
                            "what it evicts from the GPU's caches cost more on top");
}

u64 Scheduler::Flush(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                     std::source_location location) {
    JoinRecorders();
    if (state.renderpass) {
        CountRenderPassEnd(location.file_name(), location.line());
        pass_table_end = VideoCommon::GpuPassTable::SiteOf(location.file_name(), location.line());
    }
    if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::Flush");
    }
    CountProfileSite("Submits", location.file_name(), location.line());
    // When flushing, we only send data to the worker thread; no waiting is necessary.
    const u64 signal_value = SubmitExecution(signal_semaphore, wait_semaphore);
    AllocateNewContext();
    submitted_serial = record_serial;
    last_flush = std::chrono::steady_clock::now();
    flush_pending = false;
    return signal_value;
}

void Scheduler::CountCopy(u64 copies, std::source_location location) {
    CountProfileSite("In-frame copies", location.file_name(), location.line(), copies);
}

void Scheduler::CountBatchedUpload(std::source_location location) {
    CountProfileSite("Batched uploads", location.file_name(), location.line());
}

void Scheduler::CountSkippedFlush() {
    if (VideoCommon::Nx2Profile::Enabled()) {
        g_profile_skipped_flushes.fetch_add(1, std::memory_order_relaxed);
    }
}

s64 Scheduler::GpuDoneNs(u64 tick) const {
    const u32 slot = static_cast<u32>(tick % ReleaseTimeSlots);
    if (!release_time_pool ||
        release_time_ticks[slot].load(std::memory_order_acquire) != tick) {
        return 0;
    }
    u64 ticks{};
    if (device.GetLogical().GetQueryResults(*release_time_pool, slot, 1, sizeof(ticks), &ticks,
                                            sizeof(ticks),
                                            VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
        return 0;
    }
    return static_cast<s64>(static_cast<double>(ticks) * trace_timestamp_period);
}

bool Scheduler::DeferFlush() {
    JoinRecorders();
    // Fences come one per compute release: ~11,500 a second in Hyrule Warriors: Age of
    // Imprisonment fights, each a queue submission (~22,000 a second with the others), which
    // kept the Vulkan worker busy submitting. Batched within 500 us: ~10-15% more fps there.
    // Command list copies after dispatches were ~9,000 more a second, of which the front waited
    // for about 5%.
    static const s64 interval_us = [] {
        const char* value = std::getenv("EDEN_NX2_FENCE_FLUSH_US");
        if (value != nullptr) {
            return static_cast<s64>(std::atoll(value));
        }
        return s64{500};
    }();
    if (interval_us <= 0 || !VideoCommon::GpuSplit::Get().Active() ||
        !VideoCommon::GpuSplit::OwnsScheduler() ||
        std::chrono::steady_clock::now() - last_flush >= std::chrono::microseconds{interval_us}) {
        return false;
    }
    flush_pending = true;
    return true;
}

void Scheduler::FlushDeferred() {
    JoinRecorders();
    if (flush_pending) {
        Flush();
    }
}

bool Scheduler::IdleGpuAwaitsWork() {
    // Mario Kart World: the back records ~1 ms of draws per 128-draw submission while the GPU
    // sits idle, then what waits on that work (a command list copy, a fence-delayed semaphore
    // release) waits for the GPU to run all of it. 100 us left the least of that wait among 50,
    // 100 and 200 us.
    static constexpr auto age = std::chrono::microseconds{100};
    // Don't wait for a follower packet just to probe. A deferred clear belongs to the next pass.
    if ((render_recorders && VideoCommon::GpuSplit::BackHasPendingRender()) || state.renderpass ||
        deferred_clear.framebuffer || !RecordedSinceSubmit()) {
        return false;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - last_flush < age || now < next_idle_gpu_check) {
        return false;
    }
    // Rate-limit refresh attempts while the GPU stays busy.
    next_idle_gpu_check = now + age;
    const u64 last_submitted = CurrentTick() - 1;
    if (!IsFree(last_submitted)) {
        master_semaphore->Refresh();
    }
    return IsFree(last_submitted);
}

bool Scheduler::WaitSubmitted(u64 tick) {
    if (IsSubmitted(tick)) {
        return true;
    }
    auto& split = VideoCommon::GpuSplit::Get();
    split.RequestIdleHook();
    const CriticalPath::WaitScope waiting{CriticalPath::Site::TickRecorded, tick};
    // No time limit: the back can spend seconds on one entry (a large shader's translation),
    // and a fence reported as submitted before it is would release its downloads too early.
    const auto start = std::chrono::steady_clock::now();
    auto next_log = start + std::chrono::seconds{2};
    for (u32 spins = 0; !IsSubmitted(tick); ++spins) {
        if (!split.BackRunning() && !split.RenderFlushActive()) {
            return IsSubmitted(tick);
        }
        if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
            next_log = now + std::chrono::seconds{2};
            LOG_WARNING(Render_Vulkan, "Waited {} s for the GPU thread to submit tick {}",
                        std::chrono::duration_cast<std::chrono::seconds>(now - start).count(),
                        tick);
            split.RequestIdleHook();
        }
        if (spins < 64) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds{50});
        }
    }
    return true;
}

void Scheduler::Finish(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                       std::source_location location) {
    JoinRecorders();
    if (state.renderpass) {
        CountRenderPassEnd(location.file_name(), location.line());
        pass_table_end = VideoCommon::GpuPassTable::SiteOf(location.file_name(), location.line());
    }
    if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::Finish");
    }
    CountProfileSite("Submits", location.file_name(), location.line());
    // When finishing, we need to wait for the submission to have executed on the device.
    const VideoCommon::StutterTrace::SiteScope site{VideoCommon::StutterTrace::Site::SchedulerFinish};
    const u64 presubmit_tick = CurrentTick();
    const bool profile = VideoCommon::Nx2Profile::Enabled();
    const u64 start = profile ? VideoCommon::Nx2Profile::Now() : 0;
    SubmitExecution(signal_semaphore, wait_semaphore);
    Wait(presubmit_tick);
    AllocateNewContext();
    submitted_serial = record_serial;
    last_flush = std::chrono::steady_clock::now();
    flush_pending = false;
    if (profile) {
        g_profile_finishes.fetch_add(1, std::memory_order_relaxed);
        g_profile_finish_ns.fetch_add(VideoCommon::Nx2Profile::Now() - start,
                                      std::memory_order_relaxed);
    }
}

void Scheduler::WaitWorker() {
    JoinRecorders();
    DispatchWork();

    const CriticalPath::WaitScope waiting{CriticalPath::Site::WorkerDrain};
    // Ensure the queue is drained.
    {
        std::unique_lock ql{queue_mutex};
        if (!work_queue.empty()) {
            ++empty_waiters;
            empty_cv.wait(ql, [this] { return work_queue.empty(); });
            --empty_waiters;
        }
    }

    // Now wait for execution to finish.
    std::scoped_lock el{execution_mutex};
    if (submitter) {
        // Callers go on to use the queue: what was recorded before must be on it.
        submitter->Drain();
    }
}

Scheduler::FrameMark Scheduler::NextFrameMark() {
    JoinRecorders();
    if (Common::DkbFrameTrace::Enabled() || VideoCommon::GpuPassTable::Enabled()) {
        return FrameMark::Both;
    }
    u32 marks = gpu_busy_marks.load(std::memory_order_relaxed);
    if (marks == 0 ||
        !gpu_busy_marks.compare_exchange_strong(marks, marks - 1, std::memory_order_relaxed)) {
        return FrameMark::None;
    }
    return marks == 2 ? FrameMark::Start : FrameMark::End;
}

void Scheduler::MarkFrameEnd(u64 frame, FrameMark mark) {
    JoinRecorders();
    // The worker submits late frames back to back, so its own clock can't tell how long one took.
    Record([this, frame, mark, now_ns = Common::Nx2Activity::NowNs()](vk::CommandBuffer) {
        trace_frame_end = frame;
        trace_frame_mark = mark;
        trace_frame_end_ns = now_ns;
    });
}

std::optional<double> Scheduler::GpuBusyMs() const {
    std::scoped_lock lock{gpu_busy_mutex};
    if (!gpu_busy || std::chrono::steady_clock::now() - gpu_busy->taken > std::chrono::seconds{3}) {
        return std::nullopt;
    }
    return gpu_busy->ms;
}

void Scheduler::OpenHoistSlot() {
    JoinRecorders();
    hoist_slot.reset();
    hoist_awaits_pass = false;
    if (state.renderpass) {
        return;
    }
    auto slot = std::make_shared<std::vector<SlotCommand>>();
    Record([slot](vk::CommandBuffer cmdbuf) {
        // As GraphicsPipeline::ConfigureDraw records them around a dispatch in its place: all that
        // came before is visible to the dispatches, and what they write to the draws.
        static constexpr VkMemoryBarrier BEFORE{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        static constexpr VkMemoryBarrier AFTER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        bool sharing = false;
        const auto share = [&](bool on) {
            if (on == std::exchange(sharing, on)) {
                return;
            }
            if (on) {
                cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, BEFORE);
            } else {
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                       VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, 0, AFTER);
            }
        };
        for (const SlotCommand& command : *slot) {
            share(command.barriers == HoistBarriers::Shared);
            command.run(cmdbuf);
        }
        share(false);
    });
    // Assigned after Record: a full chunk makes Record dispatch, which drops the previous slot.
    hoist_slot = std::move(slot);
    hoist_record_serial = record_serial;
    hoist_awaits_pass = true;
}

bool Scheduler::ContinuesActivePass(const Framebuffer* framebuffer) const {
    // A draw continues the active pass whenever the same framebuffer and area are bound. The
    // render-pass *variant* (a deferred clear's loadOp=CLEAR form) is only meaningful at begin -
    // loadOps are applied once, and the base/variant passes are render-pass-compatible (only
    // loadOp/storeOp differ). Comparing the exact handle here made every draw after a deferred
    // clear restart the pass and re-LOAD what was just CLEARed (~118 MB of attachment traffic per
    // world-target turn). The framebuffer handle already fixes the attachment structure and key,
    // so it is the correct identity to compare.
    const VkExtent2D render_area = framebuffer->RenderArea();
    return state.renderpass && framebuffer->Handle() == state.framebuffer &&
           render_area.width == state.render_area.width &&
           render_area.height == state.render_area.height;
}

bool Scheduler::CanHoist(const Framebuffer* framebuffer) const {
    JoinRecorders();
    return hoist_slot && !hoist_awaits_pass && render_pass_serial == hoist_pass_serial &&
           deferred_clear.framebuffer != framebuffer && ContinuesActivePass(framebuffer);
}

void Scheduler::Hoist(HoistedCommand&& command, HoistBarriers barriers) {
    if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::Hoist");
    }
    ASSERT(hoist_slot != nullptr);
    hoist_slot->push_back({std::move(command), barriers});
}

void Scheduler::DispatchWork() {
    JoinRecorders();
    // The worker runs the slot's commands from here on.
    hoist_slot.reset();
    if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::DispatchWork");
    }
    if (uploads_pending) {
        // The worker must receive everything recorded so far.
        FlushUploads();
    }
    if (chunk && !chunk->Empty()) {
        // Waking the worker is a system call (~2% of the GPU thread at one dispatch per 8
        // draws): skip it while the worker is still busy, it pops the queue before waiting.
        bool wake;
        {
            std::scoped_lock ql{queue_mutex};
            CriticalPath::Signal(CriticalPath::Channel::Chunk, ++chunks_sent);
            work_queue.push(std::move(chunk));
            wake = worker_waiting;
        }
        if (wake) {
            work_cv.notify_one();
        }
        AcquireNewChunk();
    }
}

void Scheduler::RecordUpload(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies) {
    JoinRecorders();
    if (VideoCommon::GpuSplit::check_owner) {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::RecordUpload");
        BufferArena::CheckRecord("Scheduler::RecordUpload", std::source_location::current());
    }
    // Check each region so even a single upload larger than the capacity stays bounded, and
    // overlapping regions within that upload cannot enter the same batch.
    for (const VkBufferCopy& copy : copies) {
        const std::span<const VkBufferCopy> region{&copy, 1};
        if (uploads_pending && !upload_batch->CanAdd(src, dst, region)) {
            FlushUploads();
        }
        upload_batch->Add(src, dst, region);
        uploads_pending = true;
    }
}

void Scheduler::FlushUploads(std::source_location location) {
    // A batch is recorded at the first command after its uploads: on MoltenVK one blit encoder.
    CountProfileSite("Upload batches recorded before", location.file_name(), location.line());
    uploads_pending = false;
    RecordWithTwoArrays<VkBufferCopy, UploadBatch::Group>(
        upload_batch->copies, upload_batch->groups,
        [](std::span<const VkBufferCopy> copies, std::span<const UploadBatch::Group> groups) {
            return [copies, groups](vk::CommandBuffer cmdbuf) {
                UploadBatch::Record(cmdbuf, copies, groups);
            };
        },
        location);
    upload_batch->copies.clear();
    upload_batch->groups.clear();
}

void Scheduler::BeginRenderPassImpl(const Framebuffer* framebuffer, VkRenderPass renderpass,
                                    const VkClearValue* clear_values, u32 clear_value_count,
                                    u32 color_clear_mask, bool depth_stencil_clear) {
    if (VideoCommon::Nx2Profile::Enabled()) {
        g_profile_renderpasses.fetch_add(1, std::memory_order_relaxed);
    }
    const VkFramebuffer framebuffer_handle = framebuffer->Handle();
    const VkExtent2D render_area = framebuffer->RenderArea();
    if (keep_hoist_slots &&
        (!hoist_awaits_pass || record_serial != hoist_record_serial || uploads_pending)) {
        OpenHoistSlot();
    }
    ++render_pass_serial;
    if (hoist_awaits_pass) {
        hoist_awaits_pass = false;
        if (record_serial == hoist_record_serial && !uploads_pending) {
            hoist_pass_serial = render_pass_serial;
        } else {
            // Something else was recorded, or an upload batched, between the slot and this pass.
            hoist_slot.reset();
        }
    }
    state.renderpass = renderpass;
    state.framebuffer = framebuffer_handle;
    state.render_area = render_area;

    if (GPU::Logging::IsActive() && Settings::values.gpu_log_vulkan_calls.GetValue()) {
        const std::string render_pass_info =
            fmt::format("renderArea={}x{}, numImages={}", render_area.width, render_area.height,
                        framebuffer->NumImages());
        GPU::Logging::GPULogger::GetInstance().LogRenderPassBegin(render_pass_info);
    }

    std::array<VkClearValue, 9> values{};
    for (u32 i = 0; i < clear_value_count && i < values.size(); ++i) {
        values[i] = clear_values[i];
    }
    const bool after_compute = std::exchange(compute_writes_pending, false);
    if (pass_table_pool) {
        const RenderPassKey& base = framebuffer->RenderPassKeyBase();
        Record([this, key = VideoCommon::GpuPassTable::Key{
                          .kind = VideoCommon::GpuPassTable::Kind::RenderPass,
                          .width = render_area.width,
                          .height = render_area.height,
                          .color_formats = base.color_formats,
                          .depth_format = base.depth_format,
                          .samples = static_cast<u32>(base.samples),
                          .color_clear_mask = color_clear_mask,
                          .color_discard_mask =
                              framebuffer->DiscardsMsaaColor() ? color_clear_mask : 0U,
                          .depth_clear = depth_stencil_clear,
                          .depth_discard =
                              depth_stencil_clear && framebuffer->DiscardsMsaaDepthStencil(),
                      }](vk::CommandBuffer cmdbuf) {
            if (!trace_gpu_recording) {
                return;
            }
            PassTableSite(cmdbuf, VideoCommon::GpuPassTable::AfterPass);
            pass_table_pass = key;
            pass_table_draws = 0;
        });
    }
    Record([renderpass, framebuffer_handle, render_area, values, clear_value_count,
            after_compute](vk::CommandBuffer cmdbuf) {
        const VkRenderPassBeginInfo renderpass_bi{
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .pNext = nullptr,
            .renderPass = renderpass,
            .framebuffer = framebuffer_handle,
            .renderArea =
                {
                    .offset = {.x = 0, .y = 0},
                    .extent = render_area,
                },
            .clearValueCount = clear_value_count,
            .pClearValues = clear_value_count != 0 ? values.data() : nullptr,
        };
        if (after_compute) {
            // Draws read compute output as indirect arguments, vertices and resources; nothing
            // else orders those reads after the dispatch.
            static constexpr VkMemoryBarrier COMPUTE_TO_GRAPHICS{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, 0, COMPUTE_TO_GRAPHICS);
        }
        cmdbuf.BeginRenderPass(renderpass_bi, VK_SUBPASS_CONTENTS_INLINE);
    });
    num_renderpass_images = framebuffer->NumImages();
    renderpass_images = framebuffer->Images();
    renderpass_image_ranges = framebuffer->ImageRanges();
    framebuffer->MarkResolveShadowsUpToDate();
}

void Scheduler::RealizeDeferredClear() {
    if (deferred_clear.framebuffer == nullptr) {
        return;
    }
    const DeferredClear dc = deferred_clear;
    deferred_clear = {};

    std::array<VkClearValue, 9> clear_values{};
    u32 count = 0;
    const RenderPassKey& base = dc.framebuffer->RenderPassKeyBase();
    for (u32 slot = 0; slot < 8; ++slot) {
        if (base.color_formats[slot] == VideoCore::Surface::PixelFormat::Invalid) {
            continue;
        }
        clear_values[count++] = dc.color_values[slot];
    }
    if (base.depth_format != VideoCore::Surface::PixelFormat::Invalid) {
        clear_values[count++] = dc.depth_stencil_value;
    }
    const u32 color_discard_mask =
        dc.framebuffer->DiscardsMsaaColor() ? dc.color_clear_mask : 0u;
    const bool depth_stencil_discard =
        dc.depth_stencil && dc.framebuffer->DiscardsMsaaDepthStencil();
    const VkRenderPass renderpass = dc.framebuffer->RenderPassVariant(
        dc.color_clear_mask, dc.depth_stencil, color_discard_mask, depth_stencil_discard);
    EndRenderPass();
    BeginRenderPassImpl(dc.framebuffer, renderpass, clear_values.data(), count,
                        dc.color_clear_mask, dc.depth_stencil);
}

bool Scheduler::DeferColorClear(const Framebuffer* framebuffer, u32 rt_slot,
                                const VkClearValue& value) {
    JoinRecorders();
    if (IsRenderPassActive()) {
        return false;
    }
    if (deferred_clear.framebuffer != nullptr && deferred_clear.framebuffer != framebuffer) {
        RealizeDeferredClear();
        EndRenderPass();
    }
    deferred_clear.framebuffer = framebuffer;
    deferred_clear.color_clear_mask |= 1u << rt_slot;
    deferred_clear.color_values[rt_slot] = value;
    return true;
}

bool Scheduler::DeferDepthStencilClear(const Framebuffer* framebuffer, const VkClearValue& value) {
    JoinRecorders();
    if (IsRenderPassActive()) {
        return false;
    }
    if (deferred_clear.framebuffer != nullptr && deferred_clear.framebuffer != framebuffer) {
        RealizeDeferredClear();
        EndRenderPass();
    }
    deferred_clear.framebuffer = framebuffer;
    deferred_clear.depth_stencil = true;
    deferred_clear.depth_stencil_value = value;
    return true;
}

void Scheduler::FlushDeferredClear() {
    JoinRecorders();
    if (deferred_clear.framebuffer == nullptr) {
        return;
    }
    RealizeDeferredClear();
    EndRenderPass();
}

void Scheduler::RequestRenderpass(const Framebuffer* framebuffer, std::source_location location) {
    JoinRecorders();
    if (deferred_clear.framebuffer == framebuffer) {
        RealizeDeferredClear();
        return;
    }
    const VkRenderPass renderpass = framebuffer->RenderPass();
    if (ContinuesActivePass(framebuffer)) {
        return;
    }
    if (state.renderpass) {
        CountRenderPassEnd(location.file_name(), location.line());
        pass_table_end = VideoCommon::GpuPassTable::SiteOf(location.file_name(), location.line());
    }
    // Ends any active pass and realizes a deferred clear
    EndRenderPass();
    BeginRenderPassImpl(framebuffer, renderpass, nullptr, 0);
}

void Scheduler::RequestOutsideRenderPassOperationContext(std::source_location location) {
    JoinRecorders();
    if (state.renderpass) {
        CountRenderPassEnd(location.file_name(), location.line());
        pass_table_end = VideoCommon::GpuPassTable::SiteOf(location.file_name(), location.line());
    }
    EndRenderPass();
}

bool Scheduler::UpdateGraphicsPipeline(GraphicsPipeline* pipeline) {
    JoinRecorders();
    if (state.graphics_pipeline == pipeline) {
        if (pipeline && pipeline->UsesExtendedDynamicState() &&
            state.needs_state_enable_refresh) {
            state_tracker.InvalidateStateEnableFlag();
            state.needs_state_enable_refresh = false;
        }
        return false;
    }

    state.graphics_pipeline = pipeline;

    if (!pipeline) {
        return true;
    }

    if (!pipeline->UsesExtendedDynamicState()) {
        state.needs_state_enable_refresh = true;
    } else if (state.needs_state_enable_refresh) {
        state_tracker.InvalidateStateEnableFlag();
        state.needs_state_enable_refresh = false;
    }

    return true;
}

bool Scheduler::UpdateRescaling(bool is_rescaling, bool mesh_layout) {
    JoinRecorders();
    if (state.rescaling_defined && is_rescaling == state.is_rescaling &&
        mesh_layout == state.mesh_layout) {
        return false;
    }
    state.rescaling_defined = true;
    state.is_rescaling = is_rescaling;
    state.mesh_layout = mesh_layout;
    return true;
}

bool Scheduler::UpdateRescalingWords(VkShaderStageFlags stages, std::span<const u32, 6> words,
                                     bool overwrites_offset_zero) {
    JoinRecorders();
    if (overwrites_offset_zero) {
        state.rescaling_words_valid = false;
        return true;
    }
    if (state.rescaling_words_valid && state.rescaling_words_stages == stages &&
        std::memcmp(state.rescaling_words.data(), words.data(), sizeof(state.rescaling_words)) ==
            0) {
        return false;
    }
    state.rescaling_words_valid = true;
    state.rescaling_words_stages = stages;
    std::memcpy(state.rescaling_words.data(), words.data(), sizeof(state.rescaling_words));
    return true;
}

bool Scheduler::UpdateDescriptorBufferChunk(u32 descriptor_chunk) {
    JoinRecorders();
    if (state.descriptor_buffer_bound && descriptor_chunk == state.descriptor_buffer_chunk) {
        return false;
    }
    state.descriptor_buffer_bound = true;
    state.descriptor_buffer_chunk = descriptor_chunk;
    return true;
}

void Scheduler::WorkerThread(std::stop_token stop_token) {
    Common::SetCurrentThreadName("VulkanWorker");
    CriticalPath::NameThread(CriticalPath::Role::Worker);
    u64 chunks_taken = 0;
    const Common::DkbCpuTrace::Registration trace_thread{Common::DkbCpuTrace::Role::VulkanWorker};
    const VideoCommon::StutterTrace::ThreadScope stutter_thread{
        VideoCommon::StutterTrace::Thread::Worker};
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Critical);
    Common::SetCurrentThreadToPerformanceCores();
    if (Settings::values.pin_gpu_threads.GetValue()) {
        Common::PinCurrentThread(Common::PinnedRole::GuestCore);
    }

    const auto TryPopQueue{[this](auto& work) -> bool {
        if (work_queue.empty()) {
            return false;
        }

        work = std::move(work_queue.front());
        work_queue.pop();
        if (empty_waiters != 0 && work_queue.empty()) {
            empty_cv.notify_all();
        }
        return true;
    }};

    while (!stop_token.stop_requested()) {
        std::unique_ptr<CommandChunk> work;

        {
            std::unique_lock lk{queue_mutex};

            // Wait for work.
            {
                const VideoCommon::Nx2Profile::Scope scope{VideoCommon::Nx2Profile::Zone::WorkerIdle};
                const CriticalPath::WaitScope waiting{CriticalPath::Site::WorkerQueue,
                                                      ++chunks_taken};
                work_cv.wait(lk, stop_token, [&] {
                    worker_waiting = !TryPopQueue(work);
                    return !worker_waiting;
                });
            }
            worker_waiting = false;

            // If we've been asked to stop, we're done.
            if (stop_token.stop_requested()) {
                return;
            }

            // Exchange lock ownership so that we take the execution lock before
            // the queue lock goes out of scope. This allows us to force execution
            // to complete in the next step.
            void(std::exchange(lk, std::unique_lock{execution_mutex}));

            // Perform the work, tracking whether the chunk was a submission
            // before executing.
            const bool has_submit = work->HasSubmit();
            work->ExecuteAll(current_cmdbuf);

            // If the chunk was a submission, reallocate the command buffer.
            if (has_submit) {
                const bool profile = VideoCommon::Nx2Profile::Enabled();
                const u64 start = profile ? VideoCommon::Nx2Profile::Now() : 0;
                AllocateWorkerCommandBuffer();
                if (profile) {
                    g_submit_parts.begin_ns.fetch_add(VideoCommon::Nx2Profile::Now() - start,
                                                      std::memory_order_relaxed);
                }
            }
        }

        {
            std::scoped_lock rl{reserve_mutex};

            // Recycle the chunk back to the reserve.
            chunk_reserve.emplace_back(std::move(work));
        }
        VideoCommon::Nx2Profile::Report("Vulkan worker");
    }
}

void Scheduler::AllocateWorkerCommandBuffer() {
    current_cmdbuf = vk::CommandBuffer(command_pool->Commit(), device.GetDispatchLoader());
    current_cmdbuf.Begin({
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    });
    upload_cmdbuf_active = false;
    upload_cmdbuf_has_writes = false;
    if (trace_query_pool && !trace_gpu_failed && (trace_gpu_pending || trace_gpu_sampling)) {
        TraceGpuSubmission();
    }
}

vk::CommandBuffer Scheduler::EnsureUploadCommandBuffer(bool has_writes) {
    if (!upload_cmdbuf_active) {
        current_upload_cmdbuf =
            vk::CommandBuffer(command_pool->Commit(), device.GetDispatchLoader());
        current_upload_cmdbuf.Begin({
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .pNext = nullptr,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            .pInheritanceInfo = nullptr,
        });
        upload_cmdbuf_active = true;
    }
    if (has_writes) {
        upload_cmdbuf_has_writes = true;
    }
    return current_upload_cmdbuf;
}

void Scheduler::TraceShader(u64 hash, u32 stage) {
    if (hash == 0) {
        return;
    }
    for (u32 i = 0; i < trace_work.num_shaders; ++i) {
        if (trace_work.shaders[i].hash == hash && trace_work.shaders[i].stage == stage) {
            return;
        }
    }
    if (trace_work.num_shaders == trace_work.shaders.size()) {
        ++trace_work.untracked_uses;
        return;
    }
    trace_work.shaders[trace_work.num_shaders++] = {hash, stage};
}

void Scheduler::TraceGraphicsPipeline(const std::array<u64, 6>& hashes) {
    JoinRecorders();
    if (!trace_work_pool) {
        return;
    }
    Record([this, hashes](vk::CommandBuffer) {
        if (!trace_gpu_recording) {
            return;
        }
        ++trace_work.draw_attempts;
        for (u32 stage = 0; stage < hashes.size(); ++stage) {
            TraceShader(hashes[stage], stage);
        }
        ++trace_pass.draws;
        const auto vertex = std::ranges::find_if(hashes.begin(), hashes.end() - 1,
                                                 [](u64 hash) { return hash != 0; });
        if (vertex != hashes.end() - 1) {
            TracePassShaders(*vertex, static_cast<u32>(vertex - hashes.begin()), hashes[5]);
        }
    });
}

void Scheduler::TraceComputePipeline(u64 hash) {
    JoinRecorders();
    if (!trace_work_pool) {
        return;
    }
    Record([this, hash](vk::CommandBuffer) {
        if (!trace_gpu_recording) {
            return;
        }
        ++trace_work.dispatch_attempts;
        TraceShader(hash, 6);
        ++trace_pass.dispatches;
        TracePassShaders(hash, 6, 0);
    });
}

void Scheduler::TracePassShaders(u64 hash, u32 stage, u64 fragment_hash) {
    for (u32 i = 0; i < trace_pass.num_shaders; ++i) {
        const auto& shaders = trace_pass.shaders[i];
        if (shaders.hash == hash && shaders.fragment_hash == fragment_hash) {
            return;
        }
    }
    if (trace_pass.num_shaders == trace_pass.shaders.size()) {
        ++trace_pass.untracked_uses;
        return;
    }
    trace_pass.shaders[trace_pass.num_shaders++] = {hash, fragment_hash, stage};
}

void Scheduler::TracePassEnd(vk::CommandBuffer cmdbuf, VkExtent2D extent) {
    if (!trace_gpu_recording || !trace_pass_pool || trace_pass_count == TraceMaxPasses) {
        return;
    }
    trace_pass.submission = trace_gpu_count;
    trace_pass.extent = extent;
    trace_pass_items[trace_pass_count] = trace_pass;
    cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *trace_pass_pool,
                          trace_pass_count);
    ++trace_pass_count;
    trace_pass = {};
}

void Scheduler::ReportPassTimes(const std::vector<u64>& submission_begin,
                                const std::vector<u64>& submission_end) {
    if (!trace_pass_pool) {
        return;
    }
    const u32 count = trace_pass_count;
    trace_pass_count = 0;
    struct Result {
        u64 timestamp;
        u64 available;
    };
    std::vector<Result> results(count);
    if (count != 0 &&
        device.GetLogical().GetQueryResults(
            *trace_pass_pool, 0, count, results.size() * sizeof(Result), results.data(),
            sizeof(Result), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) !=
            VK_SUCCESS) {
        return;
    }
    const auto to_ms = [this](u64 begin, u64 end) {
        return static_cast<double>(
                   Common::DkbFrameTrace::TimestampDelta(begin, end, trace_timestamp_bits)) *
               trace_timestamp_period / 1e6;
    };
    struct Segment {
        double ms;
        const PassTrace* pass;
        bool tail;
    };
    std::vector<Segment> segments;
    double total_ms{};
    u32 next = 0;
    for (u32 submission = 0; submission < submission_end.size(); ++submission) {
        u64 previous = submission_begin[submission];
        for (; next < count && trace_pass_items[next].submission == submission; ++next) {
            if (results[next].available == 0) {
                continue;
            }
            const double ms = to_ms(previous, results[next].timestamp);
            segments.push_back({ms, &trace_pass_items[next], false});
            total_ms += ms;
            previous = results[next].timestamp;
        }
        const double ms = to_ms(previous, submission_end[submission]);
        segments.push_back({ms, &trace_pass_tails[submission], true});
        total_ms += ms;
    }
    std::ranges::sort(segments, std::greater<>{}, &Segment::ms);
    LOG_INFO(Render_Vulkan, "DKB gpu_passes renderer_frame={} passes={}{} timed_ms={:.3f}",
             trace_sample_frame, count, count == TraceMaxPasses ? " (full)" : "", total_ms);
    for (size_t i = 0; i < segments.size() && i < 16; ++i) {
        const auto& [ms, pass, tail] = segments[i];
        std::string shaders;
        for (u32 s = 0; s < pass->num_shaders; ++s) {
            const auto& shader = pass->shaders[s];
            shaders += fmt::format("{}s{}:{:016x}", shaders.empty() ? "" : ",", shader.stage,
                                   shader.hash);
            if (shader.fragment_hash != 0) {
                shaders += fmt::format("+s5:{:016x}", shader.fragment_hash);
            }
        }
        LOG_INFO(Render_Vulkan,
                 "DKB gpu_pass {:.3f}ms submission={} {} draws={} dispatches={} shaders={} "
                 "untracked_uses={}",
                 ms, pass->submission,
                 tail ? std::string{"after the last pass"}
                      : fmt::format("pass {}x{}", pass->extent.width, pass->extent.height),
                 pass->draws, pass->dispatches, shaders, pass->untracked_uses);
    }
}

void Scheduler::RecordPassTableSite(std::source_location location) {
    auto marker = [this, site = VideoCommon::GpuPassTable::SiteOf(
                             location.file_name(), location.line())](vk::CommandBuffer cmdbuf) {
        if (trace_gpu_recording && !pass_table_pass && site != pass_table_site) {
            PassTableSite(cmdbuf, site);
        }
    };
    if (!chunk->Record(marker)) {
        DispatchWork();
        (void)chunk->Record(marker);
    }
}

void Scheduler::PassTableSite(vk::CommandBuffer cmdbuf, VideoCommon::GpuPassTable::Site site) {
    PassTableStamp(cmdbuf, {.kind = VideoCommon::GpuPassTable::Kind::Between,
                            .site = std::exchange(pass_table_site, site)});
}

void Scheduler::PassTableStamp(vk::CommandBuffer cmdbuf,
                               const VideoCommon::GpuPassTable::Key& key,
                               VideoCommon::GpuPassTable::Site ended_by) {
    const u32 query = static_cast<u32>(pass_table_stamps.size());
    if (query == PassTableMaxStamps) {
        return;
    }
    pass_table_stamps.push_back({
        .key = key,
        .submission = trace_gpu_count,
        .draws = std::exchange(pass_table_draws, 0),
        .ended_by = ended_by,
    });
    cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *pass_table_pool, query);
}

void Scheduler::ReportPassTable(const std::vector<u64>& submission_begin,
                                const std::vector<u64>& submission_end) {
    namespace PassTable = VideoCommon::GpuPassTable;
    if (!pass_table_pool || submission_begin.empty()) {
        return;
    }
    struct Result {
        u64 timestamp;
        u64 available;
    };
    std::vector<Result> results(pass_table_stamps.size());
    if (!results.empty() &&
        device.GetLogical().GetQueryResults(
            *pass_table_pool, 0, static_cast<u32>(results.size()), results.size() * sizeof(Result),
            results.data(), sizeof(Result),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != VK_SUCCESS) {
        return;
    }
    const auto ticks = [this, first = submission_begin.front()](u64 timestamp) {
        return Common::DkbFrameTrace::TimestampDelta(first, timestamp, trace_timestamp_bits);
    };
    std::vector<PassTable::Stamp> stamps;
    stamps.reserve(results.size());
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i].available != 0) {
            stamps.push_back(pass_table_stamps[i]);
            stamps.back().ticks = ticks(results[i].timestamp);
        }
    }
    std::vector<std::pair<u64, u64>> submissions;
    submissions.reserve(submission_begin.size());
    for (size_t i = 0; i < submission_begin.size(); ++i) {
        submissions.emplace_back(ticks(submission_begin[i]), ticks(submission_end[i]));
    }
    const auto now = std::chrono::steady_clock::now();
    if (pass_table.Frames() == 0) {
        pass_table_start = now;
    }
    pass_table.AddFrame(stamps, submissions, trace_timestamp_period / 1e6);
    pass_table_full_frames += pass_table_stamps.size() == PassTableMaxStamps ? 1 : 0;
    if (now - pass_table_start < std::chrono::seconds{10}) {
        return;
    }

    const double frames = pass_table.Frames();
    const double total_ms = pass_table.TotalMs();
    const auto rows = pass_table.Sorted();
    u64 passes{};
    u64 dispatches{};
    double pass_ms{};
    double dispatch_ms{};
    for (const auto& [key, row] : rows) {
        if (key.kind == PassTable::Kind::RenderPass) {
            passes += row.count;
            pass_ms += row.ms;
        } else if (key.kind == PassTable::Kind::Dispatch) {
            dispatches += row.count;
            dispatch_ms += row.ms;
        }
    }
    LOG_INFO(Render_Vulkan,
             "GPU pass table: {} frames, {:.3f} ms/frame: {:.1f} render passes {:.3f} ms, {:.1f} "
             "dispatches {:.3f} ms, the rest {:.3f} ms; {} rows, {} frames out of timestamps",
             pass_table.Frames(), total_ms / frames, static_cast<double>(passes) / frames,
             pass_ms / frames, static_cast<double>(dispatches) / frames, dispatch_ms / frames,
             (total_ms - pass_ms - dispatch_ms) / frames, rows.size(), pass_table_full_frames);
    // L/C: loaded or cleared, S/D: stored or discarded.
    const auto attachment = [](VideoCore::Surface::PixelFormat format, bool clear, bool discard) {
        return fmt::format(" {}:{}{}", format, clear ? 'C' : 'L', discard ? 'D' : 'S');
    };
    const auto site_text = [](const PassTable::Site& site) {
        return site.line == 0 ? std::string{site.file.empty() ? "elsewhere" : site.file}
                              : fmt::format("{}:{}", site.file, site.line);
    };
    // What split the render passes that cost most.
    u32 split_rows = 0;
    for (size_t i = 0; i < rows.size() && i < 60; ++i) {
        const auto& [key, row] = rows[i];
        std::string what;
        switch (key.kind) {
        case PassTable::Kind::Between:
            what = fmt::format("between: {}", site_text(key.site));
            break;
        case PassTable::Kind::SubmissionEnd:
            what = "after the last pass or dispatch of a submission";
            break;
        case PassTable::Kind::Dispatch:
            what = key.width == 0
                       ? fmt::format("dispatch {:016x} indirect", key.shader)
                       : fmt::format("dispatch {:016x} {}x{}x{}", key.shader, key.width,
                                     key.height, key.depth);
            break;
        case PassTable::Kind::RenderPass:
            what = fmt::format("pass {}x{} x{}", key.width, key.height, key.samples);
            for (u32 slot = 0; slot < key.color_formats.size(); ++slot) {
                if (key.color_formats[slot] != VideoCore::Surface::PixelFormat::Invalid) {
                    what += attachment(key.color_formats[slot],
                                       ((key.color_clear_mask >> slot) & 1) != 0,
                                       ((key.color_discard_mask >> slot) & 1) != 0);
                }
            }
            if (key.depth_format != VideoCore::Surface::PixelFormat::Invalid) {
                what += attachment(key.depth_format, key.depth_clear, key.depth_discard);
            }
            break;
        }
        LOG_INFO(Render_Vulkan, "GPU pass table {:7.3f} ms {:4.1f}% {:6.1f}x {:7.1f} draws | {}",
                 row.ms / frames, total_ms > 0.0 ? row.ms * 100.0 / total_ms : 0.0,
                 static_cast<double>(row.count) / frames, static_cast<double>(row.draws) / frames,
                 what);
        if (key.kind == PassTable::Kind::RenderPass && row.count > pass_table.Frames() &&
            split_rows++ < 6) {
            std::string ends;
            for (const auto& [site, count] : row.EndedBy()) {
                ends += fmt::format("{} {} {:.1f}x", ends.empty() ? "" : ",", site_text(site),
                                    static_cast<double>(count) / frames);
            }
            LOG_INFO(Render_Vulkan, "GPU pass table   ended by:{}", ends);
        }
    }
    pass_table.Clear();
    pass_table_full_frames = 0;
}

void Scheduler::ReportWorkTimes() {
    const u32 count = trace_work_count;
    trace_work_count = 0;
    if (count == 0) {
        return;
    }
    struct Result {
        u64 timestamp;
        u64 available;
    };
    std::vector<Result> results(count * 2);
    const auto result = device.GetLogical().GetQueryResults(
        *trace_work_pool, 0, count * 2, results.size() * sizeof(Result), results.data(),
        sizeof(Result), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (result != VK_SUCCESS) {
        return;
    }
    struct Totals {
        double total_ms{};
        double max_ms{};
        u32 count{};
        std::array<u32, 3> max_size{};
    };
    std::map<std::pair<u64, u64>, Totals> by_shaders;
    double total_ms{};
    for (u32 i = 0; i < count; ++i) {
        if (results[i * 2].available == 0 || results[i * 2 + 1].available == 0) {
            continue;
        }
        const double ms = static_cast<double>(Common::DkbFrameTrace::TimestampDelta(
                              results[i * 2].timestamp, results[i * 2 + 1].timestamp,
                              trace_timestamp_bits)) *
                          trace_timestamp_period / 1e6;
        const WorkTrace& item = trace_work_items[i];
        Totals& totals = by_shaders[{item.hash, item.fragment_hash}];
        totals.total_ms += ms;
        ++totals.count;
        if (ms > totals.max_ms) {
            totals.max_ms = ms;
            totals.max_size = item.size;
        }
        total_ms += ms;
    }
    std::vector<std::pair<std::pair<u64, u64>, Totals>> sorted(by_shaders.begin(),
                                                               by_shaders.end());
    std::ranges::sort(sorted, std::greater<>{},
                      [](const auto& entry) { return entry.second.total_ms; });
    if (sorted.size() > 8) {
        sorted.resize(8);
    }
    std::string slowest;
    for (const auto& [shaders, totals] : sorted) {
        const auto& [hash, fragment_hash] = shaders;
        slowest += fragment_hash == 0
                       ? fmt::format(" s6:{:016x}", hash)
                       : fmt::format(" s1:{:016x}+s5:{:016x}", hash, fragment_hash);
        slowest += fmt::format("={:.3f}ms/{}x(max {:.3f}ms size {}x{}x{})", totals.total_ms,
                               totals.count, totals.max_ms, totals.max_size[0],
                               totals.max_size[1], totals.max_size[2]);
    }
    LOG_INFO(Render_Vulkan,
             "DKB gpu_work renderer_frame={} timed={} timed_sum_ms={:.3f} slowest:{}",
             trace_sample_frame, count, total_ms, slowest);
}

void Scheduler::RecordSiteMarker(std::source_location location) {
    auto marker = [this, file = location.file_name(),
                   line = static_cast<u32>(location.line())](vk::CommandBuffer cmdbuf) {
        TraceSite(cmdbuf, file, line);
    };
    if (!chunk->Record(marker)) {
        DispatchWork();
        (void)chunk->Record(marker);
    }
}

void Scheduler::TraceSite(vk::CommandBuffer cmdbuf, const char* file, u32 line) {
    if (!trace_gpu_recording || !trace_site_pool || trace_site_count > TraceMaxSites) {
        return;
    }
    // One query past the sites marks where commands stop having markers (file nullptr), so
    // every traced site keeps only its own time.
    if (trace_site_count == TraceMaxSites) {
        file = nullptr;
        line = 0;
    }
    trace_site_items[trace_site_count] = {file, line, trace_gpu_count};
    cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *trace_site_pool,
                          trace_site_count);
    ++trace_site_count;
}

void Scheduler::ReportSiteTimes(const std::vector<u64>& submission_begin,
                                const std::vector<u64>& submission_end) {
    const u32 count = trace_site_count;
    if (count == 0 || submission_begin.empty()) {
        return;
    }
    struct Result {
        u64 timestamp;
        u64 available;
    };
    std::vector<Result> results(count);
    const auto result = device.GetLogical().GetQueryResults(
        *trace_site_pool, 0, count, results.size() * sizeof(Result), results.data(),
        sizeof(Result), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (result != VK_SUCCESS) {
        return;
    }
    const auto to_ms = [this](u64 begin, u64 end) {
        return static_cast<double>(
                   Common::DkbFrameTrace::TimestampDelta(begin, end, trace_timestamp_bits)) *
               trace_timestamp_period / 1e6;
    };
    struct Totals {
        double ms{};
        double max_ms{};
        u32 count{};
    };
    // Keyed by file name and line: file_name() is static storage, but one header compiled in
    // several translation units has a pointer per unit. Line 0 is the submission start entry.
    using SiteKey = std::pair<std::string_view, u32>;
    std::map<SiteKey, Totals> by_site;
    const auto add = [&by_site](const SiteKey& site, double ms) {
        Totals& totals = by_site[site];
        totals.ms += ms;
        totals.max_ms = std::max(totals.max_ms, ms);
        ++totals.count;
    };
    const auto site_key = [](const SiteTrace& site) {
        std::string_view file{site.file};
        if (const auto slash = file.find_last_of("/\\"); slash != std::string_view::npos) {
            file.remove_prefix(slash + 1);
        }
        return SiteKey{file, site.line};
    };
    double total_ms{};
    u32 previous_submission = ~0U;
    for (u32 i = 0; i < count; ++i) {
        const SiteTrace& site = trace_site_items[i];
        if (site.submission >= submission_end.size() || results[i].available == 0) {
            continue;
        }
        if (site.submission != previous_submission) {
            // Upload command buffer and anything before the first marker of the submission.
            const double ms = to_ms(submission_begin[site.submission], results[i].timestamp);
            add(SiteKey{"(submission start/uploads)", 0}, ms);
            total_ms += ms;
            previous_submission = site.submission;
        }
        const bool next_in_submission = i + 1 < count &&
                                        trace_site_items[i + 1].submission == site.submission &&
                                        results[i + 1].available != 0;
        const u64 end = next_in_submission ? results[i + 1].timestamp
                                           : submission_end[site.submission];
        const double ms = to_ms(results[i].timestamp, end);
        add(site.file == nullptr ? SiteKey{"(after the marker limit)", 0} : site_key(site), ms);
        total_ms += ms;
    }
    // Submissions after the one that ran out of markers have none: all of their time goes to the
    // same entry.
    if (count > TraceMaxSites) {
        for (u32 s = trace_site_items[TraceMaxSites].submission + 1; s < submission_end.size();
             ++s) {
            const double ms = to_ms(submission_begin[s], submission_end[s]);
            add(SiteKey{"(after the marker limit)", 0}, ms);
            total_ms += ms;
        }
    }
    std::vector<std::pair<SiteKey, Totals>> sorted(by_site.begin(), by_site.end());
    std::ranges::sort(sorted, std::greater<>{},
                      [](const auto& entry) { return entry.second.ms; });
    LOG_INFO(Render_Vulkan,
             "DKB gpu_sites renderer_frame={} markers={}{} attributed_ms={:.3f} sites={}",
             trace_sample_frame, count, count > TraceMaxSites ? " (full)" : "", total_ms,
             sorted.size());
    for (size_t i = 0; i < sorted.size() && i < 25; ++i) {
        const auto& [site, totals] = sorted[i];
        const auto& [file, line] = site;
        LOG_INFO(Render_Vulkan, "DKB gpu_site {:.3f}ms {}x max {:.3f}ms {}", totals.ms,
                 totals.count, totals.max_ms,
                 line == 0 ? std::string{file} : fmt::format("{}:{}", file, line));
    }
}

void Scheduler::TraceGpuSubmission() {
    if (trace_gpu_pending) {
        master_semaphore->Refresh();
        if (!master_semaphore->IsFree(trace_gpu_tick)) {
            return;
        }
        struct Result {
            u64 timestamp;
            u64 available;
        };
        std::array<Result, TraceMaxSubmissions * 2> results{};
        const auto result = device.GetLogical().GetQueryResults(
            *trace_query_pool, 0, trace_gpu_count * 2, trace_gpu_count * 2 * sizeof(Result),
            results.data(), sizeof(Result),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if (result == VK_NOT_READY) {
            return;
        }
        if (result != VK_SUCCESS) {
            LOG_WARNING(Render_Vulkan, "DKB gpu_timestamp disabled: query result {}",
                        static_cast<int>(result));
            trace_gpu_failed = true;
            return;
        }
        double total_ms{};
        std::array<std::pair<double, u32>, 4> slowest{};
        // Each submission's start and end, in ticks after the first one started.
        std::vector<std::pair<u64, u64>> intervals;
        intervals.reserve(trace_gpu_count);
        for (u32 i = 0; i < trace_gpu_count * 2; i += 2) {
            if (results[i].available == 0 || results[i + 1].available == 0) {
                return;
            }
            const auto ticks = Common::DkbFrameTrace::TimestampDelta(
                results[i].timestamp, results[i + 1].timestamp, trace_timestamp_bits);
            const double duration_ms = static_cast<double>(ticks) * trace_timestamp_period / 1e6;
            total_ms += duration_ms;
            if (duration_ms >= 10.0 && duration_ms > slowest.back().first) {
                slowest.back() = {duration_ms, i / 2};
                std::ranges::sort(slowest, std::greater<>{});
            }
            const u64 start = Common::DkbFrameTrace::TimestampDelta(
                results[0].timestamp, results[i].timestamp, trace_timestamp_bits);
            intervals.emplace_back(start, start + ticks);
        }
        // Busy time is the union of the submissions: idle gaps between them are not counted,
        // and overlapping submissions are counted once.
        std::ranges::sort(intervals);
        u64 busy_ticks{};
        u64 busy_start = intervals.front().first;
        u64 busy_end = intervals.front().second;
        for (const auto& [start, end] : intervals) {
            if (start > busy_end) {
                busy_ticks += busy_end - busy_start;
                busy_start = start;
            }
            busy_end = std::max(busy_end, end);
        }
        busy_ticks += busy_end - busy_start;
        const double busy_ms = static_cast<double>(busy_ticks) * trace_timestamp_period / 1e6;
        // Timestamps that are all equal measured nothing.
        if (trace_gpu_publish && trace_gpu_skipped == 0 && busy_ticks != 0) {
            Common::Nx2Activity::NoteGpuSample({trace_sample_begin_ns, trace_sample_end_ns,
                                                static_cast<s64>(busy_ms * 1e6)});
            std::scoped_lock lock{gpu_busy_mutex};
            gpu_busy = GpuBusySample{busy_ms, std::chrono::steady_clock::now()};
        }
        const double span_ms = trace_gpu_skipped == 0
            ? static_cast<double>(Common::DkbFrameTrace::TimestampDelta(
                  results[0].timestamp, results[trace_gpu_count * 2 - 1].timestamp,
                  trace_timestamp_bits)) * trace_timestamp_period / 1e6
            : -1.0;
        if (Common::DkbFrameTrace::Enabled()) {
            LOG_INFO(Render_Vulkan,
                     "DKB gpu_frame renderer_frame={} last_submission_tick={} "
                     "gpu_frame_span_ms={:.3f} gpu_submission_sum_ms={:.3f} gpu_busy_ms={:.3f} "
                     "measured_submissions={} dropped_submissions={} "
                     "valid_bits={} period_ns={}",
                     trace_sample_frame, trace_gpu_tick, span_ms, total_ms, busy_ms,
                     trace_gpu_count, trace_gpu_skipped, trace_timestamp_bits,
                     trace_timestamp_period);
        }
        for (const auto& [duration_ms, index] : slowest) {
            if (duration_ms < 10.0 || !Common::DkbFrameTrace::Enabled()) {
                continue;
            }
            const auto& work = trace_submissions[index];
            std::string shaders;
            for (u32 i = 0; i < work.num_shaders; ++i) {
                const auto& shader = work.shaders[i];
                shaders += fmt::format("{}s{}:{:016x}", shaders.empty() ? "" : ",",
                                       shader.stage, shader.hash);
            }
            LOG_INFO(Render_Vulkan,
                     "DKB gpu_submission renderer_frame={} tick={} gpu_ms={:.3f} "
                     "draw_attempts={} dispatch_attempts={} shaders={} untracked_uses={}",
                     trace_sample_frame, work.tick, duration_ms, work.draw_attempts,
                     work.dispatch_attempts, shaders, work.untracked_uses);
        }
        ReportWorkTimes();
        if (trace_gpu_skipped == 0) {
            std::vector<u64> submission_begin(trace_gpu_count);
            std::vector<u64> submission_end(trace_gpu_count);
            for (u32 i = 0; i < trace_gpu_count; ++i) {
                submission_begin[i] = results[i * 2].timestamp;
                submission_end[i] = results[i * 2 + 1].timestamp;
            }
            ReportSiteTimes(submission_begin, submission_end);
            ReportPassTimes(submission_begin, submission_end);
            ReportPassTable(submission_begin, submission_end);
        }
        trace_site_count = 0;
        trace_pass_count = 0;
        trace_gpu_tick = 0;
        trace_gpu_count = 0;
        trace_gpu_skipped = 0;
        trace_gpu_pending = false;
        trace_gpu_rate.next = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds{pass_table_pool ? 250 : 1000};
    }
    if (!trace_gpu_sampling || trace_gpu_count == TraceMaxSubmissions) {
        return;
    }
    vk::CommandBuffer trace_cmdbuf = EnsureUploadCommandBuffer(false);
    trace_cmdbuf.ResetQueryPool(*trace_query_pool, trace_gpu_count * 2, 2);
    if (trace_gpu_count == 0 && trace_work_pool) {
        // Draws are timed inside render passes, where queries cannot be reset.
        trace_cmdbuf.ResetQueryPool(*trace_work_pool, 0, TraceMaxWork * 2);
    }
    if (trace_gpu_count == 0 && trace_site_pool) {
        trace_cmdbuf.ResetQueryPool(*trace_site_pool, 0, TraceMaxSites + 1);
        trace_site_count = 0;
    }
    if (trace_gpu_count == 0 && trace_pass_pool) {
        trace_cmdbuf.ResetQueryPool(*trace_pass_pool, 0, TraceMaxPasses);
        trace_pass_count = 0;
        trace_pass = {};
    }
    if (pass_table_pool) {
        if (trace_gpu_count == 0) {
            trace_cmdbuf.ResetQueryPool(*pass_table_pool, 0, PassTableMaxStamps);
            pass_table_stamps.clear();
        }
        pass_table_pass.reset();
        pass_table_draws = 0;
        pass_table_site = VideoCommon::GpuPassTable::UploadsAhead;
    }
    trace_cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, *trace_query_pool,
                                trace_gpu_count * 2);
    trace_gpu_recording = true;
}

void Scheduler::StartSubmitThread() {
    if (!SubmitThreadEnabled()) {
        return;
    }
    LOG_INFO(Render_Vulkan, "EDEN_NX2_SUBMIT_THREAD: submitting on a thread of its own");
    submitter = std::make_unique<OrderedSubmitter<PendingSubmit>>(
        MaxPendingSubmits,
        [this](PendingSubmit& pending) {
            if (pending.queued_ns != 0) {
                AddMax(g_submit_parts.queue_ns, g_submit_parts.queue_max_ns,
                       VideoCommon::Nx2Profile::Now() - pending.queued_ns);
            }
            SubmitToQueue(pending.cmdbuf, pending.upload_cmdbuf, VK_NULL_HANDLE, VK_NULL_HANDLE,
                          pending.tick);
            VideoCommon::Nx2Profile::Report("Vulkan submit");
        },
        [] {
            Common::SetCurrentThreadName("VulkanSubmit");
            CriticalPath::NameThread(CriticalPath::Role::Submit);
            Common::SetCurrentThreadPriority(Common::ThreadPriority::Critical);
            Common::SetCurrentThreadToPerformanceCores();
            if (Settings::values.pin_gpu_threads.GetValue()) {
                Common::PinCurrentThread(Common::PinnedRole::GuestCore);
            }
        });
}

void Scheduler::Submit(vk::CommandBuffer cmdbuf, VkCommandBuffer upload_cmdbuf,
                       VkSemaphore signal_semaphore, VkSemaphore wait_semaphore, u64 tick) {
    if (!submitter) {
        SubmitToQueue(cmdbuf, upload_cmdbuf, signal_semaphore, wait_semaphore, tick);
        return;
    }
    const bool profile = VideoCommon::Nx2Profile::Enabled();
    const u64 start = profile ? VideoCommon::Nx2Profile::Now() : 0;
    if (signal_semaphore || wait_semaphore) {
        // A binary semaphore's signal must be on the queue before its wait. The present thread
        // submits that wait once the worker reaches the command after this one.
        submitter->Drain();
        if (profile) {
            g_submit_parts.drain_ns.fetch_add(VideoCommon::Nx2Profile::Now() - start,
                                              std::memory_order_relaxed);
        }
        SubmitToQueue(cmdbuf, upload_cmdbuf, signal_semaphore, wait_semaphore, tick);
        return;
    }
    submitter->Push({cmdbuf, upload_cmdbuf, tick, start});
    if (profile) {
        g_submit_parts.queued.fetch_add(1, std::memory_order_relaxed);
        g_submit_parts.push_ns.fetch_add(VideoCommon::Nx2Profile::Now() - start,
                                         std::memory_order_relaxed);
    }
}

void Scheduler::SubmitToQueue(vk::CommandBuffer cmdbuf, VkCommandBuffer upload_cmdbuf,
                              VkSemaphore signal_semaphore, VkSemaphore wait_semaphore, u64 tick) {
    const bool profile = VideoCommon::Nx2Profile::Enabled();
    const u64 lock_start = profile ? VideoCommon::Nx2Profile::Now() : 0;
    CriticalPath::WaitScope waiting{CriticalPath::Site::QueueLock};
    std::scoped_lock lock{submit_mutex};
    waiting.Pause();
    u64 call_start{};
    u64 cpu_start{};
    u64 sleeps_start{};
    if (profile) {
        AddMax(g_submit_parts.lock_ns, g_submit_parts.lock_max_ns,
               VideoCommon::Nx2Profile::Now() - lock_start);
        sleeps_start = ThreadSleeps();
        cpu_start = Common::CurrentThreadCpuTimeNs().value_or(0);
        call_start = VideoCommon::Nx2Profile::Now();
    }
    const VkResult result = [&] {
        const CriticalPath::WorkScope submitting{CriticalPath::Site::QueueSubmit, tick};
        return master_semaphore->SubmitQueue(cmdbuf, upload_cmdbuf, signal_semaphore,
                                             wait_semaphore, tick);
    }();
    CriticalPath::Signal(CriticalPath::Channel::QueueLock);
    VideoCommon::ReleaseTrace::NoteSubmitted(tick);
    if (VideoCommon::ReleaseTimes::Enabled()) {
        VideoCommon::ReleaseTimes::Recorder::Get().NoteSubmitted(tick);
    }
    if (profile) {
        const u64 call_end = VideoCommon::Nx2Profile::Now();
        const u64 cpu_end = Common::CurrentThreadCpuTimeNs().value_or(0);
        CountDriverCall(call_end - call_start, cpu_end - cpu_start,
                        ThreadSleeps() - sleeps_start);
    }
    switch (result) {
    case VK_SUCCESS:
        // Log successful queue submission
        if (GPU::Logging::IsActive() && Settings::values.gpu_log_vulkan_calls.GetValue()) {
            GPU::Logging::GPULogger::GetInstance().LogVulkanCall("vkQueueSubmit", "", VK_SUCCESS);
        }
        break;
    case VK_ERROR_DEVICE_LOST:
        device.ReportLoss();
    default:
        vk::Check(result);
        break;
    }
}

u64 Scheduler::SubmitExecution(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore) {
    if (uploads_pending) {
        // Keep the copies in the tick that protects their staging regions and buffer lifetimes.
        FlushUploads();
    }
    if (VideoCommon::Nx2Profile::Enabled()) {
        g_profile_submits.fetch_add(1, std::memory_order_relaxed);
        ReportSubmitCounts();
    }
    EndPendingOperations();
    InvalidateState();

    // Before the tick moves: who polls for it sees it at once.
    CriticalPath::Signal(CriticalPath::Channel::TickRecorded, master_semaphore->CurrentTick());
    const u64 signal_value = master_semaphore->NextTick();
    VideoCommon::BackIdleTrace::NoteGpuWork(signal_value);
    Record([signal_semaphore, wait_semaphore, signal_value, this](vk::CommandBuffer cmdbuf) {
        const bool profile = VideoCommon::Nx2Profile::Enabled();
        const u64 end_start = profile ? VideoCommon::Nx2Profile::Now() : 0;
        VkCommandBuffer upload_handle = VK_NULL_HANDLE;
        if (upload_cmdbuf_active) {
            if (upload_cmdbuf_has_writes) {
                static constexpr VkMemoryBarrier WRITE_BARRIER{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                };
                current_upload_cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                                      WRITE_BARRIER);
            }
            current_upload_cmdbuf.End();
            upload_handle = *current_upload_cmdbuf;
            upload_cmdbuf_active = false;
            upload_cmdbuf_has_writes = false;
        }
        if (trace_gpu_recording) {
            if (pass_table_on) {
                PassTableSite(cmdbuf, {});
            }
            cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *trace_query_pool,
                                 trace_gpu_count * 2 + 1);
            trace_gpu_tick = signal_value;
            trace_work.tick = signal_value;
            trace_submissions[trace_gpu_count] = trace_work;
            if (trace_pass_pool) {
                trace_pass.submission = trace_gpu_count;
                trace_pass_tails[trace_gpu_count] = trace_pass;
            }
            ++trace_gpu_count;
            trace_gpu_recording = false;
        } else if (trace_gpu_sampling) {
            ++trace_gpu_skipped;
        }
        if (trace_work_pool) {
            trace_work = {};
            trace_pass = {};
        }
        if (gpu_delay) {
            gpu_delay->Record(cmdbuf, signal_value, master_semaphore->KnownGpuTick());
        }
        if (release_time_pool) {
            // The slot's last user is long done; if not, this one goes without.
            const u32 slot = static_cast<u32>(signal_value % ReleaseTimeSlots);
            if (master_semaphore->KnownGpuTick() + ReleaseTimeSlots / 2 > signal_value) {
                cmdbuf.ResetQueryPool(*release_time_pool, slot, 1);
                cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *release_time_pool,
                                      slot);
                release_time_ticks[slot].store(signal_value, std::memory_order_release);
            } else {
                release_time_ticks[slot].store(0, std::memory_order_release);
            }
        }
        cmdbuf.End();
        if (profile) {
            auto& parts = g_submit_parts;
            parts.end_ns.fetch_add(VideoCommon::Nx2Profile::Now() - end_start,
                                   std::memory_order_relaxed);
            parts.count.fetch_add(1, std::memory_order_relaxed);
            parts.with_uploads.fetch_add(upload_handle != VK_NULL_HANDLE ? 1 : 0,
                                         std::memory_order_relaxed);
            parts.with_semaphores.fetch_add(signal_semaphore || wait_semaphore ? 1 : 0,
                                            std::memory_order_relaxed);
        }

        if (on_submit) {
            on_submit();
        }

        Submit(cmdbuf, upload_handle, signal_semaphore, wait_semaphore, signal_value);
        if (trace_frame_end != 0) {
            if (trace_gpu_sampling) {
                trace_gpu_pending = true;
                trace_gpu_sampling = false;
                trace_sample_end_ns = trace_frame_end_ns;
                // A start mark while sampling means the end mark was lost: the sample spans
                // more than one frame.
                trace_gpu_publish = trace_frame_mark != FrameMark::Start;
            }
            if (trace_query_pool && !trace_gpu_failed && !trace_gpu_pending &&
                trace_frame_mark != FrameMark::End &&
                (trace_frame_mark == FrameMark::Start ||
                 trace_gpu_rate.Ready(std::chrono::steady_clock::now()))) {
                trace_sample_frame = trace_frame_end + 1;
                trace_sample_begin_ns = trace_frame_end_ns;
                trace_gpu_sampling = true;
            }
            trace_frame_end = 0;
        }
    });
    chunk->MarkSubmit();
    DispatchWork();
    return signal_value;
}

void Scheduler::AllocateNewContext() {
    // Enable counters once again. These are disabled when a command buffer is finished.
}

void Scheduler::InvalidateState() {
    JoinRecorders();
    ++recording_epoch;
    state.graphics_pipeline = nullptr;
    state.rescaling_defined = false;
    state.rescaling_words_valid = false;
    state.descriptor_buffer_bound = false;
    state_tracker.InvalidateCommandBufferState();
}

void Scheduler::EndPendingOperations() {
    // Pause, don't reset: a submission can land between a guest's counter reset and its report,
    // and resetting here would drop the samples counted so far (the report then reads too low).
    // Tests submit compute passes with no query cache.
    if (query_cache) {
        query_cache->CounterClose(VideoCommon::QueryType::ZPassPixelCount64);
    }
    EndRenderPass();
}

void Scheduler::EndRenderPass()
    {
        RealizeDeferredClear();
        if (!state.renderpass) {
            return;
        }
        hoist_slot.reset();
        ++recording_epoch;
        // Compute dispatches or internal passes between render passes may push constants with
        // incompatible pipeline layouts, disturbing both graphics rescaling words and down_factor.
        state.rescaling_defined = false;
        state.rescaling_words_valid = false;
        fragment_barrier.Reset();
        render_pass_has_stores = false;
        ++render_pass_serial;

        // Tests run the scheduler without a query cache.
        if (query_cache) {
            query_cache->CounterClose(VideoCommon::QueryType::StreamingByteCount);
        }

        // Log render pass end
        if (GPU::Logging::IsActive() &&
            Settings::values.gpu_log_vulkan_calls.GetValue()) {
            GPU::Logging::GPULogger::GetInstance().LogRenderPassEnd();
        }

        if (query_cache) {
            query_cache->CounterEnable(VideoCommon::QueryType::ZPassPixelCount64, false);
            query_cache->NotifySegment(false);
        }

        Record([this, render_area = state.render_area, num_images = num_renderpass_images,
                       images = renderpass_images,
                       ranges = renderpass_image_ranges,
                       ended_by = std::exchange(pass_table_end, {}),
                       has_transform_feedback =
                           render_pass_used_xfb && device.IsExtTransformFeedbackSupported()](
                          vk::CommandBuffer cmdbuf) {
            std::array<VkImageMemoryBarrier, 9> barriers;
            for (size_t i = 0; i < num_images; ++i) {
                const VkImageSubresourceRange& range = ranges[i];
                const bool is_color = (range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
                const bool is_depth_stencil = (range.aspectMask
                                              & (VK_IMAGE_ASPECT_DEPTH_BIT
                                                 | VK_IMAGE_ASPECT_STENCIL_BIT)) !=0;

                VkAccessFlags src_access = 0;

                if (is_color)
                    src_access |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                else if (is_depth_stencil)
                    src_access |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                else
                    src_access |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                                  | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

                barriers[i] = VkImageMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = src_access,
                        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                                         | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT
                                         | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                                         | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                                         | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = images[i],
                        .subresourceRange = range,
                };
            }
            TracePassEnd(cmdbuf, render_area);
            cmdbuf.EndRenderPass();
            if (trace_gpu_recording && pass_table_pass) {
                PassTableStamp(cmdbuf, *pass_table_pass, ended_by);
                pass_table_pass.reset();
            }
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                                   0, nullptr, nullptr, vk::Span(barriers.data(), num_images));
            if (has_transform_feedback) {
                static constexpr VkMemoryBarrier XFB_OUTPUT_BARRIER{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT,
                    .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
                                       VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, XFB_OUTPUT_BARRIER);
            }
        });

        state.renderpass = VkRenderPass{};
        num_renderpass_images = 0;
        render_pass_used_xfb = false;
    }


void Scheduler::AcquireNewChunk() {
    std::scoped_lock rl{reserve_mutex};
    ++recording_chunk;

    if (chunk_reserve.empty()) {
        // If we don't have anything reserved, we need to make a new chunk.
        chunk = std::make_unique<CommandChunk>();
    } else {
        // Otherwise, we can just take from the reserve.
        chunk = std::move(chunk_reserve.back());
        chunk_reserve.pop_back();
    }
}

} // namespace Vulkan
