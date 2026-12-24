// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>

#include "common/critical_path.h"

namespace Vulkan {

/// Runs jobs on a thread of its own, one at a time and in the order they were pushed. Only one
/// thread may push at a time. A job that throws ends the process, as on the Vulkan worker.
template <typename Job>
class OrderedSubmitter {
public:
    /// `run` executes a job; `on_start` runs first on the new thread.
    explicit OrderedSubmitter(size_t capacity_, std::function<void(Job&)> run_,
                              std::function<void()> on_start = {})
        : capacity{capacity_}, run{std::move(run_)},
          thread{[this, start = std::move(on_start)] {
              if (start) {
                  start();
              }
              Loop();
          }} {}

    /// Runs everything pushed so far, then ends the thread.
    ~OrderedSubmitter() {
        {
            std::scoped_lock lock{mutex};
            stopping = true;
        }
        work_cv.notify_one();
        thread.join();
    }

    OrderedSubmitter(const OrderedSubmitter&) = delete;
    OrderedSubmitter& operator=(const OrderedSubmitter&) = delete;

    /// Waits while `capacity` jobs are pending (the running one included).
    void Push(Job job) {
        {
            std::unique_lock lock{mutex};
            if (pending >= capacity) {
                const Common::CriticalPath::WaitScope waiting{
                    Common::CriticalPath::Site::SubmitRoom};
                done_cv.wait(lock, [this] { return pending < capacity; });
            }
            ++pending;
            jobs.push(std::move(job));
        }
        work_cv.notify_one();
    }

    /// Returns once every job pushed before the call has finished running.
    void Drain() {
        std::unique_lock lock{mutex};
        if (pending != 0) {
            const Common::CriticalPath::WaitScope waiting{Common::CriticalPath::Site::SubmitRoom};
            done_cv.wait(lock, [this] { return pending == 0; });
        }
    }

private:
    void Loop() {
        std::unique_lock lock{mutex};
        while (true) {
            {
                const Common::CriticalPath::WaitScope waiting{
                    Common::CriticalPath::Site::SubmitQueue};
                work_cv.wait(lock, [this] { return stopping || !jobs.empty(); });
            }
            if (jobs.empty()) {
                return;
            }
            Job job = std::move(jobs.front());
            jobs.pop();
            lock.unlock();
            run(job);
            lock.lock();
            --pending;
            done_cv.notify_all();
        }
    }

    const size_t capacity;
    const std::function<void(Job&)> run;
    std::mutex mutex;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    std::queue<Job> jobs;
    size_t pending{}; ///< Queued jobs and the one running
    bool stopping{};
    std::thread thread; ///< Last: it uses every member above
};

} // namespace Vulkan
