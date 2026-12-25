// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <chrono>

#include "common/common_types.h"
#include "common/thread_worker.h"

namespace Kernel {

class KernelCore;
class KWorkerTask;

class KWorkerTaskManager final {
public:
    enum class WorkerType : u32 {
        Exit,
        Count,
    };

    KWorkerTaskManager();

    static void AddTask(KernelCore& kernel, WorkerType type, KWorkerTask* task);

    /// Waits for at most `limit`. Returns whether the tasks are done.
    bool WaitForTasks(std::chrono::nanoseconds limit) {
        return m_waiting_thread.WaitForRequestsFor(limit);
    }

private:
    void AddTask(KernelCore& kernel, KWorkerTask* task);

private:
    Common::ThreadWorker m_waiting_thread;
};

} // namespace Kernel
