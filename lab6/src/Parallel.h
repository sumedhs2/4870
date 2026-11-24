#pragma once

// Shared parallel loop for CPU-only experiments. ZedBoard bare-metal builds
// intentionally run serially; Lab 6 threading is evaluated on the host PC.
#include <algorithm>
#include <cstddef>
#include <functional>

#if !defined(ZEDBOARD)
#define LAB6_USE_THREADS 1
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>
#endif

namespace ML {
namespace detail {

#ifdef LAB6_USE_THREADS
class ThreadPool {
public:
    static ThreadPool& instance() {
        static ThreadPool pool;
        return pool;
    }

    std::size_t threadCount() const { return workers_.size() + 1; }

    void run(std::size_t parts, const std::function<void(std::size_t)>& fn) {
        if (parts <= 1 || workers_.empty()) {
            for (std::size_t i = 0; i < parts; ++i) fn(i);
            return;
        }
        std::lock_guard<std::mutex> serial(runMutex_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            task_ = &fn;
            parts_ = parts;
            next_ = 0;
            remaining_ = parts;
            ++generation_;
        }
        ready_.notify_all();
        work();
        std::unique_lock<std::mutex> lock(mutex_);
        finished_.wait(lock, [&] { return remaining_ == 0; });
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        ready_.notify_all();
        for (auto& worker : workers_) worker.join();
    }

private:
    ThreadPool() {
        unsigned count = std::thread::hardware_concurrency();
        if (count == 0) count = 1;
        if (const char* value = std::getenv("LAB6_THREADS")) {
            const int requested = std::atoi(value);
            if (requested > 0) count = static_cast<unsigned>(requested);
        }
        count = std::min(count, 64u);
        for (unsigned i = 1; i < count; ++i)
            workers_.emplace_back([this] { workerLoop(); });
    }

    void workerLoop() {
        std::size_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
            }
            work();
        }
    }

    void work() {
        for (;;) {
            std::size_t index;
            const std::function<void(std::size_t)>* task;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (next_ == parts_) return;
                index = next_++;
                task = task_;
            }
            (*task)(index);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (--remaining_ == 0) finished_.notify_one();
            }
        }
    }

    std::mutex runMutex_, mutex_;
    std::condition_variable ready_, finished_;
    std::vector<std::thread> workers_;
    const std::function<void(std::size_t)>* task_ = nullptr;
    std::size_t parts_ = 0, next_ = 0, remaining_ = 0, generation_ = 0;
    bool stop_ = false;
};
#endif

} // namespace detail

// Process non-overlapping [begin,end) partitions. minChunk limits overhead.
inline void parallelFor(std::size_t total, std::size_t minChunk,
                        const std::function<void(std::size_t, std::size_t)>& fn) {
    if (total == 0) return;
    const std::size_t maxParts = (total + minChunk - 1) / minChunk;
#ifdef LAB6_USE_THREADS
    auto& pool = detail::ThreadPool::instance();
    const std::size_t parts = std::max<std::size_t>(1, std::min(pool.threadCount() * 4, maxParts));
    pool.run(parts, [&](std::size_t index) {
        const std::size_t begin = (index * total) / parts;
        const std::size_t end = ((index + 1) * total) / parts;
        if (begin < end) fn(begin, end);
    });
#else
    (void)maxParts;
    fn(0, total);
#endif
}

} // namespace ML
