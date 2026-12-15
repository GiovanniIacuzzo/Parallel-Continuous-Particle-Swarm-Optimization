#pragma once

#if defined(__linux__) && defined(CPSO_STUDY2)
#include <pthread.h>
#include <sched.h>
#endif
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cerrno>
#include <limits>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <chrono>
namespace cpso {
#ifdef CPSO_WORKER_STATS
struct alignas(64) Activity {
    double busy = 0, window = 0;
    std::size_t items = 0;
};
inline std::vector<Activity> activity;
inline thread_local std::size_t worker_id;
#endif

// Small persistent CPU thread pool. parallel_for schedules a bounded number
// of worker tasks; each task claims indices dynamically from an atomic counter.
// The supplied callable must be safe for concurrent invocation.
class ThreadPool {
public:
    explicit ThreadPool(const std::size_t worker_count) {
        if (worker_count == 0U) {
            throw std::invalid_argument("ThreadPool requires at least one worker");
        }
        workers_.reserve(worker_count);
#ifdef CPSO_WORKER_STATS
        activity.assign(worker_count, {});
#endif
        try {
            for (std::size_t i = 0; i < worker_count; ++i) {
                workers_.emplace_back([this,i] {
#ifdef CPSO_WORKER_STATS
                    worker_id = i;
#else
                    (void)i;
#endif
                    worker_loop(i);
                });
#if defined(__linux__) && defined(CPSO_STUDY2)
                if (std::getenv("CPSO_BIND")) {
                    cpu_set_t allowed, single;
                    if (sched_getaffinity(0, sizeof(allowed), &allowed))
                        throw std::runtime_error("Cannot read CPU affinity");
                    std::size_t index = 0;
                    int cpu = 0;
                    for (; cpu < CPU_SETSIZE; ++cpu)
                        if (CPU_ISSET(cpu, &allowed) && index++ == i) break;
                    if (cpu == CPU_SETSIZE) throw std::runtime_error("Insufficient CPUs");
                    CPU_ZERO(&single);
                    CPU_SET(cpu, &single);
                    if (pthread_setaffinity_np(workers_.back().native_handle(), sizeof(single), &single))
                        throw std::runtime_error("Cannot bind worker");
                }
#endif
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(queue_mutex_);
                stopping_ = true;
            }
            condition_.notify_all();
            for (std::thread& worker : workers_) {
                if (worker.joinable()) {
                    worker.join();
                }
            }
            throw;
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            stopping_ = true;
        }
        condition_.notify_all();
        for (std::thread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    [[nodiscard]] std::size_t worker_count() const noexcept {
        return workers_.size();
    }

    template <typename Function>
    void parallel_for(const std::size_t count, Function&& function) {
        if (count == 0U) {
            return;
        }

#ifdef CPSO_WORKER_STATS
        auto phase = std::chrono::steady_clock::now();
#endif
        const std::size_t task_count = std::min(workers_.size(), count);
        // Default: original one-particle dynamic dispatch. Set
        // CPSO_THREADPOOL_CHUNK=4/8/16 to claim adjacent particles per atomically
        // scheduled block. All numeric results remain independent of chunk size.
        // Parse per invocation so experiments may change it within one process.
        std::size_t chunk_size = 1U;
        if (const char* text = std::getenv("CPSO_THREADPOOL_CHUNK")) {
            if (*text != '\0') {
                errno = 0;
                char* end = nullptr;
                const unsigned long long parsed = std::strtoull(text, &end, 10);
                if (errno != 0 || end == text || *end != '\0' || parsed == 0ULL
                    || parsed > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
                    throw std::invalid_argument("CPSO_THREADPOOL_CHUNK must be a positive integer");
                }
                chunk_size = static_cast<std::size_t>(parsed);
            }
        }
        std::atomic<std::size_t> next_index{0U};
        auto shared_function = std::make_shared<std::decay_t<Function>>(
            std::forward<Function>(function));

#ifdef CPSO_STUDY2
        const bool fixed = std::getenv("CPSO_STATIC") != nullptr;
#else
        constexpr bool fixed = false;
#endif
        auto work = [shared_function, &next_index, count, chunk_size, task_count, fixed](std::size_t task) {
            auto apply = [&](std::size_t index) {
#ifdef CPSO_WORKER_STATS
                auto begin = std::chrono::steady_clock::now();
#endif
                (*shared_function)(index);
#ifdef CPSO_WORKER_STATS
                auto& a = activity[worker_id];
                a.busy += std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
                ++a.items;
#endif
            };
            if (fixed) {
                const auto end = count * (task + 1U) / task_count;
                for (auto i = count * task / task_count; i < end; ++i)
                    apply(i);
                return;
            }
            while (true) {
                const std::size_t first = next_index.fetch_add(chunk_size, std::memory_order_relaxed);
                if (first >= count) {
                    break;
                }
                const std::size_t length = std::min(chunk_size, count - first);
                for (std::size_t offset = 0U; offset < length; ++offset) {
                    apply(first + offset);
                }
            }
        };
#ifdef CPSO_BULK
        // One publication per phase. Keep the callable and counter alive until
        // every worker acknowledges this generation, including on exceptions.
        std::unique_lock<std::mutex> serial(dispatch_mutex_);
        std::unique_lock<std::mutex> lock(queue_mutex_);
        phase_work_ = std::move(work);
        failure_ = nullptr;
        active_ = task_count;
        remaining_ = workers_.size();
        ++generation_;
        lock.unlock();
        condition_.notify_all();
        lock.lock();
        done_.wait(lock, [this] { return remaining_ == 0; });
        auto first_exception = failure_;
        phase_work_ = nullptr;
        lock.unlock();
#else
        std::vector<std::future<void>> completions;
        completions.reserve(task_count);
        for (std::size_t task = 0; task < task_count; ++task)
            completions.emplace_back(submit([work,task] { work(task); }));

        // Drain every task before propagating an exception so that references
        // captured by worker tasks remain valid until all workers have stopped.
        std::exception_ptr first_exception;
        for (std::future<void>& completion : completions) {
            try {
                completion.get();
            } catch (...) {
                if (!first_exception) {
                    first_exception = std::current_exception();
                }
            }
        }
#endif
#ifdef CPSO_WORKER_STATS
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-phase).count();
        for (auto& a : activity) a.window += seconds;
#endif
        if (first_exception) {
            std::rethrow_exception(first_exception);
        }
    }

private:
#ifdef CPSO_BULK
    std::mutex dispatch_mutex_;
    std::condition_variable done_;
    std::function<void(std::size_t)> phase_work_;
    std::exception_ptr failure_;
    std::size_t generation_{0}, remaining_{0}, active_{0};

    void worker_loop(std::size_t id) {
        std::size_t seen = 0;
        std::unique_lock<std::mutex> lock(queue_mutex_);
        while (true) {
            condition_.wait(lock, [&] { return stopping_ || seen != generation_; });
            if (stopping_) return;
            seen = generation_;
            const bool active = id < active_;
            lock.unlock();
            std::exception_ptr error;
            try {
                if (active) phase_work_(id);
            } catch (...) {
                error = std::current_exception();
            }
            lock.lock();
            if (error && !failure_) failure_ = error;
            if (--remaining_ == 0) done_.notify_one();
        }
    }
#else
    template <typename Function>
    auto submit(Function&& function) -> std::future<std::invoke_result_t<Function>> {
        using ReturnType = std::invoke_result_t<Function>;
        auto task = std::make_shared<std::packaged_task<ReturnType()>>(
            std::forward<Function>(function));
        std::future<ReturnType> completion = task->get_future();
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (stopping_) {
                throw std::runtime_error("Cannot submit work to a stopped ThreadPool");
            }
            tasks_.emplace([task] { (*task)(); });
        }
        condition_.notify_one();
        return completion;
    }

    void worker_loop(std::size_t) {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                condition_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
                if (stopping_ && tasks_.empty()) {
                    return;
                }
                task = std::move(tasks_.front());
                tasks_.pop();
            }
            task();
        }
    }

#endif
    std::vector<std::thread> workers_;
#ifndef CPSO_BULK
    std::queue<std::function<void()>> tasks_;
#endif
    std::mutex queue_mutex_;
    std::condition_variable condition_;
    bool stopping_{false};
};

}  // namespace cpso
