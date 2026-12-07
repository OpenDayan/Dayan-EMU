#ifndef DAYAN_THREAD_SAFE_QUEUE_H
#define DAYAN_THREAD_SAFE_QUEUE_H

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <utility>

namespace DAYAN {

class queue_stopped_t : public std::runtime_error {
public:
    queue_stopped_t() : std::runtime_error("queue stopped") {}
};

inline void queue_cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

template<typename T, size_t Capacity>
class MPMCQueue {
public:
    static_assert(Capacity > 0, "MPMCQueue Capacity must be greater than 0");

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
            approx_stopped_.store(true, std::memory_order_release);
        }

        not_empty_.notify_all();
        not_full_.notify_all();
    }

    void enqueue(const T& item) {
        std::unique_lock<std::mutex> lock(mutex_);

        if (!stopped_ && queue_.size() >= Capacity) {
            ++waiters_full_;
            not_full_.wait(lock, [this]() {
                return stopped_ || queue_.size() < Capacity;
            });
            --waiters_full_;
        }

        throw_if_stopped_locked_();

        queue_.push(item);
        approx_size_.store(queue_.size(), std::memory_order_release);
        const bool wake = waiters_empty_ > 0;

        lock.unlock();
        if (wake) {
            not_empty_.notify_one();
        }
    }

    void enqueue(T&& item) {
        std::unique_lock<std::mutex> lock(mutex_);

        if (!stopped_ && queue_.size() >= Capacity) {
            ++waiters_full_;
            not_full_.wait(lock, [this]() {
                return stopped_ || queue_.size() < Capacity;
            });
            --waiters_full_;
        }

        throw_if_stopped_locked_();

        queue_.push(std::move(item));
        approx_size_.store(queue_.size(), std::memory_order_release);
        const bool wake = waiters_empty_ > 0;

        lock.unlock();
        if (wake) {
            not_empty_.notify_one();
        }
    }

    T dequeue() {
        for (int spin = 0; spin < 128; ++spin) {
            if (approx_size_.load(std::memory_order_acquire) > 0 ||
                approx_stopped_.load(std::memory_order_acquire)) {
                break;
            }
            queue_cpu_pause();
        }

        std::unique_lock<std::mutex> lock(mutex_);

        if (!stopped_ && queue_.empty()) {
            ++waiters_empty_;
            not_empty_.wait(lock, [this]() {
                return stopped_ || !queue_.empty();
            });
            --waiters_empty_;
        }

        throw_if_stopped_locked_();

        T item = std::move(queue_.front());
        queue_.pop();
        approx_size_.store(queue_.size(), std::memory_order_release);
        const bool wake = waiters_full_ > 0;

        lock.unlock();
        if (wake) {
            not_full_.notify_one();
        }

        return item;
    }

    bool try_enqueue(const T& item) {
        std::unique_lock<std::mutex> lock(mutex_);

        throw_if_stopped_locked_();

        if (queue_.size() >= Capacity) {
            return false;
        }

        queue_.push(item);
        approx_size_.store(queue_.size(), std::memory_order_release);
        const bool wake = waiters_empty_ > 0;

        lock.unlock();
        if (wake) {
            not_empty_.notify_one();
        }

        return true;
    }

    bool try_enqueue(T&& item) {
        std::unique_lock<std::mutex> lock(mutex_);

        throw_if_stopped_locked_();

        if (queue_.size() >= Capacity) {
            return false;
        }

        queue_.push(std::move(item));
        approx_size_.store(queue_.size(), std::memory_order_release);
        const bool wake = waiters_empty_ > 0;

        lock.unlock();
        if (wake) {
            not_empty_.notify_one();
        }

        return true;
    }

    std::optional<T> try_dequeue() {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);

        if (!lock.owns_lock()) {
            return std::nullopt;
        }

        throw_if_stopped_locked_();

        if (queue_.empty()) {
            return std::nullopt;
        }

        T item = std::move(queue_.front());
        queue_.pop();
        approx_size_.store(queue_.size(), std::memory_order_release);
        const bool wake = waiters_full_ > 0;

        lock.unlock();
        if (wake) {
            not_full_.notify_one();
        }

        return item;
    }

    template<typename Rep, typename Period>
    bool try_enqueue_for(
        const T& item,
        const std::chrono::duration<Rep, Period>& timeout
    ) {
        std::unique_lock<std::mutex> lock(mutex_);

        if (!stopped_ && queue_.size() >= Capacity) {
            ++waiters_full_;
            const bool ready = not_full_.wait_for(lock, timeout, [this]() {
                return stopped_ || queue_.size() < Capacity;
            });
            --waiters_full_;
            if (!ready) {
                return false;
            }
        }

        throw_if_stopped_locked_();

        queue_.push(item);
        approx_size_.store(queue_.size(), std::memory_order_release);
        const bool wake = waiters_empty_ > 0;

        lock.unlock();
        if (wake) {
            not_empty_.notify_one();
        }

        return true;
    }

    template<typename Rep, typename Period>
    std::optional<T> try_dequeue_for(
        const std::chrono::duration<Rep, Period>& timeout
    ) {
        std::unique_lock<std::mutex> lock(mutex_);

        if (!stopped_ && queue_.empty()) {
            ++waiters_empty_;
            const bool ready = not_empty_.wait_for(lock, timeout, [this]() {
                return stopped_ || !queue_.empty();
            });
            --waiters_empty_;
            if (!ready) {
                return std::nullopt;
            }
        }

        throw_if_stopped_locked_();

        T item = std::move(queue_.front());
        queue_.pop();
        approx_size_.store(queue_.size(), std::memory_order_release);
        const bool wake = waiters_full_ > 0;

        lock.unlock();
        if (wake) {
            not_full_.notify_one();
        }

        return item;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

    bool empty() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.empty();
    }

    bool full() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size() >= Capacity;
    }

private:
    void throw_if_stopped_locked_() const {
        if (stopped_) {
            throw queue_stopped_t();
        }
    }

private:
    mutable std::mutex mutex_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    std::queue<T> queue_;
    size_t waiters_empty_ = 0;
    size_t waiters_full_ = 0;
    std::atomic<size_t> approx_size_{0};
    std::atomic<bool> approx_stopped_{false};
    bool stopped_ = false;
};

} // namespace DAYAN

#endif // DAYAN_THREAD_SAFE_QUEUE_H
