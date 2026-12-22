#include "ple_prefetcher.h"

#include <cstring>

ple_prefetcher::ple_prefetcher(ple_reader & reader) : reader_(reader) {
    worker_ = std::thread([this] { run(); });
}

ple_prefetcher::~ple_prefetcher() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_data_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void ple_prefetcher::submit(uint64_t offset, size_t size) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_) {
        return;
    }
    item it;
    it.offset = offset;
    it.size   = size;
    it.data.resize(size);
    pending_.push_back(std::move(it));
    cv_data_.notify_one();
}

bool ple_prefetcher::get(void * out) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_data_.wait(lock, [&] { return stop_ || !done_.empty(); });
    if (done_.empty()) {
        return false;
    }
    item & it = done_.front();
    const bool ok = it.ok;
    if (ok) {
        std::memcpy(out, it.data.data(), it.size);
    }
    done_.pop_front();
    return ok;
}

void ple_prefetcher::run() {
    for (;;) {
        item cur;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_data_.wait(lock, [&] { return stop_ || !pending_.empty(); });
            if (pending_.empty()) {
                if (stop_) {
                    return;
                }
                continue;
            }
            cur = std::move(pending_.front());
            pending_.pop_front();
        }
        cur.ok = reader_.read(cur.offset, cur.data.data(), cur.size);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_.push_back(std::move(cur));
        }
        cv_data_.notify_all();
    }
}
