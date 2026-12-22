// Reads PLE rows on a worker thread ahead of the layers, so the main thread
// only waits when the read is not done yet.
#pragma once

#include "ple_reader.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

class ple_prefetcher {
public:
    explicit ple_prefetcher(ple_reader & reader);
    ~ple_prefetcher();

    ple_prefetcher(const ple_prefetcher &) = delete;
    ple_prefetcher & operator=(const ple_prefetcher &) = delete;

    // queues a row, never blocks
    void submit(uint64_t offset, size_t size);

    // waits for the oldest queued row and copies it to out
    bool get(void * out);

private:
    struct item {
        uint64_t offset = 0;
        size_t   size   = 0;
        bool     done   = false;
        bool     ok     = false;
        std::vector<uint8_t> data;
    };

    void run();

    ple_reader &          reader_;
    std::deque<item>      pending_; // submitted, not read yet
    std::deque<item>      done_;    // read, waiting for get
    std::mutex            mutex_;
    std::condition_variable cv_data_;
    std::thread           worker_;
    bool                  stop_ = false;
};
