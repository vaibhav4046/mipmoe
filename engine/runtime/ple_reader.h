// Streams small rows of the PLE table from NVMe with unbuffered reads, so the
// 11 GB table never enters the page cache.
#pragma once

#include <cstdint>
#include <string>

class ple_reader {
public:
    // one in-flight unbuffered read, owned by the reader until finish
    // the buffer and event are kept for reuse across reads
    struct request {
        void *   buf      = nullptr; // sector aligned staging buffer
        size_t   buf_size = 0;       // capacity
        size_t   read_size = 0;      // bytes of the current read
        size_t   size     = 0;
        uint64_t offset   = 0;
        uint64_t begin    = 0;
        void *   ov       = nullptr; // OVERLAPPED with its event

        request() = default;
        request(const request &) = delete;
        request & operator=(const request &) = delete;
        ~request();
    };

    explicit ple_reader(const std::string & path);
    ~ple_reader();

    ple_reader(const ple_reader &) = delete;
    ple_reader & operator=(const ple_reader &) = delete;

    bool valid() const { return handle_ != nullptr; }

    // reads size bytes at offset into out, which need not be aligned; the read
    // itself is sector aligned and unbuffered
    bool read(uint64_t offset, void * out, size_t size);

    // starts the read, returns immediately; finish waits for it and copies to out
    bool start(uint64_t offset, size_t size, request & req);
    bool finish(request & req, void * out);

private:
    void *   handle_ = nullptr; // HANDLE
    uint32_t sector_ = 512;
};
