#include "ple_reader.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _WIN32
ple_reader::ple_reader(const std::string & path) {
    DWORD sectors_per_cluster = 0;
    DWORD bytes_per_sector    = 512;
    DWORD n_free_clusters     = 0;
    DWORD n_total_clusters    = 0;
    char root[4] = { path[0], ':', '\\', 0 };
    if (GetDiskFreeSpaceA(root, &sectors_per_cluster, &bytes_per_sector, &n_free_clusters, &n_total_clusters)) {
        sector_ = bytes_per_sector;
    }
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "ple_reader: cannot open %s unbuffered\n", path.c_str());
        return;
    }
    handle_ = h;
}

ple_reader::~ple_reader() {
    if (handle_ != nullptr) {
        CloseHandle((HANDLE) handle_);
    }
}

bool ple_reader::read(uint64_t offset, void * out, size_t size) {
    if (handle_ == nullptr || size == 0) {
        return false;
    }
    const uint64_t sector = sector_;
    const uint64_t begin  = offset - offset % sector;
    const uint64_t end    = (offset + size + sector - 1) / sector * sector;
    const size_t   buf_size = (size_t) (end - begin);

    void * buf = _aligned_malloc(buf_size, sector);
    if (buf == nullptr) {
        return false;
    }
    HANDLE event = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    if (event == nullptr) {
        _aligned_free(buf);
        return false;
    }

    OVERLAPPED ov;
    std::memset(&ov, 0, sizeof(ov));
    ov.Offset     = (DWORD) (begin & 0xffffffffu);
    ov.OffsetHigh = (DWORD) (begin >> 32);
    ov.hEvent     = event;

    DWORD n_read = 0;
    BOOL ok = ReadFile((HANDLE) handle_, buf, (DWORD) buf_size, &n_read, &ov);
    if (!ok && GetLastError() == ERROR_IO_PENDING) {
        ok = GetOverlappedResult((HANDLE) handle_, &ov, &n_read, TRUE);
    }
    bool res = ok && n_read == buf_size;
    if (res) {
        std::memcpy(out, (const uint8_t *) buf + (offset - begin), size);
    } else {
        std::fprintf(stderr, "ple_reader: read failed at %llu size %llu (err %lu)\n",
                (unsigned long long) offset, (unsigned long long) size, GetLastError());
    }
    CloseHandle(event);
    _aligned_free(buf);
    return res;
}

bool ple_reader::start(uint64_t offset, size_t size, request & req) {
    if (handle_ == nullptr || size == 0) {
        return false;
    }
    const uint64_t sector = sector_;
    req.offset = offset;
    req.size   = size;
    req.begin  = offset - offset % sector;
    const size_t buf_size = (size_t) (((offset + size + sector - 1) / sector * sector) - req.begin);

    if (req.ov == nullptr) {
        req.ov = calloc(1, sizeof(OVERLAPPED));
        if (req.ov == nullptr) {
            return false;
        }
        ((OVERLAPPED *) req.ov)->hEvent = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (((OVERLAPPED *) req.ov)->hEvent == nullptr) {
            free(req.ov);
            req.ov = nullptr;
            return false;
        }
    }
    if (req.buf_size < buf_size) {
        _aligned_free(req.buf);
        req.buf = _aligned_malloc(buf_size, sector);
        if (req.buf == nullptr) {
            req.buf_size = 0;
            return false;
        }
        req.buf_size = buf_size;
    }
    req.read_size = buf_size;

    OVERLAPPED * ov = (OVERLAPPED *) req.ov;
    const HANDLE event = ov->hEvent;
    std::memset(ov, 0, sizeof(OVERLAPPED));
    ov->hEvent     = event;
    ov->Offset     = (DWORD) (req.begin & 0xffffffffu);
    ov->OffsetHigh = (DWORD) (req.begin >> 32);

    DWORD n_read = 0;
    const BOOL ok = ReadFile((HANDLE) handle_, req.buf, (DWORD) buf_size, &n_read, ov);
    return ok || GetLastError() == ERROR_IO_PENDING;
}

bool ple_reader::finish(request & req, void * out) {
    if (req.ov == nullptr) {
        return false;
    }
    OVERLAPPED * ov = (OVERLAPPED *) req.ov;
    DWORD n_read = 0;
    const BOOL ok = GetOverlappedResult((HANDLE) handle_, ov, &n_read, TRUE);
    const bool res = ok && n_read == req.read_size;
    if (res) {
        std::memcpy(out, (const uint8_t *) req.buf + (req.offset - req.begin), req.size);
    }
    return res;
}

ple_reader::request::~request() {
    if (ov != nullptr) {
        OVERLAPPED * o = (OVERLAPPED *) ov;
        if (o->hEvent != nullptr) {
            CloseHandle(o->hEvent);
        }
        free(ov);
    }
    _aligned_free(buf);
}
#else
ple_reader::ple_reader(const std::string & path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        return;
    }
    handle_ = (void *) (intptr_t) fd;
}

ple_reader::~ple_reader() {
    if (handle_ != nullptr) {
        ::close((int) (intptr_t) handle_);
    }
}

bool ple_reader::read(uint64_t offset, void * out, size_t size) {
    if (handle_ == nullptr || size == 0) {
        return false;
    }
    void * buf = nullptr;
    const size_t buf_size = (offset % sector_ == 0) ? size : size + sector_;
    if (posix_memalign(&buf, sector_, buf_size) != 0) {
        return false;
    }
    const off_t begin = (off_t) (offset - offset % sector_);
    ssize_t n = pread((int) (intptr_t) handle_, buf, buf_size, begin);
    bool res = n == (ssize_t) buf_size;
    if (res) {
        std::memcpy(out, (const uint8_t *) buf + (offset - begin), size);
    }
    free(buf);
    return res;
}

bool ple_reader::start(uint64_t offset, size_t size, request & req) {
    req.offset = offset;
    req.size   = size;
    req.buf    = malloc(size);
    req.buf_size = size;
    return req.buf != nullptr;
}

bool ple_reader::finish(request & req, void * out) {
    const bool res = req.buf != nullptr && read(req.offset, out, req.size);
    return res;
}

ple_reader::request::~request() {
    free(buf);
}
#endif
