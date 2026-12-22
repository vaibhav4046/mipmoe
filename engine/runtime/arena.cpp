#include "arena.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#endif

#include <cstdio>

tier_arena::~tier_arena() {
    close();
}

bool tier_arena::open_host(placement_tier tier, uint64_t size) {
    close();
#ifdef _WIN32
    void * p = VirtualAlloc(nullptr, (size_t) size, MEM_RESERVE, PAGE_NOACCESS);
    if (p == nullptr) {
        std::fprintf(stderr, "VirtualAlloc reserve %llu MiB failed\n", (unsigned long long) (size >> 20));
        return false;
    }
    base_ = (uint8_t *) p;
#else
    void * p = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return false;
    }
    base_ = (uint8_t *) p;
#endif
    tier_      = tier;
    size_      = size;
    file_backed_ = false;
    return true;
}

bool tier_arena::open_file(placement_tier tier, uint64_t size, const std::string & path) {
    close();
#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "CreateFile %s failed\n", path.c_str());
        return false;
    }
    // sparse, so the file takes only the pages that are written
    DWORD n = 0;
    DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &n, nullptr);
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG) size;
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
        CloseHandle(h);
        return false;
    }
    HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READWRITE, (DWORD) (size >> 32), (DWORD) (size & 0xffffffffu), nullptr);
    if (m == nullptr) {
        CloseHandle(h);
        return false;
    }
    void * p = MapViewOfFile(m, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T) size);
    if (p == nullptr) {
        CloseHandle(m);
        CloseHandle(h);
        return false;
    }
    handle_ = m;
    base_   = (uint8_t *) p;
    // keep the file handle in the mapping handle's shadow: close it, the mapping keeps it alive
    CloseHandle(h);
#else
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        return false;
    }
    if (ftruncate(fd, (off_t) size) != 0) {
        ::close(fd);
        return false;
    }
    void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        return false;
    }
    base_ = (uint8_t *) p;
#endif
    tier_        = tier;
    size_        = size;
    path_        = path;
    file_backed_ = true;
    return true;
}

bool tier_arena::commit(uint64_t offset, uint64_t size) {
    if (base_ == nullptr || offset + size > size_) {
        return false;
    }
    if (file_backed_) {
        return true;
    }
#ifdef _WIN32
    return VirtualAlloc(base_ + offset, (size_t) size, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    return mprotect(base_ + offset, size, PROT_READ | PROT_WRITE) == 0;
#endif
}

void tier_arena::close() {    if (base_ == nullptr) {
        return;
    }
#ifdef _WIN32
    if (file_backed_) {
        UnmapViewOfFile(base_);
        if (handle_ != nullptr) {
            CloseHandle((HANDLE) handle_);
        }
    } else {
        VirtualFree(base_, 0, MEM_RELEASE);
    }
#else
    munmap(base_, size_);
#endif
    base_   = nullptr;
    handle_ = nullptr;
    size_   = 0;
}
