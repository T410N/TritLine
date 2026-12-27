#include "trit_format.hpp"

#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace tritline {

void* aligned_alloc_128(size_t bytes) {
    if (bytes == 0) return nullptr;
    size_t padded = (bytes + TRIT_ALIGN - 1) / TRIT_ALIGN * TRIT_ALIGN;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, TRIT_ALIGN, padded) != 0) {
        throw std::bad_alloc();
    }
    std::memset(ptr, 0, padded);
    return ptr;
}

void aligned_free_128(void* ptr) {
    if (ptr) {
        std::free(ptr);
    }
}

TritFile::~TritFile() {
    if (mapped_ && mapped_ != MAP_FAILED) {
        munmap(mapped_, file_size_);
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
}

bool TritFile::load(const std::string& path) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        std::cerr << "[TritFile] Failed to open: " << path << "\n";
        return false;
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(TritHeader))) {
        std::cerr << "[TritFile] Invalid file size: " << path << "\n";
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    mapped_ = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped_ == MAP_FAILED) {
        std::cerr << "[TritFile] mmap failed for: " << path << "\n";
        mapped_ = nullptr;
        return false;
    }

    std::memcpy(&header_, mapped_, sizeof(TritHeader));
    if (std::memcmp(header_.magic, TRIT_MAGIC, 8) != 0) {
        std::cerr << "[TritFile] Bad magic in: " << path << "\n";
        return false;
    }
    if (header_.version != TRIT_VERSION_V2 && header_.version != TRIT_VERSION_V3) {
        std::cerr << "[TritFile] Unsupported version: " << header_.version << "\n";
        return false;
    }

    const uint64_t table_bytes = static_cast<uint64_t>(header_.num_tensors) * sizeof(TritTensorDesc);
    if (header_.table_offset + table_bytes > file_size_) {
        std::cerr << "[TritFile] Corrupt descriptor table bounds in: " << path << "\n";
        return false;
    }

    descs_.resize(header_.num_tensors);
    const uint8_t* base = static_cast<const uint8_t*>(mapped_);
    std::memcpy(
        descs_.data(),
        base + header_.table_offset,
        static_cast<size_t>(table_bytes));

    index_.clear();
    for (size_t i = 0; i < descs_.size(); ++i) {
        std::string name(descs_[i].name, strnlen(descs_[i].name, sizeof(descs_[i].name)));
        index_[name] = i;
    }
    return true;
}

bool TritFile::has_tensor(const std::string& name) const {
    return index_.find(name) != index_.end();
}

TensorView TritFile::get_tensor(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) {
        throw std::runtime_error("Missing tensor in .trit file: " + name);
    }
    const TritTensorDesc& d = descs_[it->second];
    const uint8_t* base = static_cast<const uint8_t*>(mapped_);
    TensorView view;
    view.desc = &d;
    view.data = base + d.data_offset;
    if (d.scale_bytes > 0) {
        view.scales = reinterpret_cast<const float*>(base + d.scale_offset);
        view.num_scales = static_cast<size_t>(d.scale_bytes) / sizeof(float);
    }
    return view;
}

void unpack_trits_4(const uint8_t* packed, int8_t* out, size_t rows, size_t cols) {
    const size_t packed_cols = (cols + 3) / 4;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* src = packed + r * packed_cols;
        int8_t* dst = out + r * cols;
        size_t c = 0;
        for (size_t b = 0; b < packed_cols; ++b) {
            uint8_t u = src[b];
            for (int j = 0; j < 4 && c < cols; ++j, ++c) {
                dst[c] = static_cast<int8_t>(((u >> (2 * j)) & 0x03) - 1);
            }
        }
    }
}

void unpack_trits_5(const uint8_t* packed, int8_t* out, size_t rows, size_t cols) {
    const size_t packed_cols = (cols + 4) / 5;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* src = packed + r * packed_cols;
        int8_t* dst = out + r * cols;
        size_t c = 0;
        for (size_t b = 0; b < packed_cols; ++b) {
            int rem = static_cast<int>(src[b]);
            for (int j = 0; j < 5 && c < cols; ++j, ++c) {
                dst[c] = static_cast<int8_t>((rem % 3) - 1);
                rem /= 3;
            }
        }
    }
}

}  // namespace tritline
