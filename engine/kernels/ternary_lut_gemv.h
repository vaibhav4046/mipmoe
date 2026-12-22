// Packed 1.58-bit ternary GEMV: weights in {-1,0,+1}, 2-bit codes in memory, no BF16/FP16 unpack.
//
// Layout (K a multiple of 128): each 128-weight block is 32 bytes. Byte j holds the weights
// at block offsets j, 32+j, 64+j, 96+j in bit pairs 0,2,4,6; code = w + 1 (0:-1, 1:0, 2:+1).
// One scale per row. Activations are int8 in [-127,127] with one float scale per token.
// y[n] = (float)dot_int32(row n, x) * (row_scale[n] * x_scale)
//
// The storage cost is 2.0 bits/weight (+ 32 bit row scale), not the 1.585 bit entropy floor.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

struct TernaryMatrix {
    int n = 0, k = 0;
    size_t row_bytes = 0;            // k / 4
    std::vector<uint8_t> packed;     // n * row_bytes
    std::vector<float> scale;        // n
};

constexpr int TERNARY_BLOCK = 128;

void ternary_pack(const int8_t * w, int n, int k, const float * scale, TernaryMatrix & out);
void ternary_quantize_act(const float * x, int k, int8_t * q, float * scale);

// integer dot products, exact; y_int has n entries
void ternary_gemv_ref_int(const int8_t * w, int n, int k, const int8_t * x, int32_t * y_int);   // scalar, unpacked weights
void ternary_gemv_lut_int(const TernaryMatrix & m, const int8_t * x, int32_t * y_int);          // AVX2 vpshufb LUT + vpsignb
void ternary_gemv_sub_int(const TernaryMatrix & m, const int8_t * x, int32_t * y_int);          // AVX2 code-1 arithmetic decode
uint64_t ternary_stream_sum(const TernaryMatrix & m);                                           // read-only byte-sum ceiling
void ternary_finish(const int32_t * y_int, const float * scale, float xs, int n, float * y);
