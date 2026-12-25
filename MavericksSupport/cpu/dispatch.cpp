#include "ggml-cpu.h"
#include <cpuid.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" ggml_backend_reg_t mavericks_cpu_sse2();
extern "C" ggml_backend_reg_t mavericks_cpu_ssse3();
extern "C" ggml_backend_reg_t mavericks_cpu_avx();
extern "C" ggml_backend_reg_t mavericks_cpu_f16c();
extern "C" ggml_backend_reg_t mavericks_cpu_avx2();

namespace {
enum Level { sse2, ssse3, avx, f16c, avx2 };

// Clang also enables SSE4 and POPCNT with -mavx. Check all prerequisites.
constexpr unsigned simd = bit_SSE3 | bit_SSSE3;
constexpr unsigned ymm = simd | bit_SSE41 | bit_SSE42 | bit_POPCNT | bit_XSAVE | bit_OSXSAVE | bit_AVX;
constexpr unsigned advanced = bit_AVX2 | bit_BMI2;

constexpr Level select_cpu(unsigned ecx, unsigned ebx7, unsigned xcr0) {
    if ((ecx & simd) != simd) return sse2;
    if ((ecx & ymm) != ymm || (xcr0 & 6) != 6) return ssse3;
    if (!(ecx & bit_F16C)) return avx;
    if (!(ecx & bit_FMA) || (ebx7 & advanced) != advanced) return f16c;
    return avx2;
}

static_assert(select_cpu(0, 0, 0) == sse2);
static_assert(select_cpu(ymm & ~bit_OSXSAVE, advanced, 6) == ssse3);
static_assert(select_cpu(ymm, advanced, 2) == ssse3);
static_assert(select_cpu(ymm, 0, 6) == avx);
static_assert(select_cpu(ymm | bit_F16C | bit_FMA, bit_AVX2, 6) == f16c);
static_assert(select_cpu(ymm | bit_F16C | bit_FMA, advanced, 6) == avx2);

// XGETBV itself requires OSXSAVE. XCR0 bits 1 and 2 enable XMM and YMM state.
__attribute__((target("xsave"))) unsigned xcr0() {
    return (unsigned) __builtin_ia32_xgetbv(0);
}

Level detect_cpu() {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return sse2;
    const unsigned features = c;
    const unsigned state = (features & ymm) == ymm ? xcr0() : 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) b = 0;
    return select_cpu(features, b, state);
}

ggml_backend_reg_t load_cpu() {
    static const char * const names[] = {"sse2", "ssse3", "avx", "f16c", "avx2"};
    Level level = detect_cpu();
    // The diagnostic override may lower the selected level, never raise it.
    if (const char * limit = std::getenv("GGML_MAVERICKS_CPU_MAX")) {
        unsigned i = 0;
        while (i <= avx2 && std::strcmp(limit, names[i])) ++i;
        if (i > avx2) std::fprintf(stderr, "Ignoring unknown GGML_MAVERICKS_CPU_MAX=%s\n", limit);
        if (i < level) level = static_cast<Level>(i);
        std::fprintf(stderr, "Mavericks CPU backend: %s\n", names[level]);
    }
    switch (level) {
        case avx2:  return mavericks_cpu_avx2();
        case f16c:  return mavericks_cpu_f16c();
        case avx:   return mavericks_cpu_avx();
        case ssse3: return mavericks_cpu_ssse3();
        case sse2:  return mavericks_cpu_sse2();
    }
    std::abort();
}
} // namespace

ggml_backend_reg_t ggml_backend_cpu_reg() {
    static ggml_backend_reg_t reg = load_cpu();
    return reg;
}
