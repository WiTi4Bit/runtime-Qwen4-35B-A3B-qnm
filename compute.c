/*
 * Dikembangkan oleh Tim Riset Independent Rekayasa AI Pokdartik
 * Hak Cipta POKDARTIK 2026, witiai@pokdartik.or.id
 * Lisensi: Creative Commons Attribution-NonCommercial 4.0
 * International (CC BY-NC 4.0) -- lihat
 * https://creativecommons.org/licenses/by-nc/4.0/
 * Tidak untuk komersil: dilarang menjual / menggunakan untuk
 * tujuan komersial tanpa izin tertulis pemegang hak cipta.
 */
/*
 * compute.c - Ruang Komputasi Quantum QNM (kernel INT4/INT8 CPU).
 * =====================================================================
 * Kecerdasan model hidup di proses komputasi tensornya; runtime
 * lama memanggil kernel yang tersebar di dalam qnm_runtime.c.
 * Berkas ini memisahkan *ruang komputasi* itu menjadi satu modul
 * mandiri: sebuah QcSpace memegang buffer aktivasi terkuantisasi
 * (INT8/INT16 + skala per blok 32) dan dispatch kernelnya sendiri
 * (skalar referensi vs AVX2 berdasarkan deteksi CPU), sehingga
 * komputasi QNM dapat dipakai, diuji, dan di-benchmark tanpa
 * menyentuh logika chat/runtime.
 *
 * Pola yang didukung hanya pola QNM kanonik hasil Pemilahan
 * kandidat skala dengan MSE terkecil per blok (qnm_quant.c):
 *   INT4: [f16 scale][16B nibble terblok]  v=(code-8)*scale
 *   INT8: [f16 scale][32B int8]            v=int8*scale
 *
 * Build standalone (uji kebenaran + benchmark skalar vs AVX2):
 *   gcc -O3 -std=c11 -D_GNU_SOURCE -DCOMPUTE_STANDALONE_MAIN \
 *       -o compute_test compute.c -lm
 * Build sebagai pustaka untuk runtime:
 *   gcc -O3 -std=c11 -D_GNU_SOURCE -c compute.c -o compute.o
 * =====================================================================
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <time.h>

#include "compute.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
#include <cpuid.h>
#include <immintrin.h>
#define QC_X86_GCC 1
#define QC_AVX2_TARGET __attribute__((target("avx2,fma,f16c")))
#elif defined(_M_X64) || defined(_M_IX86)
#include <intrin.h>
#ifdef __AVX2__
#define QC_X86_MSVC 1
#define QC_AVX2_TARGET
#endif
#endif

/* ------------------------------------------------------------------ */
/* utilitas                                                            */
/* ------------------------------------------------------------------ */

static void *qc_xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "compute: oom %zu\n", n); exit(1); }
    return p;
}

static float qc_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; e--; }
            mant &= 0x3FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float qc_block_scale(const uint8_t *p) {
    uint16_t h = (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
    return qc_f16_to_f32(h);
}

static inline long qc_lround(float x) {
    return (long)(x + (x >= 0.0f ? 0.5f : -0.5f));
}

/* ------------------------------------------------------------------ */
/* ruang komputasi                                                     */
/* ------------------------------------------------------------------ */

static int qc_detect_avx2(void) {
#if QC_X86_GCC
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    if (!(ecx & bit_AVX) || !(ecx & bit_OSXSAVE)) return 0;
    unsigned int a7, b7, c7, d7;
    if (!__get_cpuid_count(7, 0, &a7, &b7, &c7, &d7)) return 0;
    return (b7 & bit_AVX2) != 0;
#elif QC_X86_MSVC
    int info[4] = {0};
    __cpuid(info, 1);
    if (!(info[2] & (1 << 28))) return 0;
    int info7[4] = {0};
    __cpuidex(info7, 7, 0);
    return (info7[1] & (1 << 5)) != 0;
#else
    return 0;
#endif
}

size_t qc_system_ram_bytes(void) {
#if defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return (size_t)st.ullTotalPhys;
    return 0;
#elif defined(__linux__)
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[128];
        size_t kb = 0;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "MemTotal: %zu", &kb) == 1) break;
            kb = 0;
        }
        fclose(f);
        if (kb) return kb * 1024;
    }
    return 0;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long psz = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psz > 0) return (size_t)pages * (size_t)psz;
    return 0;
#endif
}

/* --- cap resident (working set) ----------------------------------- */
#define QC_MAX_RANGES 8
typedef struct { const void *base; size_t size; } QcRange;
static QcRange g_qc_ranges[QC_MAX_RANGES];
static size_t g_qc_ranges_n = 0;
static size_t g_qc_resident_cap = 0;
#if defined(_WIN32)
static int g_qc_ws_hardcap_ok = 0;
#endif

void qc_register_mmap_range(const void *base, size_t size) {
    if (!base || !size) return;
    for (size_t i = 0; i < g_qc_ranges_n; i++) {
        if (g_qc_ranges[i].base == base) {
            if (size > g_qc_ranges[i].size) g_qc_ranges[i].size = size;
            return;
        }
    }
    if (g_qc_ranges_n < QC_MAX_RANGES) {
        g_qc_ranges[g_qc_ranges_n].base = base;
        g_qc_ranges[g_qc_ranges_n].size = size;
        g_qc_ranges_n++;
    }
}

void qc_resident_cap(size_t cap_bytes) {
    g_qc_resident_cap = cap_bytes;
#if defined(_WIN32)
    g_qc_ws_hardcap_ok = 0;
    if (cap_bytes) {
        /* Hard max working set: OS membatasi resident proses
         * (termasuk halaman berkas mmap) sampai cap_bytes,
         * halaman terlama keluar lebih dulu. Minimum working
         * set dipertahankan dari nilai berjalan (mn=0 ditolak
         * Windows dengan ERROR_INVALID_PARAMETER); cap
         * dibulatkan turun ke kelipatan ukuran halaman.
         * Bila gagal (privilege), qc_trim_resident() fallback
         * ke trim paksa working set per panggilan. */
        {
            SYSTEM_INFO si;
            SIZE_T mn = 0, mxcur = 0, cap = cap_bytes;
            DWORD fl = 0;
            GetSystemInfo(&si);
            if (si.dwPageSize) cap -= cap % si.dwPageSize;
            if (GetProcessWorkingSetSizeEx(GetCurrentProcess(),
                                           &mn, &mxcur, &fl)) {
                if (mn > cap) mn = cap;
                if (SetProcessWorkingSetSizeEx(GetCurrentProcess(), mn, cap,
                                               QUOTA_LIMITS_HARDWS_MAX_ENABLE))
                    g_qc_ws_hardcap_ok = 1;
            }
        }
    }
#endif
}

size_t qc_resident_cap_bytes(void) { return g_qc_resident_cap; }

void qc_trim_resident(void) {
    if (!g_qc_resident_cap) return;
#if defined(_WIN32)
    if (!g_qc_ws_hardcap_ok)
        SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
    /* hard cap aktif: OS sudah menahan working set; tidak perlu trim */
#else
    for (size_t i = 0; i < g_qc_ranges_n; i++) {
#if defined(MADV_PAGEOUT)
        madvise((void *)g_qc_ranges[i].base, g_qc_ranges[i].size, MADV_PAGEOUT);
#elif defined(MADV_DONTNEED)
        madvise((void *)g_qc_ranges[i].base, g_qc_ranges[i].size, MADV_DONTNEED);
#endif
    }
#endif
}

QcSpace *qc_space_new_for_model(uint64_t active_params, size_t max_elems) {
    QcSpace *sp = (QcSpace *)qc_xmalloc(sizeof(QcSpace));
    memset(sp, 0, sizeof(*sp));
    size_t nb = (max_elems + 31) / 32;
    if (nb == 0) nb = 1;
    sp->cap_blocks = nb;
    sp->act_q16 = (int16_t *)qc_xmalloc(nb * 32 * sizeof(int16_t));
    sp->act_q8 = (int8_t *)qc_xmalloc(nb * 32 * sizeof(int8_t));
    sp->act_scale16 = (float *)qc_xmalloc(nb * sizeof(float));
    sp->act_scale8 = (float *)qc_xmalloc(nb * sizeof(float));
    sp->has_avx2 = qc_detect_avx2();
    sp->force_scalar = 0;
    sp->active_params = active_params;
    return sp;
}

QcSpace *qc_space_new(size_t max_elems) {
    return qc_space_new_for_model(0, max_elems);
}

void qc_space_free(QcSpace *sp) {
    if (!sp) return;
    free(sp->act_q16);
    free(sp->act_q8);
    free(sp->act_scale16);
    free(sp->act_scale8);
    free(sp);
}

int qc_has_avx2(const QcSpace *sp) { return sp && sp->has_avx2 && !sp->force_scalar; }

/* ------------------------------------------------------------------ */
/* kuantisasi aktivasi (per blok 32)                                   */
/* ------------------------------------------------------------------ */

#if QC_X86_GCC || QC_X86_MSVC
QC_AVX2_TARGET static void qc_quantize_q16_avx2(const float *x, int16_t *q16, float *scale, size_t n);
QC_AVX2_TARGET static void qc_quantize_q8_avx2(const float *x, int8_t *q8, float *scale, size_t n);
static int qc_avx2_cached(void) {
    static int v = -1;
    if (v < 0) v = qc_detect_avx2();
    return v;
}
#endif

void qc_quantize_q8(const float *x, int8_t *q8, float *scale, size_t n) {
#if QC_X86_GCC || QC_X86_MSVC
    if (qc_avx2_cached()) { qc_quantize_q8_avx2(x, q8, scale, n); return; }
#endif
    size_t nb = n / 32;
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * 32;
        float mx = 0.0f;
        for (int i = 0; i < 32; i++) { float a = fabsf(xp[i]); if (a > mx) mx = a; }
        float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        scale[b] = mx > 0.0f ? mx / 127.0f : 0.0f;
        int8_t *qp = q8 + b * 32;
        for (int i = 0; i < 32; i++) {
            long v = qc_lround(xp[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qp[i] = (int8_t)v;
        }
    }
}

#if QC_X86_GCC || QC_X86_MSVC
/* Kuantisasi aktivasi AVX2: hasil identik dengan jalur skalar
 * (pembulatan half-away via floor(|x|+0.5), clamp simetris). */
QC_AVX2_TARGET
static void qc_quantize_q16_avx2(const float *x, int16_t *q16, float *scale, size_t n) {
    size_t nb = n / 32;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 signmask = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
    const __m256 half = _mm256_set1_ps(0.5f);
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * 32;
        __m256 v0 = _mm256_loadu_ps(xp + 0);
        __m256 v1 = _mm256_loadu_ps(xp + 8);
        __m256 v2 = _mm256_loadu_ps(xp + 16);
        __m256 v3 = _mm256_loadu_ps(xp + 24);
        __m256 a0 = _mm256_and_ps(v0, absmask), a1 = _mm256_and_ps(v1, absmask);
        __m256 a2 = _mm256_and_ps(v2, absmask), a3 = _mm256_and_ps(v3, absmask);
        __m256 m = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        __m128 low = _mm256_castps256_ps128(m);
        __m128 hi = _mm256_extractf128_ps(m, 1);
        __m128 m2 = _mm_max_ps(low, hi);
        m2 = _mm_max_ps(m2, _mm_shuffle_ps(m2, m2, _MM_SHUFFLE(1, 0, 3, 2)));
        m2 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, _MM_SHUFFLE(0, 0, 0, 1)));
        float mx = _mm_cvtss_f32(m2);
        int16_t *qp = q16 + b * 32;
        if (mx == 0.0f) {
            scale[b] = 0.0f;
            memset(qp, 0, 32 * sizeof(int16_t));
            continue;
        }
        float inv = 32767.0f / mx;
        scale[b] = mx / 32767.0f;
        __m256 vinv = _mm256_set1_ps(inv);
        __m256i lim = _mm256_set1_epi32(32767);
        __m256i nlim = _mm256_set1_epi32(-32767);
        __m256 vs[4] = { v0, v1, v2, v3 };
        for (int k = 0; k < 4; k++) {
            __m256 sc = _mm256_mul_ps(vs[k], vinv);
            __m256 ab = _mm256_and_ps(sc, absmask);
            __m256 f = _mm256_floor_ps(_mm256_add_ps(ab, half));
            f = _mm256_or_ps(f, _mm256_and_ps(sc, signmask));
            __m256i iv = _mm256_cvttps_epi32(f);
            iv = _mm256_max_epi32(nlim, _mm256_min_epi32(lim, iv));
            int32_t tmp[8];
            _mm256_storeu_si256((__m256i *)tmp, iv);
            for (int i = 0; i < 8; i++) qp[k * 8 + i] = (int16_t)tmp[i];
        }
    }
}

QC_AVX2_TARGET
static void qc_quantize_q8_avx2(const float *x, int8_t *q8, float *scale, size_t n) {
    size_t nb = n / 32;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 signmask = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
    const __m256 half = _mm256_set1_ps(0.5f);
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * 32;
        __m256 v0 = _mm256_loadu_ps(xp + 0);
        __m256 v1 = _mm256_loadu_ps(xp + 8);
        __m256 v2 = _mm256_loadu_ps(xp + 16);
        __m256 v3 = _mm256_loadu_ps(xp + 24);
        __m256 a0 = _mm256_and_ps(v0, absmask), a1 = _mm256_and_ps(v1, absmask);
        __m256 a2 = _mm256_and_ps(v2, absmask), a3 = _mm256_and_ps(v3, absmask);
        __m256 m = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        __m128 low = _mm256_castps256_ps128(m);
        __m128 hi = _mm256_extractf128_ps(m, 1);
        __m128 m2 = _mm_max_ps(low, hi);
        m2 = _mm_max_ps(m2, _mm_shuffle_ps(m2, m2, _MM_SHUFFLE(1, 0, 3, 2)));
        m2 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, _MM_SHUFFLE(0, 0, 0, 1)));
        float mx = _mm_cvtss_f32(m2);
        int8_t *qp = q8 + b * 32;
        if (mx == 0.0f) {
            scale[b] = 0.0f;
            memset(qp, 0, 32);
            continue;
        }
        float inv = 127.0f / mx;
        scale[b] = mx / 127.0f;
        __m256 vinv = _mm256_set1_ps(inv);
        __m256i lim = _mm256_set1_epi32(127);
        __m256i nlim = _mm256_set1_epi32(-127);
        __m256 vs[4] = { v0, v1, v2, v3 };
        for (int k = 0; k < 4; k++) {
            __m256 sc = _mm256_mul_ps(vs[k], vinv);
            __m256 ab = _mm256_and_ps(sc, absmask);
            __m256 f = _mm256_floor_ps(_mm256_add_ps(ab, half));
            f = _mm256_or_ps(f, _mm256_and_ps(sc, signmask));
            __m256i iv = _mm256_cvttps_epi32(f);
            iv = _mm256_max_epi32(nlim, _mm256_min_epi32(lim, iv));
            int32_t tmp[8];
            _mm256_storeu_si256((__m256i *)tmp, iv);
            for (int i = 0; i < 8; i++) qp[k * 8 + i] = (int8_t)tmp[i];
        }
    }
}
#endif

void qc_quantize_q16(const float *x, int16_t *q16, float *scale, size_t n) {
#if QC_X86_GCC || QC_X86_MSVC
    if (qc_avx2_cached()) { qc_quantize_q16_avx2(x, q16, scale, n); return; }
#endif
    size_t nb = n / 32;
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * 32;
        float mx = 0.0f;
        for (int i = 0; i < 32; i++) { float a = fabsf(xp[i]); if (a > mx) mx = a; }
        float id = mx > 0.0f ? 32767.0f / mx : 0.0f;
        scale[b] = mx > 0.0f ? mx / 32767.0f : 0.0f;
        int16_t *qp = q16 + b * 32;
        for (int i = 0; i < 32; i++) {
            long v = qc_lround(xp[i] * id);
            if (v > 32767) v = 32767;
            if (v < -32767) v = -32767;
            qp[i] = (int16_t)v;
        }
    }
}

/* ------------------------------------------------------------------ */
/* jalur skalar (referensi kebenaran; selalu tersedia)                 */
/* ------------------------------------------------------------------ */

static void qc_dequant_q4_scalar(const uint8_t *p, float *out, size_t n_blok) {
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * 18;
        float s = qc_block_scale(bp);
        float *o = out + b * 32;
        for (int j = 0; j < 16; j++) {
            o[j] = ((float)(bp[2 + j] & 0x0Fu) - 8.0f) * s;
            o[j + 16] = ((float)(bp[2 + j] >> 4) - 8.0f) * s;
        }
    }
}

static void qc_dequant_q8_scalar(const uint8_t *p, float *out, size_t n_blok) {
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * 34;
        float s = qc_block_scale(bp);
        float *o = out + b * 32;
        for (int i = 0; i < 32; i++) o[i] = (float)(int8_t)bp[2 + i] * s;
    }
}

static float qc_dot_q4_f32_scalar(const uint8_t *p, const float *x, size_t n_blok) {
    float acc = 0.0f;
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * 18;
        float s = qc_block_scale(bp);
        const float *xp = x + b * 32;
        float blk = 0.0f;
        for (int j = 0; j < 16; j++) {
            blk += ((float)(bp[2 + j] & 0x0Fu) - 8.0f) * xp[j];
            blk += ((float)(bp[2 + j] >> 4) - 8.0f) * xp[j + 16];
        }
        acc += blk * s;
    }
    return acc;
}

static float qc_dot_q8_f32_scalar(const uint8_t *p, const float *x, size_t n_blok) {
    float acc = 0.0f;
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * 34;
        float s = qc_block_scale(bp);
        const float *xp = x + b * 32;
        float blk = 0.0f;
        for (int i = 0; i < 32; i++) blk += (float)(int8_t)bp[2 + i] * xp[i];
        acc += blk * s;
    }
    return acc;
}

static float qc_dot_q4_q16_scalar(const uint8_t *p, const int16_t *q16,
                                  const float *scale, size_t n_blok) {
    float acc = 0.0f;
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * 18;
        float sw = qc_block_scale(bp);
        const int16_t *q = q16 + b * 32;
        int64_t sum = 0;
        for (int j = 0; j < 16; j++) {
            sum += (int64_t)((int)(bp[2 + j] & 0x0Fu) - 8) * q[j];
            sum += (int64_t)((int)(bp[2 + j] >> 4) - 8) * q[j + 16];
        }
        acc += sw * scale[b] * (float)sum;
    }
    return acc;
}

static float qc_dot_q4_q8_scalar(const uint8_t *p, const int8_t *q8,
                                 const float *scale, size_t n_blok) {
    float acc = 0.0f;
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * 18;
        float sw = qc_block_scale(bp);
        const int8_t *q = q8 + b * 32;
        int sum = 0;
        for (int j = 0; j < 16; j++) {
            sum += ((int)(bp[2 + j] & 0x0Fu) - 8) * (int)q[j];
            sum += ((int)(bp[2 + j] >> 4) - 8) * (int)q[j + 16];
        }
        acc += sw * scale[b] * (float)sum;
    }
    return acc;
}

/* ------------------------------------------------------------------ */
/* jalur AVX2 (hanya x86 GCC/Clang/MSVC ber-AVX2 dikompilasi)          */
/* ------------------------------------------------------------------ */

#if QC_X86_GCC || QC_X86_MSVC

QC_AVX2_TARGET
static inline __m256i qc_blk_q4_q16(const uint8_t *p, const int16_t *xp) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i off = _mm_set1_epi8(8);
    __m128i v = _mm_loadu_si128((const __m128i *)(p + 2));
    __m128i lo = _mm_and_si128(v, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
    __m256i w0 = _mm256_cvtepi8_epi16(_mm_sub_epi8(lo, off));
    __m256i w1 = _mm256_cvtepi8_epi16(_mm_sub_epi8(hi, off));
    __m256i x0 = _mm256_loadu_si256((const __m256i *)(xp + 0));
    __m256i x1 = _mm256_loadu_si256((const __m256i *)(xp + 16));
    return _mm256_add_epi32(_mm256_madd_epi16(w0, x0), _mm256_madd_epi16(w1, x1));
}

QC_AVX2_TARGET
static inline __m256i qc_blk_q4_q8(const uint8_t *p, const int8_t *xp) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i off = _mm_set1_epi8(8);
    __m128i v = _mm_loadu_si128((const __m128i *)(p + 2));
    __m128i lo = _mm_and_si128(v, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
    __m128i w0 = _mm_sub_epi8(lo, off);
    __m128i w1 = _mm_sub_epi8(hi, off);
    __m256i wv = _mm256_set_m128i(w1, w0);
    __m256i qv = _mm256_loadu_si256((const __m256i *)xp);
    __m256i aw = _mm256_sign_epi8(wv, wv);
    __m256i sq = _mm256_sign_epi8(qv, wv);
    __m256i p16 = _mm256_maddubs_epi16(aw, sq);
    return _mm256_madd_epi16(_mm256_set1_epi16(1), p16);
}

QC_AVX2_TARGET
static inline float qc_hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

QC_AVX2_TARGET
static float qc_dot_q4_q16_avx2(const uint8_t *p, const int16_t *q16,
                                const float *scale, size_t n_blok) {
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * 18;
        __m256i d = qc_blk_q4_q16(bp, q16 + b * 32);
        float sc = qc_block_scale(bp) * scale[b];
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(sc), acc);
    }
    return qc_hsum256(acc);
}

QC_AVX2_TARGET
static float qc_dot_q4_q8_avx2(const uint8_t *p, const int8_t *q8,
                               const float *scale, size_t n_blok) {
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * 18;
        __m256i d = qc_blk_q4_q8(bp, q8 + b * 32);
        float sc = qc_block_scale(bp) * scale[b];
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(sc), acc);
    }
    return qc_hsum256(acc);
}

QC_AVX2_TARGET
static float qc_dot_q4_f32_avx2(const uint8_t *p, const float *x, size_t n_blok) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i off = _mm_set1_epi8(8);
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * 18;
        __m256 scale = _mm256_set1_ps(qc_block_scale(bp));
        __m128i v = _mm_loadu_si128((const __m128i *)(bp + 2));
        __m128i lo = _mm_and_si128(v, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        __m128i w0 = _mm_sub_epi8(lo, off);
        __m128i w1 = _mm_sub_epi8(hi, off);
        const float *xp = x + b * 32;
        __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0)), scale);
        __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0, 8))), scale);
        __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1)), scale);
        __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w1, 8))), scale);
        acc = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp + 0), acc);
        acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp + 8), acc);
        acc = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp + 16), acc);
        acc = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp + 24), acc);
    }
    return qc_hsum256(acc);
}

QC_AVX2_TARGET
static float qc_dot_q8_f32_avx2(const uint8_t *p, const float *x, size_t n_blok) {
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * 34;
        __m256 scale = _mm256_set1_ps(qc_block_scale(bp));
        const float *xp = x + b * 32;
        __m128i v0 = _mm_loadu_si128((const __m128i *)(bp + 2));
        __m128i v1 = _mm_loadu_si128((const __m128i *)(bp + 18));
        __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0)), scale);
        __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8))), scale);
        __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1)), scale);
        __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8))), scale);
        acc = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp + 0), acc);
        acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp + 8), acc);
        acc = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp + 16), acc);
        acc = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp + 24), acc);
    }
    return qc_hsum256(acc);
}

QC_AVX2_TARGET
static void qc_dequant_q4_avx2(const uint8_t *p, float *out, size_t n_blok) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i off = _mm_set1_epi8(8);
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * 18;
        __m256 scale = _mm256_set1_ps(qc_block_scale(bp));
        __m128i v = _mm_loadu_si128((const __m128i *)(bp + 2));
        __m128i lo = _mm_and_si128(v, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        __m128i w0 = _mm_sub_epi8(lo, off);
        __m128i w1 = _mm_sub_epi8(hi, off);
        float *o = out + b * 32;
        _mm256_storeu_ps(o + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0)), scale));
        _mm256_storeu_ps(o + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0, 8))), scale));
        _mm256_storeu_ps(o + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1)), scale));
        _mm256_storeu_ps(o + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w1, 8))), scale));
    }
}

QC_AVX2_TARGET
static void qc_dequant_q8_avx2(const uint8_t *p, float *out, size_t n_blok) {
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * 34;
        __m256 scale = _mm256_set1_ps(qc_block_scale(bp));
        __m128i v0 = _mm_loadu_si128((const __m128i *)(bp + 2));
        __m128i v1 = _mm_loadu_si128((const __m128i *)(bp + 18));
        float *o = out + b * 32;
        _mm256_storeu_ps(o + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0)), scale));
        _mm256_storeu_ps(o + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8))), scale));
        _mm256_storeu_ps(o + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1)), scale));
        _mm256_storeu_ps(o + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8))), scale));
    }
}

#endif /* QC_X86_GCC || QC_X86_MSVC */

/* ------------------------------------------------------------------ */
/* dispatch publik                                                     */
/* ------------------------------------------------------------------ */

void qc_dequant_q4(const QcSpace *sp, const uint8_t *p, float *out, size_t n_blok) {
#if QC_X86_GCC || QC_X86_MSVC
    if (qc_has_avx2(sp)) { qc_dequant_q4_avx2(p, out, n_blok); return; }
#endif
    qc_dequant_q4_scalar(p, out, n_blok);
}

void qc_dequant_q8(const QcSpace *sp, const uint8_t *p, float *out, size_t n_blok) {
#if QC_X86_GCC || QC_X86_MSVC
    if (qc_has_avx2(sp)) { qc_dequant_q8_avx2(p, out, n_blok); return; }
#endif
    qc_dequant_q8_scalar(p, out, n_blok);
}

float qc_dot_q4_f32(const QcSpace *sp, const uint8_t *q4m, const float *x, size_t n_blok) {
#if QC_X86_GCC || QC_X86_MSVC
    if (qc_has_avx2(sp)) return qc_dot_q4_f32_avx2(q4m, x, n_blok);
#endif
    return qc_dot_q4_f32_scalar(q4m, x, n_blok);
}

float qc_dot_q8_f32(const QcSpace *sp, const uint8_t *q8m, const float *x, size_t n_blok) {
#if QC_X86_GCC || QC_X86_MSVC
    if (qc_has_avx2(sp)) return qc_dot_q8_f32_avx2(q8m, x, n_blok);
#endif
    return qc_dot_q8_f32_scalar(q8m, x, n_blok);
}

float qc_dot_q4_q16(const QcSpace *sp, const uint8_t *q4m, const int16_t *q16,
                    const float *scale, size_t n_blok) {
#if QC_X86_GCC || QC_X86_MSVC
    if (qc_has_avx2(sp)) return qc_dot_q4_q16_avx2(q4m, q16, scale, n_blok);
#endif
    return qc_dot_q4_q16_scalar(q4m, q16, scale, n_blok);
}

float qc_dot_q4_q8(const QcSpace *sp, const uint8_t *q4m, const int8_t *q8,
                   const float *scale, size_t n_blok) {
#if QC_X86_GCC || QC_X86_MSVC
    if (qc_has_avx2(sp)) return qc_dot_q4_q8_avx2(q4m, q8, scale, n_blok);
#endif
    return qc_dot_q4_q8_scalar(q4m, q8, scale, n_blok);
}

void qc_matvec_q4(const QcSpace *sp, const uint8_t *mat, const float *x,
                  float *y, uint32_t rows, uint32_t cols) {
    size_t n_blok = cols / 32;
    if (n_blok > sp->cap_blocks) {
        /* Aktivasi tidak muat di ruang ini: jalan aman per baris */
        size_t row_bytes = n_blok * 18;
        for (uint32_t r = 0; r < rows; r++)
            y[r] = qc_dot_q4_f32(sp, mat + (size_t)r * row_bytes, x, n_blok);
        return;
    }
    qc_quantize_q16(x, sp->act_q16, sp->act_scale16, (size_t)n_blok * 32);
    size_t row_bytes = n_blok * 18;
    for (uint32_t r = 0; r < rows; r++)
        y[r] = qc_dot_q4_q16(sp, mat + (size_t)r * row_bytes,
                             sp->act_q16, sp->act_scale16, n_blok);
}

void qc_matvec_q8(const QcSpace *sp, const uint8_t *mat, const float *x,
                  float *y, uint32_t rows, uint32_t cols) {
    size_t n_blok = cols / 32;
    size_t row_bytes = n_blok * 34;
    for (uint32_t r = 0; r < rows; r++)
        y[r] = qc_dot_q8_f32(sp, mat + (size_t)r * row_bytes, x, n_blok);
}

float qc_softmax_stats(const float *logits, size_t n, int chosen,
                       QcProbStats *stats_out) {
    if (!logits || n == 0) return 0.0f;
    float mx = logits[0];
    int top1 = 0;
    for (size_t i = 1; i < n; i++) {
        if (logits[i] > mx) { mx = logits[i]; top1 = (int)i; }
    }
    double z = 0.0, wz = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = exp((double)logits[i] - (double)mx);
        z += e;
        wz += e * ((double)logits[i] - (double)mx);
    }
    if (stats_out) {
        double logz = log(z);
        stats_out->top1 = top1;
        stats_out->p_top1 = (float)(1.0 / z);
        stats_out->entropy = (float)(logz - wz / z);
    }
    if (chosen < 0 || (size_t)chosen >= n) return 0.0f;
    return (float)(exp((double)logits[chosen] - (double)mx) / z);
}

/* ------------------------------------------------------------------ */
/* pipeline token bergiliran                                           */
/* ------------------------------------------------------------------ */

#define QC_PIPE_CAP 64

struct QcPipe {
    QcEmitFn emit;
    void *user;
    int queue[QC_PIPE_CAP];
    int qhead, qtail, qcount, closed;
#ifdef _WIN32
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE cv_has, cv_room;
    HANDLE th;
#else
    pthread_mutex_t mu;
    pthread_cond_t cv_has, cv_room;
    pthread_t th;
#endif
};

#ifdef _WIN32
static void qc_pipe_lock(QcPipe *p) { EnterCriticalSection(&p->mu); }
static void qc_pipe_unlock(QcPipe *p) { LeaveCriticalSection(&p->mu); }
static void qc_pipe_wait_has(QcPipe *p) { SleepConditionVariableCS(&p->cv_has, &p->mu, INFINITE); }
static void qc_pipe_wait_room(QcPipe *p) { SleepConditionVariableCS(&p->cv_room, &p->mu, INFINITE); }
static void qc_pipe_signal_has(QcPipe *p) { WakeConditionVariable(&p->cv_has); }
static void qc_pipe_signal_room(QcPipe *p) { WakeConditionVariable(&p->cv_room); }
static unsigned __stdcall qc_pipe_consumer(void *arg) {
#else
static void qc_pipe_lock(QcPipe *p) { pthread_mutex_lock(&p->mu); }
static void qc_pipe_unlock(QcPipe *p) { pthread_mutex_unlock(&p->mu); }
static void qc_pipe_wait_has(QcPipe *p) { pthread_cond_wait(&p->cv_has, &p->mu); }
static void qc_pipe_wait_room(QcPipe *p) { pthread_cond_wait(&p->cv_room, &p->mu); }
static void qc_pipe_signal_has(QcPipe *p) { pthread_cond_signal(&p->cv_has); }
static void qc_pipe_signal_room(QcPipe *p) { pthread_cond_signal(&p->cv_room); }
static void *qc_pipe_consumer(void *arg) {
#endif
    QcPipe *p = (QcPipe *)arg;
    qc_pipe_lock(p);
    for (;;) {
        while (p->qcount == 0 && !p->closed) qc_pipe_wait_has(p);
        if (p->qcount == 0 && p->closed) break;
        int tok = p->queue[p->qhead];
        p->qhead = (p->qhead + 1) % QC_PIPE_CAP;
        p->qcount--;
        qc_pipe_signal_room(p);
        qc_pipe_unlock(p);
        p->emit(tok, p->user);
        qc_pipe_lock(p);
    }
    qc_pipe_unlock(p);
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

QcPipe *qc_pipe_new(QcEmitFn emit, void *user) {
    if (!emit) return NULL;
    QcPipe *p = (QcPipe *)qc_xmalloc(sizeof(QcPipe));
    memset(p, 0, sizeof(*p));
    p->emit = emit;
    p->user = user;
#ifdef _WIN32
    InitializeCriticalSection(&p->mu);
    InitializeConditionVariable(&p->cv_has);
    InitializeConditionVariable(&p->cv_room);
    p->th = (HANDLE)_beginthreadex(NULL, 0, qc_pipe_consumer, p, 0, NULL);
    if (!p->th) { free(p); return NULL; }
#else
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_has, NULL);
    pthread_cond_init(&p->cv_room, NULL);
    if (pthread_create(&p->th, NULL, qc_pipe_consumer, p) != 0) { free(p); return NULL; }
#endif
    return p;
}

int qc_pipe_push(QcPipe *p, int token_id) {
    if (!p) return -1;
    qc_pipe_lock(p);
    while (p->qcount == QC_PIPE_CAP && !p->closed) qc_pipe_wait_room(p);
    if (p->closed) { qc_pipe_unlock(p); return -1; }
    p->queue[p->qtail] = token_id;
    p->qtail = (p->qtail + 1) % QC_PIPE_CAP;
    p->qcount++;
    qc_pipe_signal_has(p);
    qc_pipe_unlock(p);
    return 0;
}

void qc_pipe_close(QcPipe *p) {
    if (!p) return;
    qc_pipe_lock(p);
    p->closed = 1;
    qc_pipe_signal_has(p);
    qc_pipe_unlock(p);
#ifdef _WIN32
    WaitForSingleObject(p->th, INFINITE);
    CloseHandle(p->th);
    DeleteCriticalSection(&p->mu);
#else
    pthread_join(p->th, NULL);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_has);
    pthread_cond_destroy(&p->cv_room);
#endif
    free(p);
}

/* ------------------------------------------------------------------ */
/* uji mandiri + benchmark (hanya dengan COMPUTE_STANDALONE_MAIN)      */
/* ------------------------------------------------------------------ */

#ifdef COMPUTE_STANDALONE_MAIN

static uint32_t qc_rng_state = 12345u;
static float qc_randf(void) {
    qc_rng_state = qc_rng_state * 1664525u + 1013904223u;
    return ((qc_rng_state >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
}

static double qc_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int g_pipe_seen[1000];
static int g_pipe_n = 0;
static void pipe_test_emit(int tok, void *u) {
    (void)u;
    if (g_pipe_n < 1000) g_pipe_seen[g_pipe_n] = tok;
    g_pipe_n++;
#ifdef _WIN32
    Sleep(1);
#else
    usleep(1000);
#endif
}

int main(void) {
    const uint32_t ROWS = 256, COLS = 2048;
    const size_t NB = COLS / 32;
    const size_t mat4_bytes = (size_t)ROWS * NB * 18;
    const size_t mat8_bytes = (size_t)ROWS * NB * 34;
    uint8_t *mat4 = (uint8_t *)qc_xmalloc(mat4_bytes);
    uint8_t *mat8 = (uint8_t *)qc_xmalloc(mat8_bytes);
    float *x = (float *)qc_xmalloc(COLS * sizeof(float));
    float *y1 = (float *)qc_xmalloc(ROWS * sizeof(float));
    float *y2 = (float *)qc_xmalloc(ROWS * sizeof(float));
    float *dq1 = (float *)qc_xmalloc(COLS * sizeof(float));
    float *dq2 = (float *)qc_xmalloc(COLS * sizeof(float));
    for (size_t i = 0; i < mat4_bytes; i++) mat4[i] = (uint8_t)(qc_rng_state = qc_rng_state * 1664525u + 1013904223u, qc_rng_state >> 24);
    for (size_t i = 0; i < mat8_bytes; i++) mat8[i] = (uint8_t)(qc_rng_state = qc_rng_state * 1664525u + 1013904223u, qc_rng_state >> 24);
    /* Skala f16 yang valid per blok (byte acak akan menghasilkan NaN/Inf) */
    for (size_t b = 0; b < (size_t)ROWS * NB; b++) {
        float s4 = 0.002f * (1.0f + 0.13f * (float)(b % 17));
        uint32_t bits;
        memcpy(&bits, &s4, 4);
        uint16_t h = (uint16_t)(((bits >> 23) & 0xFFu) - 127u + 15u) << 10 |
                     (uint16_t)((bits >> 13) & 0x3FFu);
        mat4[b * 18 + 0] = (uint8_t)(h & 0xFF);
        mat4[b * 18 + 1] = (uint8_t)(h >> 8);
        float s8 = 0.001f * (1.0f + 0.17f * (float)(b % 13));
        memcpy(&bits, &s8, 4);
        h = (uint16_t)(((bits >> 23) & 0xFFu) - 127u + 15u) << 10 |
            (uint16_t)((bits >> 13) & 0x3FFu);
        mat8[b * 34 + 0] = (uint8_t)(h & 0xFF);
        mat8[b * 34 + 1] = (uint8_t)(h >> 8);
    }
    for (uint32_t i = 0; i < COLS; i++) x[i] = qc_randf() * 0.5f;

    QcSpace *sp = qc_space_new(COLS);
    printf("compute: AVX2=%d\n", qc_has_avx2(sp));

    int fails = 0;
    if (qc_resident_cap_bytes() != 0) fails++;
    qc_trim_resident(); /* cap 0: harus no-op aman */
    qc_register_mmap_range(NULL, 0);
    {
        size_t ram = qc_system_ram_bytes();
        printf("RAM terdeteksi: %zu byte\n", ram);
        QcSpace *big = qc_space_new_for_model(20000000ULL, COLS);
        QcSpace *huge = qc_space_new_for_model(56000000000ULL, COLS);
        if (!big || !huge || big->active_params != 20000000ULL ||
            huge->active_params != 56000000000ULL) fails++;
        qc_space_free(big);
        qc_space_free(huge);
    }

    /* kebenaran + benchmark kuantisasi aktivasi (jalur hidden) */
    {
        const size_t HN = 65536;
        float *hx = (float *)qc_xmalloc(HN * sizeof(float));
        int16_t *hq1 = (int16_t *)qc_xmalloc(HN * sizeof(int16_t));
        int16_t *hq2 = (int16_t *)qc_xmalloc(HN * sizeof(int16_t));
        float *hs1 = (float *)qc_xmalloc((HN / 32) * sizeof(float));
        float *hs2 = (float *)qc_xmalloc((HN / 32) * sizeof(float));
        for (size_t i = 0; i < HN; i++) hx[i] = qc_randf() * ((i % 97 == 0) ? 40.0f : 0.3f);
        hx[123] = 0.0f;
        /* referensi skalar tulis-tangan */
        for (size_t b = 0; b < HN / 32; b++) {
            float mx = 0.0f;
            for (int i = 0; i < 32; i++) { float a = fabsf(hx[b * 32 + i]); if (a > mx) mx = a; }
            float id = mx > 0.0f ? 32767.0f / mx : 0.0f;
            hs1[b] = mx > 0.0f ? mx / 32767.0f : 0.0f;
            for (int i = 0; i < 32; i++) {
                float v = hx[b * 32 + i] * id;
                long q = (long)(v + (v >= 0.0f ? 0.5f : -0.5f));
                if (q > 32767) q = 32767;
                if (q < -32767) q = -32767;
                hq1[b * 32 + i] = (int16_t)q;
            }
        }
        qc_quantize_q16(hx, hq2, hs2, HN);
        int qdiff = 0;
        for (size_t i = 0; i < HN; i++) if (hq1[i] != hq2[i]) qdiff++;
        double sdiff = 0.0;
        for (size_t i = 0; i < HN / 32; i++) { double d = fabs((double)hs1[i] - hs2[i]); if (d > sdiff) sdiff = d; }
        printf("kuantisasi hidden q16: %d elemen berbeda, skala maxdiff=%.3g\n", qdiff, sdiff);
        if (qdiff != 0 || sdiff != 0.0) { printf("UJI KUANTISASI: GAGAL\n"); fails++; }
        double t0 = qc_now_sec();
        for (int rep = 0; rep < 200; rep++) qc_quantize_q16(hx, hq2, hs2, HN);
        double dtq = qc_now_sec() - t0;
        printf("benchmark kuantisasi q16 (%zu elemen x200): %.3fs = %.1f Melem/s\n",
               HN, dtq, (double)HN * 200 / dtq / 1e6);
        free(hx); free(hq1); free(hq2); free(hs1); free(hs2);
    }

    /* kebenaran: skalar vs AVX2 untuk semua kernel */
    sp->force_scalar = 1;
    qc_matvec_q4(sp, mat4, x, y1, ROWS, COLS);
    qc_dequant_q4(sp, mat4, dq1, NB);
    float ref_f32 = qc_dot_q4_f32(sp, mat4, x, NB);
    float ref_q8f = qc_dot_q8_f32(sp, mat8, x, NB);
    sp->force_scalar = 0;
    float *y1s = (float *)qc_xmalloc(ROWS * sizeof(float));
    memcpy(y1s, y1, ROWS * sizeof(float));
    qc_matvec_q4(sp, mat4, x, y2, ROWS, COLS);
    qc_dequant_q4(sp, mat4, dq2, NB);
    float got_f32 = qc_dot_q4_f32(sp, mat4, x, NB);
    float got_q8f = qc_dot_q8_f32(sp, mat8, x, NB);
    double maxdiff = 0.0;
    for (uint32_t i = 0; i < ROWS; i++) {
        double d = fabs((double)y1s[i] - y2[i]);
        if (d > maxdiff) maxdiff = d;
    }
    double maxdq = 0.0;
    for (uint32_t i = 0; i < COLS; i++) {
        double d = fabs((double)dq1[i] - dq2[i]);
        if (d > maxdq) maxdq = d;
    }
    printf("kebenaran: matvec_q4 maxdiff=%.3g dequant_q4 maxdiff=%.3g dot_f32 ref=%.6g got=%.6g dot_q8 ref=%.6g got=%.6g\n",
           maxdiff, maxdq, ref_f32, got_f32, ref_q8f, got_q8f);
    if (maxdiff > 1e-3 || maxdq > 1e-6 ||
        fabs((double)ref_f32 - got_f32) > 1e-3 * (1.0 + fabs((double)ref_f32)) ||
        fabs((double)ref_q8f - got_q8f) > 1e-3 * (1.0 + fabs((double)ref_q8f))) {
        printf("UJI: GAGAL\n");
        fails++;
    }
    free(y1s);

    /* benchmark matvec_q4: skalar vs AVX2 */
    const int REPS = 30;
    double best_scalar = 1e300, best_avx2 = 1e300;
    for (int rep = 0; rep < 3; rep++) {
        sp->force_scalar = 1;
        double t0 = qc_now_sec();
        for (int i = 0; i < REPS; i++) qc_matvec_q4(sp, mat4, x, y1, ROWS, COLS);
        double dt = qc_now_sec() - t0;
        if (dt < best_scalar) best_scalar = dt;
        sp->force_scalar = 0;
        t0 = qc_now_sec();
        for (int i = 0; i < REPS; i++) qc_matvec_q4(sp, mat4, x, y2, ROWS, COLS);
        dt = qc_now_sec() - t0;
        if (dt < best_avx2) best_avx2 = dt;
    }
    double gmacs = (double)ROWS * COLS * REPS / 1e9;
    printf("benchmark matvec_q4 %ux%d x%d: skalar %.3fs (%.2f GMAC/s) AVX2 %.3fs (%.2f GMAC/s) speedup %.2fx\n",
           ROWS, COLS, REPS, best_scalar, gmacs / best_scalar,
           best_avx2, gmacs / best_avx2,
           best_avx2 > 0 ? best_scalar / best_avx2 : 0.0);

    /* statistik probabilitas: bandingkan dengan softmax naif */
    {
        const size_t NV = 1000;
        float *lg = (float *)qc_xmalloc(NV * sizeof(float));
        for (size_t i = 0; i < NV; i++) lg[i] = qc_randf() * 6.0f;
        int chosen = 777;
        QcProbStats ps;
        float pc = qc_softmax_stats(lg, NV, chosen, &ps);
        double mx = lg[0]; int t1 = 0;
        for (size_t i = 1; i < NV; i++) if (lg[i] > mx) { mx = lg[i]; t1 = (int)i; }
        double z = 0.0;
        for (size_t i = 0; i < NV; i++) z += exp((double)lg[i] - mx);
        double pref = exp((double)lg[chosen] - mx) / z;
        double ent = 0.0;
        for (size_t i = 0; i < NV; i++) {
            double pp = exp((double)lg[i] - mx) / z;
            ent -= pp * log(pp);
        }
        printf("probabilitas: p(chosen)=%.8f (ref %.8f) top1=%d (ref %d) entropy=%.6f (ref %.6f)\n",
               pc, pref, ps.top1, t1, ps.entropy, ent);
        if (fabs((double)pc - pref) > 1e-6 || ps.top1 != t1 ||
            fabs((double)ps.entropy - ent) > 1e-4) {
            printf("UJI PROBABILITAS: GAGAL\n");
            fails++;
        }
        free(lg);
    }

    /* pipeline token bergiliran: produser tidak menunggu emit */
    {
        g_pipe_n = 0;
        QcPipe *pp = qc_pipe_new(pipe_test_emit, NULL);
        double pt0 = qc_now_sec();
        for (int i = 0; i < 1000; i++) {
            if (qc_pipe_push(pp, i) != 0) { printf("UJI PIPELINE: push gagal\n"); fails++; break; }
        }
        double after_push = qc_now_sec() - pt0;
        qc_pipe_close(pp);
        double total = qc_now_sec() - pt0;
        int seq_ok = (g_pipe_n == 1000);
        for (int i = 0; seq_ok && i < 1000; i++)
            if (g_pipe_seen[i] != i) seq_ok = 0;
        printf("pipeline token: push 1000 selesai %.3fs, total emit(1ms/token) %.3fs, urutan %s\n",
               after_push, total, seq_ok ? "benar" : "SALAH");
        if (!seq_ok) { printf("UJI PIPELINE: GAGAL\n"); fails++; }
    }

    free(mat4); free(mat8); free(x); free(y1); free(y2); free(dq1); free(dq2);
    qc_space_free(sp);
    if (fails == 0) printf("UJI COMPUTE: LULUS\n");
    return fails != 0;
}

#endif /* COMPUTE_STANDALONE_MAIN */
