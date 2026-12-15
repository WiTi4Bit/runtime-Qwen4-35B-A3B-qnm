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
 * qnm_runtime.c - Runtime mmap + SIMD untuk tensor QnM (blok 4-bit).
 * =====================================================================
 * Fokus: kernel CPU murni sebagai implementasi mandiri alternatif;
 * format QNM v3 dan algoritma kuantisasinya adalah rancangan sendiri.
 * Berkas QnM dipetakan dengan mmap, lalu didequant/didot memakai SIMD.
 *
 * Jalur tercepat tidak mendequant bobot ke float: aktivasi dikuantisasi
 * ke Q16 (atau Q8_0), lalu kernel AVX2 menghitung dot integer langsung
 * dari nibble Q4M. Ada fallback skalar untuk CPU tanpa AVX2.
 *
 * KONVENSI KODE (format QNM versi 3, pola baku QNM - identik qnm_quant.c):
 *   INT4 blok 32 = [ skala f16 2 byte ][ 16 byte nibble terblok ]
 *     byte ke-j: nibble bawah = elemen ke-j, atas = elemen ke-(j+16)
 *     v = (code - 8) * skala
 *   INT8 blok 32 (norm, Q8_0) =
 *     [ skala f16 2 byte ][ 32 byte int8 dua komplemen ]
 *     v = (int8) * skala
 *
 * Build:
 *   gcc -O3 -std=c11 -D_GNU_SOURCE -shared -fPIC -msse2 -o libqnm.so qnm_runtime.c compute.c -lm
 *
 * Pemakaian dari Python ada di qnm_runtime.py.
 * Pemakaian dari C ada di qnm_chat.c (via #include "qnm_runtime.h").
 * Catatan: kernel INT4/INT8 didelegasikan ke compute.c
 * (ruang komputasi QcSpace; lihat compute.h).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <fcntl.h>
#ifndef _MSC_VER
#include <unistd.h>
#endif
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#include <sys/types.h>

#include "qnm_runtime.h"
#include "compute.h"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

/* -- deteksi SIMD saat runtime ------------------------------------------- */
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <immintrin.h>
#endif

cpu_caps g_caps = {0, 0, 0, 0, 0, 0};

static void qnm_detect_cpu(void) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = {0};
    __cpuid(info, 1);
    g_caps.sse2   = (info[3] >> 26) & 1;
    g_caps.sse41  = (info[2] >> 19) & 1;
    g_caps.avx    = (info[2] >> 28) & 1;
    g_caps.fma    = (info[2] >> 12) & 1;
    if (g_caps.avx) {
        int info7[4] = {0};
        __cpuidex(info7, 7, 0);
        g_caps.avx2    = (info7[1] >> 5) & 1;
        g_caps.avx512f = (info7[1] >> 16) & 1;
    }
#elif defined(__x86_64__) || defined(__i386__)
    uint32_t eax, ebx, ecx, edx;
    __cpuid(1, eax, ebx, ecx, edx);
    g_caps.sse2   = (edx >> 26) & 1;
    g_caps.sse41  = (ecx >> 19) & 1;
    g_caps.avx    = (ecx >> 28) & 1;
    g_caps.fma    = (ecx >> 12) & 1;
    if (g_caps.avx) {
        uint32_t ebx7 = 0, ecx7 = 0;
        __cpuid_count(7, 0, eax, ebx7, ecx7, edx);
        g_caps.avx2    = (ebx7 >> 5) & 1;
        g_caps.avx512f = (ebx7 >> 16) & 1;
    }
#endif
}

static QcSpace *g_qc_space = NULL;

static void qnm_ensure_cpu(void) {
    static int sudah = 0;
    if (!g_qc_space) g_qc_space = qc_space_new(1024);
    if (!sudah) {
        qnm_detect_cpu();
        sudah = 1;
    }
}

int qnm_cpu_caps(char *out, size_t n) {
    qnm_detect_cpu();
    return snprintf(out, n,
        "sse2=%d sse41=%d avx=%d avx2=%d avx512f=%d fma=%d",
        g_caps.sse2, g_caps.sse41, g_caps.avx, g_caps.avx2,
        g_caps.avx512f, g_caps.fma);
}

/* -- konversi FP16 -> FP32 (IEEE half) ----------------------------------- */
float qnm_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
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

uint16_t qnm_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;

    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    if (exp >= 0x1F) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half  = 1u << (shift - 1);
        uint32_t m = (mant + half - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | m);
    }
    uint32_t half = 1u << 12;
    uint32_t m = (mant + half - 1u + ((mant >> 13) & 1u)) >> 13;
    if (m >= 0x400u) { exp++; m = 0; }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

/* -- deteksi SSE2 / helper pembulatan ------------------------------------ */
#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))
#define QNM_X86 1
#else
#define QNM_X86 0
#endif

#if QNM_X86 && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#define QNM_HAVE_SSE2_KERNEL 1
#else
#define QNM_HAVE_SSE2_KERNEL 0
#endif

#if QNM_HAVE_SSE2_KERNEL && !defined(__SSE2__)
#include <emmintrin.h>
#endif


/* -- dequant Q4M satu blok (v3, Q4_0): jalur skalar -----------
 * Byte ke-j: nibble bawah = elemen ke-j (0..15), nibble atas =
 * elemen ke-(j+16) (16..31). Skala f16 di 2 byte pertama. */
void qnm_deq_q4_block(const uint8_t *p, float *out) {
    qnm_ensure_cpu();
    qc_dequant_q4(g_qc_space, p, out, 1);
}

/* -- dequant INT2 satu blok: skala f16 + 4 kata U16 (8 kode 2-bit/kata) -- */
void qnm_deq_q2_block(const uint8_t *p, float *out) {
    float s = qnm_f16_to_f32((uint16_t)(p[0] | ((uint16_t)p[1] << 8)));
    for (int w = 0; w < 4; w++) {
        uint32_t word = (uint32_t)p[2 + 2 * w] | ((uint32_t)p[3 + 2 * w] << 8);
        out[8 * w + 0] = ((float)(word & 0x03u) - 2.0f) * s;
        out[8 * w + 1] = ((float)((word >> 2) & 0x03u) - 2.0f) * s;
        out[8 * w + 2] = ((float)((word >> 4) & 0x03u) - 2.0f) * s;
        out[8 * w + 3] = ((float)((word >> 6) & 0x03u) - 2.0f) * s;
        out[8 * w + 4] = ((float)((word >> 8) & 0x03u) - 2.0f) * s;
        out[8 * w + 5] = ((float)((word >> 10) & 0x03u) - 2.0f) * s;
        out[8 * w + 6] = ((float)((word >> 12) & 0x03u) - 2.0f) * s;
        out[8 * w + 7] = ((float)((word >> 14) & 0x03u) - 2.0f) * s;
    }
}

/* -- dequant Q4M (v3): jalur SSE2 ----------------------------------------
 * Strategi: pisahkan nibble rendah (elemen 0..15) & tinggi (16..31),
 * kurangi 8 di level integer, simpan berurutan per belahan blok.
 */
#if QNM_HAVE_SSE2_KERNEL
void qnm_deq_q4_sse2(const uint8_t *p, float *out, size_t n_blok) {
    /* Simbol kompatibilitas: implementasi sekarang di compute.c. */
    qnm_ensure_cpu();
    qc_dequant_q4(g_qc_space, p, out, n_blok);
}
#endif

/* -- dequant umum QnM (identik konverter q4m_u4_gemma_3_riset_nearest.py) - */
static inline uint32_t qnm_get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

void qnm_dequant(const uint8_t *base, size_t offset_byte, size_t n_blok,
                 int bits, int blok, float *out) {
    /* Format QNM v3 saja: INT4 Q4_0 / INT8 Q8_0, blok 32. */
    const uint8_t *p = base + offset_byte;
    qnm_ensure_cpu();
    if (bits == 4 && blok == 32) {
        qc_dequant_q4(g_qc_space, p, out, n_blok);
        return;
    }
    if (bits == 8 && blok == 32) {
        qc_dequant_q8(g_qc_space, p, out, n_blok);
        return;
    }
    fprintf(stderr,
            "qnm_dequant: hanya bits=4/8 blok=32 (v3), diberikan bits=%d blok=%d\n",
            bits, blok);
    abort();
}

/* ========================================================================
 *  Q4M x Q8_0
 * ========================================================================
 * Bobot Q4M tidak didequant ke float. Aktivasi x dikuantisasi sekali per
 * matvec menjadi int8 + skala per 32 elemen; lalu kernel integer SIMD
 * menghitung sum((code-8)*q) dan mengalikannya dengan skala bobot/aktivasi.
 */

void qnm_quantize_q8_0(const float *x, int8_t *q8, float *skala, size_t n) {
    qc_quantize_q8(x, q8, skala, n);
}

float qnm_vec_dot_q4m_q8(const uint8_t *q4m, const int8_t *q8,
                         const float *skala, size_t n_blok) {
    qnm_ensure_cpu();
    return qc_dot_q4_q8(g_qc_space, q4m, q8, skala, n_blok);
}

void qnm_quantize_q16(const float *x, int16_t *q16, float *skala, size_t n) {
    qc_quantize_q16(x, q16, skala, n);
}

void qnm_quantize_q16_perm32(const float *x, int16_t *q16p, float *skala,
                             size_t n) {
    qnm_quantize_q16(x, q16p, skala, n);
    size_t nb = n / 32;
    for (size_t b = 0; b < nb; b++) {
        int16_t tmp[32];
        memcpy(tmp, q16p + b * 32, sizeof(tmp));
        for (int k = 0; k < 4; k++)
            for (int j = 0; j < 8; j++)
                q16p[b * 32 + k * 8 + j] = tmp[4 * j + k];
    }
}

static float qnm_vec_dot_q2m_q16_scalar(const uint8_t *q2m,
                                        const int16_t *q16p,
                                        const float *skala, size_t nb) {
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *p = q2m + b * 10;
        float w[32];
        qnm_deq_q2_block(p, w);
        const int16_t *q = q16p + b * 32;
        float blk = 0.0f;
        for (int idx = 0; idx < 32; idx++)
            blk += w[idx] * (float)q[((idx & 3) * 8) + (idx >> 2)];
        acc += blk * skala[b];
    }
    return acc;
}

float qnm_vec_dot_q2m_q16(const uint8_t *q2m, const int16_t *q16p,
                          const float *skala, size_t n_blok) {
    /* Catatan: kernel AVX2 lama nonaktif (#if 0); INT2 memakai
     * jalur skalar (format lama, bukan pola INT4/INT8 compute.c). */
    qnm_ensure_cpu();
    return qnm_vec_dot_q2m_q16_scalar(q2m, q16p, skala, n_blok);
}

float qnm_vec_dot_q4m_q16(const uint8_t *q4m, const int16_t *q16,
                          const float *skala, size_t n_blok) {
    qnm_ensure_cpu();
    return qc_dot_q4_q16(g_qc_space, q4m, q16, skala, n_blok);
}

float qnm_vec_dot_q4m_f32(const uint8_t *q4m, const float *x, size_t n_blok) {
    qnm_ensure_cpu();
    return qc_dot_q4_f32(g_qc_space, q4m, x, n_blok);
}

/* -- statistik ringkas tanpa menyalin seluruh tensor --------------------- */
void qnm_stat_q4(const uint8_t *base, size_t offset_byte, size_t n_blok,
                 float *out_min, float *out_max, double *out_sum) {
    const uint8_t *p = base + offset_byte;
    float mn = 1e30f, mx = -1e30f;
    double sum = 0.0;
    qnm_ensure_cpu();
    for (size_t i = 0; i < n_blok; i++) {
        float tmp[32];
        qc_dequant_q4(g_qc_space, p + i * 18, tmp, 1);
        for (int j = 0; j < 32; j++) {
            if (tmp[j] < mn) mn = tmp[j];
            if (tmp[j] > mx) mx = tmp[j];
            sum += (double)tmp[j];
        }
    }
    *out_min = mn;
    *out_max = mx;
    *out_sum = sum;
}

/* -- API mmap ------------------------------------------------------------ */
#ifdef _WIN32
/* Windows: CreateFileMapping + MapViewOfFile. File masih dipetakan, tidak
 * disalin ke RAM (kecuali QNM_CHAT_HUGEPAGE=1, yang disalin ke VirtualAlloc). */
qnm_mmap_t qnm_mmap_buka(const char *path) {
    qnm_mmap_t m;
    memset(&m, 0, sizeof(m));
    m.fd = -1;
    qnm_detect_cpu();

    /* Akses expert MoE acak tersebar di berkas raksasa, bukan sekuensial:
     * FILE_FLAG_RANDOM_ACCESS menjaga halaman mmap di cache Windows.
     * SEQUENTIAL_SCAN membuat cache agresif membuang halaman yang
     * baru dibaca, sehingga expert yang sama dibaca ulang dari disk. */
    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                               OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, NULL);
    if (hFile == INVALID_HANDLE_VALUE) return m;

    LARGE_INTEGER sz;
    if (!GetFileSizeEx(hFile, &sz) || sz.QuadPart <= 0 ||
        (uint64_t)sz.QuadPart > (uint64_t)SIZE_MAX) {
        CloseHandle(hFile);
        return m;
    }

    HANDLE hMap = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMap) { CloseHandle(hFile); return m; }

    void *view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!view) { CloseHandle(hMap); CloseHandle(hFile); return m; }

    m.file = (void *)hFile;
    m.mapping = (void *)hMap;
    m.map = view;
    m.size = (size_t)sz.QuadPart;
    m.ok = 1;

    if (getenv("QNM_CHAT_HUGEPAGE")) {
        void *anon = VirtualAlloc(NULL, m.size, MEM_COMMIT, PAGE_READWRITE);
        if (anon) {
            memcpy(anon, view, m.size);
            UnmapViewOfFile(view);
            CloseHandle(hMap);
            CloseHandle(hFile);
            m.map = anon;
            m.file = NULL;
            m.mapping = NULL;
            m.anon = 1;
        }
    }
    if (m.ok) qc_register_mmap_range(m.map, m.size);
    return m;
}

void qnm_mmap_tutup(qnm_mmap_t *m) {
    if (!m || !m->ok) return;
    if (m->anon) {
        VirtualFree(m->map, 0, MEM_RELEASE);
    } else {
        UnmapViewOfFile(m->map);
        if (m->mapping) CloseHandle((HANDLE)m->mapping);
        if (m->file) CloseHandle((HANDLE)m->file);
    }
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}
#else
qnm_mmap_t qnm_mmap_buka(const char *path) {
    qnm_mmap_t m = { -1, NULL, 0, 0 };
    qnm_detect_cpu();
    m.fd = open(path, O_RDONLY);
    if (m.fd < 0) return m;
    struct stat st;
    if (fstat(m.fd, &st) != 0) { close(m.fd); m.fd = -1; return m; }
    m.size = (size_t)st.st_size;

#ifdef __linux__
    /* Beri tahu kernel bahwa berkas dibaca berurutan dan
     * panaskan page table sekali di awal (MAP_POPULATE) agar forward pass
     * tidak sibuk menangani minor fault. QNM_CHAT_NO_POPULATE=1 mematikan
     * prefault untuk model yang lebih besar dari RAM. */
    posix_fadvise(m.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

    int flags = MAP_PRIVATE;
#if defined(MAP_POPULATE)
    if (!getenv("QNM_CHAT_NO_POPULATE")) flags |= MAP_POPULATE;
#endif
    m.map = mmap(NULL, m.size, PROT_READ, flags, m.fd, 0);
    if (m.map == MAP_FAILED) { close(m.fd); m.fd = -1; m.map = NULL; return m; }
    m.ok = 1;
    qc_register_mmap_range(m.map, m.size);

    /* Opsional: salin ke memori anonim ber-hugepage untuk mengurangi TLB
     * miss pada model besar. Butuh RAM sebesar berkas. */
    if (getenv("QNM_CHAT_HUGEPAGE")) {
        void *anon = mmap(NULL, m.size, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (anon != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
            madvise(anon, m.size, MADV_HUGEPAGE);
#endif
            memcpy(anon, m.map, m.size);
            munmap(m.map, m.size);
            m.map = anon;
            qc_register_mmap_range(m.map, m.size);
        }
    }
#ifdef MADV_WILLNEED
    /* no-op bila MAP_POPULATE sudah berhasil; membantu saat prefault mati */
    madvise(m.map, m.size, MADV_WILLNEED);
#endif
#ifdef MADV_HUGEPAGE
    /* Kurangi TLB miss pada model besar; diabaikan kernel bila tidak didukung. */
    madvise(m.map, m.size, MADV_HUGEPAGE);
#endif
    return m;
}

void qnm_mmap_tutup(qnm_mmap_t *m) {
    if (!m || !m->ok) return;
    munmap(m->map, m->size);
    close(m->fd);
    m->ok = 0;
    m->map = NULL;
}
#endif

const uint8_t *qnm_mmap_data(const qnm_mmap_t *m) {
    return (const uint8_t *)m->map;
}

/* ========================================================================
 *  ALGEBRA: matriks + aktivasi (dipakai forward pass chat)
 * ======================================================================== */

/* y = a.x  (dot produk) - SSE2 4-float per iterasi */
float qnm_vec_dot(const float *a, const float *x, size_t n) {
#if defined(__SSE2__)
    __m128 acc = _mm_setzero_ps();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128 va = _mm_loadu_ps(a + i);
        __m128 vx = _mm_loadu_ps(x + i);
        acc = _mm_add_ps(acc, _mm_mul_ps(va, vx));
    }
    __m128 h = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
    float out = _mm_cvtss_f32(h);
    for (; i < n; i++) out += a[i] * x[i];
    return out;
#else
    float s = 0.0f;
    for (size_t i = 0; i < n; i++) s += a[i] * x[i];
    return s;
#endif
}

/* y += scale * x  (akumulasi vektor) */
void qnm_vec_axpy(const float *x, float scale, float *y, size_t n) {
#if defined(__SSE2__)
    __m128 vs = _mm_set1_ps(scale);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128 vx = _mm_loadu_ps(x + i);
        __m128 vy = _mm_loadu_ps(y + i);
        _mm_storeu_ps(y + i, _mm_add_ps(vy, _mm_mul_ps(vs, vx)));
    }
    for (; i < n; i++) y[i] += scale * x[i];
#else
    for (size_t i = 0; i < n; i++) y[i] += scale * x[i];
#endif
}

/* y = x.s + b  (skala + bias) */
void qnm_vec_scale_add(const float *x, float s, const float *b, float *y, size_t n) {
    if (b) {
        for (size_t i = 0; i < n; i++) y[i] = x[i] * s + b[i];
    } else {
        for (size_t i = 0; i < n; i++) y[i] = x[i] * s;
    }
}

/* GELU tanh: 0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x3))) */
static float qnm_gelu_exact(float x) {
    const float k = 0.7978845608028654f;   /* sqrt(2/pi) */
    float x3 = x * x * x;
    float inner = k * (x + 0.044715f * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

/* Tabel + interpolasi linear: menghindari tanhf per elemen FF (ratusan
 * ribu per token), tetap akurat ~1e-6 pada rentang [-10, 10]. */
#define GELU_N 8192
#define GELU_X0 (-10.0f)
#define GELU_X1 ( 10.0f)
static float g_gelu_tab[GELU_N + 1];
static int   g_gelu_ready = 0;

void qnm_gelu_init(void) {
    if (g_gelu_ready) return;
    for (int i = 0; i <= GELU_N; i++) {
        float x = GELU_X0 + (GELU_X1 - GELU_X0) * (float)i / (float)GELU_N;
        g_gelu_tab[i] = qnm_gelu_exact(x);
    }
    g_gelu_ready = 1;
}

float qnm_gelu_tanh(float x) {
    if (!g_gelu_ready) return qnm_gelu_exact(x);
    if (x <= GELU_X0) return 0.0f;
    if (x >= GELU_X1) return x;
    float t = (x - GELU_X0) * ((float)GELU_N / (GELU_X1 - GELU_X0));
    int i = (int)t;
    float f = t - (float)i;
    return g_gelu_tab[i] + f * (g_gelu_tab[i + 1] - g_gelu_tab[i]);
}

void qnm_gelu_tanh_vec(const float *x, float *y, size_t n) {
    for (size_t i = 0; i < n; i++) y[i] = qnm_gelu_tanh(x[i]);
}

/* argmax */
size_t qnm_argmax(const float *x, size_t n) {
    size_t best = 0;
    float bv = x[0];
    for (size_t i = 1; i < n; i++) {
        if (x[i] > bv) { bv = x[i]; best = i; }
    }
    return best;
}

/* softmax (dengan pengurangan max untuk stabilitas) */
void qnm_softmax(float *x, size_t n) {
    if (n == 0) return;
    float mx = x[0];
    for (size_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        x[i] = (float)exp((double)(x[i] - mx));
        sum += x[i];
    }
    if (sum > 0.0) {
        float inv = (float)(1.0 / sum);
        for (size_t i = 0; i < n; i++) x[i] *= inv;
    }
}

/* RMSNorm: y = x / sqrt(mean(x2) + eps) */
void qnm_rmsnorm(const float *x, float *y, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (size_t i = 0; i < n; i++) y[i] = x[i] * inv;
}