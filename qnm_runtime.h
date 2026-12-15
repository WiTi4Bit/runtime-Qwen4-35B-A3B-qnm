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
 * qnm_runtime.h - Antarmuka runtime mmap + SIMD untuk tensor QnM.
 * =====================================================================
 * Fokus: kernel CPU murni sebagai implementasi mandiri alternatif;
 * format QNM v3 dan algoritma kuantisasinya adalah rancangan sendiri.
 * Build (Windows 10 MinGW/GCC):
 *   gcc -O3 -std=c11 -msse2 -o qnm_chat.exe qnm_chat.c qnm_runtime.c compute.c -lm
 *
 * Build (Linux/GCC):
 *   gcc -O3 -std=c11 -D_GNU_SOURCE -shared -fPIC -msse2 -o libqnm.so qnm_runtime.c compute.c -lm
 *
 * Konvensi kode format QNM v3 (pola baku QNM, identik qnm_quant.c):
 *   INT4 blok 32 = [ skala f16 ][ 16 byte nibble terblok ]
 *     byte ke-j: bawah = elemen ke-j, atas = elemen ke-(j+16);
 *     v = (code - 8) * skala
 *   INT8 blok 32 (norm, Q8_0) = [ skala f16 ][ 32 int8 ];
 *     v = (int8) * skala
 */

#ifndef QNM_RUNTIME_H
#define QNM_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int sse2, sse41, avx, avx2, avx512f, fma;
} cpu_caps;

extern cpu_caps g_caps;

/* Deteksi kemampuan CPU; menulis ringkasan ke `out`. */
int qnm_cpu_caps(char *out, size_t n);

/* Konversi half <-> float. */
float qnm_f16_to_f32(uint16_t h);
uint16_t qnm_f32_to_f16(float f);

/* Dequant Q4M satu blok (32 elemen). */
void qnm_deq_q4_block(const uint8_t *p, float *out);

/* Dequant umum: n_blok kemasan -> out (n_blok * blok float).
 * bits 2/4/6/8/10/12, blok 32 (atau 8). */
void qnm_dequant(const uint8_t *base, size_t offset_byte, size_t n_blok,
                 int bits, int blok, float *out);

/* Kuantisasi aktivasi ke Q8_0 (32 elemen per blok, skala float terpisah).
 * `n` harus kelipatan 32. Hasil q8 berurutan natural (x[0]..x[n-1]). */
void qnm_quantize_q8_0(const float *x, int8_t *q8, float *skala, size_t n);

/* Dot Q4M x Q8_0 tanpa dequant float perantara. */
float qnm_vec_dot_q4m_q8(const uint8_t *q4m, const int8_t *q8,
                         const float *skala, size_t n_blok);

/* Alternatif Q16: error aktivasi jauh lebih kecil dari Q8, tetap integer. */
void qnm_quantize_q16(const float *x, int16_t *q16, float *skala, size_t n);
float qnm_vec_dot_q4m_q16(const uint8_t *q4m, const int16_t *q16,
                          const float *skala, size_t n_blok);

/* INT2 per blok: [skala f16][4 kata U16 = 8 kode 2-bit/kata], 10 byte/blok.
 * v = (code - 2) * skala, code 0..3 LSB-first di dalam kata. */
void qnm_deq_q2_block(const uint8_t *p, float *out);

/* Kuantisasi Q16 dengan layout terpermutasi per blok 32 untuk kernel INT2:
 * q16p[b*32 + k*8 + j] = nilai natural ke-(4j+k) dari blok b. */
void qnm_quantize_q16_perm32(const float *x, int16_t *q16p, float *skala,
                             size_t n);

/* Dot INT2 x Q16-terpermutasi (lihat qnm_quantize_q16_perm32). */
float qnm_vec_dot_q2m_q16(const uint8_t *q2m, const int16_t *q16p,
                          const float *skala, size_t n_blok);

/* Dot Q4M x FP32 fused (jalur presisi; tanpa buffer dequant perantara). */
float qnm_vec_dot_q4m_f32(const uint8_t *q4m, const float *x, size_t n_blok);

/* Statistik tanpa menyalin seluruh tensor. */
void qnm_stat_q4(const uint8_t *base, size_t offset_byte, size_t n_blok,
                 float *out_min, float *out_max, double *out_sum);

/* -- API mmap ------------------------------------------------------------ */
typedef struct {
    int      fd;
    void    *map;
    size_t   size;
    int      ok;
#ifdef _WIN32
    void    *file;     /* HANDLE dari CreateFileA */
    void    *mapping;  /* HANDLE dari CreateFileMappingA */
    int      anon;     /* 1 = map berasal dari VirtualAlloc, bukan view */
#endif
} qnm_mmap_t;

qnm_mmap_t qnm_mmap_buka(const char *path);
void       qnm_mmap_tutup(qnm_mmap_t *m);
const uint8_t *qnm_mmap_data(const qnm_mmap_t *m);

/* -- ALGEBRA (forward pass) ---------------------------------------------- */
float qnm_vec_dot(const float *a, const float *x, size_t n);
void  qnm_vec_axpy(const float *x, float scale, float *y, size_t n);
void  qnm_vec_scale_add(const float *x, float s, const float *b, float *y, size_t n);
float qnm_gelu_tanh(float x);
void  qnm_gelu_tanh_vec(const float *x, float *y, size_t n);
void  qnm_gelu_init(void);
size_t qnm_argmax(const float *x, size_t n);
void  qnm_softmax(float *x, size_t n);
void  qnm_rmsnorm(const float *x, float *y, size_t n, float eps);

/* Dequant Q4M SSE2 (dipakai uji internal). */
#if defined(__SSE2__)
void qnm_deq_q4_sse2(const uint8_t *p, float *out, size_t n_blok);
#endif

#ifdef __cplusplus
}
#endif

#endif /* QNM_RUNTIME_H */