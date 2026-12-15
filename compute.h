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
 * compute.h - Ruang Komputasi QNM: kernel tensor INT4/INT8 QNM v3.
 *
 * Ruang komputasi ini hanya berlaku untuk pola QNM yang bloknya
 * dihasilkan pencarian kandidat skala dengan MSE dekuantisasi
 * terkecil per blok (qnm_quant.c):
 *   INT4 blok 32 = [ skala f16 ][ 16 byte nibble terblok ]
 *     byte ke-j: nibble bawah = elemen ke-j, atas = elemen ke-(j+16)
 *     v = (code - 8) * skala
 *   INT8 blok 32 (norm) =
 *     [ skala f16 ][ 32 byte int8 dua komplemen ]
 *     v = (int8) * skala
 *
 * Semantik bit-per-bit sama dengan qnm_runtime.c;
 * Keputusan final proyek: SATU ruang komputasi (berkas ini) yang
 * dipakai jalur utama;
 * bedanya semua
 * keadaan komputasi (buffer aktivasi terkuantisasi + skala per
 * blok) hidup di dalam QcSpace milik pemanggil, bukan global,
 * dan dispatch AVX2/skalar dipilih per-space. Jalur skalar selalu
 * tersedia sebagai referensi kebenaran.
 */
#ifndef QNM_COMPUTE_H
#define QNM_COMPUTE_H

#include <stddef.h>
#include <stdint.h>

typedef struct QcSpace {
    int16_t *act_q16;     /* aktivasi terkuantisasi INT16 per blok 32 */
    int8_t  *act_q8;      /* aktivasi terkuantisasi INT8 per blok 32 */
    float   *act_scale16; /* skala per blok untuk act_q16 */
    float   *act_scale8;  /* skala per blok untuk act_q8 */
    size_t   cap_blocks;  /* kapasitas dalam blok 32 elemen */
    int      has_avx2;    /* CPU mendukung AVX2 (deteksi runtime) */
    int      force_scalar;/* 1: paksa jalur skalar (uji/benchmark) */
    uint64_t active_params;/* parameter aktif per token pemilik ruang (0 = tak diketahui) */
} QcSpace;

/* Total RAM fisik mesin (byte), 0 bila tidak terdeteksi. */
size_t qc_system_ram_bytes(void);

/* Rentang mmap terdaftar untuk trim resident (POSIX). */
void qc_register_mmap_range(const void *base, size_t size);
/* Tetapkan cap working set proses (byte; 0 = tanpa cap).
 * Windows: hard max working set lewat SetProcessWorkingSetSizeEx.
 * POSIX: cap dipakai qc_trim_resident() pada range terdaftar. */
void   qc_resident_cap(size_t cap_bytes);
size_t qc_resident_cap_bytes(void);
/* Pangkas resident: paksa halaman di luar kebutuhan terkini keluar
 * dari working set (qc_resident_cap harus > 0). Dipanggil per token
 * oleh runtime chat; mapping tidak berubah, halaman termuat ulang
 * dari page cache/cache berkas bila disentuh lagi. */
void   qc_trim_resident(void);

QcSpace *qc_space_new(size_t max_elems);
/* Space tanpa arena: hanya buffer aktivasi terkuantisasi sebesar
 * max_elems yang dialokasi. active_params hanya disimpan sebagai
 * informasi (parameter yang benar-benar dihitung per token;
 * untuk MoE: dense + top-k expert + shared per lapis). */
QcSpace *qc_space_new_for_model(uint64_t active_params, size_t max_elems);
void     qc_space_free(QcSpace *sp);
int      qc_has_avx2(const QcSpace *sp);

/* Kuantisasi aktivasi per blok 32 (skala = maxabs/127 atau /32767). */
void qc_quantize_q8(const float *x, int8_t *q8, float *scale, size_t n);
void qc_quantize_q16(const float *x, int16_t *q16, float *scale, size_t n);

/* Dekuantisasi tensor blok (n_blok * blok 32 elemen). */
void qc_dequant_q4(const QcSpace *sp, const uint8_t *p, float *out, size_t n_blok);
void qc_dequant_q8(const QcSpace *sp, const uint8_t *p, float *out, size_t n_blok);

/* Dot produk langsung terhadap blok terkuantisasi. */
float qc_dot_q4_f32(const QcSpace *sp, const uint8_t *q4m, const float *x, size_t n_blok);
float qc_dot_q4_q16(const QcSpace *sp, const uint8_t *q4m, const int16_t *q16,
                    const float *scale, size_t n_blok);
float qc_dot_q4_q8(const QcSpace *sp, const uint8_t *q4m, const int8_t *q8,
                   const float *scale, size_t n_blok);
float qc_dot_q8_f32(const QcSpace *sp, const uint8_t *q8m, const float *x, size_t n_blok);

/* Matvec baris-per-baris; aktivasi dikuantisasi sekali ke ruang ini
 * lalu dipakai ulang untuk semua baris.
 *   qc_matvec_q4: matriks INT4 (rows x cols, cols kelipatan 32)
 *   qc_matvec_q8: matriks INT8 Q8_0 (rows x cols, cols kelipatan 32) */
void qc_matvec_q4(const QcSpace *sp, const uint8_t *mat, const float *x,
                  float *y, uint32_t rows, uint32_t cols);
void qc_matvec_q8(const QcSpace *sp, const uint8_t *mat, const float *x,
                  float *y, uint32_t rows, uint32_t cols);

/* Statistik softmax satu pass atas vektor logits: probabilitas
 * token terpilih, probabilitas + id argmax, dan entropy (nats).
 * Inilah nilai probabilitas yang diambil berurut pada saat
 * komputasi tiap posisi selesai — sebelum token dicetak dan
 * sebelum komputasi posisi berikutnya dimulai. */
typedef struct { float p_top1; int top1; float entropy; } QcProbStats;
float qc_softmax_stats(const float *logits, size_t n, int chosen,
                       QcProbStats *stats_out);

/* --- Pipeline token bergiliran ---------------------------------------
 * Pola komputasi per token: token yang sudah dihasilkan (forward +
 * sampling selesai di thread produser) langsung diantrekan, lalu
 * diproses/dicetak oleh thread consumer selagi produser melanjutkan
 * komputasi token berikutnya di ruang komputasi. qc_pipe_push bersifat
 * non-blocking selama antrean belum penuh; qc_pipe_close menutup
 * antrean, menunggu consumer mengeringkan sisa token, lalu join. */
typedef struct QcPipe QcPipe;
typedef void (*QcEmitFn)(int token_id, void *user);

QcPipe *qc_pipe_new(QcEmitFn emit, void *user);
int     qc_pipe_push(QcPipe *pipe, int token_id); /* 0 ok, -1 gagal/tutup */
void    qc_pipe_close(QcPipe *pipe);

#endif /* QNM_COMPUTE_H */
