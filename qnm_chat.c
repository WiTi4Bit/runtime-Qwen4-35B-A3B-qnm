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
 * qnm_chat.c - Chat murni C (CPU-only) untuk berkas model .qnm
 * hasil konverter qnm_quant.c (format QNM1).
 *
 * Fokus: inferensi CPU murni (tanpa GPU/pustaka eksternal) sebagai
 * implementasi mandiri alternatif; format berkas QNM v3, kernel SIMD,
 * dan algoritma kuantisasinya adalah rancangan sendiri.
 * =====================================================================
 * Berkas .qnm berisi:
 *   [ magic "QNM1" ][ metadata_len ][ metadata TLV ]
 *   [ index_len ][ index JSON ][ payload tensor ]
 *
 * Metadata TLV menanam config.json dan tokenizer.qnm (KV QNM hasil
 * parse tokenizer sumber di qnm_quant.c; format QNM versi 3 saja)
 * sehingga satu berkas sudah cukup untuk chat. Payload tensor
 * pola baku QNM per tensor (offset sejajar 32 byte):
 *   - q4m              : Q4_0 (skala f16 + nibble terblok)
 *   - qnm (norm)       : Q8_0 (skala f16 + int8 dua komplemen)
 *   - raw              : tensor non-float apa adanya
 *
 * Fitur:
 *   - mmap berkas .qnm (tanpa menyalin bobot ke RAM)
 *   - parser container QNM1, metadata TLV, dan index JSON
 *   - tokenizer dari KV QNM tertanam (tokens/scores/types/merges
 *     hasil parse qnm_quant.c; encoding byte-unicode -> BPE JSON,
 *     encoding raw -> SentencePiece)
 *   - arsitektur Gemma-2/3 (embed_scale, 4 norm per layer, GQA,
 *     sliding window per layer, q_norm/k_norm, lm_head tied)
 *   - arsitektur Llama-3.x (mis. Llama-3.2-3B): 2 norm/layer, SiLU,
 *     RoPE llama3, GQA, lm_head tied, softmax, template header chat,
 *     tokenizer BPE byte-level dari KV QNM
 *   - KV-cache persisten antar giliran, pemangkasan giliran lama saat penuh
 *   - attention DR9 (default, mengikuti runtime.py) atau softmax
 *   - sampling temperature / top-k / top-p / repetition penalty
 *   - mode chat interaktif (perintah /read untuk konteks berkas,
 *     /save untuk menulis transkrip) dan one-shot
 *   - kernel Q4M x Q16 integer AVX2/FMA (fallback skalar)
 *   - Gemma4 (folder nvidia): per-layer embeddings (PLE), KV sharing antar-layer,
 *     MLP double-wide di layer shared, rope proportional parsial + v-norm
 *
 * Lingkungan:
 *   QNM_CHAT_EXACT=1        paksa dot Q4M x FP32 (paling presisi, lebih lambat)
 *   QNM_CHAT_ACT=q8         aktivasi Q8 (kernel batch per blok; default Q16)
 *   QNM_CHAT_AFFINITY=0     matikan pin thread pool (default aktif)
 *   QNM_CHAT_PRIORITY=high  (Windows) prioritas proses HIGH
 *   QNM_CHAT_NO_POPULATE=1  matikan prefault mmap (Linux; model > RAM)
 *   QNM_CHAT_POLL=N         level spin thread pool 0..100 (default 50)
 *   QNM_CHAT_RESIDENT_CAP_MB=N cap working set MiB (default tanpa cap)
 *
 * Kernel dot per blok straight-line SIMD (tanpa looping per elemen):
 *   Q4M x Q16/Q8 AVX2 memproses 4 blok sekaligus dengan konversi
 *   skala f16 vektor; sisa blok ditangani fallthrough per blok.
 *
 * Build:
 *   gcc -O3 -std=c11 -D_GNU_SOURCE -msse2 -pthread \
 *       -o qnm_chat qnm_chat.c qnm_runtime.c compute.c -lm
 *
 * Contoh:
 *   ./qnm_chat /home/witi/data/gemma3-4b-it-text-q4m/model.qnm
 *   ./qnm_chat /home/witi/data/gemma3-4b-it-text-q4m -p "Halo, siapa kamu?"
 *
 * Catatan: aplikasi ini tidak memakai pustaka eksternal/CUDA. Semua forward
 * pass dan tokenizer diimplementasikan di berkas ini + qnm_runtime.c + compute.c.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <stdarg.h>
#include <setjmp.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <ctype.h>
#include <limits.h>
#ifndef _WIN32
#include <unistd.h>
#include <pthread.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#include <windows.h>
#include <process.h>
#include <io.h>
#include <malloc.h>
#endif
#include <sys/stat.h>
#include <sys/types.h>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#define POOL_RELAX() _mm_pause()
#elif defined(__aarch64__) || defined(__arm__)
#define POOL_RELAX() __asm__ volatile("yield" ::: "memory")
#else
#define POOL_RELAX() ((void)0)
#endif

#include "qnm_runtime.h"
#include "compute.h"

#ifdef _WIN32
#ifndef STDIN_FILENO
#define STDIN_FILENO 0
#endif
#ifndef PATH_MAX
#define PATH_MAX MAX_PATH
#endif
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
#define witi_aligned_free(p) _aligned_free(p)
#define posix_memalign(pptr, align, sz)     ((*(pptr) = _aligned_malloc((sz), (align))) ? 0 : ENOMEM)
#define qnm_getpid() ((unsigned int)GetCurrentProcessId())

static ptrdiff_t witi_getline(char **lineptr, size_t *n, FILE *stream) {
    if (!lineptr || !n || !stream) return -1;
    if (!*lineptr || *n == 0) {
        *n = 256;
        *lineptr = (char *)malloc(*n);
        if (!*lineptr) return -1;
    }
    size_t pos = 0;
    for (;;) {
        int c = fgetc(stream);
        if (c == EOF) {
            if (pos == 0) return -1;
            break;
        }
        if (pos + 2 > *n) {
            size_t nc = (*n) * 2;
            char *np = (char *)realloc(*lineptr, nc);
            if (!np) return -1;
            *lineptr = np;
            *n = nc;
        }
        (*lineptr)[pos++] = (char)c;
        if (c == '\n') break;
    }
    (*lineptr)[pos] = '\0';
    return (ptrdiff_t)pos;
}
#else
#define witi_aligned_free(p) free(p)
#define qnm_getpid() ((unsigned int)getpid())
#endif

#ifndef QNM_ENGINE_H
#define QNM_ENGINE_H
#ifdef _WIN32
#define QNM_CALL __stdcall
#else
#define QNM_CALL
#endif
typedef void (QNM_CALL *qnm_token_cb)(const char *utf8, int len, void *user);
typedef void (QNM_CALL *qnm_log_cb)(const char *msg, void *user);
enum {
    QNM_STOP_EOS = 0,
    QNM_STOP_CANCEL = 1,
    QNM_STOP_CONTEXT = 2,
    QNM_STOP_LIMIT = 3,
    QNM_STOP_ERROR = 4
};
typedef struct {
    const char *model_path;
    const char *system;
    int         ctx;
    int         threads;
    float       temp;
    int         top_k;
    float       top_p;
    float       rep_penalty;
    int         rep_window;
    unsigned int seed;
    int         exact;
    int         act_q8;
} qnm_engine_options;
typedef struct {
    int    tokens;
    double seconds;
    double tokens_per_second;
    int    stop_reason;
    int    n_past;
    int    context_size;
} qnm_engine_stats;
#endif

#define QNM_CHAT_VERSION "3.0-qnm"
#define MAX_TENSORS       32768 /* MiniCPM5-MoE saja 13269 tensor (expert per tensor) */
#define MAX_THREADS       32
#define MAX_DIM           8

/* Mode pembobotan attention. Default: DR9 (sama dengan runtime.py). */
typedef enum {
    ATTN_DR9 = 0,
    ATTN_SOFTMAX
} AttentionMode;

static AttentionMode g_attention_mode = ATTN_DR9;

static const char *attention_name(AttentionMode m) {
    return m == ATTN_SOFTMAX ? "softmax" : "dr9";
}

/* ========================================================================
 *  UTILITAS UMUM
 * ======================================================================== */
/* -- jembatan DLL -----------------------------------------------------------
 * Saat dipakai sebagai DLL, fatal() tidak boleh exit(1): itu akan menutup
 * proses WinUI 3. Guard longjmp menangkap error saat init/generate. */
static jmp_buf  g_engine_jmp;
static int      g_engine_guard = 0;
static int      g_engine_ready = 0;
static char     g_engine_err[512] = "";
static char     g_engine_info[512] = "";
static qnm_log_cb g_log_cb = NULL;
static void       *g_log_ud = NULL;

static void engine_logf(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (g_log_cb) {
        g_log_cb(buf, g_log_ud);
    } else {
        fputs(buf, stderr);
        fflush(stderr);
    }
}

static void engine_set_err(const char *s) {
    snprintf(g_engine_err, sizeof(g_engine_err), "%s", s ? s : "error");
}

static void fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    snprintf(g_engine_err, sizeof(g_engine_err), "qnm_chat: ");
    size_t n = strlen(g_engine_err);
    if (n < sizeof(g_engine_err))
        vsnprintf(g_engine_err + n, sizeof(g_engine_err) - n, fmt, ap);
    va_end(ap);

    if (!g_engine_guard) {
        fprintf(stderr, "%s\n", g_engine_err);
        exit(1);
    }
    longjmp(g_engine_jmp, 1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) fatal("kehabisan memori (%zu byte)", n);
    return p;
}

static void *xcalloc(size_t n, size_t s) {
    void *p = calloc(n ? n : 1, s ? s : 1);
    if (!p) fatal("kehabisan memori (%zu x %zu byte)", n, s);
    return p;
}

static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) fatal("kehabisan memori (%zu byte)", n);
    return q;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s);
    char *p = xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

#ifdef _WIN32
static double now_sec(void) {
    static LARGE_INTEGER freq;
    static int init = 0;
    LARGE_INTEGER ctr;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart / (double)freq.QuadPart;
}
#else
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif


/* vektor id token yang bisa tumbuh */
typedef struct {
    int   *v;
    size_t n, cap;
} IdVec;

static void idvec_init(IdVec *a) {
    a->v = NULL; a->n = 0; a->cap = 0;
}

static void idvec_push(IdVec *a, int x) {
    if (a->n == a->cap) {
        a->cap = a->cap ? a->cap * 2 : 64;
        a->v = xrealloc(a->v, a->cap * sizeof(int));
    }
    a->v[a->n++] = x;
}

static void idvec_free(IdVec *a) {
    free(a->v);
    a->v = NULL; a->n = a->cap = 0;
}

/* buffer string yang bisa tumbuh */
typedef struct {
    char  *s;
    size_t n, cap;
} StrBuf;

static void sb_init(StrBuf *b) {
    b->s = NULL; b->n = 0; b->cap = 0;
}

static void sb_need(StrBuf *b, size_t extra) {
    if (b->n + extra + 1 > b->cap) {
        size_t nc = b->cap ? b->cap : 128;
        while (nc < b->n + extra + 1) nc *= 2;
        b->s = xrealloc(b->s, nc);
        b->cap = nc;
    }
}

static void sb_append_n(StrBuf *b, const char *s, size_t n) {
    sb_need(b, n);
    memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
}

static void sb_append(StrBuf *b, const char *s) {
    sb_append_n(b, s, strlen(s));
}

static void sb_free(StrBuf *b) {
    free(b->s);
    b->s = NULL; b->n = b->cap = 0;
}

static void out_putc(unsigned char c) {
    fputc(c, stdout);
}

/* Token sink dipakai engine DLL; CLI tetap menulis ke stdout. */
static qnm_token_cb g_token_cb = NULL;
static void        *g_token_ud = NULL;
static volatile int g_cancel_req = 0;
static int          g_stream = 0;       /* --stream: flush stdout tiap token */
static StrBuf      *g_emit_capture = NULL; /* tangkap teks jawaban untuk /save */

static void emit_token_bytes(const char *s, size_t n) {
    if (g_emit_capture) sb_append_n(g_emit_capture, s, n);
    if (g_token_cb) {
        g_token_cb(s, (int)n, g_token_ud);
        return;
    }
    for (size_t i = 0; i < n; i++) out_putc((unsigned char)s[i]);
}

/* trim spasi ASCII di kedua ujung (setara filter trim template chat) */
static void trim_range(const char *s, size_t n, const char **out, size_t *out_n) {
    size_t a = 0, b = n;
    while (a < b && isspace((unsigned char)s[a])) a++;
    while (b > a && isspace((unsigned char)s[b - 1])) b--;
    *out = s + a;
    *out_n = b - a;
}

/* ========================================================================
 *  PARSER JSON (DOM) + ARENA
 * ======================================================================== */
typedef enum {
    J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ
} JType;

typedef struct JVal JVal;
struct JVal {
    JType    t;
    double   num;
    int      b;
    char    *str;
    size_t   slen;

    JVal   **arr;
    size_t   alen, acap;

    char   **keys;
    JVal   **vals;
    size_t   olen, ocap;
};

typedef struct {
    char  *buf;
    size_t cap, used;
} Arena;

typedef struct {
    const char *p, *end;
    Arena      *a;
    int         err;
    int         depth;
} JParser;

static void *ar_alloc(Arena *a, size_t n) {
    n = (n + 15u) & ~(size_t)15u;
    if (!a->buf || a->used + n > a->cap) return NULL;
    void *p = a->buf + a->used;
    a->used += n;
    return p;
}

static JVal *jnew(JParser *ps, JType t) {
    JVal *v = (JVal *)ar_alloc(ps->a, sizeof(JVal));
    if (!v) { ps->err = 1; return NULL; }
    memset(v, 0, sizeof(*v));
    v->t = t;
    return v;
}

static void jws(JParser *ps) {
    while (ps->p < ps->end) {
        char c = *ps->p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ps->p++;
        else break;
    }
}

static int hexval(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_hex4(const char *s, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hexval((unsigned char)s[i]);
        if (h < 0) return 0;
        v = (v << 4) | (uint32_t)h;
    }
    *out = v;
    return 1;
}

static char *utf8_put(uint32_t cp, char *o) {
    if (cp <= 0x7Fu) {
        *o++ = (char)cp;
    } else if (cp <= 0x7FFu) {
        *o++ = (char)(0xC0u | (cp >> 6));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0xFFFFu) {
        *o++ = (char)(0xE0u | (cp >> 12));
        *o++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    } else {
        *o++ = (char)(0xF0u | (cp >> 18));
        *o++ = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        *o++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    }
    return o;
}

static char *jparse_string(JParser *ps, size_t *out_len) {
    if (ps->p >= ps->end || *ps->p != '"') { ps->err = 1; return NULL; }
    const char *start = ps->p + 1;
    const char *q = start;

    while (q < ps->end) {
        unsigned char c = (unsigned char)*q;
        if (c == '"') break;
        if (c == '\\') {
            q++;
            if (q >= ps->end) { ps->err = 1; return NULL; }
            if (*q == 'u') {
                if (q + 4 >= ps->end) { ps->err = 1; return NULL; }
                q += 5;
            } else {
                q++;
            }
        } else {
            q++;
        }
    }
    if (q >= ps->end) { ps->err = 1; return NULL; }

    size_t raw = (size_t)(q - start);
    char *out = (char *)ar_alloc(ps->a, raw + 1);
    if (!out) { ps->err = 1; return NULL; }

    char *o = out;
    const char *s = start;
    while (s < q) {
        unsigned char c = (unsigned char)*s++;
        if (c != '\\') {
            *o++ = (char)c;
            continue;
        }
        if (s >= q) { ps->err = 1; return NULL; }
        c = (unsigned char)*s++;
        switch (c) {
            case '"':  *o++ = '"';  break;
            case '\\': *o++ = '\\'; break;
            case '/':  *o++ = '/';  break;
            case 'b':  *o++ = '\b'; break;
            case 'f':  *o++ = '\f'; break;
            case 'n':  *o++ = '\n'; break;
            case 'r':  *o++ = '\r'; break;
            case 't':  *o++ = '\t'; break;
            case 'u': {
                if (s + 4 > q) { ps->err = 1; return NULL; }
                uint32_t cp = 0;
                if (!parse_hex4(s, &cp)) { ps->err = 1; return NULL; }
                s += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu &&
                    s + 6 <= q && s[0] == '\\' && s[1] == 'u') {
                    uint32_t lo = 0;
                    if (parse_hex4(s + 2, &lo) &&
                        lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        s += 6;
                    }
                }
                if (cp == 0 || (cp >= 0xD800u && cp <= 0xDFFFu) || cp > 0x10FFFFu)
                    cp = 0xFFFDu;
                o = utf8_put(cp, o);
                break;
            }
            default:
                ps->err = 1;
                return NULL;
        }
    }
    *o = 0;
    ps->p = q + 1;
    if (out_len) *out_len = (size_t)(o - out);
    return out;
}

static JVal *jparse_value(JParser *ps, int depth);

static int jarr_push(JParser *ps, JVal *a, JVal *item) {
    if (a->alen == a->acap) {
        size_t nc = a->acap ? a->acap * 2 : 8;
        JVal **nv = (JVal **)ar_alloc(ps->a, nc * sizeof(JVal *));
        if (!nv) { ps->err = 1; return 0; }
        if (a->arr) memcpy(nv, a->arr, a->alen * sizeof(JVal *));
        a->arr = nv;
        a->acap = nc;
    }
    a->arr[a->alen++] = item;
    return 1;
}

static int jobj_push(JParser *ps, JVal *o, char *key, JVal *val) {
    if (o->olen == o->ocap) {
        size_t nc = o->ocap ? o->ocap * 2 : 8;
        char **nk = (char **)ar_alloc(ps->a, nc * sizeof(char *));
        JVal **nv = (JVal **)ar_alloc(ps->a, nc * sizeof(JVal *));
        if (!nk || !nv) { ps->err = 1; return 0; }
        if (o->keys) {
            memcpy(nk, o->keys, o->olen * sizeof(char *));
            memcpy(nv, o->vals, o->olen * sizeof(JVal *));
        }
        o->keys = nk;
        o->vals = nv;
        o->ocap = nc;
    }
    o->keys[o->olen] = key;
    o->vals[o->olen] = val;
    o->olen++;
    return 1;
}

static JVal *jparse_number(JParser *ps) {
    char tmp[96];
    size_t n = 0;
    const char *s = ps->p;

    while (s < ps->end && n + 1 < sizeof(tmp)) {
        char c = *s;
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' ||
            c == '.' || c == 'e' || c == 'E') {
            tmp[n++] = c;
            s++;
        } else {
            break;
        }
    }
    if (n == 0) { ps->err = 1; return NULL; }
    tmp[n] = 0;
    char *ep = NULL;
    errno = 0;
    double v = strtod(tmp, &ep);
    if (ep == tmp) { ps->err = 1; return NULL; }

    JVal *jv = jnew(ps, J_NUM);
    if (!jv) return NULL;
    jv->num = v;
    ps->p = s;
    return jv;
}

static JVal *jparse_value(JParser *ps, int depth) {
    if (depth > 64) { ps->err = 1; return NULL; }
    jws(ps);
    if (ps->p >= ps->end) { ps->err = 1; return NULL; }

    char c = *ps->p;
    if (c == '"') {
        size_t n = 0;
        char *s = jparse_string(ps, &n);
        if (!s) return NULL;
        JVal *v = jnew(ps, J_STR);
        if (!v) return NULL;
        v->str = s;
        v->slen = n;
        return v;
    }
    if (c == '{') {
        JVal *o = jnew(ps, J_OBJ);
        if (!o) return NULL;
        ps->p++;
        jws(ps);
        if (ps->p < ps->end && *ps->p == '}') { ps->p++; return o; }
        for (;;) {
            jws(ps);
            size_t kn = 0;
            char *k = jparse_string(ps, &kn);
            if (!k) return NULL;
            (void)kn;
            jws(ps);
            if (ps->p >= ps->end || *ps->p != ':') { ps->err = 1; return NULL; }
            ps->p++;
            JVal *v = jparse_value(ps, depth + 1);
            if (!v) return NULL;
            if (!jobj_push(ps, o, k, v)) return NULL;
            jws(ps);
            if (ps->p < ps->end && *ps->p == ',') { ps->p++; continue; }
            if (ps->p < ps->end && *ps->p == '}') { ps->p++; break; }
            ps->err = 1;
            return NULL;
        }
        return o;
    }
    if (c == '[') {
        JVal *a = jnew(ps, J_ARR);
        if (!a) return NULL;
        ps->p++;
        jws(ps);
        if (ps->p < ps->end && *ps->p == ']') { ps->p++; return a; }
        for (;;) {
            JVal *v = jparse_value(ps, depth + 1);
            if (!v) return NULL;
            if (!jarr_push(ps, a, v)) return NULL;
            jws(ps);
            if (ps->p < ps->end && *ps->p == ',') { ps->p++; continue; }
            if (ps->p < ps->end && *ps->p == ']') { ps->p++; break; }
            ps->err = 1;
            return NULL;
        }
        return a;
    }
    if (c == 't' && ps->end - ps->p >= 4 && !memcmp(ps->p, "true", 4)) {
        ps->p += 4;
        JVal *v = jnew(ps, J_BOOL);
        if (v) v->b = 1;
        return v;
    }
    if (c == 'f' && ps->end - ps->p >= 5 && !memcmp(ps->p, "false", 5)) {
        ps->p += 5;
        JVal *v = jnew(ps, J_BOOL);
        if (v) v->b = 0;
        return v;
    }
    if (c == 'n' && ps->end - ps->p >= 4 && !memcmp(ps->p, "null", 4)) {
        ps->p += 4;
        return jnew(ps, J_NULL);
    }
    if (c == '-' || (c >= '0' && c <= '9')) return jparse_number(ps);

    ps->err = 1;
    return NULL;
}

static JVal *json_parse(const char *src, size_t len, Arena *a) {
    JParser ps;
    ps.p = src;
    ps.end = src + len;
    ps.a = a;
    ps.err = 0;
    ps.depth = 0;

    JVal *v = jparse_value(&ps, 0);
    if (ps.err || !v) return NULL;
    jws(&ps);
    if (ps.p != ps.end) return NULL;
    return v;
}


static JVal *jget(const JVal *o, const char *key) {
    if (!o || o->t != J_OBJ) return NULL;
    size_t kl = strlen(key);
    for (size_t i = 0; i < o->olen; i++) {
        if (o->keys[i] && strlen(o->keys[i]) == kl &&
            !memcmp(o->keys[i], key, kl))
            return o->vals[i];
    }
    return NULL;
}

static double jnum(const JVal *v, double def) {
    return (v && v->t == J_NUM) ? v->num : def;
}

static int jbool(const JVal *v, int def) {
    return (v && v->t == J_BOOL) ? v->b : def;
}

static const char *jstr(const JVal *v, const char *def) {
    return (v && v->t == J_STR) ? v->str : def;
}

/* Cari key di root; untuk model multimodal, prioritaskan text_config. */
static JVal *cfg_find(JVal *root, const char *key) {
    if (!root) return NULL;
    JVal *tc = jget(root, "text_config");
    if (tc && tc->t == J_OBJ) {
        JVal *v = jget(tc, key);
        if (v) return v;
    }
    return jget(root, key);
}

static int cfg_i(JVal *root, const char *key, int def) {
    JVal *v = cfg_find(root, key);
    return (v && v->t == J_NUM) ? (int)v->num : def;
}

static double cfg_f(JVal *root, const char *key, double def) {
    JVal *v = cfg_find(root, key);
    return (v && v->t == J_NUM) ? v->num : def;
}

/* ========================================================================
 *  KONFIGURASI MODEL
 * ======================================================================== */
#define MAX_LAYERS 512

typedef struct {
    int   n_layer;
    int   n_embd;
    int   n_head;
    int   n_kv;
    int   head_dim;
    int   global_head_dim;   /* Gemma4: head_dim layer full_attention */
    int   ple_dim;           /* Gemma4: hidden_size_per_layer_input */
    int   n_kv_shared;       /* Gemma4: jumlah layer terakhir berbagi KV */
    int   n_ff;
    int   n_ff_max;          /* maks intermediate antar-layer (double-wide Gemma4) */
    int   n_vocab;
    int   n_ctx;
    int   ctx_max;
    int   sliding_window;
    int   use_sliding_window; /* Qwen2: false pada Qwen2.5-Coder walau sliding_window tertulis */
    int   sliding_pattern;
    int   has_layer_types;
    uint8_t layer_local[MAX_LAYERS];
    int   q_dim, kv_dim;
    int   bos;
    int   n_eos;
    int   eos[8];
    float eps;
    float rope_theta;
    float rope_local;
    float rope_factor;   /* faktor linear RoPE global; 1.0 = tanpa skala */
    int   rope_linear;   /* 1 bila config memakai rope_type=linear */
    int   rope_llama3;   /* 1 bila config memakai rope_type=llama3 (Llama-3.2) */
    float rope_llama3_factor;      /* rope_scaling.factor (32.0 pada 3.2-3B) */
    float rope_low_freq_factor;    /* rope_scaling.low_freq_factor (1.0) */
    float rope_high_freq_factor;   /* rope_scaling.high_freq_factor (4.0) */
    float rope_orig_ctx_len;       /* rope_scaling.original_max_position_embeddings */
    float rope_partial_full; /* Gemma4: fraksi dimensi dirotasi (full_attention) */
    float attn_scale;
    float embed_scale;
    float attn_softcap;
    float logit_softcap;
    int   attention_bias;
    int   n_routed_experts;      /* MiniCPM5 MoE */
    int   num_experts_per_tok;
    int   moe_intermediate;
    int   n_shared_experts;
    int   use_gated_attention;
    int   norm_topk_prob;
    int   n_group, topk_group;
    float routed_scaling_factor;
    /* Qwen4-MoE */
    int   hc_count, hc_lowrank;
    int   lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, lin_conv_kernel;
    int   ple_conv_kernel, ple_embed_dim, ngram_size, heads_per_ngram;
    int   shared_intermediate;
    float partial_rotary;
    uint8_t layer_linear[MAX_LAYERS];
} Config;

static Config g_cfg;

/* Model encoder E5 (multilingual-e5-small) dalam format .qnm. */
static int g_e5 = 0;

/* Gemma4 (folder nvidia): PLE, KV sharing, head_dim per tipe layer. */
static int g_gemma4 = 0;

/* Gemma2: sliding window berselang-seling (layer genap lokal, ganjil
 * global), tanpa q_norm/k_norm, softcap atensi 50, embed_scale sqrt(n). */
static int g_gemma2 = 0;

/* Gemma 1 / CodeGemma (model_type "gemma"/"codegemma"): 2 norm/layer
 * gaya Llama (post_attention_layernorm = norm sebelum MLP, tanpa
 * pre/post_feedforward_layernorm), sliding window di semua layer,
 * rope_theta global, embed_scale sqrt(n), norm (1+w) gaya Gemma. */
static int g_gemma1 = 0;

/* Qwen2/2.5 dense (model_type "qwen2", mis. Qwen2.5-Coder-3B-Instruct):
 * topologi 2-norm gaya Llama + bias q/k/v_proj, SiLU, embedding tanpa
 * skala, norm w apa adanya, rope_theta global, ChatML. */
static int g_qwen2 = 0;

/* MiniCPM5 MoE (model_type "minicpm5_moe", mis. MiniCPM5-15B-A2.5B):
 * 2 norm/layer gaya Llama (RMSNorm w apa adanya, embedding tanpa
 * skala, SiLU), gated attention (q_proj ganda: q lalu gate sigmoid),
 * MoE setelah layer dense pertama (router sigmoid+correction bias,
 * routed expert top-k ternormalisasi x routed_scaling_factor,
 * plus shared expert), ChatML + <think> di prompt generasi. */
static int g_minicpm5 = 0;

/* Qwen4 MoE (model_type "qwen4_moe_text"): jalur forward khusus —
 * hyper-connection (hc_count stream), GatedDeltaNet pada layer
 * linear_attention, full attention berp gerbang output pada layer
 * full_attention, MoE expert fused + shared expert sigmoid-gated,
 * dan PLE ngram pada layer ple_layer_ids. Lihat forward_token_qwen4. */
static int g_qwen4 = 0;

/* Cap resident (working set) proses, byte; 0 = nonaktif (default).
 * Bila diisi lewat env QNM_CHAT_RESIDENT_CAP_MB, cap dipasang lewat
 * compute.c (qc_resident_cap/qc_trim_resident). Tanpa cap, halaman
 * mmap dikelola OS (standby/page cache) sesuai tekanan RAM. */
static size_t g_resident_cap = 0;

/* Llama (model_type="llama", mis. Llama-3.2-3B): tanpa embed_scale,
 * tanpa +1 pada bobot norm, 2 norm/layer (post_attention_layernorm
 * sebelum MLP), MLP SiLU, RoPE llama3, tokenizer.json BPE byte-level,
 * template chat header <|start_header_id|>...<|eot_id|>. */
static int g_llama = 0;
static int g_first_shared = 0;      /* indeks layer shared pertama (reuse KV) */
static int g_prod_sliding = -1;     /* layer produsen KV sliding terakhir */
static int g_prod_full = -1;        /* layer produsen KV full terakhir */
static int g_cache_slot[MAX_LAYERS]; /* slot cache KV per layer (-1 = shared) */

static int layer_is_local(int l) {
    if (g_llama) return 0;   /* Llama text biasa: full attention semua layer */
    if (g_cfg.has_layer_types) return g_cfg.layer_local[l] != 0;
    /* Gemma2: pola tetap, layer genap sliding, layer ganjil global. */
    if (g_gemma2) return g_cfg.sliding_window > 0 && (l % 2 == 0);
    /* Gemma 1/CodeGemma: sliding window (4096) di semua layer. */
    if (g_gemma1) return g_cfg.sliding_window > 0;
    /* Qwen2.5: sliding hanya bila use_sliding_window (Coder-3B: false =
     * full attention semua layer walau sliding_window=32768 tertulis). */
    if (g_qwen2) return g_cfg.use_sliding_window && g_cfg.sliding_window > 0;
    /* MiniCPM5: tanpa sliding window (mask kausal penuh). */
    if (g_minicpm5) return 0;
    return g_cfg.sliding_window > 0 &&
           ((l + 1) % g_cfg.sliding_pattern != 0);
}

/* Terapkan satu entri rope_parameters/rope_scaling. */
static void rope_entry_apply(JVal *e, float *theta,
                             float *factor, int *linear) {
    if (!e || e->t != J_OBJ) return;
    JVal *th = jget(e, "rope_theta");
    if (th && th->t == J_NUM && theta) *theta = (float)th->num;

    const char *rt = jstr(jget(e, "rope_type"), jstr(jget(e, "type"), ""));
    double f = jnum(jget(e, "factor"), 1.0);
    if (factor && linear && strcmp(rt, "linear") == 0 && f > 1.0) {
        *linear = 1;
        *factor = (float)f;
    }
}

static void config_load(const char *json, size_t len, int user_ctx) {
    size_t cap = len * 8u + 256u * 1024u;
    if (cap < 1024u * 1024u) cap = 1024u * 1024u;
    Arena ar;
    ar.buf = xmalloc(cap);
    ar.cap = cap;
    ar.used = 0;

    JVal *root = json_parse(json, len, &ar);
    if (!root || root->t != J_OBJ)
        fatal("config.json yang tertanam di .qnm tidak valid");

    memset(&g_cfg, 0, sizeof(g_cfg));
    {
        const char *mt = jstr(cfg_find(root, "model_type"), "");
        g_e5 = (strcmp(mt, "e5-qnm") == 0);
        g_gemma4 = (strncmp(mt, "gemma4", 6) == 0);
        g_gemma2 = (strncmp(mt, "gemma2", 6) == 0);
        g_gemma1 = (strcmp(mt, "gemma") == 0 || strncmp(mt, "codegemma", 9) == 0);
        g_qwen2 = (strncmp(mt, "qwen2", 5) == 0);
        g_minicpm5 = (strncmp(mt, "minicpm5", 8) == 0);
        g_qwen4 = (strncmp(mt, "qwen4", 5) == 0);
        g_llama = (strcmp(mt, "llama") == 0);
        if (!g_llama || !g_qwen2 || !g_minicpm5 || !g_qwen4) {
            /* Cadangan: architectures[0] bentuk LlamaForCausalLM /
             * Qwen2ForCausalLM (untuk .qnm lama berlabel generik). */
            JVal *archs = cfg_find(root, "architectures");
            if (archs && archs->t == J_ARR && archs->alen > 0) {
                const char *a0 = jstr(archs->arr[0], "");
                if (!strncmp(a0, "Llama", 5)) g_llama = 1;
                if (strcmp(a0, "Qwen2ForCausalLM") == 0) g_qwen2 = 1;
                if (strcmp(a0, "MiniCPM5MoEForCausalLM") == 0) g_minicpm5 = 1;
                if (strcmp(a0, "Qwen4MoeForCausalLM") == 0) g_qwen4 = 1;
            }
        }
    }
    g_cfg.n_layer = cfg_i(root, "num_hidden_layers", 0);
    g_cfg.n_embd  = cfg_i(root, "hidden_size", 0);
    g_cfg.n_head  = cfg_i(root, "num_attention_heads", 0);
    g_cfg.n_kv    = cfg_i(root, "num_key_value_heads", g_cfg.n_head);
    g_cfg.head_dim = cfg_i(root, "head_dim", 0);
    if (g_cfg.head_dim <= 0 && g_cfg.n_head > 0)
        g_cfg.head_dim = g_cfg.n_embd / g_cfg.n_head;
    g_cfg.global_head_dim = cfg_i(root, "global_head_dim", g_cfg.head_dim);
    if (g_cfg.global_head_dim <= 0) g_cfg.global_head_dim = g_cfg.head_dim;
    g_cfg.n_ff    = cfg_i(root, "intermediate_size", 0);
    if (g_cfg.n_ff <= 0) g_cfg.n_ff = cfg_i(root, "moe_intermediate_size", 0); /* Qwen4: tanpa intermediate dense */
    g_cfg.n_ff_max = g_cfg.n_ff;
    g_cfg.ple_dim = cfg_i(root, "hidden_size_per_layer_input", 0);
    g_cfg.n_kv_shared = cfg_i(root, "num_kv_shared_layers", 0);
    g_cfg.n_vocab = cfg_i(root, "vocab_size", 0);
    g_cfg.ctx_max = cfg_i(root, "max_position_embeddings", 32768);
    g_cfg.sliding_window = cfg_i(root, "sliding_window", 0);
    g_cfg.use_sliding_window = jbool(cfg_find(root, "use_sliding_window"), 0);
    g_cfg.sliding_pattern = cfg_i(root, "sliding_window_pattern", 0);
    g_cfg.eps = (float)cfg_f(root, "rms_norm_eps", 1e-6);
    g_cfg.rope_theta = (float)cfg_f(root, "rope_theta", 1000000.0);
    g_cfg.rope_local = (float)cfg_f(root, "rope_local_base_freq", 10000.0);
    g_cfg.rope_factor = 1.0f;
    g_cfg.rope_linear = 0;
    g_cfg.rope_llama3 = 0;
    g_cfg.rope_llama3_factor = 32.0f;
    g_cfg.rope_low_freq_factor = 1.0f;
    g_cfg.rope_high_freq_factor = 4.0f;
    g_cfg.rope_orig_ctx_len = 8192.0f;
    g_cfg.rope_partial_full = 1.0f;

    /* Gemma-3 memakai rope_parameters per jenis layer; Gemma-2 memakai
     * rope_scaling global. Keduanya didukung di sini. */
    JVal *rp = cfg_find(root, "rope_parameters");
    if (!rp) rp = cfg_find(root, "rope_scaling");
    if (rp && rp->t == J_OBJ) {
        JVal *full = jget(rp, "full_attention");
        JVal *sliding = jget(rp, "sliding_attention");
        if (full || sliding) {
            rope_entry_apply(full, &g_cfg.rope_theta,
                             &g_cfg.rope_factor, &g_cfg.rope_linear);
            rope_entry_apply(sliding, &g_cfg.rope_local, NULL, NULL);
            if (full) {
                JVal *pf = jget(full, "partial_rotary_factor");
                if (pf && pf->t == J_NUM) g_cfg.rope_partial_full = (float)pf->num;
            }
        } else {
            rope_entry_apply(rp, &g_cfg.rope_theta,
                             &g_cfg.rope_factor, &g_cfg.rope_linear);
            /* RoPE llama3 (Llama-3.2): frekuensi panjang gelombang
             * rendah dibagi factor, transisi halus di antaranya
             * (formula _compute_llama3_parameters di transformers). */
            const char *rt = jstr(jget(rp, "rope_type"),
                                  jstr(jget(rp, "type"), ""));
            if (!strcmp(rt, "llama3")) {
                g_cfg.rope_llama3 = 1;
                g_cfg.rope_llama3_factor =
                    (float)jnum(jget(rp, "factor"), 32.0);
                g_cfg.rope_low_freq_factor =
                    (float)jnum(jget(rp, "low_freq_factor"), 1.0);
                g_cfg.rope_high_freq_factor =
                    (float)jnum(jget(rp, "high_freq_factor"), 4.0);
                g_cfg.rope_orig_ctx_len = (float)jnum(
                    jget(rp, "original_max_position_embeddings"), 8192.0);
            }
        }
    }

    /* layer_types (Gemma-3) menentukan sliding vs full per layer. */
    JVal *lt = cfg_find(root, "layer_types");
    if (lt && lt->t == J_ARR && (int)lt->alen >= g_cfg.n_layer) {
        g_cfg.has_layer_types = 1;
        for (int l = 0; l < g_cfg.n_layer; l++) {
            const char *s = jstr(lt->arr[l], "");
            g_cfg.layer_local[l] = strcmp(s, "sliding_attention") == 0;
            g_cfg.layer_linear[l] = strstr(s, "linear") != NULL;
        }
    }

    double qscalar = cfg_f(root, "query_pre_attn_scalar", g_cfg.head_dim);
    if (qscalar <= 0) qscalar = g_cfg.head_dim;
    g_cfg.attn_scale = (float)(1.0 / sqrt(qscalar));
    if (g_gemma4) g_cfg.attn_scale = 1.0f; /* Gemma4: scaling=1.0, q/k dinorm RMS */
    g_cfg.embed_scale = g_e5 ? (float)cfg_f(root, "embed_scale", 1.0)
                       : (g_llama || g_qwen2 || g_minicpm5 || g_qwen4) ? 1.0f   /* Llama/Qwen2/MiniCPM5/Qwen4: tanpa skala */
                                 : sqrtf((float)g_cfg.n_embd);
    g_cfg.attn_softcap = (float)cfg_f(root, "attn_logit_softcapping", 0.0);
    g_cfg.logit_softcap = (float)cfg_f(root, "final_logit_softcapping", 0.0);
    g_cfg.attention_bias = jbool(cfg_find(root, "attention_bias"), 0);
    g_cfg.n_routed_experts = cfg_i(root, "n_routed_experts", 0);
    if (!g_cfg.n_routed_experts) g_cfg.n_routed_experts = cfg_i(root, "num_local_experts", 0);
    if (!g_cfg.n_routed_experts) g_cfg.n_routed_experts = cfg_i(root, "num_experts", 0);
    g_cfg.num_experts_per_tok = cfg_i(root, "num_experts_per_tok", 0);
    g_cfg.moe_intermediate = cfg_i(root, "moe_intermediate_size", 0);
    g_cfg.n_shared_experts = cfg_i(root, "n_shared_experts", 0);
    g_cfg.shared_intermediate = cfg_i(root, "shared_expert_intermediate_size", 0);
    g_cfg.hc_count = cfg_i(root, "hc_count", 1);
    g_cfg.hc_lowrank = cfg_i(root, "hc_lowrank", 0);
    g_cfg.lin_k_heads = cfg_i(root, "linear_num_key_heads", 0);
    g_cfg.lin_v_heads = cfg_i(root, "linear_num_value_heads", 0);
    g_cfg.lin_k_dim = cfg_i(root, "linear_key_head_dim", 0);
    g_cfg.lin_v_dim = cfg_i(root, "linear_value_head_dim", 0);
    g_cfg.lin_conv_kernel = cfg_i(root, "linear_conv_kernel_dim", 0);
    g_cfg.ple_conv_kernel = cfg_i(root, "ple_conv_kernel_size", 0);
    g_cfg.ple_embed_dim = cfg_i(root, "ple_embed_dim", 0);
    g_cfg.ngram_size = cfg_i(root, "ngram_size", 0);
    g_cfg.heads_per_ngram = cfg_i(root, "heads_per_ngram", 0);
    { double pr = cfg_f(root, "partial_rotary_factor", -1.0);
      if (pr < 0) { JVal *rp = cfg_find(root, "rope_parameters");
                    pr = rp ? jnum(jget(rp, "partial_rotary_factor"), 1.0) : 1.0; }
      g_cfg.partial_rotary = (float)pr; }
    g_cfg.use_gated_attention = jbool(cfg_find(root, "use_gated_attention"), 0);
    if (g_qwen4 && jget(root, "output_gate_type")) g_cfg.use_gated_attention = 1;
    g_cfg.norm_topk_prob = jbool(cfg_find(root, "norm_topk_prob"), (g_minicpm5 || g_qwen4) ? 1 : 0);
    g_cfg.n_group = cfg_i(root, "n_group", 1);
    g_cfg.topk_group = cfg_i(root, "topk_group", 1);
    g_cfg.routed_scaling_factor = (float)cfg_f(root, "routed_scaling_factor", 1.0);

    g_cfg.bos = cfg_i(root, "bos_token_id", g_qwen2 ? 151643 : 2);
    g_cfg.n_eos = 0;
    JVal *eos = cfg_find(root, "eos_token_id");
    if (eos) {
        if (eos->t == J_NUM) {
            g_cfg.eos[g_cfg.n_eos++] = (int)eos->num;
        } else if (eos->t == J_ARR) {
            for (size_t i = 0; i < eos->alen && g_cfg.n_eos < 8; i++) {
                if (eos->arr[i]->t == J_NUM)
                    g_cfg.eos[g_cfg.n_eos++] = (int)eos->arr[i]->num;
            }
        }
    }
    if (g_cfg.n_eos == 0) g_cfg.eos[g_cfg.n_eos++] = 1;

    if (g_cfg.n_layer <= 0 || g_cfg.n_layer > MAX_LAYERS ||
        g_cfg.n_embd <= 0 || g_cfg.n_head <= 0 ||
        g_cfg.head_dim <= 0 || g_cfg.n_ff <= 0 || g_cfg.n_vocab <= 0)
        fatal("config.json tidak lengkap (layer/embd/head/ff/vocab)");
    if (g_cfg.n_kv <= 0 || g_cfg.n_head % g_cfg.n_kv != 0)
        fatal("num_key_value_heads tidak valid");
    if (g_cfg.sliding_pattern <= 0)
        g_cfg.sliding_pattern = g_cfg.n_layer + 1;
    if (g_cfg.attention_bias && !g_e5 && !g_qwen2)
        fatal("attention_bias=true belum didukung (model ini bias=false)");
    if (g_minicpm5) {
        if (g_cfg.n_routed_experts <= 0 || g_cfg.num_experts_per_tok <= 0)
            fatal("config MiniCPM5 MoE tidak lengkap (routed_experts/top_k)");
        if (g_cfg.num_experts_per_tok > 64)
            fatal("num_experts_per_tok terlalu besar: %d", g_cfg.num_experts_per_tok);
        if (g_cfg.n_group != 1 || g_cfg.topk_group != 1)
            fatal("group top-k router MiniCPM5 (n_group/topk_group) belum didukung");
    }

    if (g_gemma4) {
        g_cfg.q_dim = g_cfg.n_head * g_cfg.global_head_dim;
        g_cfg.kv_dim = g_cfg.n_kv * g_cfg.global_head_dim;
    } else {
        g_cfg.q_dim = g_cfg.n_head * g_cfg.head_dim;
        g_cfg.kv_dim = g_cfg.n_kv * g_cfg.head_dim;
    }
    g_first_shared = g_cfg.n_layer;
    g_prod_sliding = g_prod_full = -1;
    for (int l = 0; l < g_cfg.n_layer; l++) g_cache_slot[l] = l;
    if (g_gemma4 && g_cfg.n_kv_shared > 0) {
        g_first_shared = g_cfg.n_layer - g_cfg.n_kv_shared;
        if (g_first_shared < 0) g_first_shared = 0;
        int slot = 0;
        for (int l = 0; l < g_cfg.n_layer; l++) {
            if (l < g_first_shared) {
                g_cache_slot[l] = slot++;
                if (layer_is_local(l)) g_prod_sliding = l; else g_prod_full = l;
            } else {
                g_cache_slot[l] = -1;
            }
        }
        for (int l = g_first_shared; l < g_cfg.n_layer; l++) {
            if (layer_is_local(l) && g_prod_sliding < 0)
                fatal("tidak ada layer produsen KV sliding untuk layer shared %d", l);
            if (!layer_is_local(l) && g_prod_full < 0)
                fatal("tidak ada layer produsen KV full untuk layer shared %d", l);
        }
    }

    int ctx = user_ctx > 0 ? user_ctx : 4096;
    if (ctx > g_cfg.ctx_max) ctx = g_cfg.ctx_max;
    if (ctx < 64) ctx = 64;
    g_cfg.n_ctx = ctx;

    free(ar.buf);
}

/* ========================================================================
 *  TOKENIZER SENTENCEPIECE BPE
 * ======================================================================== */
typedef struct {
    const char *s;
    uint32_t    len;
    float       score;
    uint8_t     type;      /* 1=NORMAL 2=UNKNOWN 3=CONTROL 4=USER 5=UNUSED 6=BYTE */
    uint32_t    id;
} Piece;

static Piece   *g_pieces = NULL;
static int      g_n_pieces = 0;
static int32_t *g_hash = NULL;
static uint32_t g_hash_mask = 0;

static uint8_t *g_atomic = NULL;      /* 1 = dicocokkan atomik */
static uint8_t *g_is_special = NULL;  /* 1 = special (tidak ditampilkan) */
static uint8_t *g_atomic_len = NULL;  /* panjang yang punya piece atomik */
static size_t   g_atomic_maxlen = 0;

static int      g_byte_id[256];
static int      g_unk_id = 3;
static int      g_end_turn_id = 106;
static uint8_t *g_stop_flag = NULL;
static uint8_t *g_disallow = NULL;
static int      g_nl_ids[8];
static int      g_n_nl = 0;

#define SP_PIECE "\xE2\x96\x81"   /* U+2581  */
#define SP_PIECE_LEN 3

static uint32_t hash_bytes(const void *p, size_t n) {
    const uint8_t *s = (const uint8_t *)p;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= s[i];
        h *= 16777619u;
    }
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return h;
}

static int find_piece_range(const char *s, uint32_t len) {
    if (!g_hash || g_n_pieces == 0) return -1;
    uint32_t idx = hash_bytes(s, len) & g_hash_mask;
    for (;;) {
        int32_t id = g_hash[idx];
        if (id < 0) return -1;
        Piece *p = &g_pieces[id];
        if (p->len == len && !memcmp(p->s, s, len)) return (int)id;
        idx = (idx + 1) & g_hash_mask;
    }
}

static void tok_build_hash(void) {
    uint32_t cap = 1;
    while (cap < (uint32_t)g_n_pieces * 2u) cap <<= 1;
    if (cap < 1024) cap = 1024;
    g_hash = xmalloc((size_t)cap * sizeof(int32_t));
    g_hash_mask = cap - 1;
    for (uint32_t i = 0; i < cap; i++) g_hash[i] = -1;

    for (int i = 0; i < g_n_pieces; i++) {
        Piece *p = &g_pieces[i];
        if (!p->s) continue;
        uint32_t idx = hash_bytes(p->s, p->len) & g_hash_mask;
        while (g_hash[idx] >= 0) idx = (idx + 1) & g_hash_mask;
        g_hash[idx] = i;
    }
}

static void tok_mark_special(int id) {
    if (id >= 0 && id < g_n_pieces) {
        g_is_special[id] = 1;
        g_atomic[id] = 1;
    }
}

static void tok_rebuild_atomic_lens(void) {
    free(g_atomic_len);
    g_atomic_len = NULL;
    g_atomic_maxlen = 0;
    for (int i = 0; i < g_n_pieces; i++) {
        if (!g_atomic[i]) continue;
        if (g_pieces[i].len > g_atomic_maxlen)
            g_atomic_maxlen = g_pieces[i].len;
    }
    if (g_atomic_maxlen == 0) return;
    g_atomic_len = xcalloc(g_atomic_maxlen + 1, 1);
    for (int i = 0; i < g_n_pieces; i++) {
        if (!g_atomic[i]) continue;
        size_t l = g_pieces[i].len;
        if (l <= g_atomic_maxlen) g_atomic_len[l] = 1;
    }
}

/* -- Tokenizer tokenizer.json (BPE byte-level, mis. Llama-3.2-3B) ----------
 * Repo HF Llama-3 tidak membawa tokenizer.model SentencePiece, hanya
 * tokenizer.json: vocab token->id (string byte-unicode GPT-2), merges
 * berpasangan [[A,B],...] (rank = urutan), added_tokens khusus, dan
 * pre-tokenizer Split (regex GPT-4) + ByteLevel. Representasi internal
 * di sini sama dengan jalur SentencePiece (Piece berisi byte teks asli),
 * sehingga encode/decode lain tidak perlu tahu asal formatnya. */
static int g_tok_json_mode = 0;
/* Tokenizer.json gaya SentencePiece: normalizer mengganti spasi ASCII
 * menjadi U+2581. Vocab berupa teks UTF-8 apa adanya (bukan byte-unicode
 * GPT-2), sehingga spasi dinormalisasi saat encode dan U+2581 dipulihkan
 * menjadi spasi saat decode. */
static int g_tok_metaspace = 0;

typedef struct {
    uint8_t *s;        /* byte hasil gabungan (tanpa terminator dihitung) */
    uint32_t len;
    int      rank;
    uint8_t  used;
} MergeEnt;

static MergeEnt *g_merges = NULL;
static uint32_t  g_merges_cap = 0;
static int32_t  *g_cp2byte = NULL;   /* codepoint byte-unicode -> byte asli */
static int      *g_special_ids = NULL;
static int       g_n_special_ids = 0;

static int utf8_decode_cp(const uint8_t *s, size_t n, uint32_t *cp, uint32_t *used) {
    if (n == 0) return 0;
    uint8_t c = s[0];
    if (c < 0x80u) { *cp = c; *used = 1; return 1; }
    int len = (c & 0xE0u) == 0xC0u ? 2 : (c & 0xF0u) == 0xE0u ? 3 :
              (c & 0xF8u) == 0xF0u ? 4 : 0;
    if (!len || (size_t)len > n) { *cp = c; *used = 1; return 1; }
    uint32_t v = c & (len == 2 ? 0x1Fu : len == 3 ? 0x0Fu : 0x07u);
    for (int i = 1; i < len; i++) {
        if ((s[i] & 0xC0u) != 0x80u) { *cp = c; *used = 1; return 1; }
        v = (v << 6) | (uint32_t)(s[i] & 0x3Fu);
    }
    *cp = v; *used = (uint32_t)len;
    return 1;
}

static void byte_unicode_init(void) {
    if (g_cp2byte) return;
    g_cp2byte = xmalloc(65536u * sizeof(int32_t));
    memset(g_cp2byte, 0xFF, 65536u * sizeof(int32_t));
    int bs[256], cs[256], nb = 0;
    for (int b = '!'; b <= '~'; b++) bs[nb++] = b;
    for (int b = 0xA1; b <= 0xAC; b++) bs[nb++] = b;
    for (int b = 0xAE; b <= 0xFF; b++) bs[nb++] = b;
    for (int i = 0; i < nb; i++) cs[i] = bs[i];
    int cnt = 0;
    for (int b = 0; b < 256; b++) {
        int ada = 0;
        for (int i = 0; i < nb; i++) if (bs[i] == b) { ada = 1; break; }
        if (!ada) { bs[nb + cnt] = b; cs[nb + cnt] = 256 + cnt; cnt++; }
    }
    for (int i = 0; i < 256; i++) g_cp2byte[cs[i]] = bs[i];
}

/* String byte-unicode -> byte teks asli (malloc). Codepoint tak dikenal
 * (di luar peta byte) ditulis sebagai UTF-8 apa adanya. */
static uint8_t *byte_unicode_decode(const char *s, size_t n, size_t *out_len) {
    uint8_t *out = xmalloc(n * 4u + 1u);
    size_t o = 0, i = 0;
    while (i < n) {
        uint32_t cp = 0, used = 0;
        utf8_decode_cp((const uint8_t *)s + i, n - i, &cp, &used);
        i += used;
        if (cp < 65536u && g_cp2byte && g_cp2byte[cp] >= 0) {
            out[o++] = (uint8_t)g_cp2byte[cp];
        } else {
            char tmp[4];
            char *e = utf8_put(cp, tmp);
            size_t tl = (size_t)(e - tmp);
            memcpy(out + o, tmp, tl);
            o += tl;
        }
    }
    *out_len = o;
    return out;
}

static int merge_find_rank(const uint8_t *s, size_t n) {
    if (!g_merges || g_merges_cap == 0) return -1;
    uint32_t idx = hash_bytes(s, n) & (g_merges_cap - 1u);
    for (;;) {
        MergeEnt *e = &g_merges[idx];
        if (!e->used) return -1;
        if (e->len == n && !memcmp(e->s, s, n)) return e->rank;
        idx = (idx + 1u) & (g_merges_cap - 1u);
    }
}

static void merge_insert(uint8_t *s, uint32_t len, int rank) {
    uint32_t idx = hash_bytes(s, len) & (g_merges_cap - 1u);
    while (g_merges[idx].used) idx = (idx + 1u) & (g_merges_cap - 1u);
    g_merges[idx].s = s;
    g_merges[idx].len = len;
    g_merges[idx].rank = rank;
    g_merges[idx].used = 1;
}

static void tok_mark_special_json(int id) {
    if (id < 0 || id >= g_n_pieces || g_is_special[id]) return;
    g_is_special[id] = 1;
    g_atomic[id] = 1;
    g_special_ids = xrealloc(g_special_ids,
                             (size_t)(g_n_special_ids + 1) * sizeof(int));
    g_special_ids[g_n_special_ids++] = id;
}

/* -- Tokenizer KV QNM (v3): blob "tokenizer.qnm" hasil parse qnm_quant.c --
 * Format QKV1 (kunci qnm.tokenizer.*): tokens/scores/types/merges
 * sebagai array, special token id sebagai U32. Representasi internal
 * sama dengan dua loader lama (Piece berisi byte teks asli), hanya
 * sumber datanya KV ter-parse - berkas baseline tidak diperlukan. */
typedef struct { const uint8_t *p; const uint8_t *end; } QkvCur;

static int qkv_u32(QkvCur *c, uint32_t *out) {
    if (c->end - c->p < 4) return 0;
    memcpy(out, c->p, 4);
    c->p += 4;
    return 1;
}
static int qkv_f32(QkvCur *c, float *out) {
    if (c->end - c->p < 4) return 0;
    memcpy(out, c->p, 4);
    c->p += 4;
    return 1;
}
static int qkv_bytes(QkvCur *c, const uint8_t **ptr, size_t *len) {
    if (c->end - c->p < 8) return 0;
    uint64_t n64;
    memcpy(&n64, c->p, 8);
    c->p += 8;
    if (n64 > (uint64_t)(c->end - c->p)) return 0;
    *ptr = c->p;
    *len = (size_t)n64;
    c->p += n64;
    return 1;
}
static int qkv_key_is(const uint8_t *k, uint32_t n, const char *s) {
    size_t l = strlen(s);
    return n == l && !memcmp(k, s, l);
}

static void tokenizer_load_kv(const uint8_t *blob, size_t n) {
    if (n < 8 || memcmp(blob, "QKV1", 4) != 0)
        fatal("tokenizer.qnm tidak valid (magic QKV1 tidak cocok)");
    QkvCur cur = { blob + 4, blob + n };
    uint32_t count = 0;
    if (!qkv_u32(&cur, &count)) fatal("tokenizer.qnm terpotong");

    const uint8_t **toks = NULL, **mers = NULL;
    uint32_t *toklens = NULL, *merlens = NULL;
    int ntoks = 0, nmers = 0, nscores = 0, ntypes = 0;
    float *scores = NULL;
    uint8_t *types = NULL;
    char encoding[32] = "raw";
    int kv_unk = -1, kv_special[16], n_kv_special = 0;

    for (uint32_t e = 0; e < count; e++) {
        uint32_t klen = 0, typ = 0;
        const uint8_t *key = NULL;
        size_t keylen = 0;
        if (!qkv_u32(&cur, &klen) || (size_t)(cur.end - cur.p) < klen)
            fatal("tokenizer.qnm terpotong (kunci)");
        key = cur.p;
        keylen = klen;
        cur.p += klen;
        if (!qkv_u32(&cur, &typ)) fatal("tokenizer.qnm terpotong (tipe)");
        if (typ == 1) {                     /* U32 */
            uint32_t v = 0;
            if (!qkv_u32(&cur, &v)) fatal("tokenizer.qnm terpotong (u32)");
            if (qkv_key_is(key, (uint32_t)keylen, "qnm.tokenizer.unk_id")) {
                kv_unk = (int)v;
            } else if (keylen >= 3 && !memcmp(key + keylen - 3, "_id", 3) &&
                       n_kv_special < 16) {
                kv_special[n_kv_special++] = (int)v;
            }
        } else if (typ == 2) {              /* F32 */
            float v = 0;
            if (!qkv_f32(&cur, &v)) fatal("tokenizer.qnm terpotong (f32)");
        } else if (typ == 3) {              /* STRING */
            const uint8_t *s = NULL;
            size_t sl = 0;
            if (!qkv_bytes(&cur, &s, &sl)) fatal("tokenizer.qnm terpotong (string)");
            if (qkv_key_is(key, (uint32_t)keylen, "qnm.tokenizer.encoding")) {
                size_t cpy = sl < sizeof(encoding) - 1 ? sl : sizeof(encoding) - 1;
                memcpy(encoding, s, cpy);
                encoding[cpy] = 0;
            }
        } else if (typ == 4) {              /* BOOL */
            if (cur.end - cur.p < 1) fatal("tokenizer.qnm terpotong (bool)");
            cur.p += 1;
        } else if (typ == 5) {              /* ARR_BYTES */
            uint64_t cnt64 = 0;
            if (cur.end - cur.p < 8) fatal("tokenizer.qnm terpotong (array)");
            memcpy(&cnt64, cur.p, 8);
            cur.p += 8;
            int is_toks = qkv_key_is(key, (uint32_t)keylen, "qnm.tokenizer.tokens");
            int is_mers = qkv_key_is(key, (uint32_t)keylen, "qnm.tokenizer.merges");
            if (is_toks || is_mers) {
                const uint8_t **arr = xcalloc((size_t)cnt64, sizeof(*arr));
                uint32_t *lens = xcalloc((size_t)cnt64, sizeof(*lens));
                for (uint64_t i = 0; i < cnt64; i++) {
                    const uint8_t *s = NULL;
                    size_t sl = 0;
                    if (!qkv_bytes(&cur, &s, &sl))
                        fatal("tokenizer.qnm terpotong (elemen array)");
                    arr[i] = s;
                    lens[i] = (uint32_t)sl;
                }
                if (is_toks) { toks = arr; toklens = lens; ntoks = (int)cnt64; }
                else { mers = arr; merlens = lens; nmers = (int)cnt64; }
            } else {
                for (uint64_t i = 0; i < cnt64; i++) {
                    const uint8_t *s = NULL;
                    size_t sl = 0;
                    if (!qkv_bytes(&cur, &s, &sl))
                        fatal("tokenizer.qnm terpotong (elemen array)");
                }
            }
        } else if (typ == 6) {              /* ARR_U32 */
            uint64_t cnt64 = 0;
            if (cur.end - cur.p < 8) fatal("tokenizer.qnm terpotong (array u32)");
            memcpy(&cnt64, cur.p, 8);
            cur.p += 8;
            if (qkv_key_is(key, (uint32_t)keylen, "qnm.tokenizer.types")) {
                types = xcalloc((size_t)cnt64, 1);
                ntypes = (int)cnt64;
                for (uint64_t i = 0; i < cnt64; i++) {
                    uint32_t v = 0;
                    if (!qkv_u32(&cur, &v)) fatal("tokenizer.qnm terpotong (types)");
                    types[i] = (uint8_t)v;
                }
            } else {
                if ((uint64_t)(cur.end - cur.p) < cnt64 * 4u)
                    fatal("tokenizer.qnm terpotong (array u32)");
                cur.p += cnt64 * 4u;
            }
        } else if (typ == 7) {              /* ARR_F32 */
            uint64_t cnt64 = 0;
            if (cur.end - cur.p < 8) fatal("tokenizer.qnm terpotong (array f32)");
            memcpy(&cnt64, cur.p, 8);
            cur.p += 8;
            if (qkv_key_is(key, (uint32_t)keylen, "qnm.tokenizer.scores")) {
                scores = xcalloc((size_t)cnt64, sizeof(float));
                nscores = (int)cnt64;
                for (uint64_t i = 0; i < cnt64; i++)
                    if (!qkv_f32(&cur, &scores[i]))
                        fatal("tokenizer.qnm terpotong (scores)");
            } else {
                if ((uint64_t)(cur.end - cur.p) < cnt64 * 4u)
                    fatal("tokenizer.qnm terpotong (array f32)");
                cur.p += cnt64 * 4u;
            }
        } else {
            fatal("tipe KV tokenizer.qnm tak dikenal: %u", typ);
        }
    }

    if (!toks || ntoks < 256)
        fatal("tokenizer.qnm tidak valid (hanya %d token)", ntoks);

    g_tok_json_mode = !strcmp(encoding, "byte_unicode");
    /* Deteksi vocab gaya SentencePiece/Gemma: ada token U+2581
     * (spasi metaspace). Tokenizer byte-unicode GPT-2 memakai
     * U+0120, jadi token U+2581 hanya muncul pada gaya Gemma. */
    g_tok_metaspace = 0;
    if (g_tok_json_mode) {
        for (int i = 0; i < ntoks; i++) {
            if (toklens[i] == 3 && toks[i][0] == 0xE2 &&
                toks[i][1] == 0x96 && toks[i][2] == 0x81) {
                g_tok_metaspace = 1;
                break;
            }
        }
    }
    if (g_tok_json_mode && !g_tok_metaspace) {
        byte_unicode_init();
    } else {
        g_cp2byte = NULL;
        memset(g_byte_id, 0xFF, sizeof(g_byte_id));
    }
    g_pieces = xcalloc((size_t)ntoks, sizeof(Piece));
    g_n_pieces = ntoks;
    for (int i = 0; i < ntoks; i++) {
        Piece *pc = &g_pieces[i];
        pc->type = (uint8_t)(i < ntypes ? types[i] : 1);
        pc->score = i < nscores ? scores[i] : 0.0f;
        pc->id = (uint32_t)i;
        if (g_tok_json_mode && !g_tok_metaspace) {
            size_t dlen = 0;
            uint8_t *dec = byte_unicode_decode((const char *)toks[i], toklens[i], &dlen);
            pc->s = (const char *)dec;
            pc->len = (uint32_t)dlen;
            if (dlen == 1) g_byte_id[dec[0]] = i;
        } else if (g_tok_metaspace) {
            uint8_t *raw = xmalloc(toklens[i] ? toklens[i] : 1);
            memcpy(raw, toks[i], toklens[i]);
            pc->s = (const char *)raw;
            pc->len = toklens[i];
            if (toklens[i] == 1) g_byte_id[toks[i][0]] = i;
        } else {
            pc->s = (const char *)toks[i];
            pc->len = toklens[i];
        }
    }

    tok_build_hash();
    g_atomic = xcalloc((size_t)g_n_pieces, 1);
    g_is_special = xcalloc((size_t)g_n_pieces, 1);
    for (int i = 0; i < g_n_pieces; i++) {
        uint8_t t = g_pieces[i].type;
        if (t == 2 || t == 3 || t == 4) g_atomic[i] = 1;
        if (t == 3) {
            if (g_tok_json_mode) tok_mark_special_json(i);
            else tok_mark_special(i);
        }
    }
    for (int i = 0; i < n_kv_special; i++) {
        if (g_tok_json_mode) tok_mark_special_json(kv_special[i]);
        else tok_mark_special(kv_special[i]);
    }
    if (g_tok_json_mode) {
        for (int b = 0; b < 256; b++)
            if (g_byte_id[b] < 0) {
                char nm[8];
                snprintf(nm, sizeof(nm), "<0x%02X>", b);
                g_byte_id[b] = find_piece_range(nm, 6);
            }
    } else {
        for (int b = 0; b < 256; b++) {
            char nm[8];
            snprintf(nm, sizeof(nm), "<0x%02X>", b);
            g_byte_id[b] = find_piece_range(nm, 6);
        }
    }
    if (kv_unk >= 0 && kv_unk < g_n_pieces) {
        g_unk_id = kv_unk;
    } else {
        int unk = find_piece_range("<unk>", 5);
        g_unk_id = unk >= 0 ? unk : 3;
    }

    /* Merges: urutan daftar = rank. */
    if (mers && nmers > 0) {
        uint32_t mcap = 1024;
        while (mcap < (uint32_t)nmers * 4u) mcap <<= 1;
        g_merges = xcalloc(mcap, sizeof(MergeEnt));
        g_merges_cap = mcap;
        for (int i = 0; i < nmers; i++) {
            const uint8_t *m = mers[i];
            uint32_t mln = merlens[i];
            const uint8_t *sp = memchr(m, ' ', mln);
            if (!sp) continue;
            size_t la = 0, lb = 0;
            const uint8_t *a = m, *b = sp + 1;
            size_t alen = (size_t)(sp - m), blen = mln - alen - 1;
            uint8_t *da = NULL, *db = NULL;
            if (g_tok_json_mode && !g_tok_metaspace) {
                da = byte_unicode_decode((const char *)a, alen, &la);
                db = byte_unicode_decode((const char *)b, blen, &lb);
                a = da;
                b = db;
            } else {
                la = alen;
                lb = blen;
            }
            uint8_t *cat = xmalloc(la + lb + 1u);
            memcpy(cat, a, la);
            memcpy(cat + la, b, lb);
            cat[la + lb] = 0;
            free(da);
            free(db);
            merge_insert(cat, (uint32_t)(la + lb), i);
        }
    }

    tok_rebuild_atomic_lens();

    free(g_stop_flag);
    free(g_disallow);
    g_stop_flag = xcalloc((size_t)g_n_pieces, 1);
    g_disallow = xcalloc((size_t)g_n_pieces, 1);
    for (int i = 0; i < g_cfg.n_eos; i++) {
        int id = g_cfg.eos[i];
        if (id >= 0 && id < g_n_pieces) g_stop_flag[id] = 1;
    }
    {
        int eot = find_piece_range("<|eot_id|>", 10);
        if (eot >= 0) { g_end_turn_id = eot; g_stop_flag[eot] = 1; }
        int eotx = find_piece_range("<|end_of_text|>", 15);
        if (eotx >= 0) g_stop_flag[eotx] = 1;
        int et = find_piece_range("<end_of_turn>", 13);
        if (et >= 0) { g_end_turn_id = et; g_stop_flag[et] = 1; }
        if (g_llama && eot >= 0) g_end_turn_id = eot;
        { int ime = find_piece_range("<|im_end|>", 10);   /* Qwen2.5/MiniCPM5/Qwen4 ChatML */
          if (ime >= 0) { g_stop_flag[ime] = 1; if (g_qwen2 || g_minicpm5 || g_qwen4) g_end_turn_id = ime; } }
        if (g_gemma4) {
            int tt = find_piece_range("<turn|>", 7);
            if (tt >= 0) g_stop_flag[tt] = 1;
        }
    }
    for (int i = 0; i < g_n_pieces; i++) {
        Piece *pc = &g_pieces[i];
        if (!pc->s) continue;
        if (g_is_special[i] && !g_stop_flag[i]) g_disallow[i] = 1;
        if (pc->len >= 8 && !memcmp(pc->s, "<unused", 7)) g_disallow[i] = 1;
        if (pc->len == 6 && !memcmp(pc->s, "<mask>", 6)) g_disallow[i] = 1;
        if (pc->len == 12 && !memcmp(pc->s, "[multimodal]", 12)) g_disallow[i] = 1;
    }

    g_n_nl = 0;
    {
        IdVec tmp;
        idvec_init(&tmp);
        extern void tokenize_text(const char *, size_t, IdVec *);
        tokenize_text("\n", 1, &tmp);
        for (size_t i = 0; i < tmp.n && g_n_nl < 8; i++)
            g_nl_ids[g_n_nl++] = tmp.v[i];
        idvec_free(&tmp);
    }

    free(toks);
    free(toklens);
    free(mers);
    free(merlens);
    free(scores);
    free(types);
}

static int jb_letter(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80u;
}
static int jb_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static int jb_space(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
static int jb_punct(uint8_t c) { return !jb_letter(c) && !jb_digit(c) && !jb_space(c); }

/* BPE satu chunk pre-token: gabung pasangan dengan rank merges terkecil
 * berulang kali (semua kemunculan pasangan terbaik per iterasi). */
static void bpe_merge_chunk_json(const uint8_t *s, size_t n, IdVec *out) {
    if (n == 0) return;
    uint32_t *starts = xmalloc(n * sizeof(uint32_t));
    uint32_t *lens = xmalloc(n * sizeof(uint32_t));
    size_t ns = n;
    for (size_t i = 0; i < n; i++) { starts[i] = (uint32_t)i; lens[i] = 1; }

    for (;;) {
        int best_rank = INT_MAX;
        for (size_t k = 0; k + 1 < ns; k++) {
            size_t cl = (size_t)lens[k] + lens[k + 1];
            if (cl > 1024u) continue;
            int r = merge_find_rank(s + starts[k], cl);
            if (r >= 0 && r < best_rank) best_rank = r;
        }
        if (best_rank == INT_MAX) break;
        size_t w = 0;
        for (size_t k = 0; k < ns; ) {
            if (k + 1 < ns) {
                size_t cl = (size_t)lens[k] + lens[k + 1];
                if (cl <= 1024u &&
                    merge_find_rank(s + starts[k], cl) == best_rank) {
                    starts[w] = starts[k];
                    lens[w] = (uint32_t)cl;
                    w++; k += 2;
                    continue;
                }
            }
            starts[w] = starts[k];
            lens[w] = lens[k];
            w++; k++;
        }
        ns = w;
    }

    for (size_t k = 0; k < ns; k++) {
        int id = find_piece_range((const char *)s + starts[k], lens[k]);
        if (id >= 0) {
            idvec_push(out, id);
        } else {
            for (uint32_t j = 0; j < lens[k]; j++) {
                uint8_t b = s[starts[k] + j];
                idvec_push(out, g_byte_id[b] >= 0 ? g_byte_id[b] : g_unk_id);
            }
        }
    }
    free(starts);
    free(lens);
}

/* Pemecah pre-token aproksimasi pola Split Llama-3:
 * (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
 *  ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * Klasifikasi byte: ASCII letters/digits/spasi eksplisit; byte >=0x80
 * diperlakukan sebagai huruf (menjaga rangkaian UTF-8 tetap utuh). */
static void bpe_json_run(const uint8_t *s, size_t n, IdVec *out) {
    size_t pos = 0;
    while (pos < n) {
        size_t start = pos, end = pos;
        uint8_t c = s[pos];

        /* Kontraksi: 's 't 're 've 'm 'll 'd (case-insensitive). */
        int clen = 0;
        if (c == '\'' && pos + 1 < n) {
            char a0 = (char)(s[pos + 1] | 32u);
            char a1 = pos + 2 < n ? (char)(s[pos + 2] | 32u) : 0;
            if ((a0 == 'r' && a1 == 'e') || (a0 == 'v' && a1 == 'e') ||
                (a0 == 'l' && a1 == 'l'))
                clen = 2;
            else if (a0 == 's' || a0 == 't' || a0 == 'm' || a0 == 'd')
                clen = 1;
        }
        if (clen > 0) {
            end = pos + 1u + (size_t)clen;
        } else if (jb_letter(c)) {
            end = pos + 1;
            while (end < n && jb_letter(s[end])) end++;
        } else if (jb_digit(c)) {
            end = pos + 1;
            while (end < n && jb_digit(s[end]) && end - pos < 3u) end++;
        } else if (jb_space(c)) {
            size_t ws = pos;
            int has_nl = 0;
            size_t last_nl_end = pos;
            while (ws < n && jb_space(s[ws])) {
                if (s[ws] == '\n' || s[ws] == '\r') {
                    has_nl = 1;
                    last_nl_end = ws + 1;
                }
                ws++;
            }
            size_t wlen = ws - pos;
            if (has_nl) {
                end = last_nl_end;
            } else if (ws >= n) {
                end = ws;
            } else if (jb_letter(s[ws])) {
                if (wlen == 1) {
                    end = ws + 1;
                    while (end < n && jb_letter(s[end])) end++;
                } else {
                    end = ws - 1;   /* sisakan satu spasi untuk kata berikut */
                }
            } else if (jb_punct(s[ws])) {
                if (wlen == 1) {
                    end = ws + 1;
                    while (end < n && jb_punct(s[end])) end++;
                    while (end < n && (s[end] == '\n' || s[end] == '\r')) end++;
                } else {
                    end = ws - 1;
                }
            } else {
                end = (wlen > 1) ? ws - 1 : ws;
            }
        } else {
            /* Tanda baca: awalan satu karakter sebelum huruf, atau
             * rangkaian tanda baca + baris baru di belakangnya. */
            if (pos + 1 < n && jb_letter(s[pos + 1])) {
                end = pos + 2;
                while (end < n && jb_letter(s[end])) end++;
            } else {
                end = pos + 1;
                while (end < n && jb_punct(s[end])) end++;
                while (end < n && (s[end] == '\n' || s[end] == '\r')) end++;
            }
        }
        if (end <= start) end = start + 1;
        bpe_merge_chunk_json(s + start, end - start, out);
        pos = end;
    }
}

static void tokenize_text_json(const char *text, size_t len, IdVec *out) {
    const uint8_t *s = (const uint8_t *)text;
    uint8_t *run = xmalloc(len ? len : 1);
    size_t rn = 0, i = 0;
    while (i < len) {
        int best_id = -1;
        size_t best_len = 0;
        for (int k = 0; k < g_n_special_ids; k++) {
            Piece *pc = &g_pieces[g_special_ids[k]];
            if (pc->len > best_len && pc->len <= len - i &&
                !memcmp(pc->s, s + i, pc->len)) {
                best_len = pc->len;
                best_id = g_special_ids[k];
            }
        }
        if (best_id >= 0) {
            if (rn) { bpe_json_run(run, rn, out); rn = 0; }
            idvec_push(out, best_id);
            i += best_len;
        } else {
            run[rn++] = s[i++];
        }
    }
    if (rn) bpe_json_run(run, rn, out);
    free(run);
}

static size_t utf8_char_len(const uint8_t *s, size_t n) {
    if (n == 0) return 0;
    uint8_t c = s[0];
    size_t l = 1;
    if ((c & 0x80u) == 0) l = 1;
    else if ((c & 0xE0u) == 0xC0u) l = 2;
    else if ((c & 0xF0u) == 0xE0u) l = 3;
    else if ((c & 0xF8u) == 0xF0u) l = 4;
    else l = 1;
    if (l > n) l = 1;
    return l;
}

typedef struct { uint32_t start, len; } Sym;

static void bpe_encode_run(const uint8_t *s, size_t n, IdVec *out) {
    if (n == 0) return;
    Sym *sym = xmalloc(n * sizeof(Sym));
    size_t ns = 0;
    size_t i = 0;

    while (i < n) {
        size_t l = utf8_char_len(s + i, n - i);
        if (l == 0) l = 1;
        sym[ns].start = (uint32_t)i;
        sym[ns].len = (uint32_t)l;
        ns++;
        i += l;
    }

    while (ns > 1) {
        int best = -1;
        float best_score = -INFINITY;

        for (size_t k = 0; k + 1 < ns; k++) {
            size_t total = (size_t)sym[k].len + sym[k + 1].len;
            int id = find_piece_range((const char *)s + sym[k].start,
                                      (uint32_t)total);
            if (id < 0) continue;
            float score = g_pieces[id].score;
            if (best < 0 || score > best_score) {
                best = (int)k;
                best_score = score;
            }
        }
        if (best < 0) break;

        sym[best].len += sym[best + 1].len;
        memmove(&sym[best + 1], &sym[best + 2],
                (ns - (size_t)best - 2) * sizeof(Sym));
        ns--;
    }

    for (size_t k = 0; k < ns; k++) {
        int id = find_piece_range((const char *)s + sym[k].start, sym[k].len);
        if (id >= 0) {
            idvec_push(out, id);
            continue;
        }
        for (uint32_t j = 0; j < sym[k].len; j++) {
            uint8_t b = s[sym[k].start + j];
            idvec_push(out, g_byte_id[b] >= 0 ? g_byte_id[b] : g_unk_id);
        }
    }
    free(sym);
}

void tokenize_text(const char *text, size_t len, IdVec *out) {
    if (g_tok_json_mode) {
        if (g_tok_metaspace && len) {
            /* Normalizer Gemma: spasi ASCII -> U+2581 (E2 96 81). */
            uint8_t *norm = xmalloc(len * 3u + 1u);
            size_t nn = 0;
            for (size_t i = 0; i < len; i++) {
                if ((unsigned char)text[i] == ' ') {
                    norm[nn++] = 0xE2;
                    norm[nn++] = 0x96;
                    norm[nn++] = 0x81;
                } else {
                    norm[nn++] = (uint8_t)text[i];
                }
            }
            tokenize_text_json((const char *)norm, nn, out);
            free(norm);
            return;
        }
        tokenize_text_json(text, len, out);
        return;
    }
    /* Normalisasi Gemma: escape spasi ASCII menjadi U+2581. */
    size_t cap = len * SP_PIECE_LEN + 1;
    uint8_t *norm = xmalloc(cap);
    size_t nn = 0;
    for (size_t i = 0; i < len; i++) {
        if ((unsigned char)text[i] == ' ') {
            norm[nn++] = 0xE2;
            norm[nn++] = 0x96;
            norm[nn++] = 0x81;
        } else {
            norm[nn++] = (uint8_t)text[i];
        }
    }

    uint8_t *run = xmalloc(nn + 1);
    size_t rn = 0;
    size_t i = 0;

    while (i < nn) {
        int match = -1;
        size_t mlen = 0;
        size_t maxl = nn - i;
        if (g_atomic_maxlen > 0 && maxl > g_atomic_maxlen)
            maxl = g_atomic_maxlen;

        for (size_t l = maxl; l >= 1; l--) {
            if (!g_atomic_len || !g_atomic_len[l]) continue;
            int id = find_piece_range((const char *)norm + i, (uint32_t)l);
            if (id >= 0 && g_atomic[id]) {
                match = id;
                mlen = l;
                break;
            }
        }

        if (match >= 0) {
            if (rn) {
                bpe_encode_run(run, rn, out);
                rn = 0;
            }
            idvec_push(out, match);
            i += mlen;
        } else {
            run[rn++] = norm[i++];
        }
    }
    if (rn) bpe_encode_run(run, rn, out);

    free(run);
    free(norm);
}

/* Normalisasi digit subscript/superscript ke ASCII. Model Gemma sering
 * menulis H2O; byte UTF-8-nya (E2 82 82) tampil sebagai "Gee" bila konsol
 * memakai CP437. Mengubahnya ke "2" membuat output aman di console mana pun.
 * Mengembalikan 1 + panjang byte yang dikonsumsi lewat *used. */
static int ascii_digit_from_utf8(const char *s, uint32_t len, uint32_t i,
                                 char *out, uint32_t *used) {
    const unsigned char *b = (const unsigned char *)s;
    if (i + 2 < len && b[i] == 0xE2 && b[i + 1] == 0x82 &&
        b[i + 2] >= 0x80 && b[i + 2] <= 0x89) {          /* U+2080..2089 */
        *out = (char)('0' + (b[i + 2] - 0x80)); *used = 3; return 1;
    }
    if (i + 2 < len && b[i] == 0xE2 && b[i + 1] == 0x80 &&
        b[i + 2] == 0xB0) {                               /* U+2070 */
        *out = '0'; *used = 3; return 1;
    }
    if (i + 2 < len && b[i] == 0xE2 && b[i + 1] == 0x81 &&
        b[i + 2] >= 0xB4 && b[i + 2] <= 0xB9) {           /* U+2074..2079 */
        *out = (char)('0' + (b[i + 2] - 0xB4 + 4)); *used = 3; return 1;
    }
    if (i + 1 < len && b[i] == 0xC2 &&
        (b[i + 1] == 0xB2 || b[i + 1] == 0xB3 ||
         b[i + 1] == 0xB9)) {                             /* U+00B2/B3/B9 */
        *out = b[i + 1] == 0xB2 ? '2' :
               b[i + 1] == 0xB3 ? '3' : '9';
        *used = 2; return 1;
    }
    if (i + 2 < len && b[i] == 0xE2 && b[i + 1] == 0x96 &&
        b[i + 2] == 0x81) {                               /* U+2581 -> spasi */
        *out = ' '; *used = 3; return 1;
    }
    return 0;
}

/* Pemisahan tampilan blok think vs jawaban: tag <think>/</think> tidak
 * dicetak mentah, melainkan diganti penanda [Berpikir] ... [/Berpikir]
 * dan label Jawaban sesudahnya, supaya kedua bagian mudah dibedakan
 * (termasuk di tangkapan /save dan callback DLL). Prompt MiniCPM5
 * sudah membuka <think> sehingga generasi mulai dalam mode think. */
static double g_measure_input_t0 = 0.0; /* waktu input pertanyaan diterima (ukur probabilitas) */

static int g_think_open = 0;    /* sedang di dalam blok think */
static int g_think_header = 0;  /* penanda [Berpikir] sudah dicetak */
static int g_answer_fresh = 0;  /* tepat sesudah [/Berpikir]: buang ws awal jawaban */
static int piece_is_tag(const Piece *p, const char *tag) {
    size_t n = strlen(tag);
    return p->s && p->len == n && !memcmp(p->s, tag, n);
}
static void think_begin_display(void) {
    if (!g_think_header) {
        const char *s = "\n[Berpikir]\n";
        emit_token_bytes(s, strlen(s));
        g_think_header = 1;
    }
}
static void think_close_display(int with_answer) {
    if (g_think_header) {
        const char *s = with_answer ? "\n[/Berpikir]\n\nJawaban:\n"
                                    : "\n[/Berpikir]\n";
        emit_token_bytes(s, strlen(s));
    }
    g_think_open = 0;
    g_think_header = 0;
    g_answer_fresh = with_answer;
}

static void print_token(int id) {
    if (id < 0 || id >= g_n_pieces) return;
    Piece *p = &g_pieces[id];
    if (piece_is_tag(p, "</think>")) { think_close_display(1); return; }
    if (piece_is_tag(p, "<think>")) {
        g_think_open = 1;
        think_begin_display();
        return;
    }
    if (g_think_open) think_begin_display();
    if (g_answer_fresh && !g_is_special[id]) {
        /* Token whitespace pertama sesudah [/Berpikir] tidak dicetak:
         * penanda Jawaban sudah diakhiri newline. */
        int all_ws = p->s && p->len > 0;
        for (uint32_t i = 0; all_ws && i < p->len; ) {
            unsigned char c = (unsigned char)p->s[i];
            if (c == ' ' || c == '\n' || c == '\r' || c == '\t') i++;
            else if (c == 0xE2 && i + 2 < p->len && (unsigned char)p->s[i + 1] == 0x96 &&
                     (unsigned char)p->s[i + 2] == 0x81) i += 3;   /* metaspace */
            else all_ws = 0;
        }
        if (all_ws) return;
        g_answer_fresh = 0;
    }
    if (g_is_special[id]) return;

    /* Tokenizer.json byte-level: piece sudah berupa byte teks asli hasil
     * decode byte-unicode saat load; salin apa adanya. Tokenizer.json gaya
     * SentencePiece (Gemma) memakai U+2581 sebagai spasi dan byte fallback,
     * jadi diproses seperti jalur SentencePiece di bawah. */
    if (g_tok_json_mode && !g_tok_metaspace) {
        if (p->s && p->len) emit_token_bytes(p->s, p->len);
        return;
    }

    if (p->type == 6 || (g_tok_metaspace && p->len == 6 &&
                         p->s[0] == '<' && p->s[1] == '0' &&
                         p->s[5] == '>')) {
        if (p->len == 6 && p->s[0] == '<' && p->s[1] == '0' &&
            p->s[2] == 'x' && p->s[5] == '>') {
            int hi = hexval((unsigned char)p->s[3]);
            int lo = hexval((unsigned char)p->s[4]);
            if (hi >= 0 && lo >= 0) {
                unsigned char b = (unsigned char)((hi << 4) | lo);
                emit_token_bytes((const char *)&b, 1);
            }
        }
        return;
    }

    /* Kumpulkan satu token dulu supaya C# menerima satu panggilan per token,
     * bukan satu panggilan per byte. */
    char buf[512];
    size_t n = 0;
    for (uint32_t i = 0; i < p->len; i++) {
        unsigned char c = (unsigned char)p->s[i];
        char norm;
        uint32_t used = 0;
        if (c == 0xE2 && i + 2 < p->len &&
            (unsigned char)p->s[i + 1] == 0x96 &&
            (unsigned char)p->s[i + 2] == 0x81) {
            /* U+2581 (spasi metaspace gaya Gemma/SentencePiece) di
             * render sebagai spasi biasa, sama seperti decoder HF. */
            buf[n++] = ' ';
            i += 2;
            continue;
        }
        if (ascii_digit_from_utf8(p->s, p->len, i, &norm, &used)) {
            c = (unsigned char)norm;
            i += used - 1;
        }
        if (n + 1 >= sizeof(buf)) {
            emit_token_bytes(buf, n);
            n = 0;
        }
        buf[n++] = (char)c;
    }
    if (n) emit_token_bytes(buf, n);
}

/* ========================================================================
 *  BERKAS .QNM (QNM1): METADATA + INDEX + PAYLOAD
 * ======================================================================== */
#define DR9_CHUNK_ELEMS 4000000u

typedef enum {
    T_QNM = 0,      /* q4m / qnm: blok 32, skala f16 + kode terkemas */
    T_SPLIT4,       /* fp16-split4: 4 aliran nibble FP16 */
    T_RAW,          /* tensor non-float apa adanya */
    T_DR9,          /* q4m-dr9 / qnm-dr9: {3,6} -> INT2, lainnya -> INT4/QnM */
    T_FP8_SPLIT2,    /* fp8-split2: 2 aliran nibble INT8 + skala f16 per blok */
    T_FP4_SPLIT2    /* fp4-split2: INT4 (2 nilai per U8, bias+8) + skala f16 per blok */
} TensorMode;

typedef struct {
    uint64_t elem_start;
    uint32_t elem_count;
    uint32_t n2, n4;
    uint64_t mask_off;
    uint64_t q2_off;
    uint64_t q4_off;
} Dr9Chunk;

typedef struct {
    char     name[256];
    char     dtype[16];
    int      ndim;
    uint64_t dim[MAX_DIM];
    uint64_t off;          /* offset absolut dari awal berkas/container */
    const uint8_t *base;   /* alamat mmap container asal tensor ini */
    uint64_t bytes;
    uint64_t n_elems;
    uint64_t nblok;
    uint64_t n_pad;
    TensorMode mode;
    int      bits, blok, block_bytes;
    int      bits_36, block_bytes_36;
    Dr9Chunk *dr9_chunks;
    int       n_dr9_chunks;
    uint32_t *dr9_row_c0;
    uint32_t *dr9_row_q2;
    uint32_t  dr9_nrows;
} Tensor;

static Tensor g_tensors[MAX_TENSORS];
static int    g_ntensors = 0;

typedef struct {
    qnm_mmap_t mm;
    const uint8_t *base;
    size_t      size;
    uint64_t    data_start;
    const uint8_t *config;
    size_t      config_n;
    const uint8_t *tok_kv;      /* tokenizer.qnm (KV QNM v3) */
    size_t      tok_kv_n;
} Model;

static Model g_model;
static int   g_qnm_version = 0;   /* versi index QNM; hanya 3 didukung */

/* State bersama untuk pelatih/evaluator yang menyertakan berkas ini. */
static float  *g_hidden_dump = NULL;
static Tensor *g_embed = NULL;
static Tensor *g_lm_head = NULL;

static uint64_t tensor_nelem(const Tensor *t) {
    return t->n_elems;
}

static const uint8_t *tensor_data(const Tensor *t) {
    return t->base + t->off;
}

static int dtype_size(const char *d) {
    if (!strcmp(d, "F32")) return 4;
    if (!strcmp(d, "F16") || !strcmp(d, "BF16")) return 2;
    if (!strcmp(d, "U8") || !strcmp(d, "I8") || !strcmp(d, "BOOL")) return 1;
    if (!strcmp(d, "F64")) return 8;
    if (!strcmp(d, "I16")) return 2;
    if (!strcmp(d, "I32")) return 4;
    if (!strcmp(d, "I64")) return 8;
    return 0;
}

static uint32_t rd_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static uint64_t rd_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static Tensor *find_tensor(const char *name) {
    for (int i = 0; i < g_ntensors; i++)
        if (!strcmp(g_tensors[i].name, name)) return &g_tensors[i];
    return NULL;
}

static Tensor *require_tensor(const char *name) {
    Tensor *t = find_tensor(name);
    if (!t) fatal("tensor '%s' tidak ditemukan di .qnm", name);
    return t;
}

/* Metadata TLV: [n_files u32] lalu n x [nama u64][nama][data u64][data]. */
static void qnm_metadata_parse(const uint8_t *p, size_t n) {
    if (n < 4) fatal("metadata .qnm tidak lengkap");
    uint32_t nf = rd_u32(p);
    size_t off = 4;

    for (uint32_t i = 0; i < nf; i++) {
        if (off + 8 > n) fatal("metadata .qnm terpotong (nama)");
        uint64_t nl = rd_u64(p + off);
        off += 8;
        if (nl > n - off) fatal("metadata .qnm terpotong (nama)");
        const char *name = (const char *)(p + off);
        off += (size_t)nl;

        if (off + 8 > n) fatal("metadata .qnm terpotong (data)");
        uint64_t dl = rd_u64(p + off);
        off += 8;
        if (dl > n - off) fatal("metadata .qnm terpotong (data)");
        const uint8_t *data = p + off;
        off += (size_t)dl;

        if (nl == 11 && !memcmp(name, "config.json", 11)) {
            g_model.config = data;
            g_model.config_n = (size_t)dl;
        } else if (nl == 13 && !memcmp(name, "tokenizer.qnm", 13)) {
            g_model.tok_kv = data;
            g_model.tok_kv_n = (size_t)dl;
        }
    }
}

/* Tokenizer v3: hanya KV QNM (tokenizer.qnm). Loader baseline
 * (tokenizer.model/tokenizer.json) sudah dihapus - qnm_quant.c
 * meng-parse tokenizer sumber ke KV saat packing. */
static void tokenizer_load_any(const uint8_t *kv, size_t kv_n) {
    if (kv && kv_n > 0) {
        tokenizer_load_kv(kv, kv_n);
    } else {
        fatal("tokenizer.qnm tidak tertanam di .qnm (format v3 wajib KV QNM)");
    }
}

static void model_load(const char *path) {
    memset(&g_model, 0, sizeof(g_model));
    g_ntensors = 0;
    g_model.mm = qnm_mmap_buka(path);
    if (!g_model.mm.ok) fatal("gagal mmap '%s'", path);
    g_model.base = qnm_mmap_data(&g_model.mm);
    g_model.size = g_model.mm.size;

    if (g_model.size < 20) fatal("berkas .qnm terlalu kecil");
    if (memcmp(g_model.base, "QNM1", 4) != 0)
        fatal("'%s' bukan berkas .qnm (magic bukan QNM1)", path);

    uint64_t meta_len = rd_u64(g_model.base + 4);
    if (meta_len > g_model.size - 12)
        fatal("metadata .qnm melewati akhir berkas");
    qnm_metadata_parse(g_model.base + 12, (size_t)meta_len);

    size_t off = 12 + (size_t)meta_len;
    if (off + 8 > g_model.size) fatal("index .qnm terpotong");
    uint64_t index_len = rd_u64(g_model.base + off);
    off += 8;
    if (index_len > g_model.size - off)
        fatal("index .qnm melewati akhir berkas");
    const char *index_json = (const char *)(g_model.base + off);
    g_model.data_start = off + index_len;

    if (!g_model.config || g_model.config_n == 0)
        fatal("config.json tidak tertanam di .qnm");
    if (!g_model.tok_kv || g_model.tok_kv_n == 0)
        fatal("tokenizer.qnm tidak tertanam di .qnm (format v3 wajib KV QNM)");

    /* Arena JSON: kebutuhan parse per tensor jauh lebih besar dari teks
     * JSON-nya (JVal + string + array per entri, ditambah sisa alokasi
     * pertumbuhan array). Model MoE dengan belasan ribu tensor expert
     * (index 4 MB) butuh arena belasan kali lipat index_len-nya, jadi
     * parse diulang dengan arena yang digandakan bila gagal, bukan
     * langsung menyimpulkan index rusak. */
    Arena ar;
    size_t cap = (size_t)index_len * 4u + 1024u * 1024u;
    JVal *root = NULL;
    for (;;) {
        ar.buf = xmalloc(cap);
        ar.cap = cap;
        ar.used = 0;
        root = json_parse(index_json, (size_t)index_len, &ar);
        if (root) break;
        free(ar.buf);
        ar.buf = NULL;
        if (cap >= (size_t)index_len * 32u) break;
        cap *= 2;
    }
    if (!root || root->t != J_OBJ) fatal("index JSON .qnm tidak valid");

    g_qnm_version = (int)jnum(jget(root, "version"), 0);
    if (g_qnm_version != 3)
        fatal("format .qnm versi %d tidak didukung (hanya versi 3 pola "
              "baku QNM dari qnm_quant.c; packing ulang modelnya)", g_qnm_version);

    int index_bits = (int)jnum(jget(root, "bits"), 4);
    int index_blok = (int)jnum(jget(root, "block"), 32);
    int index_blkb = (int)jnum(jget(root, "block_bytes"), 18);

    JVal *arr = jget(root, "tensors");
    if (!arr || arr->t != J_ARR) fatal("index .qnm tidak punya daftar tensor");

    for (size_t i = 0; i < arr->alen; i++) {
        JVal *e = arr->arr[i];
        if (!e || e->t != J_OBJ) continue;
        if (g_ntensors >= MAX_TENSORS)
            fatal("terlalu banyak tensor (maks %d)", MAX_TENSORS);

        Tensor *t = &g_tensors[g_ntensors];
        memset(t, 0, sizeof(*t));

        const char *name = jstr(jget(e, "name"), NULL);
        if (!name) fatal("entri tensor .qnm tanpa nama");
        snprintf(t->name, sizeof(t->name), "%s", name);
        snprintf(t->dtype, sizeof(t->dtype), "%s",
                 jstr(jget(e, "dtype"), "U8"));

        JVal *sh = jget(e, "shape");
        if (sh && sh->t == J_ARR) {
            t->ndim = (int)sh->alen;
            if (t->ndim > MAX_DIM)
                fatal("dimensi tensor '%s' terlalu besar", name);
            for (int j = 0; j < t->ndim; j++)
                t->dim[j] = (uint64_t)jnum(sh->arr[j], 0);
        }

        t->base = g_model.base;
        t->off = g_model.data_start +
                 (uint64_t)jnum(jget(e, "offset"), 0);
        t->bytes = (uint64_t)jnum(jget(e, "bytes"), 0);
        t->n_elems = (uint64_t)jnum(jget(e, "n_elems"), 0);
        if (t->off < g_model.data_start ||
            t->bytes > g_model.size - t->off)
            fatal("tensor '%s' melewati akhir berkas .qnm", name);

        const char *mode = jstr(jget(e, "mode"), "");
        if (!strcmp(mode, "q4m") || !strcmp(mode, "qnm")) {
            t->mode = T_QNM;
            t->bits = (int)jnum(jget(e, "bits"), index_bits);
            t->blok = (int)jnum(jget(e, "block"), index_blok);
            t->block_bytes = (int)jnum(jget(e, "block_bytes"), index_blkb);
            if (!((t->bits == 4 && t->blok == 32 && t->block_bytes == 18) ||
                  (t->bits == 8 && t->blok == 32 && t->block_bytes == 34)))
                fatal("tensor QNM v3 '%s' tidak didukung (bits=%d blok=%d "
                      "block_bytes=%d; hanya Q4_0/Q8_0 blok 32)",
                      name, t->bits, t->blok, t->block_bytes);
            uint64_t expect_blocks =
                (t->n_elems + (uint64_t)t->blok - 1) / (uint64_t)t->blok;
            t->nblok = (uint64_t)jnum(jget(e, "blocks"), expect_blocks);
            if (t->nblok != expect_blocks ||
                t->bytes != t->nblok * (uint64_t)t->block_bytes)
                fatal("ukuran QnM '%s' tidak cocok (bytes=%llu, blok=%llu)",
                      name, (unsigned long long)t->bytes,
                      (unsigned long long)t->nblok);
        } else if (!strcmp(mode, "fp16-split4")) {
            t->mode = T_SPLIT4;
            t->n_pad = (uint64_t)jnum(jget(e, "n_pad"),
                                      t->n_elems + (t->n_elems & 1u));
            if (t->n_pad < t->n_elems || (t->n_pad & 1u))
                fatal("n_pad '%s' tidak valid", name);
            if (t->bytes != t->n_pad * 2u)
                fatal("ukuran fp16-split4 '%s' tidak cocok", name);
        } else if (!strcmp(mode, "fp8-split2")) {
            t->mode = T_FP8_SPLIT2;
            t->blok = (int)jnum(jget(e, "block"), index_blok);
            if (t->blok < 2 || (t->blok & 1))
                fatal("block fp8-split2 '%s' tidak valid (block=%d)", name, t->blok);
            uint64_t def_pad = ((t->n_elems + (uint64_t)t->blok - 1) / (uint64_t)t->blok)
                             * (uint64_t)t->blok;
            t->n_pad = (uint64_t)jnum(jget(e, "n_pad"), (double)def_pad);
            if (t->n_pad < t->n_elems || (t->n_pad & 1u) ||
                (t->n_pad % (uint64_t)t->blok) != 0)
                fatal("n_pad fp8-split2 '%s' tidak valid", name);
            uint64_t expect_blocks = t->n_pad / (uint64_t)t->blok;
            t->nblok = (uint64_t)jnum(jget(e, "blocks"), (double)expect_blocks);
            if (t->nblok != expect_blocks ||
                t->bytes != t->n_pad + t->nblok * 2u)
                fatal("ukuran fp8-split2 '%s' tidak cocok (bytes=%llu, n_pad=%llu, blok=%llu)",
                      name, (unsigned long long)t->bytes,
                      (unsigned long long)t->n_pad,
                      (unsigned long long)t->nblok);
        } else if (!strcmp(mode, "fp4-split2")) {
            t->mode = T_FP4_SPLIT2;
            t->blok = (int)jnum(jget(e, "block"), index_blok);
            if (t->blok < 2 || (t->blok & 1))
                fatal("block fp4-split2 '%s' tidak valid (block=%d)", name, t->blok);
            uint64_t def_pad = ((t->n_elems + (uint64_t)t->blok - 1) / (uint64_t)t->blok)
                             * (uint64_t)t->blok;
            t->n_pad = (uint64_t)jnum(jget(e, "n_pad"), (double)def_pad);
            if (t->n_pad < t->n_elems || (t->n_pad & 1u) ||
                (t->n_pad % (uint64_t)t->blok) != 0)
                fatal("n_pad fp4-split2 '%s' tidak valid", name);
            uint64_t expect_blocks = t->n_pad / (uint64_t)t->blok;
            t->nblok = (uint64_t)jnum(jget(e, "blocks"), (double)expect_blocks);
            if (t->nblok != expect_blocks ||
                t->bytes != t->n_pad / 2u + t->nblok * 2u)
                fatal("ukuran fp4-split2 '%s' tidak cocok (bytes=%llu, n_pad=%llu, blok=%llu)",
                      name, (unsigned long long)t->bytes,
                      (unsigned long long)t->n_pad,
                      (unsigned long long)t->nblok);
        } else if (!strcmp(mode, "q4m-dr9") || !strcmp(mode, "qnm-dr9")) {
            t->mode = T_DR9;
            t->bits = (int)jnum(jget(e, "bits"), index_bits);
            t->bits_36 = (int)jnum(jget(e, "bits_filter_36"), 2);
            t->blok = (int)jnum(jget(e, "block"), index_blok);
            int d2 = (t->blok * t->bits_36 + 7) / 8;
            int d4 = (t->blok * t->bits + 7) / 8;
            t->block_bytes_36 = 2 + d2;
            t->block_bytes = 2 + d4;
            if (t->bits < 1 || t->bits > 16 || t->bits_36 != 2 ||
                (t->blok != 32 && t->blok != 8))
                fatal("parameter DR9 '%s' tidak didukung (bits=%d/%d blok=%d)",
                      name, t->bits_36, t->bits, t->blok);

            int nc = t->n_elems == 0 ? 0
                   : (int)((t->n_elems + DR9_CHUNK_ELEMS - 1) / DR9_CHUNK_ELEMS);
            t->dr9_chunks = nc ? xcalloc((size_t)nc, sizeof(Dr9Chunk)) : NULL;
            t->n_dr9_chunks = nc;

            const uint8_t *td = tensor_data(t);
            uint64_t pos_el = 0;
            uint64_t off_b = 0;
            for (int k = 0; k < nc; k++) {
                uint64_t rem = t->n_elems - pos_el;
                uint32_t take = rem > DR9_CHUNK_ELEMS ? DR9_CHUNK_ELEMS : (uint32_t)rem;
                if (off_b + 8 > t->bytes)
                    fatal("DR9 '%s' terpotong di header chunk %d", name, k);
                uint32_t n2 = rd_u32(td + off_b);
                uint32_t n4 = rd_u32(td + off_b + 4);
                if ((uint64_t)n2 + (uint64_t)n4 != take)
                    fatal("DR9 '%s' n2+n4 (%u+%u) != %u", name, n2, n4, take);
                uint64_t mask_off = off_b + 8;
                uint64_t mask_len = (take + 7u) / 8u;
                uint64_t nb2 = n2 ? ((uint64_t)n2 + (uint64_t)t->blok - 1) / (uint64_t)t->blok : 0;
                uint64_t len2 = nb2 * (uint64_t)t->block_bytes_36;
                uint64_t q2_off = mask_off + mask_len;
                uint64_t nb4 = n4 ? ((uint64_t)n4 + (uint64_t)t->blok - 1) / (uint64_t)t->blok : 0;
                uint64_t len4 = nb4 * (uint64_t)t->block_bytes;
                uint64_t q4_off = q2_off + len2;
                if (q4_off + len4 > t->bytes)
                    fatal("DR9 '%s' melewati batas tensor di chunk %d", name, k);
                t->dr9_chunks[k].elem_start = pos_el;
                t->dr9_chunks[k].elem_count = take;
                t->dr9_chunks[k].n2 = n2;
                t->dr9_chunks[k].n4 = n4;
                t->dr9_chunks[k].mask_off = mask_off;
                t->dr9_chunks[k].q2_off = q2_off;
                t->dr9_chunks[k].q4_off = q4_off;
                pos_el += take;
                off_b = q4_off + len4;
            }
            if (off_b != t->bytes)
                fatal("DR9 '%s' ukuran payload tidak cocok (%llu != %llu)",
                      name, (unsigned long long)off_b, (unsigned long long)t->bytes);

            if (t->ndim == 2 && t->dim[0] > 0 && t->dim[1] > 0) {
                uint32_t nrows = (uint32_t)t->dim[0];
                uint32_t ncol = (uint32_t)t->dim[1];
                t->dr9_nrows = nrows;
                t->dr9_row_c0 = xmalloc((size_t)nrows * sizeof(uint32_t));
                t->dr9_row_q2 = xmalloc((size_t)nrows * sizeof(uint32_t));

                uint32_t cur_c = 0;
                uint32_t cur_q2 = 0;
                uint32_t prev_in_c = 0;
                for (uint32_t r = 0; r < nrows; r++) {
                    uint64_t e0 = (uint64_t)r * (uint64_t)ncol;
                    while (cur_c + 1 < (uint32_t)nc &&
                           e0 >= t->dr9_chunks[cur_c].elem_start + t->dr9_chunks[cur_c].elem_count) {
                        cur_c++;
                        cur_q2 = 0;
                        prev_in_c = 0;
                    }
                    uint32_t in_c = (uint32_t)(e0 - t->dr9_chunks[cur_c].elem_start);
                    const uint8_t *mp = td + t->dr9_chunks[cur_c].mask_off;
                    uint32_t idx = prev_in_c;
                    while (idx < in_c && (idx & 7u)) {
                        cur_q2 += (mp[idx >> 3] >> (idx & 7u)) & 1u;
                        idx++;
                    }
                    while (idx + 64u <= in_c) {
                        uint64_t w64;
                        memcpy(&w64, mp + (idx >> 3), 8);
                        w64 = w64 - ((w64 >> 1) & 0x5555555555555555ULL);
                        w64 = (w64 & 0x3333333333333333ULL) + ((w64 >> 2) & 0x3333333333333333ULL);
                        w64 = (w64 + (w64 >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
                        cur_q2 += (uint32_t)((w64 * 0x0101010101010101ULL) >> 56);
                        idx += 64u;
                    }
                    while (idx + 8u <= in_c) {
                        uint8_t b = mp[idx >> 3];
                        b = (uint8_t)(b - ((b >> 1) & 0x55u));
                        b = (uint8_t)((b & 0x33u) + ((b >> 2) & 0x33u));
                        cur_q2 += (uint32_t)((b + (b >> 4)) & 0x0Fu);
                        idx += 8u;
                    }
                    while (idx < in_c) {
                        cur_q2 += (mp[idx >> 3] >> (idx & 7u)) & 1u;
                        idx++;
                    }
                    t->dr9_row_c0[r] = cur_c;
                    t->dr9_row_q2[r] = cur_q2;
                    prev_in_c = in_c;
                }
            }
        } else if (!strcmp(mode, "raw")) {
            t->mode = T_RAW;
            if (t->n_elems == 0 && t->ndim > 0) {
                t->n_elems = 1;
                for (int j = 0; j < t->ndim; j++) t->n_elems *= t->dim[j];
            }
        } else {
            fatal("mode tensor '%s' tidak didukung: '%s'", name, mode);
        }

        g_ntensors++;
    }

    if (getenv("QNM_CHAT_VERBOSE"))
        fprintf(stderr, "[model] %d tensor, payload mulai %llu\n",
                g_ntensors, (unsigned long long)g_model.data_start);

    free(ar.buf);
}

/*  dequant  */
static void dequant_blocks(const Tensor *t, uint64_t b0, size_t nblok,
                           float *out) {
    /* v3 saja: Q4_0 (bits=4) / Q8_0 (bits=8), keduanya blok 32 -
     * qnm_dequant kini membaca tepat pola byte tersebut. */
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    qnm_dequant(base, 0, nblok, t->bits, t->blok, out);
}

/* Satu nilai FP16 dari 4 aliran nibble (mode fp16-split4). */
static float split4_value(const Tensor *t, uint64_t e) {
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);
    size_t p = (size_t)(e >> 1);
    int sh = (int)(e & 1u) * 4;
    uint16_t u = (uint16_t)(((b[p] >> sh) & 0x0Fu)
               | (((b[stride + p] >> sh) & 0x0Fu) << 4)
               | (((b[2 * stride + p] >> sh) & 0x0Fu) << 8)
               | (((b[3 * stride + p] >> sh) & 0x0Fu) << 12));
    return qnm_f16_to_f32(u);
}

static void split4_range_to_f32(const Tensor *t, uint64_t e0, size_t n,
                                float *out) {
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);

    for (size_t i = 0; i < n; i++) {
        uint64_t e = e0 + i;
        size_t p = (size_t)(e >> 1);
        int sh = (int)(e & 1u) * 4;
        uint16_t u = (uint16_t)(((b[p] >> sh) & 0x0Fu)
                   | (((b[stride + p] >> sh) & 0x0Fu) << 4)
                   | (((b[2 * stride + p] >> sh) & 0x0Fu) << 8)
                   | (((b[3 * stride + p] >> sh) & 0x0Fu) << 12));
        out[i] = qnm_f16_to_f32(u);
    }
}

/* Satu nilai INT8 + skala f16 dari 2 aliran nibble (mode fp8-split2).
 * Layout harus cocok dengan quant_256.py:
 *   data = [nibble_low_plane][nibble_high_plane]  (masing-masing n_pad/2 byte)
 *   lalu  [skala f16 per blok]                     (n_blok * 2 byte)
 *   u8 = (nib_hi << 4) | nib_lo ;  nilai = (u8 - 128) * skala_blok
 */
static void fp8_split2_range_to_f32(const Tensor *t, uint64_t e0, size_t n,
                                    float *out) {
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);
    const uint8_t *scales = b + t->n_pad;
    uint64_t blok = (uint64_t)t->blok;
    uint64_t cur_blk = UINT64_MAX;
    float s = 0.0f;

    for (size_t i = 0; i < n; i++) {
        uint64_t e = e0 + i;
        uint64_t blk = e / blok;
        if (blk != cur_blk) {
            cur_blk = blk;
            const uint8_t *sp = scales + blk * 2u;
            s = qnm_f16_to_f32((uint16_t)(sp[0] | ((uint16_t)sp[1] << 8)));
        }
        size_t p = (size_t)(e >> 1);
        int sh = (int)(e & 1u) * 4;
        uint8_t lo = (uint8_t)((b[p] >> sh) & 0x0Fu);
        uint8_t hi = (uint8_t)((b[stride + p] >> sh) & 0x0Fu);
        uint8_t u8 = (uint8_t)(lo | (hi << 4));
        out[i] = (float)((int)u8 - 128) * s;
    }
}

/* Satu nilai INT4 + skala f16 dari 2 nilai per U8 (mode fp4-split2).
 * Layout (kompatibel quant4.py INT4 / fp4-split2):
 *   data = [n_pad/2 byte data][2 INT4 per byte, low=even, high=odd, u4 = q+8]
 *   skala = [n_blok * 2 byte f16 per blok]
 *   nilai = (u4 - 8) * skala_blok
 */
static void fp4_split2_range_to_f32(const Tensor *t, uint64_t e0, size_t n,
                                    float *out) {
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);
    const uint8_t *scales = b + stride;
    uint64_t blok = (uint64_t)t->blok;
    uint64_t cur_blk = UINT64_MAX;
    uint64_t blk_end = 0;
    float s = 0.0f;

    size_t i = 0;
    while (i < n) {
        uint64_t e = e0 + i;
        uint64_t blk = e / blok;
        if (blk != cur_blk) {
            cur_blk = blk;
            blk_end = (blk + 1u) * blok;
            const uint8_t *sp = scales + blk * 2u;
            s = qnm_f16_to_f32((uint16_t)(sp[0] | ((uint16_t)sp[1] << 8)));
        }
        if ((e & 1u) == 0 && i + 1u < n && e + 1u < blk_end) {
            uint8_t bytev = b[(size_t)(e >> 1)];
            out[i]     = (float)((int)(bytev & 0x0Fu) - 8) * s;
            out[i + 1] = (float)((int)(bytev >> 4)   - 8) * s;
            i += 2;
        } else {
            size_t p = (size_t)(e >> 1);
            int sh = (int)(e & 1u) * 4;
            uint8_t u4 = (uint8_t)((b[p] >> sh) & 0x0Fu);
            out[i] = (float)((int)u4 - 8) * s;
            i++;
        }
    }
}

static inline float dr9_q2_elem(const uint8_t *q2_base, uint32_t idx, int blok, int blkb2) {
    uint32_t b = idx / (uint32_t)blok;
    uint32_t o = idx - b * (uint32_t)blok;
    const uint8_t *bp = q2_base + (size_t)b * (size_t)blkb2;
    float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
    uint8_t bytev = bp[2 + (o >> 2)];
    uint32_t code = (bytev >> ((o & 3u) * 2u)) & 0x03u;
    return ((float)code - 2.0f) * s;
}

static inline float dr9_q4_elem(const uint8_t *q4_base, uint32_t idx, int bits, int blok, int blkb4) {
    uint32_t b = idx / (uint32_t)blok;
    uint32_t o = idx - b * (uint32_t)blok;
    const uint8_t *bp = q4_base + (size_t)b * (size_t)blkb4;
    float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
    if (bits == 4) {
        uint8_t bytev = bp[2 + (o >> 1)];
        uint32_t code = (o & 1u) ? (bytev >> 4) : (bytev & 0x0Fu);
        return ((float)code - 8.0f) * s;
    }
    uint32_t max_neg = 1u << (bits - 1);
    uint32_t mask = (1u << bits) - 1u;
    uint32_t bitpos = o * (uint32_t)bits;
    uint32_t bytepos = bitpos >> 3;
    uint32_t shift = bitpos & 7u;
    uint32_t w = (uint32_t)bp[2 + bytepos];
    if (shift + (uint32_t)bits > 8u)
        w |= (uint32_t)bp[3 + bytepos] << 8;
    if (shift + (uint32_t)bits > 16u)
        w |= (uint32_t)bp[4 + bytepos] << 16;
    uint32_t code = (w >> shift) & mask;
    return ((float)code - (float)max_neg) * s;
}

static void dr9_all_to_f32(const Tensor *t, float *out) {
    const uint8_t *td = tensor_data(t);
    for (int k = 0; k < t->n_dr9_chunks; k++) {
        const Dr9Chunk *ch = &t->dr9_chunks[k];
        const uint8_t *mp = td + ch->mask_off;
        const uint8_t *q2p = td + ch->q2_off;
        const uint8_t *q4p = td + ch->q4_off;
        float *op = out + ch->elem_start;
        uint32_t i2 = 0, i4 = 0;
        for (uint32_t i = 0; i < ch->elem_count; i++) {
            if ((mp[i >> 3] >> (i & 7u)) & 1u)
                op[i] = dr9_q2_elem(q2p, i2++, t->blok, t->block_bytes_36);
            else
                op[i] = dr9_q4_elem(q4p, i4++, t->bits, t->blok, t->block_bytes);
        }
    }
}

static void dr9_row_f32(const Tensor *t, uint32_t row, uint32_t ncol, float *out) {
    const uint8_t *td = tensor_data(t);
    uint32_t c = t->dr9_row_c0[row];
    uint32_t i2 = t->dr9_row_q2[row];
    const Dr9Chunk *ch = &t->dr9_chunks[c];
    uint32_t in_c = (uint32_t)((uint64_t)row * (uint64_t)ncol - ch->elem_start);
    uint32_t i4 = in_c - i2;
    const uint8_t *mp = td + ch->mask_off;
    const uint8_t *q2p = td + ch->q2_off;
    const uint8_t *q4p = td + ch->q4_off;

    for (uint32_t col = 0; col < ncol; col++) {
        if (in_c >= ch->elem_count) {
            c++;
            ch = &t->dr9_chunks[c];
            in_c = 0;
            i2 = 0;
            i4 = 0;
            mp = td + ch->mask_off;
            q2p = td + ch->q2_off;
            q4p = td + ch->q4_off;
        }
        if ((mp[in_c >> 3] >> (in_c & 7u)) & 1u)
            out[col] = dr9_q2_elem(q2p, i2++, t->blok, t->block_bytes_36);
        else
            out[col] = dr9_q4_elem(q4p, i4++, t->bits, t->blok, t->block_bytes);
        in_c++;
    }
}

static float row_dot_dr9(const Tensor *t, uint32_t row, uint32_t ncol, const float *x) {
    const uint8_t *td = tensor_data(t);
    uint32_t c = t->dr9_row_c0[row];
    uint32_t i2 = t->dr9_row_q2[row];
    const Dr9Chunk *ch = &t->dr9_chunks[c];
    uint32_t in_c = (uint32_t)((uint64_t)row * (uint64_t)ncol - ch->elem_start);
    uint32_t i4 = in_c - i2;
    const uint8_t *mp = td + ch->mask_off;
    const uint8_t *q2p = td + ch->q2_off;
    const uint8_t *q4p = td + ch->q4_off;

    float acc = 0.0f;
    for (uint32_t col = 0; col < ncol; col++) {
        if (in_c >= ch->elem_count) {
            c++;
            ch = &t->dr9_chunks[c];
            in_c = 0;
            i2 = 0;
            i4 = 0;
            mp = td + ch->mask_off;
            q2p = td + ch->q2_off;
            q4p = td + ch->q4_off;
        }
        float w = ((mp[in_c >> 3] >> (in_c & 7u)) & 1u)
                ? dr9_q2_elem(q2p, i2++, t->blok, t->block_bytes_36)
                : dr9_q4_elem(q4p, i4++, t->bits, t->blok, t->block_bytes);
        acc += w * x[col];
        in_c++;
    }
    return acc;
}

static void tensor_to_f32(const Tensor *t, float *out) {
    uint64_t n = tensor_nelem(t);
    if (t->mode == T_DR9) {
        dr9_all_to_f32(t, out);
        return;
    }
    if (t->mode == T_QNM) {
        /* dequant_blocks menulis blok penuh (padding); bila n tidak kelipatan
         * blok (mis. q_norm Gemma4 16 elemen), dequant ke buffer sementara. */
        size_t padded = (size_t)t->nblok * (size_t)t->blok;
        if (padded == (size_t)n) {
            dequant_blocks(t, 0, (size_t)t->nblok, out);
        } else {
            float *tmp = xmalloc(padded * sizeof(float));
            dequant_blocks(t, 0, (size_t)t->nblok, tmp);
            memcpy(out, tmp, (size_t)n * sizeof(float));
            free(tmp);
        }
        return;
    }
    if (t->mode == T_SPLIT4) {
        split4_range_to_f32(t, 0, (size_t)n, out);
        return;
    }
    if (t->mode == T_FP8_SPLIT2) {
        fp8_split2_range_to_f32(t, 0, (size_t)n, out);
        return;
    }
    if (t->mode == T_FP4_SPLIT2) {
        fp4_split2_range_to_f32(t, 0, (size_t)n, out);
        return;
    }

    const uint8_t *raw = tensor_data(t);
    if (!strcmp(t->dtype, "F32")) {
        memcpy(out, raw, (size_t)n * 4);
    } else if (!strcmp(t->dtype, "F16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint64_t i = 0; i < n; i++) out[i] = qnm_f16_to_f32(h[i]);
    } else if (!strcmp(t->dtype, "BF16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint64_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)h[i] << 16;
            float f;
            memcpy(&f, &u, 4);
            out[i] = f;
        }
    } else {
        fatal("tensor_to_f32: dtype '%s' tidak didukung", t->dtype);
    }
}

static void tensor_row_f32(const Tensor *t, uint32_t row, uint32_t ncol,
                           float *out) {
    if (t->mode == T_DR9) {
        dr9_row_f32(t, row, ncol, out);
        return;
    }
    if (t->mode == T_QNM) {
        uint64_t e0 = (uint64_t)row * ncol;
        uint64_t b0 = e0 / (uint64_t)t->blok;
        uint64_t b1 = (e0 + ncol - 1) / (uint64_t)t->blok;
        size_t nb = (size_t)(b1 - b0 + 1);

        if (e0 % (uint64_t)t->blok == 0 &&
            ncol % (uint64_t)t->blok == 0) {
            dequant_blocks(t, b0, ncol / (uint32_t)t->blok, out);
        } else {
            float *tmp = xmalloc(nb * (size_t)t->blok * sizeof(float));
            dequant_blocks(t, b0, nb, tmp);
            uint64_t skip = e0 - b0 * (uint64_t)t->blok;
            memcpy(out, tmp + skip, (size_t)ncol * sizeof(float));
            free(tmp);
        }
        return;
    }
    if (t->mode == T_SPLIT4) {
        split4_range_to_f32(t, (uint64_t)row * ncol, ncol, out);
        return;
    }
    if (t->mode == T_FP8_SPLIT2) {
        fp8_split2_range_to_f32(t, (uint64_t)row * ncol, ncol, out);
        return;
    }
    if (t->mode == T_FP4_SPLIT2) {
        fp4_split2_range_to_f32(t, (uint64_t)row * ncol, ncol, out);
        return;
    }

    int esz = dtype_size(t->dtype);
    const uint8_t *raw = tensor_data(t)
                       + (size_t)row * ncol * (size_t)esz;
    if (!strcmp(t->dtype, "F32")) {
        memcpy(out, raw, (size_t)ncol * 4);
    } else if (!strcmp(t->dtype, "F16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint32_t i = 0; i < ncol; i++) out[i] = qnm_f16_to_f32(h[i]);
    } else if (!strcmp(t->dtype, "BF16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint32_t i = 0; i < ncol; i++) {
            uint32_t u = (uint32_t)h[i] << 16;
            float f;
            memcpy(&f, &u, 4);
            out[i] = f;
        }
    } else {
        fatal("tensor_row_f32: dtype '%s' tidak didukung", t->dtype);
    }
}

/* Dot satu baris tensor fp16-split4: dua nilai per byte, tanpa dequant
 * buffer perantara. */
static float row_dot_split4(const Tensor *t, uint32_t row, uint32_t ncol,
                            const float *x) {
    uint64_t e0 = (uint64_t)row * ncol;
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);
    float acc = 0.0f;
    uint32_t c = 0;

    if ((e0 & 1u) == 0) {
        for (; c + 1 < ncol; c += 2) {
            size_t p = (size_t)((e0 + c) >> 1);
            uint8_t b0 = b[p], b1 = b[stride + p];
            uint8_t b2 = b[2 * stride + p], b3 = b[3 * stride + p];
            uint16_t lo = (uint16_t)((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4)
                         | ((b2 & 0x0Fu) << 8) | ((b3 & 0x0Fu) << 12));
            uint16_t hi = (uint16_t)((b0 >> 4) | ((b1 >> 4) << 4)
                         | ((b2 >> 4) << 8) | ((b3 >> 4) << 12));
            acc += qnm_f16_to_f32(lo) * x[c]
                 + qnm_f16_to_f32(hi) * x[c + 1];
        }
    }
    for (; c < ncol; c++)
        acc += split4_value(t, e0 + c) * x[c];
    return acc;
}

/* Dot satu baris tensor fp8-split2: 2 aliran nibble INT8 + skala f16 per blok. */
static float row_dot_fp8_split2(const Tensor *t, uint32_t row, uint32_t ncol,
                                const float *x) {
    uint64_t e0 = (uint64_t)row * ncol;
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);
    const uint8_t *scales = b + t->n_pad;
    uint64_t blok = (uint64_t)t->blok;
    uint64_t cur_blk = e0 / blok;
    uint64_t blk_end = (cur_blk + 1u) * blok;
    const uint8_t *sp = scales + cur_blk * 2u;
    float s = qnm_f16_to_f32((uint16_t)(sp[0] | ((uint16_t)sp[1] << 8)));

    float total = 0.0f;
    float blk_acc = 0.0f;
    uint32_t c = 0;

    while (c < ncol) {
        uint64_t e = e0 + c;
        if (e >= blk_end) {
            total += blk_acc * s;
            blk_acc = 0.0f;
            cur_blk = e / blok;
            blk_end = (cur_blk + 1u) * blok;
            sp = scales + cur_blk * 2u;
            s = qnm_f16_to_f32((uint16_t)(sp[0] | ((uint16_t)sp[1] << 8)));
        }
        if ((e & 1u) == 0 && (uint64_t)c + 1u < ncol && e + 1u < blk_end) {
            size_t p = (size_t)(e >> 1);
            uint8_t b0 = b[p], b1 = b[stride + p];
            uint8_t u0 = (uint8_t)((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
            uint8_t u1 = (uint8_t)((b0 >> 4)    | ((b1 >> 4) << 4));
            blk_acc += (float)((int)u0 - 128) * x[c]
                     + (float)((int)u1 - 128) * x[c + 1];
            c += 2;
        } else {
            size_t p = (size_t)(e >> 1);
            int sh = (int)(e & 1u) * 4;
            uint8_t u8 = (uint8_t)(((b[p] >> sh) & 0x0Fu)
                       | (((b[stride + p] >> sh) & 0x0Fu) << 4));
            blk_acc += (float)((int)u8 - 128) * x[c];
            c++;
        }
    }
    total += blk_acc * s;
    return total;
}

/* Dot satu baris tensor fp4-split2: 2 nilai INT4 per U8 + skala f16 per blok. */
static float row_dot_fp4_split2(const Tensor *t, uint32_t row, uint32_t ncol,
                                const float *x) {
    uint64_t e0 = (uint64_t)row * ncol;
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);
    const uint8_t *scales = b + stride;
    uint64_t blok = (uint64_t)t->blok;
    uint64_t cur_blk = e0 / blok;
    uint64_t blk_end = (cur_blk + 1u) * blok;
    const uint8_t *sp = scales + cur_blk * 2u;
    float s = qnm_f16_to_f32((uint16_t)(sp[0] | ((uint16_t)sp[1] << 8)));

    float total = 0.0f;
    float blk_acc = 0.0f;
    uint32_t c = 0;

    while (c < ncol) {
        uint64_t e = e0 + c;
        if (e >= blk_end) {
            total += blk_acc * s;
            blk_acc = 0.0f;
            cur_blk = e / blok;
            blk_end = (cur_blk + 1u) * blok;
            sp = scales + cur_blk * 2u;
            s = qnm_f16_to_f32((uint16_t)(sp[0] | ((uint16_t)sp[1] << 8)));
        }
        if ((e & 1u) == 0 && (uint64_t)c + 1u < ncol && e + 1u < blk_end) {
            uint8_t bytev = b[(size_t)(e >> 1)];
            blk_acc += (float)((int)(bytev & 0x0Fu) - 8) * x[c]
                     + (float)((int)(bytev >> 4)   - 8) * x[c + 1];
            c += 2;
        } else {
            size_t p = (size_t)(e >> 1);
            int sh = (int)(e & 1u) * 4;
            uint8_t u4 = (uint8_t)((b[p] >> sh) & 0x0Fu);
            blk_acc += (float)((int)u4 - 8) * x[c];
            c++;
        }
    }
    total += blk_acc * s;
    return total;
}

static float row_dot_qnm(const Tensor *t, uint32_t row, uint32_t ncol,
                         const float *x) {
    uint64_t e0 = (uint64_t)row * ncol;
    uint64_t blk = (uint64_t)t->blok;
    uint64_t b0 = e0 / blk;
    uint64_t b1 = (e0 + ncol - 1) / blk;
    float buf[8 * 64];
    float acc = 0.0f;
    uint64_t bi = b0;

    while (bi <= b1) {
        uint64_t nb = b1 - bi + 1;
        if (nb > 8) nb = 8;
        dequant_blocks(t, bi, (size_t)nb, buf);

        uint64_t cstart = bi * blk;
        uint64_t cend = (bi + nb) * blk;
        uint64_t s = e0 > cstart ? e0 : cstart;
        uint64_t e = (e0 + ncol) < cend ? (e0 + ncol) : cend;
        if (e > s) {
            size_t lo = (size_t)(s - cstart);
            size_t xi = (size_t)(s - e0);
            acc += qnm_vec_dot(buf + lo, x + xi, (size_t)(e - s));
        }
        bi += nb;
    }
    return acc;
}

static float row_dot_plain(const Tensor *t, uint32_t row, uint32_t ncol,
                           const float *x) {
    int esz = dtype_size(t->dtype);
    const uint8_t *raw = tensor_data(t)
                       + (size_t)row * ncol * (size_t)esz;
    if (!strcmp(t->dtype, "F32")) {
        return qnm_vec_dot((const float *)raw, x, ncol);
    }
    if (!strcmp(t->dtype, "F16")) {
        const uint16_t *h = (const uint16_t *)raw;
        float s = 0.0f;
        for (uint32_t i = 0; i < ncol; i++) s += qnm_f16_to_f32(h[i]) * x[i];
        return s;
    }
    if (!strcmp(t->dtype, "BF16")) {
        const uint16_t *h = (const uint16_t *)raw;
        float s = 0.0f;
        for (uint32_t i = 0; i < ncol; i++) {
            uint32_t u = (uint32_t)h[i] << 16;
            float f;
            memcpy(&f, &u, 4);
            s += f * x[i];
        }
        return s;
    }
    fatal("row_dot_plain: dtype '%s' tidak didukung", t->dtype);
    return 0.0f;
}

/*  aktivasi Q16 untuk kernel Q4M x Q16  */
static int g_exact_mode = 0;

/* Dipakai bersama oleh semua thread selama satu matvec.
 * Hanya ditulis oleh thread pemanggil, lalu dibaca paralel. */
typedef struct {
    int16_t *q;
    float   *skala;
    size_t   cap;
} Q16Act;
static Q16Act g_q16act;

typedef struct {
    int8_t *q;
    float  *skala;
    size_t  cap;
} Q8Act;
static Q8Act g_q8act;
static int g_act_q8 = 0;

static int q4m_fast(const Tensor *t, uint32_t ncol) {
    return t->mode == T_QNM && t->bits == 4 && t->blok == 32 &&
           t->block_bytes == 18 && (ncol % 32u) == 0;
}

static int q2m_fast(const Tensor *t, uint32_t ncol) {
    return t->mode == T_QNM && t->bits == 2 && t->blok == 32 &&
           t->block_bytes == 10 && (ncol % 32u) == 0;
}

static void  q16_prepare(const float *x, uint32_t ncol);
static void  q2_prepare(const float *x, uint32_t ncol);
static void  q8_prepare(const float *x, uint32_t ncol);
static float row_dot_qnm_q2(const Tensor *t, uint32_t row, uint32_t ncol);
static float row_dot_qnm_q16(const Tensor *t, uint32_t row, uint32_t ncol);
static float row_dot_qnm_q8(const Tensor *t, uint32_t row, uint32_t ncol);
static float row_dot_qnm_f32(const Tensor *t, uint32_t row, uint32_t ncol,
                             const float *x);

static float row_dot(const Tensor *t, uint32_t row, uint32_t ncol,
                     const float *x) {
    if (t->mode == T_DR9) return row_dot_dr9(t, row, ncol, x);
    if (t->mode == T_SPLIT4) return row_dot_split4(t, row, ncol, x);
    if (t->mode == T_FP8_SPLIT2) return row_dot_fp8_split2(t, row, ncol, x);
    if (t->mode == T_FP4_SPLIT2) return row_dot_fp4_split2(t, row, ncol, x);
    if (t->mode != T_QNM) return row_dot_plain(t, row, ncol, x);
    if (!g_exact_mode && !g_act_q8 && q2m_fast(t, ncol))
        return row_dot_qnm_q2(t, row, ncol);
    if (!g_exact_mode && q4m_fast(t, ncol))
        return g_act_q8 ? row_dot_qnm_q8(t, row, ncol)
                        : row_dot_qnm_q16(t, row, ncol);
    if (g_exact_mode && q4m_fast(t, ncol))
        return row_dot_qnm_f32(t, row, ncol, x);
    return row_dot_qnm(t, row, ncol, x);
}

/*  matvec paralel  */
static int g_nthreads = 1;

static void q16_free(void) {
    witi_aligned_free(g_q16act.q);
    witi_aligned_free(g_q16act.skala);
    g_q16act.q = NULL;
    g_q16act.skala = NULL;
    g_q16act.cap = 0;
}

static void q16_prepare(const float *x, uint32_t ncol) {
    if (g_q16act.cap < ncol) {
        if (g_q16act.cap == 0) atexit(q16_free);
        witi_aligned_free(g_q16act.q);
        witi_aligned_free(g_q16act.skala);
        size_t cap = ((size_t)ncol + 31u) & ~(size_t)31u;
        if (posix_memalign((void **)&g_q16act.q, 32,
                           cap * sizeof(int16_t)) != 0 ||
            posix_memalign((void **)&g_q16act.skala, 32,
                           (cap / 32u) * sizeof(float)) != 0)
            fatal("gagal alokasi buffer aktivasi Q16");
        g_q16act.cap = cap;
    }
    qnm_quantize_q16(x, g_q16act.q, g_q16act.skala, ncol);
}

static float row_dot_qnm_q16(const Tensor *t, uint32_t row, uint32_t ncol) {
    uint64_t b0 = (uint64_t)row * ncol / (uint64_t)t->blok;
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    return qnm_vec_dot_q4m_q16(base, g_q16act.q, g_q16act.skala,
                               (size_t)(ncol / (uint32_t)t->blok));
}

static void q8_free(void) {
    witi_aligned_free(g_q8act.q);
    witi_aligned_free(g_q8act.skala);
    g_q8act.q = NULL;
    g_q8act.skala = NULL;
    g_q8act.cap = 0;
}

static void q8_prepare(const float *x, uint32_t ncol) {
    if (g_q8act.cap < ncol) {
        if (g_q8act.cap == 0) atexit(q8_free);
        witi_aligned_free(g_q8act.q);
        witi_aligned_free(g_q8act.skala);
        size_t cap = ((size_t)ncol + 31u) & ~(size_t)31u;
        if (posix_memalign((void **)&g_q8act.q, 32, cap * sizeof(int8_t)) != 0 ||
            posix_memalign((void **)&g_q8act.skala, 32,
                           (cap / 32u) * sizeof(float)) != 0)
            fatal("gagal alokasi buffer aktivasi Q8");
        g_q8act.cap = cap;
    }
    qnm_quantize_q8_0(x, g_q8act.q, g_q8act.skala, ncol);
}

static float row_dot_qnm_q8(const Tensor *t, uint32_t row, uint32_t ncol) {
    uint64_t b0 = (uint64_t)row * ncol / (uint64_t)t->blok;
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    return qnm_vec_dot_q4m_q8(base, g_q8act.q, g_q8act.skala,
                              (size_t)(ncol / (uint32_t)t->blok));
}

/* Buffer aktivasi Q16 terpermutasi khusus kernel INT2. */
static Q16Act g_q2act;

static void q2_free(void) {
    witi_aligned_free(g_q2act.q);
    witi_aligned_free(g_q2act.skala);
    g_q2act.q = NULL;
    g_q2act.skala = NULL;
    g_q2act.cap = 0;
}

static void q2_prepare(const float *x, uint32_t ncol) {
    if (g_q2act.cap < ncol) {
        if (g_q2act.cap == 0) atexit(q2_free);
        witi_aligned_free(g_q2act.q);
        witi_aligned_free(g_q2act.skala);
        size_t cap = ((size_t)ncol + 31u) & ~(size_t)31u;
        if (posix_memalign((void **)&g_q2act.q, 32,
                           cap * sizeof(int16_t)) != 0 ||
            posix_memalign((void **)&g_q2act.skala, 32,
                           (cap / 32u) * sizeof(float)) != 0)
            fatal("gagal alokasi buffer aktivasi Q2");
        g_q2act.cap = cap;
    }
    qnm_quantize_q16_perm32(x, g_q2act.q, g_q2act.skala, ncol);
}

static float row_dot_qnm_q2(const Tensor *t, uint32_t row, uint32_t ncol) {
    uint64_t b0 = (uint64_t)row * ncol / (uint64_t)t->blok;
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    return qnm_vec_dot_q2m_q16(base, g_q2act.q, g_q2act.skala,
                               (size_t)(ncol / (uint32_t)t->blok));
}

static float row_dot_qnm_f32(const Tensor *t, uint32_t row, uint32_t ncol,
                             const float *x) {
    uint64_t b0 = (uint64_t)row * ncol / (uint64_t)t->blok;
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    return qnm_vec_dot_q4m_f32(base, x,
                               (size_t)(ncol / (uint32_t)t->blok));
}

/*  thread pool persisten 
 * Membuat thread per matvec sangat mahal: ~7 matvec/layer x 26 layer.
 * Pool ini dibuat sekali dan dipakai ulang untuk semua matvec.
 */
typedef void (*PoolRangeFn)(void *ctx, uint32_t r0, uint32_t r1);

typedef struct {
#ifdef _WIN32
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE cv_start;
    CONDITION_VARIABLE cv_done;
    HANDLE           th[MAX_THREADS];
#else
    pthread_mutex_t mu;
    pthread_cond_t  cv_start;
    pthread_cond_t  cv_done;
    pthread_t       th[MAX_THREADS];
#endif
    int             nthreads;   /* total worker termasuk thread utama */
    int             started;    /* jumlah thread pool yang dibuat */
    volatile int32_t gen;       /* generasi pekerjaan (atomic) */
    volatile int32_t active;    /* worker yang belum selesai (atomic) */
    volatile int32_t next_row;  /* kursor chunk dinamis (atomic) */
    volatile int32_t stop;      /* sinyal berhenti (atomic) */
    int32_t         chunk;      /* baris per ambilan chunk */
    PoolRangeFn     fn;
    void           *ctx;
    uint32_t        rows;
} ThreadPool;

static ThreadPool g_pool;
static void pool_shutdown(void);

#if defined(__linux__)
#include <sched.h>
#endif

/* Atomik pool: gen/active/next_row dibaca worker
 * yang sedang spin tanpa memegang mutex. */
static inline int32_t pool_atomic_load(volatile int32_t *a) {
#ifdef _WIN32
    return (int32_t)(*(volatile LONG *)a);
#else
    return __atomic_load_n((int32_t *)a, __ATOMIC_ACQUIRE);
#endif
}
static inline void pool_atomic_store(volatile int32_t *a, int32_t v) {
#ifdef _WIN32
    (void)InterlockedExchange((volatile LONG *)a, (LONG)v);
#else
    __atomic_store_n((int32_t *)a, v, __ATOMIC_SEQ_CST);
#endif
}
static inline int32_t pool_atomic_fetch_add(volatile int32_t *a, int32_t d) {
#ifdef _WIN32
    return (int32_t)(InterlockedAdd((volatile LONG *)a, (LONG)d) - (LONG)d);
#else
    return __atomic_fetch_add((int32_t *)a, d, __ATOMIC_ACQ_REL);
#endif
}

/* Level spin (QNM_CHAT_POLL 0..100, default 50):
 * worker busy-poll sebanyak poll*600 putaran _mm_pause (~1 ms)
 * sebelum tidur di condvar; 0 = langsung condvar. */
static int pool_spin_rounds(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("QNM_CHAT_POLL");
        int p = e ? atoi(e) : 50;
        if (p < 0) p = 0;
        if (p > 100) p = 100;
        v = p * 600;
    }
    return v;
}

/* Windows: matikan power-throttling thread ini agar Win11 tidak memarkir core / menumpuk thread
 * di core pertama; naikkan prioritas worker sedikit. */
static void pool_thread_prepare(void) {
#ifdef _WIN32
#if _WIN32_WINNT >= 0x0602
    THREAD_POWER_THROTTLING_STATE t;
    ZeroMemory(&t, sizeof(t));
    t.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    t.StateMask = 0;
    (void)SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling,
                               &t, sizeof(t));
#endif
    (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
}

static uint32_t pool_chunk_for(uint32_t rows, int nt) {
    uint32_t chunk = rows / (uint32_t)(nt * 8);
    if (chunk < 8) chunk = 8;
    if (chunk > 256) chunk = 256;
    if (chunk > rows) chunk = rows;
    return chunk;
}

/* Ambil chunk baris berikutnya secara atomik sampai habis - core
 * cepat (P-core) otomatis mendapat lebih banyak pekerjaan daripada
 * core lambat (E-core) pada CPU hybrid. */
static void pool_grab_and_run(PoolRangeFn fn, void *ctx, uint32_t rows) {
    int32_t chunk = g_pool.chunk;
    for (;;) {
        int32_t r0 = pool_atomic_fetch_add(&g_pool.next_row, chunk);
        if (r0 >= (int32_t)rows) break;
        int32_t r1 = r0 + chunk;
        if (r1 > (int32_t)rows) r1 = (int32_t)rows;
        fn(ctx, (uint32_t)r0, (uint32_t)r1);
    }
}

/* QNM_CHAT_AFFINITY: pin thread pool ke CPU logis bergiliran
 * (mengurangi migrasi thread). Default aktif; QNM_CHAT_AFFINITY=0
 * untuk menonaktifkan. */
static int pool_affinity_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("QNM_CHAT_AFFINITY");
        v = e ? (strcmp(e, "0") != 0) : 1;
    }
    return v;
}

static int pool_ncpu(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (int)si.dwNumberOfProcessors : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

#ifdef _WIN32
static unsigned __stdcall pool_worker(void *arg) {
    (void)arg;
    pool_thread_prepare();
    int32_t seen = 0;
    for (;;) {
        /* Fase spin tanpa mutex, lalu condvar. */
        int spins = 0, maxspin = pool_spin_rounds();
        while (pool_atomic_load(&g_pool.stop) == 0 &&
               pool_atomic_load(&g_pool.gen) == seen && spins < maxspin) {
            POOL_RELAX();
            spins++;
        }
        if (pool_atomic_load(&g_pool.stop)) break;

        PoolRangeFn fn = NULL;
        void *ctx = NULL;
        uint32_t rows = 0;
        int stop = 0;
        EnterCriticalSection(&g_pool.mu);
        while (pool_atomic_load(&g_pool.stop) == 0 &&
               pool_atomic_load(&g_pool.gen) == seen)
            SleepConditionVariableCS(&g_pool.cv_start, &g_pool.mu, INFINITE);
        stop = pool_atomic_load(&g_pool.stop) != 0;
        if (!stop) {
            fn = g_pool.fn;
            ctx = g_pool.ctx;
            rows = g_pool.rows;
            seen = pool_atomic_load(&g_pool.gen);
        }
        LeaveCriticalSection(&g_pool.mu);
        if (stop) break;

        pool_grab_and_run(fn, ctx, rows);
        if (pool_atomic_fetch_add(&g_pool.active, -1) == 1)
            WakeConditionVariable(&g_pool.cv_done);
    }
    return 0;
}

static void pool_init(int nt) {
    if (nt <= 1 || g_pool.started) return;
    if (nt > MAX_THREADS) nt = MAX_THREADS;
    memset(&g_pool, 0, sizeof(g_pool));
    InitializeCriticalSection(&g_pool.mu);
    InitializeConditionVariable(&g_pool.cv_start);
    InitializeConditionVariable(&g_pool.cv_done);
    g_pool.nthreads = nt;
    pool_thread_prepare();
    if (pool_affinity_enabled())
        SetThreadAffinityMask(GetCurrentThread(), 1ULL);
    for (int i = 1; i < nt; i++) {
        uintptr_t h = _beginthreadex(NULL, 0, pool_worker,
                                     (void *)(intptr_t)i, 0, NULL);
        if (!h) fatal("gagal membuat thread pool");
        if (pool_affinity_enabled()) {
            int cpu = i % pool_ncpu();
            if (cpu >= 0 && cpu < 64)
                SetThreadAffinityMask((HANDLE)h, 1ULL << cpu);
        }
        g_pool.th[g_pool.started] = (HANDLE)h;
        g_pool.started++;
    }
    atexit(pool_shutdown);
}

static void pool_run(PoolRangeFn fn, void *ctx, uint32_t rows) {
    if (rows == 0) return;
    if (g_pool.started <= 0) {
        fn(ctx, 0, rows);
        return;
    }
    EnterCriticalSection(&g_pool.mu);
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.rows = rows;
    g_pool.chunk = (int32_t)pool_chunk_for(rows, g_pool.nthreads);
    pool_atomic_store(&g_pool.next_row, 0);
    pool_atomic_store(&g_pool.active, g_pool.started);
    pool_atomic_fetch_add(&g_pool.gen, 1);
    WakeAllConditionVariable(&g_pool.cv_start);
    LeaveCriticalSection(&g_pool.mu);

    /* Thread utama ikut sebagai worker 0 (chunk dinamis). */
    pool_grab_and_run(fn, ctx, rows);

    int spins = 0, maxspin = pool_spin_rounds() * 4;
    while (pool_atomic_load(&g_pool.active) > 0 && spins < maxspin) {
        POOL_RELAX();
        spins++;
    }
    if (pool_atomic_load(&g_pool.active) > 0) {
        EnterCriticalSection(&g_pool.mu);
        while (pool_atomic_load(&g_pool.active) > 0)
            SleepConditionVariableCS(&g_pool.cv_done, &g_pool.mu, INFINITE);
        LeaveCriticalSection(&g_pool.mu);
    }
}

static void pool_shutdown(void) {
    if (!g_pool.started) return;
    EnterCriticalSection(&g_pool.mu);
    pool_atomic_store(&g_pool.stop, 1);
    WakeAllConditionVariable(&g_pool.cv_start);
    LeaveCriticalSection(&g_pool.mu);
    for (int i = 0; i < g_pool.started; i++) {
        WaitForSingleObject(g_pool.th[i], INFINITE);
        CloseHandle(g_pool.th[i]);
    }
    g_pool.started = 0;
    DeleteCriticalSection(&g_pool.mu);
}
#else
static void *pool_worker(void *arg) {
    (void)arg;
    pool_thread_prepare();
    int32_t seen = 0;
    for (;;) {
        int spins = 0, maxspin = pool_spin_rounds();
        while (pool_atomic_load(&g_pool.stop) == 0 &&
               pool_atomic_load(&g_pool.gen) == seen && spins < maxspin) {
            POOL_RELAX();
            spins++;
        }
        if (pool_atomic_load(&g_pool.stop)) break;

        PoolRangeFn fn = NULL;
        void *ctx = NULL;
        uint32_t rows = 0;
        int stop = 0;
        pthread_mutex_lock(&g_pool.mu);
        while (pool_atomic_load(&g_pool.stop) == 0 &&
               pool_atomic_load(&g_pool.gen) == seen)
            pthread_cond_wait(&g_pool.cv_start, &g_pool.mu);
        stop = pool_atomic_load(&g_pool.stop) != 0;
        if (!stop) {
            fn = g_pool.fn;
            ctx = g_pool.ctx;
            rows = g_pool.rows;
            seen = pool_atomic_load(&g_pool.gen);
        }
        pthread_mutex_unlock(&g_pool.mu);
        if (stop) break;

        pool_grab_and_run(fn, ctx, rows);
        if (pool_atomic_fetch_add(&g_pool.active, -1) == 1)
            pthread_cond_signal(&g_pool.cv_done);
    }
    return NULL;
}

static void pool_init(int nt) {
    if (nt <= 1 || g_pool.started) return;
    if (nt > MAX_THREADS) nt = MAX_THREADS;
    memset(&g_pool, 0, sizeof(g_pool));
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_start, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    g_pool.nthreads = nt;
    pool_thread_prepare();
#if defined(__linux__)
    if (pool_affinity_enabled()) {
        cpu_set_t cs;
        CPU_ZERO(&cs); CPU_SET(0, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
#endif
    for (int i = 1; i < nt; i++) {
        if (pthread_create(&g_pool.th[g_pool.started], NULL, pool_worker,
                           (void *)(intptr_t)i) != 0)
            fatal("gagal membuat thread pool");
#if defined(__linux__)
        if (pool_affinity_enabled()) {
            cpu_set_t cs;
            CPU_ZERO(&cs); CPU_SET(i % pool_ncpu(), &cs);
            pthread_setaffinity_np(g_pool.th[g_pool.started], sizeof(cs), &cs);
        }
#endif
        g_pool.started++;
    }
    atexit(pool_shutdown);
}

static void pool_run(PoolRangeFn fn, void *ctx, uint32_t rows) {
    if (rows == 0) return;
    if (g_pool.started <= 0) {
        fn(ctx, 0, rows);
        return;
    }
    pthread_mutex_lock(&g_pool.mu);
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.rows = rows;
    g_pool.chunk = (int32_t)pool_chunk_for(rows, g_pool.nthreads);
    pool_atomic_store(&g_pool.next_row, 0);
    pool_atomic_store(&g_pool.active, g_pool.started);
    pool_atomic_fetch_add(&g_pool.gen, 1);
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);

    pool_grab_and_run(fn, ctx, rows);

    int spins = 0, maxspin = pool_spin_rounds() * 4;
    while (pool_atomic_load(&g_pool.active) > 0 && spins < maxspin) {
        POOL_RELAX();
        spins++;
    }
    if (pool_atomic_load(&g_pool.active) > 0) {
        pthread_mutex_lock(&g_pool.mu);
        while (pool_atomic_load(&g_pool.active) > 0)
            pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
        pthread_mutex_unlock(&g_pool.mu);
    }
}

static void pool_shutdown(void) {
    if (!g_pool.started) return;
    pthread_mutex_lock(&g_pool.mu);
    pool_atomic_store(&g_pool.stop, 1);
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);
    for (int i = 0; i < g_pool.started; i++)
        pthread_join(g_pool.th[i], NULL);
    g_pool.started = 0;
    pthread_mutex_destroy(&g_pool.mu);
    pthread_cond_destroy(&g_pool.cv_start);
    pthread_cond_destroy(&g_pool.cv_done);
}
#endif

typedef struct {
    const Tensor *t;
    const float  *x;
    float        *y;
    uint32_t      ncol;
} MvJob;

static void mv_range(void *arg, uint32_t r0, uint32_t r1) {
    MvJob *j = (MvJob *)arg;
    for (uint32_t r = r0; r < r1; r++)
        j->y[r] = row_dot(j->t, r, j->ncol, j->x);
}

/* Jalur cepat Q4M (INT4, blok 32): dispatch dan offset baris di-hoist keluar
 * dari loop per-baris row_dot(). Stride baris tetap (ncol/32)*18 byte dan
 * jumlah blok tetap ncol/32 untuk semua baris tensor q4m_fast. */
typedef struct {
    const uint8_t *base;
    float        *y;
    size_t        row_bytes;
    size_t        nb;
    const int16_t *q16;
    const int8_t  *q8;
    const float   *skala;
    int           bits;
} MvFastJob;

static void mv_fast_range(void *arg, uint32_t r0, uint32_t r1) {
    const MvFastJob *j = (const MvFastJob *)arg;
    if (j->bits == 2) {
        for (uint32_t r = r0; r < r1; r++)
            j->y[r] = qnm_vec_dot_q2m_q16(j->base + (size_t)r * j->row_bytes,
                                          j->q16, j->skala, j->nb);
    } else if (g_act_q8) {
        for (uint32_t r = r0; r < r1; r++)
            j->y[r] = qnm_vec_dot_q4m_q8(j->base + (size_t)r * j->row_bytes,
                                         j->q8, j->skala, j->nb);
    } else {
        for (uint32_t r = r0; r < r1; r++)
            j->y[r] = qnm_vec_dot_q4m_q16(j->base + (size_t)r * j->row_bytes,
                                          j->q16, j->skala, j->nb);
    }
}

static MvFastJob mv_fast_job(const Tensor *t, float *y, uint32_t ncol) {
    MvFastJob j;
    j.base = tensor_data(t);
    j.y = y;
    j.bits = t->bits;
    j.row_bytes = (size_t)(ncol / (uint32_t)t->blok) * (size_t)t->block_bytes;
    j.nb = ncol / (uint32_t)t->blok;
    if (t->bits == 2) {
        j.q16 = g_q2act.q;
        j.q8 = NULL;
        j.skala = g_q2act.skala;
    } else {
        j.q16 = g_act_q8 ? NULL : g_q16act.q;
        j.q8 = g_act_q8 ? g_q8act.q : NULL;
        j.skala = g_act_q8 ? g_q8act.skala : g_q16act.skala;
    }
    return j;
}

static void matvec(const Tensor *t, const float *x, float *y,
                   uint32_t rows, uint32_t ncol) {
    int fast2 = !g_exact_mode && !g_act_q8 && q2m_fast(t, ncol);
    int fast4 = !g_exact_mode && q4m_fast(t, ncol);
    if (fast2 || fast4) {
        if (fast2) q2_prepare(x, ncol);
        else if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
        MvFastJob job = mv_fast_job(t, y, ncol);
        if (g_nthreads <= 1 || rows < 128 || ncol < 64)
            mv_fast_range(&job, 0, rows);
        else
            pool_run(mv_fast_range, &job, rows);
        return;
    }

    if (g_nthreads <= 1 || rows < 128 || ncol < 64) {
        for (uint32_t r = 0; r < rows; r++)
            y[r] = row_dot(t, r, ncol, x);
        return;
    }

    MvJob job = { t, x, y, ncol };
    pool_run(mv_range, &job, rows);
}

typedef struct {
    const Tensor *q, *k, *v;
    const float  *x;
    float        *qy, *ky, *vy;
    uint32_t      qrows, krows, ncol;
} QkvJob;

static void qkv_range(void *arg, uint32_t r0, uint32_t r1) {
    QkvJob *j = (QkvJob *)arg;
    for (uint32_t r = r0; r < r1; r++)
        j->qy[r] = row_dot(j->q, r, j->ncol, j->x);

    uint32_t kr0 = (uint32_t)((uint64_t)r0 * j->krows / j->qrows);
    uint32_t kr1 = (uint32_t)((uint64_t)r1 * j->krows / j->qrows);
    for (uint32_t r = kr0; r < kr1; r++) {
        j->ky[r] = row_dot(j->k, r, j->ncol, j->x);
        j->vy[r] = row_dot(j->v, r, j->ncol, j->x);
    }
}

typedef struct {
    const uint8_t *qb, *kb, *vb;
    float        *qy, *ky, *vy;
    size_t        row_bytes;
    size_t        nb;
    const int16_t *q16;
    const int8_t  *q8;
    const float   *skala;
    uint32_t      qrows, krows;
} QkvFastJob;

static void qkv_fast_range(void *arg, uint32_t r0, uint32_t r1) {
    const QkvFastJob *j = (const QkvFastJob *)arg;
    uint32_t kr0 = (uint32_t)((uint64_t)r0 * j->krows / j->qrows);
    uint32_t kr1 = (uint32_t)((uint64_t)r1 * j->krows / j->qrows);
    if (g_act_q8) {
        for (uint32_t r = r0; r < r1; r++)
            j->qy[r] = qnm_vec_dot_q4m_q8(j->qb + (size_t)r * j->row_bytes,
                                         j->q8, j->skala, j->nb);
        for (uint32_t r = kr0; r < kr1; r++) {
            j->ky[r] = qnm_vec_dot_q4m_q8(j->kb + (size_t)r * j->row_bytes,
                                          j->q8, j->skala, j->nb);
            j->vy[r] = qnm_vec_dot_q4m_q8(j->vb + (size_t)r * j->row_bytes,
                                          j->q8, j->skala, j->nb);
        }
    } else {
        for (uint32_t r = r0; r < r1; r++)
            j->qy[r] = qnm_vec_dot_q4m_q16(j->qb + (size_t)r * j->row_bytes,
                                           j->q16, j->skala, j->nb);
        for (uint32_t r = kr0; r < kr1; r++) {
            j->ky[r] = qnm_vec_dot_q4m_q16(j->kb + (size_t)r * j->row_bytes,
                                           j->q16, j->skala, j->nb);
            j->vy[r] = qnm_vec_dot_q4m_q16(j->vb + (size_t)r * j->row_bytes,
                                           j->q16, j->skala, j->nb);
        }
    }
}

static void matvec_qkv(const Tensor *q, const Tensor *k, const Tensor *v,
                       const float *x, float *qy, float *ky, float *vy,
                       uint32_t qrows, uint32_t krows, uint32_t ncol) {
    if (!g_exact_mode && q4m_fast(q, ncol) && q4m_fast(k, ncol) &&
        q4m_fast(v, ncol)) {
        if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
        QkvFastJob job = { tensor_data(q), tensor_data(k), tensor_data(v),
                           qy, ky, vy,
                           (size_t)(ncol / 32u) * 18u, ncol / 32u,
                           g_act_q8 ? NULL : g_q16act.q,
                           g_act_q8 ? g_q8act.q : NULL,
                           g_act_q8 ? g_q8act.skala : g_q16act.skala,
                           qrows, krows };
        if (g_nthreads <= 1 || qrows < 128 || ncol < 64)
            qkv_fast_range(&job, 0, qrows);
        else
            pool_run(qkv_fast_range, &job, qrows);
        return;
    }
    if (!g_exact_mode && !g_act_q8 &&
        (q2m_fast(q, ncol) || q2m_fast(k, ncol) || q2m_fast(v, ncol)))
        q2_prepare(x, ncol);
    if (!g_exact_mode &&
        (q4m_fast(q, ncol) || q4m_fast(k, ncol) || q4m_fast(v, ncol))) {
        if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
    }

    if (g_nthreads <= 1 || qrows < 128 || ncol < 64) {
        for (uint32_t r = 0; r < qrows; r++)
            qy[r] = row_dot(q, r, ncol, x);
        for (uint32_t r = 0; r < krows; r++) {
            ky[r] = row_dot(k, r, ncol, x);
            vy[r] = row_dot(v, r, ncol, x);
        }
        return;
    }

    QkvJob job = { q, k, v, x, qy, ky, vy, qrows, krows, ncol };
    pool_run(qkv_range, &job, qrows);
}
typedef struct {
    const Tensor *gate, *up;
    const float  *x;
    float        *y;
    uint32_t      ncol;
} GuJob;

/* Aktivasi gerbang MLP: Gemma memakai GELU-tanh, Llama/Qwen2/MiniCPM5/Qwen4 memakai SiLU. */
static inline float gate_act(float g) {
    if (g_llama || g_qwen2 || g_minicpm5 || g_qwen4) return g / (1.0f + expf(-g));
    return qnm_gelu_tanh(g);
}

static void gu_range(void *arg, uint32_t r0, uint32_t r1) {
    GuJob *j = (GuJob *)arg;
    for (uint32_t r = r0; r < r1; r++) {
        float g = row_dot(j->gate, r, j->ncol, j->x);
        float u = row_dot(j->up, r, j->ncol, j->x);
        j->y[r] = gate_act(g) * u;
    }
}

typedef struct {
    const uint8_t *gb, *ub;
    float        *y;
    size_t        row_bytes;
    size_t        nb;
    const int16_t *q16;
    const int8_t  *q8;
    const float   *skala;
} GuFastJob;

static void gu_fast_range(void *arg, uint32_t r0, uint32_t r1) {
    const GuFastJob *j = (const GuFastJob *)arg;
    if (g_act_q8) {
        for (uint32_t r = r0; r < r1; r++) {
            float gv = qnm_vec_dot_q4m_q8(j->gb + (size_t)r * j->row_bytes,
                                          j->q8, j->skala, j->nb);
            float uv = qnm_vec_dot_q4m_q8(j->ub + (size_t)r * j->row_bytes,
                                          j->q8, j->skala, j->nb);
            j->y[r] = gate_act(gv) * uv;
        }
    } else {
        for (uint32_t r = r0; r < r1; r++) {
            float gv = qnm_vec_dot_q4m_q16(j->gb + (size_t)r * j->row_bytes,
                                           j->q16, j->skala, j->nb);
            float uv = qnm_vec_dot_q4m_q16(j->ub + (size_t)r * j->row_bytes,
                                           j->q16, j->skala, j->nb);
            j->y[r] = gate_act(gv) * uv;
        }
    }
}

static void matvec_gate_up(const Tensor *gate, const Tensor *up,
                           const float *x, float *y,
                           uint32_t rows, uint32_t ncol) {
    if (!g_exact_mode && q4m_fast(gate, ncol) && q4m_fast(up, ncol)) {
        if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
        GuFastJob job = { tensor_data(gate), tensor_data(up), y,
                          (size_t)(ncol / 32u) * 18u, ncol / 32u,
                          g_act_q8 ? NULL : g_q16act.q,
                          g_act_q8 ? g_q8act.q : NULL,
                          g_act_q8 ? g_q8act.skala : g_q16act.skala };
        if (g_nthreads <= 1 || rows < 128 || ncol < 64)
            gu_fast_range(&job, 0, rows);
        else
            pool_run(gu_fast_range, &job, rows);
        return;
    }
    if (!g_exact_mode && !g_act_q8 &&
        (q2m_fast(gate, ncol) || q2m_fast(up, ncol)))
        q2_prepare(x, ncol);
    if (!g_exact_mode &&
        (q4m_fast(gate, ncol) || q4m_fast(up, ncol))) {
        if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
    }

    if (g_nthreads <= 1 || rows < 128 || ncol < 64) {
        for (uint32_t r = 0; r < rows; r++) {
            float g = row_dot(gate, r, ncol, x);
            float u = row_dot(up, r, ncol, x);
            y[r] = gate_act(g) * u;
        }
        return;
    }

    GuJob job = { gate, up, x, y, ncol };
    pool_run(gu_range, &job, rows);
}

/* ========================================================================
 *  BOBOT MODEL + BUFFER FORWARD
 * ======================================================================== */
typedef struct {
    Tensor *q, *k, *v, *o;
    Tensor *gate, *up, *down;
    Tensor *in_norm, *post_attn_norm, *pre_ff_norm, *post_ff_norm;
    Tensor *q_norm, *k_norm;
    float  *in_w, *post_attn_w, *pre_ff_w, *post_ff_w;
    float  *q_norm_w, *k_norm_w;
    float  *q_bias_w, *k_bias_w, *v_bias_w;   /* Qwen2: bias q/k/v_proj */
    /* Qwen4-MoE */
    int     is_linear;
    Tensor *q4_hc_attn_down, *q4_hc_attn_up, *q4_hc_attn_inject;
    float  *q4_hc_attn_norm_w;
    Tensor *q4_hc_mlp_down, *q4_hc_mlp_up, *q4_hc_mlp_inject;
    float  *q4_hc_mlp_norm_w;
    Tensor *lin_qkv, *lin_z, *lin_a, *lin_b, *lin_out;
    float  *lin_conv_w, *lin_A_log, *lin_dt_bias, *lin_norm_w;
    float  *lin_state;       /* [v_heads][k_dim][v_dim] */
    float  *lin_conv_hist;   /* [conv_dim][kernel-1] */
    Tensor *moe_router, *moe_gate_up, *moe_down;
    Tensor *sh_gate_t, *sh_up_t, *sh_down_t;
    float  *sh_gate_vec;     /* [hidden] baris shared_expert_gate */
    /* PLE (hanya layer ple) */
    Tensor *ple_key, *ple_value, *ple_conv;
    float  *ple_norm_key_w, *ple_norm_query_w, *ple_norm_conv_w, *ple_conv_w;
    float  *ple_conv_hist;   /* [hc*hidden][(ple_kernel-1)*ngram_size] */
    int64_t *ple_mult, *ple_head_sizes, *ple_head_offsets;
    Tensor **ple_shards;
    int     ple_nshards, ple_shard_rows, ple_row_dim;
    int64_t ple_prev1, ple_prev2;
    int     ple_seg;
    /* MiniCPM5 MoE (is_moe bila tensor router ditemukan) */
    int     is_moe, n_experts, expert_intermediate, sh_intermediate;
    Tensor *router;
    float  *router_bias_w;                    /* e_score_correction_bias */
    Tensor *sh_gate, *sh_up, *sh_down;        /* shared expert */
    Tensor **exp_gate, **exp_up, **exp_down;  /* routed experts [n_experts] */
    Tensor *ple_gate, *ple_proj, *post_ple_norm;   /* Gemma4 PLE */
    float  *post_ple_w;
    float   layer_scalar;
    int     intermediate;
    int     head_dim_i;
} Layer;

static Layer g_layers[512];

/* Hyper-connection Qwen4 (final mixer model-level memakai bentuk sama
 * tanpa block_inject). */
typedef struct { Tensor *down, *up; float *norm_w; } Q4HC;
static Q4HC g_q4_final_hc;

static float *load_norm1(const Tensor *t, int n, const char *label) {
    if ((int)tensor_nelem(t) != n)
        fatal("norm '%s' punya %llu elemen, seharusnya %d", label,
              (unsigned long long)tensor_nelem(t), n);
    float *v = xmalloc((size_t)n * sizeof(float));
    tensor_to_f32(t, v);
    /* Gemma2/3 & Qwen4: (1+w); Gemma4, Llama, Qwen2 & MiniCPM5: w apa adanya. */
    for (int i = 0; i < n; i++) v[i] += (g_gemma4 || g_llama || g_qwen2 || g_minicpm5) ? 0.0f : 1.0f;
    return v;
}

/* Vektor polos (bias Qwen2): dequant apa adanya, tanpa +1. */
static float *load_vec(const Tensor *t, int n, const char *label) {
    if ((int)tensor_nelem(t) != n)
        fatal("vektor '%s' punya %llu elemen, seharusnya %d", label,
              (unsigned long long)tensor_nelem(t), n);
    float *v = xmalloc((size_t)n * sizeof(float));
    tensor_to_f32(t, v);
    return v;
}

static void validate_matrix(const Tensor *t, uint32_t rows, uint32_t cols,
                            const char *label) {
    if (t->ndim != 2 || t->dim[0] != rows || t->dim[1] != cols)
        fatal("bentuk '%s' tidak cocok: %llu x %llu, harus %u x %u",
              label,
              (unsigned long long)(t->ndim > 0 ? t->dim[0] : 0),
              (unsigned long long)(t->ndim > 1 ? t->dim[1] : 0),
              rows, cols);
}

static Tensor *g_final_norm = NULL;
static float  *g_final_w = NULL;
static float  *g_emb_row = NULL;
static Tensor *g_embed_ple = NULL;        /* Gemma4: embed_tokens_per_layer */
static Tensor *g_ple_model_proj = NULL;   /* Gemma4: per_layer_model_projection */
static float  *g_ple_proj_norm_w = NULL;  /* Gemma4: per_layer_projection_norm */

/* ---- Qwen4-MoE: pemuatan bobot khusus ---- */
static void q4_load_hc(Tensor **down, Tensor **up, Tensor **inject, float **norm_w,
                       const char *prefix) {
    char nm[256];
    int hc = g_cfg.hc_count > 0 ? g_cfg.hc_count : 1;
    int hch = hc * g_cfg.n_embd;
    snprintf(nm, sizeof(nm), "%s.input_mix_weight_down.weight", prefix);
    *down = require_tensor(nm);
    validate_matrix(*down, (uint32_t)g_cfg.hc_lowrank, (uint32_t)hch, nm);
    snprintf(nm, sizeof(nm), "%s.input_mix_weight_up.weight", prefix);
    *up = require_tensor(nm);
    validate_matrix(*up, (uint32_t)hch, (uint32_t)g_cfg.hc_lowrank, nm);
    if (inject) {
        snprintf(nm, sizeof(nm), "%s.block_inject_weight.weight", prefix);
        *inject = require_tensor(nm);
        validate_matrix(*inject, (uint32_t)hc, (uint32_t)hch, nm);
    }
    snprintf(nm, sizeof(nm), "%s.hc_norm.weight", prefix);
    *norm_w = load_norm1(require_tensor(nm), hch, nm);
}

static int64_t *q4_load_i64_vec(const char *nm, int n) {
    Tensor *t = require_tensor(nm);
    if ((int)tensor_nelem(t) < n) fatal("vektor i64 '%s' terlalu pendek", nm);
    int64_t *v = (int64_t *)xmalloc((size_t)n * sizeof(int64_t));
    memcpy(v, tensor_data(t), (size_t)n * sizeof(int64_t));
    return v;
}

static void weights_load_qwen4(void) {
    const int ne = g_cfg.n_embd;
    const int hc_n = g_cfg.hc_count > 0 ? g_cfg.hc_count : 1;
    const int hch = hc_n * ne;
    const int hd = g_cfg.head_dim;
    const int qd = g_cfg.n_head * hd;
    const int kvd = g_cfg.n_kv * hd;
    const int key_dim = g_cfg.lin_k_heads * g_cfg.lin_k_dim;
    const int value_dim = g_cfg.lin_v_heads * g_cfg.lin_v_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    char nm[256];
    char base[64];

    g_embed = require_tensor("model.embed_tokens.weight");
    validate_matrix(g_embed, (uint32_t)g_cfg.n_vocab, (uint32_t)ne,
                    "model.embed_tokens.weight");
    g_lm_head = find_tensor("lm_head.weight");
    if (!g_lm_head) g_lm_head = g_embed;
    validate_matrix(g_lm_head, (uint32_t)g_cfg.n_vocab, (uint32_t)ne, "lm_head.weight");

    int64_t ple_eos = g_cfg.n_eos > 0 ? g_cfg.eos[g_cfg.n_eos - 1] : 248044;

    for (int l = 0; l < g_cfg.n_layer; l++) {
        Layer *L = &g_layers[l];
        memset(L, 0, sizeof(*L));
        L->is_linear = g_cfg.layer_linear[l];
        L->head_dim_i = hd;
        snprintf(base, sizeof(base), "model.layers.%d", l);

        snprintf(nm, sizeof(nm), "%s.attn_hyper_connection", base);
        q4_load_hc(&L->q4_hc_attn_down, &L->q4_hc_attn_up, &L->q4_hc_attn_inject,
                   &L->q4_hc_attn_norm_w, nm);
        snprintf(nm, sizeof(nm), "%s.mlp_hyper_connection", base);
        q4_load_hc(&L->q4_hc_mlp_down, &L->q4_hc_mlp_up, &L->q4_hc_mlp_inject,
                   &L->q4_hc_mlp_norm_w, nm);

        if (L->is_linear) {
            snprintf(nm, sizeof(nm), "%s.linear_attn.in_proj_qkv.weight", base);
            L->lin_qkv = require_tensor(nm);
            validate_matrix(L->lin_qkv, (uint32_t)conv_dim, (uint32_t)ne, nm);
            snprintf(nm, sizeof(nm), "%s.linear_attn.in_proj_z.weight", base);
            L->lin_z = require_tensor(nm);
            validate_matrix(L->lin_z, (uint32_t)value_dim, (uint32_t)ne, nm);
            snprintf(nm, sizeof(nm), "%s.linear_attn.in_proj_a.weight", base);
            L->lin_a = require_tensor(nm);
            validate_matrix(L->lin_a, (uint32_t)g_cfg.lin_v_heads, (uint32_t)ne, nm);
            snprintf(nm, sizeof(nm), "%s.linear_attn.in_proj_b.weight", base);
            L->lin_b = require_tensor(nm);
            validate_matrix(L->lin_b, (uint32_t)g_cfg.lin_v_heads, (uint32_t)ne, nm);
            snprintf(nm, sizeof(nm), "%s.linear_attn.out_proj.weight", base);
            L->lin_out = require_tensor(nm);
            validate_matrix(L->lin_out, (uint32_t)ne, (uint32_t)value_dim, nm);
            snprintf(nm, sizeof(nm), "%s.linear_attn.conv1d.weight", base);
            Tensor *ct = require_tensor(nm);
            if (ct->ndim != 3 || (int)ct->dim[0] != conv_dim || (int)ct->dim[2] != g_cfg.lin_conv_kernel)
                fatal("conv1d Qwen4 layer %d bentuk tak cocok", l);
            L->lin_conv_w = (float *)xmalloc((size_t)conv_dim * (size_t)g_cfg.lin_conv_kernel * sizeof(float));
            tensor_to_f32(ct, L->lin_conv_w);
            snprintf(nm, sizeof(nm), "%s.linear_attn.A_log", base);
            L->lin_A_log = load_vec(require_tensor(nm), g_cfg.lin_v_heads, nm);
            snprintf(nm, sizeof(nm), "%s.linear_attn.dt_bias", base);
            L->lin_dt_bias = load_vec(require_tensor(nm), g_cfg.lin_v_heads, nm);
            snprintf(nm, sizeof(nm), "%s.linear_attn.norm.weight", base);
            L->lin_norm_w = load_vec(require_tensor(nm), g_cfg.lin_v_dim, nm);
            L->lin_state = (float *)xcalloc(
                (size_t)g_cfg.lin_v_heads * (size_t)g_cfg.lin_k_dim * (size_t)g_cfg.lin_v_dim,
                sizeof(float));
            if (g_cfg.lin_conv_kernel > 1)
                L->lin_conv_hist = (float *)xcalloc(
                    (size_t)conv_dim * (size_t)(g_cfg.lin_conv_kernel - 1), sizeof(float));
        } else {
            snprintf(nm, sizeof(nm), "%s.self_attn.q_proj.weight", base);
            L->q = require_tensor(nm);
            validate_matrix(L->q, (uint32_t)((g_cfg.use_gated_attention ? 2 : 1) * qd),
                            (uint32_t)ne, nm);
            snprintf(nm, sizeof(nm), "%s.self_attn.k_proj.weight", base);
            L->k = require_tensor(nm);
            validate_matrix(L->k, (uint32_t)kvd, (uint32_t)ne, nm);
            snprintf(nm, sizeof(nm), "%s.self_attn.v_proj.weight", base);
            L->v = require_tensor(nm);
            validate_matrix(L->v, (uint32_t)kvd, (uint32_t)ne, nm);
            snprintf(nm, sizeof(nm), "%s.self_attn.o_proj.weight", base);
            L->o = require_tensor(nm);
            validate_matrix(L->o, (uint32_t)ne, (uint32_t)qd, nm);
            snprintf(nm, sizeof(nm), "%s.self_attn.q_norm.weight", base);
            L->q_norm_w = load_norm1(require_tensor(nm), hd, nm);
            snprintf(nm, sizeof(nm), "%s.self_attn.k_norm.weight", base);
            L->k_norm_w = load_norm1(require_tensor(nm), hd, nm);
        }

        /* MoE fused */
        snprintf(nm, sizeof(nm), "%s.mlp.gate.weight", base);
        L->moe_router = require_tensor(nm);
        if (g_cfg.n_routed_experts <= 0) g_cfg.n_routed_experts = (int)L->moe_router->dim[0];
        validate_matrix(L->moe_router, (uint32_t)g_cfg.n_routed_experts, (uint32_t)ne, nm);
        snprintf(nm, sizeof(nm), "%s.mlp.experts.gate_up_proj", base);
        L->moe_gate_up = require_tensor(nm);
        if (L->moe_gate_up->ndim != 3 || (int)L->moe_gate_up->dim[0] != g_cfg.n_routed_experts ||
            (int)L->moe_gate_up->dim[2] != ne)
            fatal("experts.gate_up_proj layer %d bentuk tak cocok", l);
        snprintf(nm, sizeof(nm), "%s.mlp.experts.down_proj", base);
        L->moe_down = require_tensor(nm);
        if (L->moe_down->ndim != 3 || (int)L->moe_down->dim[0] != g_cfg.n_routed_experts ||
            (int)L->moe_down->dim[1] != ne)
            fatal("experts.down_proj layer %d bentuk tak cocok", l);
        snprintf(nm, sizeof(nm), "%s.mlp.shared_expert.gate_proj.weight", base);
        L->sh_gate_t = require_tensor(nm);
        int sh_inter = (int)L->sh_gate_t->dim[0];
        validate_matrix(L->sh_gate_t, (uint32_t)sh_inter, (uint32_t)ne, nm);
        snprintf(nm, sizeof(nm), "%s.mlp.shared_expert.up_proj.weight", base);
        L->sh_up_t = require_tensor(nm);
        validate_matrix(L->sh_up_t, (uint32_t)sh_inter, (uint32_t)ne, nm);
        snprintf(nm, sizeof(nm), "%s.mlp.shared_expert.down_proj.weight", base);
        L->sh_down_t = require_tensor(nm);
        validate_matrix(L->sh_down_t, (uint32_t)ne, (uint32_t)sh_inter, nm);
        snprintf(nm, sizeof(nm), "%s.mlp.shared_expert_gate.weight", base);
        L->sh_gate_vec = load_vec(require_tensor(nm), ne, nm);
        L->intermediate = g_cfg.moe_intermediate;
        if (L->intermediate > g_cfg.n_ff_max) g_cfg.n_ff_max = L->intermediate;
        if (sh_inter > g_cfg.n_ff_max) g_cfg.n_ff_max = sh_inter;

        /* PLE (hanya bila tensornya ada, mis. layer 1) */
        snprintf(nm, sizeof(nm), "%s.ple.key_proj.weight", base);
        Tensor *pk = find_tensor(nm);
        if (pk) {
            L->ple_key = pk;
            validate_matrix(pk, (uint32_t)hch, (uint32_t)g_cfg.ple_embed_dim, nm);
            snprintf(nm, sizeof(nm), "%s.ple.value_proj.weight", base);
            L->ple_value = require_tensor(nm);
            validate_matrix(L->ple_value, (uint32_t)ne, (uint32_t)g_cfg.ple_embed_dim, nm);
            snprintf(nm, sizeof(nm), "%s.ple.norm_key.weight", base);
            L->ple_norm_key_w = load_norm1(require_tensor(nm), hch, nm);
            snprintf(nm, sizeof(nm), "%s.ple.norm_query.weight", base);
            L->ple_norm_query_w = load_norm1(require_tensor(nm), hch, nm);
            snprintf(nm, sizeof(nm), "%s.ple.norm_conv.weight", base);
            L->ple_norm_conv_w = load_norm1(require_tensor(nm), hch, nm);
            snprintf(nm, sizeof(nm), "%s.ple.conv1d.weight", base);
            Tensor *ct = require_tensor(nm);
            if (ct->ndim != 3 || (int)ct->dim[0] != hch || (int)ct->dim[2] != g_cfg.ple_conv_kernel)
                fatal("ple conv1d layer %d bentuk tak cocok", l);
            L->ple_conv_w = (float *)xmalloc((size_t)hch * (size_t)g_cfg.ple_conv_kernel * sizeof(float));
            tensor_to_f32(ct, L->ple_conv_w);
            int hist_len = (g_cfg.ple_conv_kernel - 1) * g_cfg.ngram_size;
            if (hist_len > 0)
                L->ple_conv_hist = (float *)xcalloc((size_t)hch * (size_t)hist_len, sizeof(float));
            snprintf(nm, sizeof(nm), "%s.ple.ple_embedding.layer_multipliers", base);
            L->ple_mult = q4_load_i64_vec(nm, g_cfg.ngram_size);
            int nheads = (g_cfg.ngram_size - 1) * g_cfg.heads_per_ngram;
            snprintf(nm, sizeof(nm), "%s.ple.ple_embedding.ngram_heads_vocab_sizes", base);
            L->ple_head_sizes = q4_load_i64_vec(nm, nheads);
            snprintf(nm, sizeof(nm), "%s.ple.ple_embedding.ngram_heads_offsets", base);
            L->ple_head_offsets = q4_load_i64_vec(nm, nheads);
            int cap = 16;
            L->ple_shards = (Tensor **)xcalloc((size_t)cap, sizeof(Tensor *));
            for (int i = 0; ; i++) {
                snprintf(nm, sizeof(nm), "%s.ple.ple_embedding.ngram_embedding.shard_%d.weight", base, i);
                Tensor *st = find_tensor(nm);
                if (!st) break;
                if (i == cap) {
                    cap *= 2;
                    L->ple_shards = (Tensor **)xrealloc(L->ple_shards, (size_t)cap * sizeof(Tensor *));
                }
                L->ple_shards[L->ple_nshards++] = st;
                if (i == 0) {
                    L->ple_shard_rows = (int)st->dim[0];
                    L->ple_row_dim = (int)st->dim[1];
                }
            }
            if (L->ple_nshards <= 0) fatal("PLE layer %d tanpa shard ngram", l);
            L->ple_prev1 = ple_eos;
            L->ple_prev2 = ple_eos;
            L->ple_seg = 0;
        }
    }

    q4_load_hc(&g_q4_final_hc.down, &g_q4_final_hc.up, NULL, &g_q4_final_hc.norm_w,
               "model.hyper_connection_mixer");
}

static void weights_load(void) {
    if (g_cfg.n_layer > (int)(sizeof(g_layers) / sizeof(g_layers[0])))
        fatal("terlalu banyak layer: %d", g_cfg.n_layer);

    if (g_qwen4) {
        weights_load_qwen4();
        return;
    }

    g_embed = require_tensor("model.embed_tokens.weight");
    validate_matrix(g_embed, (uint32_t)g_cfg.n_vocab,
                    (uint32_t)g_cfg.n_embd, "model.embed_tokens.weight");

    g_final_norm = require_tensor("model.norm.weight");
    g_final_w = load_norm1(g_final_norm, g_cfg.n_embd, "model.norm.weight");

    g_lm_head = find_tensor("lm_head.weight");
    if (!g_lm_head) g_lm_head = g_embed;
    validate_matrix(g_lm_head, (uint32_t)g_cfg.n_vocab,
                    (uint32_t)g_cfg.n_embd, "lm_head.weight");

    if (g_gemma4 && g_cfg.ple_dim > 0) {
        g_embed_ple = require_tensor("model.embed_tokens_per_layer.weight");
        validate_matrix(g_embed_ple, (uint32_t)g_cfg.n_vocab,
                        (uint32_t)(g_cfg.n_layer * g_cfg.ple_dim),
                        "model.embed_tokens_per_layer.weight");
        g_ple_model_proj = require_tensor("model.per_layer_model_projection.weight");
        validate_matrix(g_ple_model_proj,
                        (uint32_t)(g_cfg.n_layer * g_cfg.ple_dim),
                        (uint32_t)g_cfg.n_embd,
                        "model.per_layer_model_projection.weight");
        Tensor *ppn = require_tensor("model.per_layer_projection_norm.weight");
        g_ple_proj_norm_w = load_norm1(ppn, g_cfg.ple_dim,
                                       "model.per_layer_projection_norm.weight");
    }

    for (int l = 0; l < g_cfg.n_layer; l++) {
        Layer *L = &g_layers[l];
        memset(L, 0, sizeof(*L));
        char nm[256];

        int is_local_l = layer_is_local(l);
        int hd_i = is_local_l ? g_cfg.head_dim
                              : (g_gemma4 ? g_cfg.global_head_dim : g_cfg.head_dim);
        int shared_l = g_gemma4 && (l >= g_first_shared);
        L->head_dim_i = hd_i;

        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_proj.weight", l);
        L->q = require_tensor(nm);
        /* MiniCPM5 gated attention: q_proj memuat q+gate (2x baris). */
        validate_matrix(L->q, (uint32_t)((g_cfg.use_gated_attention ? 2 : 1) * g_cfg.n_head * hd_i),
                        (uint32_t)g_cfg.n_embd, nm);

        if (!shared_l) {
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_proj.weight", l);
            L->k = require_tensor(nm);
            validate_matrix(L->k, (uint32_t)(g_cfg.n_kv * hd_i),
                            (uint32_t)g_cfg.n_embd, nm);

            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.v_proj.weight", l);
            L->v = require_tensor(nm);
            validate_matrix(L->v, (uint32_t)(g_cfg.n_kv * hd_i),
                            (uint32_t)g_cfg.n_embd, nm);
        } else {
            L->k = NULL;   /* Gemma4: KV layer shared diabaikan, di-reuse dari produsen */
            L->v = NULL;
        }

        /* Qwen2: bias q/k/v_proj wajib ada dan dijumlahkan sesudah proyeksi. */
        if (g_qwen2) {
            Tensor *bt;
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_proj.bias", l);
            bt = require_tensor(nm);
            L->q_bias_w = load_vec(bt, g_cfg.n_head * hd_i, nm);
            if (!shared_l) {
                snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_proj.bias", l);
                bt = require_tensor(nm);
                L->k_bias_w = load_vec(bt, g_cfg.n_kv * hd_i, nm);
                snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.v_proj.bias", l);
                bt = require_tensor(nm);
                L->v_bias_w = load_vec(bt, g_cfg.n_kv * hd_i, nm);
            }
        }

        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.o_proj.weight", l);
        L->o = require_tensor(nm);
        validate_matrix(L->o, (uint32_t)g_cfg.n_embd,
                        (uint32_t)(g_cfg.n_head * hd_i), nm);

        /* MLP: MoE (MiniCPM5) bila tensor router ada, else dense. */
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.gate.weight", l);
        L->router = find_tensor(nm);
        if (L->router) {
            L->is_moe = 1;
            L->n_experts = g_cfg.n_routed_experts;
            if (L->n_experts <= 0) fatal("MiniCPM5: n_routed_experts tidak ada di config");
            validate_matrix(L->router, (uint32_t)L->n_experts,
                            (uint32_t)g_cfg.n_embd, nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.gate.e_score_correction_bias", l);
            { Tensor *bt = require_tensor(nm);
              L->router_bias_w = load_vec(bt, L->n_experts, nm); }
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.shared_experts.gate_proj.weight", l);
            L->sh_gate = require_tensor(nm);
            L->sh_intermediate = (int)L->sh_gate->dim[0];
            validate_matrix(L->sh_gate, (uint32_t)L->sh_intermediate,
                            (uint32_t)g_cfg.n_embd, nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.shared_experts.up_proj.weight", l);
            L->sh_up = require_tensor(nm);
            validate_matrix(L->sh_up, (uint32_t)L->sh_intermediate,
                            (uint32_t)g_cfg.n_embd, nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.shared_experts.down_proj.weight", l);
            L->sh_down = require_tensor(nm);
            validate_matrix(L->sh_down, (uint32_t)g_cfg.n_embd,
                            (uint32_t)L->sh_intermediate, nm);
            L->exp_gate = (Tensor **)xcalloc((size_t)L->n_experts, sizeof(Tensor *));
            L->exp_up = (Tensor **)xcalloc((size_t)L->n_experts, sizeof(Tensor *));
            L->exp_down = (Tensor **)xcalloc((size_t)L->n_experts, sizeof(Tensor *));
            for (int e = 0; e < L->n_experts; e++) {
                snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.gate_proj.weight", l, e);
                L->exp_gate[e] = require_tensor(nm);
                if (e == 0) L->expert_intermediate = (int)L->exp_gate[e]->dim[0];
                validate_matrix(L->exp_gate[e], (uint32_t)L->expert_intermediate,
                                (uint32_t)g_cfg.n_embd, nm);
                snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.up_proj.weight", l, e);
                L->exp_up[e] = require_tensor(nm);
                validate_matrix(L->exp_up[e], (uint32_t)L->expert_intermediate,
                                (uint32_t)g_cfg.n_embd, nm);
                snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.down_proj.weight", l, e);
                L->exp_down[e] = require_tensor(nm);
                validate_matrix(L->exp_down[e], (uint32_t)g_cfg.n_embd,
                                (uint32_t)L->expert_intermediate, nm);
            }
            L->intermediate = L->expert_intermediate;
            if (L->intermediate > g_cfg.n_ff_max) g_cfg.n_ff_max = L->intermediate;
            if (L->sh_intermediate > g_cfg.n_ff_max) g_cfg.n_ff_max = L->sh_intermediate;
        } else {
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.gate_proj.weight", l);
            L->gate = require_tensor(nm);
            L->intermediate = (int)L->gate->dim[0];
            if (L->intermediate > g_cfg.n_ff_max) g_cfg.n_ff_max = L->intermediate;
            validate_matrix(L->gate, (uint32_t)L->intermediate,
                            (uint32_t)g_cfg.n_embd, nm);

            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.up_proj.weight", l);
            L->up = require_tensor(nm);
            validate_matrix(L->up, (uint32_t)L->intermediate,
                            (uint32_t)g_cfg.n_embd, nm);

            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.down_proj.weight", l);
            L->down = require_tensor(nm);
            validate_matrix(L->down, (uint32_t)g_cfg.n_embd,
                            (uint32_t)L->intermediate, nm);
        }

        snprintf(nm, sizeof(nm), "model.layers.%d.input_layernorm.weight", l);
        L->in_norm = require_tensor(nm);
        L->in_w = load_norm1(L->in_norm, g_cfg.n_embd, nm);

        snprintf(nm, sizeof(nm), "model.layers.%d.post_attention_layernorm.weight", l);
        L->post_attn_norm = require_tensor(nm);
        L->post_attn_w = load_norm1(L->post_attn_norm, g_cfg.n_embd, nm);

        /* Gemma 2/3: norm sebelum & sesudah MLP. Llama & Gemma 1/CodeGemma:
         * keduanya tidak ada (post_attention_layernorm menjadi norm
         * sebelum MLP, output MLP langsung ke residual). */
        snprintf(nm, sizeof(nm), "model.layers.%d.pre_feedforward_layernorm.weight", l);
        L->pre_ff_norm = (g_llama || g_gemma1 || g_qwen2 || g_minicpm5) ? find_tensor(nm) : require_tensor(nm);
        L->pre_ff_w = L->pre_ff_norm ? load_norm1(L->pre_ff_norm, g_cfg.n_embd, nm) : NULL;

        snprintf(nm, sizeof(nm), "model.layers.%d.post_feedforward_layernorm.weight", l);
        L->post_ff_norm = (g_llama || g_gemma1 || g_qwen2 || g_minicpm5) ? find_tensor(nm) : require_tensor(nm);
        L->post_ff_w = L->post_ff_norm ? load_norm1(L->post_ff_norm, g_cfg.n_embd, nm) : NULL;

        L->layer_scalar = 1.0f;
        if (g_gemma4) {
            snprintf(nm, sizeof(nm), "model.layers.%d.layer_scalar", l);
            Tensor *ls = find_tensor(nm);
            if (ls) {
                float tmp1 = 1.0f;
                tensor_to_f32(ls, &tmp1);
                L->layer_scalar = tmp1;
            }
            if (g_cfg.ple_dim > 0) {
                snprintf(nm, sizeof(nm), "model.layers.%d.per_layer_input_gate.weight", l);
                L->ple_gate = require_tensor(nm);
                validate_matrix(L->ple_gate, (uint32_t)g_cfg.ple_dim,
                                (uint32_t)g_cfg.n_embd, nm);
                snprintf(nm, sizeof(nm), "model.layers.%d.per_layer_projection.weight", l);
                L->ple_proj = require_tensor(nm);
                validate_matrix(L->ple_proj, (uint32_t)g_cfg.n_embd,
                                (uint32_t)g_cfg.ple_dim, nm);
                snprintf(nm, sizeof(nm), "model.layers.%d.post_per_layer_input_norm.weight", l);
                L->post_ple_norm = require_tensor(nm);
                L->post_ple_w = load_norm1(L->post_ple_norm, g_cfg.n_embd, nm);
            }
        }

        /* q_norm/k_norm opsional: hanya ada di Gemma-3, tidak ada di Gemma-2. */
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_norm.weight", l);
        L->q_norm = find_tensor(nm);
        if (L->q_norm) {
            L->q_norm_w = load_norm1(L->q_norm, hd_i, nm);
        } else {
            L->q_norm_w = NULL;
        }

        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_norm.weight", l);
        L->k_norm = find_tensor(nm);
        if (L->k_norm) {
            L->k_norm_w = load_norm1(L->k_norm, hd_i, nm);
        } else {
            L->k_norm_w = NULL;
        }
    }
}

typedef struct {
    float *x, *normed, *proj;
    float *q, *k, *v, *attn;
    float *ff;
    float *logits;
    float *scores;
    float *k_cache, *v_cache;
    float *rope_cos_f, *rope_sin_f, *rope_cos_l, *rope_sin_l;
    float *inv_f, *inv_l;
    float *ple_tok, *ple_in, *ple_gate;                    /* Gemma4 PLE */
    float *shared_k_s, *shared_v_s, *shared_k_f, *shared_v_f; /* Gemma4 KV sharing */
    float *qgate, *attn_gate;              /* MiniCPM5 gated attention */
    float *router_logits, *router_scores, *moe_out; /* MiniCPM5 MoE */
    /* Qwen4 */
    float *q4_x, *q4_normed, *q4_up, *q4_mixed, *q4_low, *q4_inject;
    float *q4_qkv, *q4_qkvout, *q4_z, *q4_gate, *q4_ple_emb, *q4_ple_tmp;
    float *q4_a, *q4_b;
} Run;

static Run g_run;


/* Pasang cap resident. Baku: TANPA hard cap — Windows/Linux mengelola
 * halaman cache berkas sendiri (standby/page cache) sesuai tekanan RAM,
 * dan halaman expert yang panas tetap ter-cache antar-token.
 * Cap keras terbukti memotong kecepatan MoE besar: Qwen4-35B-A3B di RAM
 * 16 GiB terukur 1,00 tok/s dengan cap lama 1,13 GiB (footprint 1 token),
 * 2,14 tok/s dengan cap 4 GiB, dan 4,16 tok/s tanpa cap.
 * Override: env QNM_CHAT_RESIDENT_CAP_MB (MiB; 0 = nonaktif),
 * atau nonaktif total via QNM_CHAT_NO_RESIDENT_CAP=1. */
static void chat_resident_cap_apply(void) {
    const char *off = getenv("QNM_CHAT_NO_RESIDENT_CAP");
    const char *e = getenv("QNM_CHAT_RESIDENT_CAP_MB");
    if (off && *off && strcmp(off, "0") != 0) {
        g_resident_cap = 0;
        qc_resident_cap(0);
        return;
    }
    if (e && *e) {
        long mb = strtol(e, NULL, 10);
        g_resident_cap = mb > 0 ? (size_t)mb * 1024 * 1024 : 0;
    } else {
        g_resident_cap = 0;
    }
    qc_resident_cap(g_resident_cap);
    if (g_resident_cap)
        fprintf(stderr, "[resident] cap working set %zu byte "
                        "(footprint param aktif; QNM_CHAT_NO_RESIDENT_CAP=1 mematikan)\n",
                g_resident_cap);
}

static void run_init(void) {
    chat_resident_cap_apply();
    int ne = g_cfg.n_embd;
    int hd = g_cfg.head_dim;
    int half = hd / 2;

    g_run.x = xmalloc((size_t)ne * sizeof(float));
    g_run.normed = xmalloc((size_t)ne * sizeof(float));
    g_run.proj = xmalloc((size_t)ne * sizeof(float));
    g_run.q = xmalloc((size_t)g_cfg.q_dim * sizeof(float));
    g_run.k = xmalloc((size_t)g_cfg.kv_dim * sizeof(float));
    g_run.v = xmalloc((size_t)g_cfg.kv_dim * sizeof(float));
    g_run.attn = xmalloc((size_t)g_cfg.q_dim * sizeof(float));
    g_run.ff = xmalloc((size_t)(g_cfg.n_ff_max > g_cfg.n_ff ? g_cfg.n_ff_max
                                                            : g_cfg.n_ff) * sizeof(float));
    g_run.logits = xmalloc((size_t)g_cfg.n_vocab * sizeof(float));
    g_run.scores = xmalloc((size_t)g_cfg.n_ctx * sizeof(float));
    g_emb_row = xmalloc((size_t)ne * sizeof(float));
    if (g_cfg.use_gated_attention) {
        g_run.qgate = xmalloc((size_t)2 * (size_t)g_cfg.q_dim * sizeof(float));
        g_run.attn_gate = xmalloc((size_t)g_cfg.q_dim * sizeof(float));
    }
    if (g_cfg.n_routed_experts > 0) {
        g_run.router_logits = xmalloc((size_t)g_cfg.n_routed_experts * sizeof(float));
        g_run.router_scores = xmalloc((size_t)g_cfg.n_routed_experts * sizeof(float));
        g_run.moe_out = xmalloc((size_t)ne * sizeof(float));
    }
    if (g_qwen4) {
        int hc = g_cfg.hc_count > 0 ? g_cfg.hc_count : 1;
        int conv_dim = 2 * g_cfg.lin_k_heads * g_cfg.lin_k_dim +
                       g_cfg.lin_v_heads * g_cfg.lin_v_dim;
        int value_dim = g_cfg.lin_v_heads * g_cfg.lin_v_dim;
        g_run.q4_x = xmalloc((size_t)hc * ne * sizeof(float));
        g_run.q4_normed = xmalloc((size_t)hc * ne * sizeof(float));
        g_run.q4_up = xmalloc((size_t)hc * ne * sizeof(float));
        g_run.q4_ple_tmp = xmalloc((size_t)(hc * ne > value_dim ? hc * ne : value_dim) * sizeof(float));
        g_run.q4_mixed = xmalloc((size_t)ne * sizeof(float));
        g_run.q4_low = xmalloc((size_t)(g_cfg.hc_lowrank > 0 ? g_cfg.hc_lowrank : 1) * sizeof(float));
        g_run.q4_inject = xmalloc((size_t)hc * sizeof(float));
        g_run.q4_qkv = xmalloc((size_t)(conv_dim > 0 ? conv_dim : 1) * sizeof(float));
        g_run.q4_qkvout = xmalloc((size_t)(conv_dim > 0 ? conv_dim : 1) * sizeof(float));
        g_run.q4_a = xmalloc((size_t)(g_cfg.lin_v_heads > 0 ? g_cfg.lin_v_heads : 1) * sizeof(float));
        g_run.q4_b = xmalloc((size_t)(g_cfg.lin_v_heads > 0 ? g_cfg.lin_v_heads : 1) * sizeof(float));
        g_run.q4_z = xmalloc((size_t)(value_dim > 0 ? value_dim : 1) * sizeof(float));
        g_run.q4_gate = xmalloc((size_t)g_cfg.q_dim * sizeof(float));
        g_run.q4_ple_emb = xmalloc((size_t)(g_cfg.ple_embed_dim > 0 ? g_cfg.ple_embed_dim : 1) * sizeof(float));
        if (!g_run.attn_gate) g_run.attn_gate = xmalloc((size_t)g_cfg.q_dim * sizeof(float));
        if (!g_run.qgate) g_run.qgate = xmalloc((size_t)2 * (size_t)g_cfg.q_dim * sizeof(float));
    }

    int kv_slots = g_gemma4 ? g_first_shared : g_cfg.n_layer;
    size_t kv = (size_t)kv_slots * (size_t)g_cfg.n_ctx *
                (size_t)g_cfg.kv_dim;
    if (kv > SIZE_MAX / sizeof(float) / 2)
        fatal("KV cache terlalu besar untuk n_ctx=%d", g_cfg.n_ctx);
    g_run.k_cache = xmalloc(kv * sizeof(float));
    g_run.v_cache = xmalloc(kv * sizeof(float));

    if (g_gemma4) {
        size_t shared_stride = (size_t)g_cfg.n_ctx * (size_t)g_cfg.kv_dim;
        g_run.shared_k_s = xmalloc(shared_stride * sizeof(float));
        g_run.shared_v_s = xmalloc(shared_stride * sizeof(float));
        g_run.shared_k_f = xmalloc(shared_stride * sizeof(float));
        g_run.shared_v_f = xmalloc(shared_stride * sizeof(float));
        if (g_cfg.ple_dim > 0) {
            size_t ple_total = (size_t)g_cfg.n_layer * (size_t)g_cfg.ple_dim;
            g_run.ple_tok = xmalloc(ple_total * sizeof(float));
            g_run.ple_in = xmalloc(ple_total * sizeof(float));
            g_run.ple_gate = xmalloc((size_t)g_cfg.ple_dim * sizeof(float));
        }
    }

    int hd_max = g_gemma4 && g_cfg.global_head_dim > g_cfg.head_dim
                     ? g_cfg.global_head_dim : g_cfg.head_dim;
    int half_max = hd_max / 2;
    g_run.inv_f = xmalloc((size_t)half_max * sizeof(float));
    g_run.inv_l = xmalloc((size_t)half_max * sizeof(float));
    g_run.rope_cos_f = xmalloc((size_t)half_max * sizeof(float));
    g_run.rope_sin_f = xmalloc((size_t)half_max * sizeof(float));
    g_run.rope_cos_l = xmalloc((size_t)half_max * sizeof(float));
    g_run.rope_sin_l = xmalloc((size_t)half_max * sizeof(float));

    if (g_gemma4) {
        int half_l = g_cfg.head_dim / 2;
        int rot_f = (int)(g_cfg.rope_partial_full * (float)g_cfg.global_head_dim / 2.0f);
        if (rot_f > half_max) rot_f = half_max;
        for (int i = 0; i < half_max; i++) {
            g_run.inv_f[i] = i < rot_f
                ? (float)(1.0 / pow((double)g_cfg.rope_theta,
                                    (double)(2 * i) / (double)g_cfg.global_head_dim))
                : 0.0f;
            g_run.inv_l[i] = i < half_l
                ? (float)(1.0 / pow((double)g_cfg.rope_local,
                                    (double)(2 * i) / (double)g_cfg.head_dim))
                : 0.0f;
        }
    } else {
        double faktor = g_cfg.rope_linear ? (double)g_cfg.rope_factor : 1.0;
        for (int i = 0; i < half; i++) {
            double inv = 1.0 /
                (pow((double)g_cfg.rope_theta, (double)i / (double)half) * faktor);
            if (g_cfg.rope_llama3) {
                /* Skala llama3: panjang gelombang > batas rendah
                 * frekuensinya dibagi factor; di zona transisi
                 * diinterpolasi halus (transformers:
                 * _compute_llama3_parameters). */
                double wavelen = 2.0 * 3.14159265358979323846 / inv;
                double low_wl = (double)g_cfg.rope_orig_ctx_len /
                                (double)g_cfg.rope_low_freq_factor;
                double high_wl = (double)g_cfg.rope_orig_ctx_len /
                                 (double)g_cfg.rope_high_freq_factor;
                double f = (double)g_cfg.rope_llama3_factor;
                if (wavelen > low_wl) {
                    inv /= f;
                } else if (wavelen >= high_wl) {
                    double smooth = ((double)g_cfg.rope_orig_ctx_len / wavelen -
                                     (double)g_cfg.rope_low_freq_factor) /
                                    ((double)g_cfg.rope_high_freq_factor -
                                     (double)g_cfg.rope_low_freq_factor);
                    inv = (1.0 - smooth) * inv / f + smooth * inv;
                }
            }
            g_run.inv_f[i] = (float)inv;
            g_run.inv_l[i] = (float)(1.0 / pow((double)g_cfg.rope_local,
                                               (double)i / (double)half));
        }
    }
}

static void rope_prepare(int pos) {
    int hd_max = g_gemma4 && g_cfg.global_head_dim > g_cfg.head_dim
                     ? g_cfg.global_head_dim : g_cfg.head_dim;
    int half_max = hd_max / 2;
    int half_l = g_cfg.head_dim / 2;
    for (int i = 0; i < half_max; i++) {
        double af = (double)pos * (double)g_run.inv_f[i];
        g_run.rope_cos_f[i] = (float)cos(af);
        g_run.rope_sin_f[i] = (float)sin(af);
        if (i < half_l) {
            double al = (double)pos * (double)g_run.inv_l[i];
            g_run.rope_cos_l[i] = (float)cos(al);
            g_run.rope_sin_l[i] = (float)sin(al);
        }
    }
}

static void rope_apply(float *x, int nhead, int is_local, int hd) {
    int half = hd / 2;
    const float *cs = is_local ? g_run.rope_cos_l : g_run.rope_cos_f;
    const float *sn = is_local ? g_run.rope_sin_l : g_run.rope_sin_f;

    for (int h = 0; h < nhead; h++) {
        float *v = x + (size_t)h * hd;
        for (int i = 0; i < half; i++) {
            float a = v[i];
            float b = v[i + half];
            float c = cs[i];
            float s = sn[i];
            v[i] = a * c - b * s;
            v[i + half] = b * c + a * s;
        }
    }
}

static void gemma_norm(float *out, const float *x, const float *w1, int n) {
    if (n > 8192) fatal("norm terlalu besar: %d", n);
    float tmp[8192];
    qnm_rmsnorm(x, tmp, (size_t)n, g_cfg.eps);
    for (int i = 0; i < n; i++) out[i] = tmp[i] * w1[i];
}

static void gemma_norm_head(float *v, const float *w1, int n) {
    if (n > 1024) fatal("head_dim terlalu besar: %d", n);
    float tmp[1024];
    qnm_rmsnorm(v, tmp, (size_t)n, g_cfg.eps);
    for (int i = 0; i < n; i++) v[i] = tmp[i] * w1[i];
}

/* RMSNorm per-head tanpa bobot (v_norm Gemma4, with_scale=False). */
static void rms_norm_noscale_head(float *v, int n) {
    if (n > 1024) fatal("head_dim terlalu besar: %d", n);
    float tmp[1024];
    qnm_rmsnorm(v, tmp, (size_t)n, g_cfg.eps);
    memcpy(v, tmp, (size_t)n * sizeof(float));
}

/* ========================================================================
 *  ATTENTION: TRANSFORMASI SKOR DR9 (padanan runtime.py)
 *
 *  dr9_attention_weights() di runtime.py:
 *    - skor -> kisi BF16 terdekat; root-9 == 9 memakai skor asli,
 *      selain itu memakai kuantisasi digital d/10000 (d = 6/3/9)
 *    - repetition penalty langsung pada bobot attention (1.15)
 *    - pergeseran max, penalti baris datar, skala 1.25, clamp [-15,15]
 *    - exp + noise stokastik kecil, minimum 1e-8, normalisasi
 *  softmax tetap tersedia sebagai baseline.
 * ======================================================================== */
#define ATTN_R9_SCALE 1.0e7f

/* Kisi BF16 terdekat, round-to-nearest-even (padanan nearest_bf16 Python). */
static float nearest_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    uint32_t v = r << 16;
    float out;
    memcpy(&out, &v, sizeof(out));
    return out;
}

/* Digital root 9 dari round(|v| * 1e7): 0..9. */
static int digital_root_9(float v) {
    if (!isfinite(v) || v == 0.0f)
        return 0;
    float scaled = fabsf(v) * ATTN_R9_SCALE;
    if (!isfinite(scaled) || (double)scaled > 9.0e18)
        scaled = (float)9.0e18;
    long long n = llrint((double)scaled);
    if (n == 0)
        return 0;
    int mod9 = (int)(n % 9);
    return mod9 == 0 ? 9 : mod9;
}

/* Kuantisasi digital runtime.py: d=6 untuk [1,4), d=3 untuk [4,7),
 * selain itu d=9; q = round((v/d)*10000); hasil = (q/10000)*d. */
static float hitung_pembulatan_digital(float v) {
    double v64 = (double)v;
    double d = (v64 >= 1.0 && v64 < 4.0) ? 6.0
             : (v64 >= 4.0 && v64 < 7.0) ? 3.0
             : 9.0;
    double q = nearbyint((v64 / d) * 10000.0);
    return (float)((q / 10000.0) * d);
}

static float dr9_transform_score(float v) {
    if (digital_root_9(v) == 9)
        return nearest_bf16(v);
    return nearest_bf16(hitung_pembulatan_digital(v));
}

/* RNG terpisah untuk noise attention; tidak mengganggu RNG sampler. */
static uint64_t g_attn_rng = 1;

static uint64_t attn_rng_next(void) {
    uint64_t x = g_attn_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_attn_rng = x;
    return x * 2685821657736338717ULL;
}

static float attn_rng_unit(void) {
    return (float)((attn_rng_next() >> 40) * (1.0 / 16777216.0));
}

static void attention_rng_init(int seed) {
    if (seed == 0) {
        seed = (int)(time(NULL) ^ (qnm_getpid() * 2654435761u));
        if (seed == 0) seed = 1;
    }
    g_attn_rng = (uint64_t)(uint32_t)seed * 2862933555777941757ULL
               + 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 8; i++) attn_rng_next();
}

static void attention_weights(float *s, int n) {
    if (n <= 0) return;

    if (g_attention_mode == ATTN_SOFTMAX || g_gemma4 || g_llama) {
        /* DR9 adalah transformasi khusus runtime Gemma; Llama memakai
         * softmax standar. */
        qnm_softmax(s, (size_t)n);
        return;
    }

    /* 1. Transformasi DR9 + repetition penalty pada bobot attention. */
    for (int i = 0; i < n; i++) {
        float w = dr9_transform_score(s[i]);
        s[i] = w > 0.0f ? w / 1.15f : w * 1.15f;
    }

    /* 2. Pergeseran max. */
    float mx = -INFINITY;
    for (int i = 0; i < n; i++)
        if (s[i] > mx) mx = s[i];
    if (!isfinite(mx)) mx = 0.0f;

    double mean = 0.0;
    for (int i = 0; i < n; i++) {
        s[i] -= mx;
        mean += (double)s[i];
    }
    mean /= (double)n;

    /* 3. Penalti baris datar, skala, exp, noise, normalisasi. */
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        double w = (fabs((double)s[i] - mean) < 1e-2)
                 ? (double)s[i] - 0.5 : (double)s[i];
        w *= 1.25;
        if (w < -15.0) w = -15.0;
        if (w > 15.0) w = 15.0;

        double e = exp(w);
        e += ((double)attn_rng_unit() - 0.5) * 2e-3;
        if (e < 1e-8) e = 1e-8;
        s[i] = (float)e;
        total += e;
    }

    if (total > 0.0) {
        double inv = 1.0 / total;
        for (int i = 0; i < n; i++)
            s[i] = (float)((double)s[i] * inv);
    } else {
        for (int i = 0; i < n; i++) s[i] = 0.0f;
    }
}

/*  forward satu token  */
static int g_trace = -1;
static void trace_log(const char *fmt, ...) {
    if (g_trace < 0) {
        const char *e = getenv("QNM_CHAT_TRACE");
        g_trace = (e && *e && strcmp(e, "0") != 0) ? 1 : 0;
    }
    if (!g_trace) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fflush(stderr);
}

static void dbg_step(const char *msg) {
    static int dbg = -1;
    if (dbg < 0) {
        const char *e = getenv("QNM_DBG");
        dbg = (e && *e && strcmp(e, "0") != 0) ? 1 : 0;
    }
    if (dbg) { fprintf(stderr, "[dbg] %s\n", msg); fflush(stderr); }
}

/* ---- Qwen4-MoE: forward khusus (jalur terpisah dari forward_token) ---- */
static inline float q4_silu(float x) { return x / (1.0f + expf(-x)); }
static inline float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float q4_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(-fabsf(x))) + (x > 0.0f ? x : 0.0f);
}

static void q4_grouped_rms(float *out, const float *in, const float *w,
                           int total, int group) {
    for (int base = 0; base < total; base += group) {
        double ss = 0.0;
        for (int i = 0; i < group; i++) { double v = in[base + i]; ss += v * v; }
        float inv = (float)(1.0 / sqrt(ss / (double)group + (double)g_cfg.eps));
        for (int i = 0; i < group; i++) out[base + i] = in[base + i] * inv * w[base + i];
    }
}

/* GatedResidual Qwen4: mixed = mean_s(sigmoid(up(silu(down(normed)/hc)))[s] * normed[s]);
 * inject[s] = 2*sigmoid(inject_proj(normed)[s]/hc) bila tensor inject ada. */
static void q4_hc_mix(float *mixed, float *inject_out, const float *X,
                      Tensor *down_t, Tensor *up_t, Tensor *inject_t,
                      const float *norm_w) {
    const int hc = g_cfg.hc_count > 0 ? g_cfg.hc_count : 1;
    const int hid = g_cfg.n_embd;
    const int hch = hc * hid;
    const int low = g_cfg.hc_lowrank;
    q4_grouped_rms(g_run.q4_normed, X, norm_w, hch, hid);
    matvec(down_t, g_run.q4_normed, g_run.q4_low, (uint32_t)low, (uint32_t)hch);
    for (int i = 0; i < low; i++) g_run.q4_low[i] = q4_silu(g_run.q4_low[i] / (float)hc);
    matvec(up_t, g_run.q4_low, g_run.q4_up, (uint32_t)hch, (uint32_t)low);
    for (int i = 0; i < hid; i++) {
        double s = 0.0;
        for (int st = 0; st < hc; st++)
            s += (double)q4_sigmoid(g_run.q4_up[st * hid + i]) * g_run.q4_normed[st * hid + i];
        mixed[i] = (float)(s / (double)hc);
    }
    if (inject_t && inject_out) {
        matvec(inject_t, g_run.q4_normed, g_run.q4_inject, (uint32_t)hc, (uint32_t)hch);
        for (int st = 0; st < hc; st++)
            inject_out[st] = 2.0f * q4_sigmoid(g_run.q4_inject[st] / (float)hc);
    }
}

/* Gated DeltaNet satu token (decode): conv causal + recurrent gated delta rule. */
static void q4_linear_attn(Layer *L, const float *mixed, float *out) {
    const int ne = g_cfg.n_embd;
    const int kh = g_cfg.lin_k_heads, vh_n = g_cfg.lin_v_heads;
    const int kd = g_cfg.lin_k_dim, vd = g_cfg.lin_v_dim;
    const int key_dim = kh * kd, value_dim = vh_n * vd;
    const int conv_dim = 2 * key_dim + value_dim;
    const int kern = g_cfg.lin_conv_kernel;
    matvec(L->lin_qkv, mixed, g_run.q4_qkv, (uint32_t)conv_dim, (uint32_t)ne);
    for (int c = 0; c < conv_dim; c++) {
        const float *w = &L->lin_conv_w[(size_t)c * kern];
        float *hist = kern > 1 ? &L->lin_conv_hist[(size_t)c * (kern - 1)] : NULL;
        float acc = w[kern - 1] * g_run.q4_qkv[c];
        for (int j = 0; j + 1 < kern; j++) acc += w[j] * hist[j];
        g_run.q4_qkvout[c] = q4_silu(acc);
        if (kern > 1) {
            memmove(hist, hist + 1, (size_t)(kern - 2) * sizeof(float));
            hist[kern - 2] = g_run.q4_qkv[c];
        }
    }
    matvec(L->lin_z, mixed, g_run.q4_z, (uint32_t)value_dim, (uint32_t)ne);
    matvec(L->lin_a, mixed, g_run.q4_a, (uint32_t)vh_n, (uint32_t)ne);
    matvec(L->lin_b, mixed, g_run.q4_b, (uint32_t)vh_n, (uint32_t)ne);
    float *linout = g_run.q4_ple_tmp;
    const int repeat = vh_n / kh;
    float qvec[512], kvec[512], kvmem[512], delta[512];
    if (kd > 512 || vd > 512) fatal("Qwen4 linear head_dim terlalu besar");
    for (int vh = 0; vh < vh_n; vh++) {
        int khead = vh / repeat;
        const float *qsrc = &g_run.q4_qkvout[(size_t)khead * kd];
        const float *ksrc = &g_run.q4_qkvout[key_dim + (size_t)khead * kd];
        const float *vsrc = &g_run.q4_qkvout[2 * key_dim + (size_t)vh * vd];
        double nq = 0.0, nk = 0.0;
        for (int i = 0; i < kd; i++) { nq += (double)qsrc[i] * qsrc[i]; nk += (double)ksrc[i] * ksrc[i]; }
        float iq = (float)(1.0 / sqrt(nq + 1e-6) / sqrt((double)kd));
        float ik = (float)(1.0 / sqrt(nk + 1e-6));
        for (int i = 0; i < kd; i++) { qvec[i] = qsrc[i] * iq; kvec[i] = ksrc[i] * ik; }
        float decay = expf(-expf(L->lin_A_log[vh]) *
                           q4_softplus(g_run.q4_a[vh] + L->lin_dt_bias[vh]));
        float beta = q4_sigmoid(g_run.q4_b[vh]);
        float *S = &L->lin_state[(size_t)vh * kd * vd];
        for (int i = 0; i < kd * vd; i++) S[i] *= decay;
        for (int d2 = 0; d2 < vd; d2++) {
            double s = 0.0;
            for (int d1 = 0; d1 < kd; d1++) s += (double)S[d1 * vd + d2] * kvec[d1];
            kvmem[d2] = (float)s;
        }
        for (int d2 = 0; d2 < vd; d2++) delta[d2] = (vsrc[d2] - kvmem[d2]) * beta;
        for (int d1 = 0; d1 < kd; d1++)
            for (int d2 = 0; d2 < vd; d2++)
                S[d1 * vd + d2] += kvec[d1] * delta[d2];
        float *o = &linout[(size_t)vh * vd];
        for (int d2 = 0; d2 < vd; d2++) {
            double s = 0.0;
            for (int d1 = 0; d1 < kd; d1++) s += (double)S[d1 * vd + d2] * qvec[d1];
            o[d2] = (float)s;
        }
        double ss = 0.0;
        for (int d2 = 0; d2 < vd; d2++) ss += (double)o[d2] * o[d2];
        float inv = (float)(1.0 / sqrt(ss / (double)vd + (double)g_cfg.eps));
        const float *z = &g_run.q4_z[(size_t)vh * vd];
        for (int d2 = 0; d2 < vd; d2++)
            o[d2] = o[d2] * inv * L->lin_norm_w[d2] * q4_sigmoid(z[d2]);
    }
    matvec(L->lin_out, linout, out, (uint32_t)ne, (uint32_t)value_dim);
}

/* Full attention Qwen4: q/k norm per head, partial rotary (hanya
 * sebagian dimensi head), output gate sigmoid. Indexer sparse
 * tidak dipakai: untuk posisi <= budget*compress_ratio (8192)
 * indexer memilih semua grup sehingga identik dengan full attention. */
static void q4_full_attn(Layer *L, const float *mixed, int l, int pos, float *out) {
    const int ne = g_cfg.n_embd, nh = g_cfg.n_head, nkv = g_cfg.n_kv;
    const int hd = g_cfg.head_dim, qd = nh * hd, kvd = nkv * hd;
    const int nrep = nh / nkv;
    int gated = g_cfg.use_gated_attention;
    if (gated) {
        matvec(L->q, mixed, g_run.qgate, (uint32_t)(2 * qd), (uint32_t)ne);
        for (int h = 0; h < nh; h++) {
            memcpy(g_run.q + (size_t)h * hd, g_run.qgate + (size_t)h * 2 * hd,
                   (size_t)hd * sizeof(float));
            memcpy(g_run.attn_gate + (size_t)h * hd,
                   g_run.qgate + (size_t)h * 2 * hd + hd, (size_t)hd * sizeof(float));
        }
    } else {
        matvec(L->q, mixed, g_run.q, (uint32_t)qd, (uint32_t)ne);
    }
    matvec(L->k, mixed, g_run.k, (uint32_t)kvd, (uint32_t)ne);
    matvec(L->v, mixed, g_run.v, (uint32_t)kvd, (uint32_t)ne);
    for (int h = 0; h < nh; h++) gemma_norm_head(g_run.q + (size_t)h * hd, L->q_norm_w, hd);
    for (int h = 0; h < nkv; h++) gemma_norm_head(g_run.k + (size_t)h * hd, L->k_norm_w, hd);
    {
        /* Partial rotary Qwen4: cos/sin hasil recomposition berdimensi
         * 2*rot (duplikat), diterapkan via rotate_half pada 2*rot dimensi
         * pertama: pasangan (i, i+rot) memakai frekuensi ke-(i % (rot/2)). */
        int rot = (int)(hd * g_cfg.partial_rotary);
        if (rot > hd) rot = hd;
        rot &= ~1;
        float *bufs[2] = { g_run.q, g_run.k };
        int heads[2] = { nh, nkv };
        for (int b = 0; b < 2; b++) {
            for (int h = 0; h < heads[b]; h++) {
                float *v = bufs[b] + (size_t)h * hd;
                for (int i = 0; i < rot; i++) {
                    double ang = (double)pos * pow((double)g_cfg.rope_theta,
                                                   -(double)(2 * (i % (rot / 2))) / (double)rot);
                    float c = (float)cos(ang), s = (float)sin(ang);
                    float x1 = v[i], x2 = v[i + rot];
                    v[i] = x1 * c - x2 * s;
                    v[i + rot] = x2 * c + x1 * s;
                }
            }
        }
    }
    size_t base = ((size_t)l * (size_t)g_cfg.n_ctx + (size_t)pos) * (size_t)kvd;
    memcpy(g_run.k_cache + base, g_run.k, (size_t)kvd * sizeof(float));
    memcpy(g_run.v_cache + base, g_run.v, (size_t)kvd * sizeof(float));
    memset(g_run.attn, 0, (size_t)qd * sizeof(float));
    for (int h = 0; h < nh; h++) {
        int kvh = h / nrep;
        const float *qv = g_run.q + (size_t)h * hd;
        float mx = -1e30f;
        for (int t = 0; t <= pos; t++) {
            const float *kv = g_run.k_cache + ((size_t)l * g_cfg.n_ctx + t) * kvd +
                              (size_t)kvh * hd;
            float sc = qnm_vec_dot(qv, kv, (size_t)hd) * g_cfg.attn_scale;
            g_run.scores[t] = sc;
            if (sc > mx) mx = sc;
        }
        double sum = 0.0;
        for (int t = 0; t <= pos; t++) {
            double e = exp((double)g_run.scores[t] - mx);
            g_run.scores[t] = (float)e;
            sum += e;
        }
        float *ah = g_run.attn + (size_t)h * hd;
        float inv = (float)(1.0 / sum);
        for (int t = 0; t <= pos; t++) {
            const float *vv = g_run.v_cache + ((size_t)l * g_cfg.n_ctx + t) * kvd +
                              (size_t)kvh * hd;
            qnm_vec_axpy(vv, g_run.scores[t] * inv, ah, (size_t)hd);
        }
    }
    if (gated)
        for (int i = 0; i < qd; i++)
            g_run.attn[i] *= q4_sigmoid(g_run.attn_gate[i]);
    matvec(L->o, g_run.attn, out, (uint32_t)ne, (uint32_t)qd);
}

static Tensor q4_slice_elems(const Tensor *src, uint64_t elem_off,
                             uint64_t rows, uint64_t cols) {
    Tensor t = *src;
    if (t.mode == T_QNM)
        t.off += (elem_off / (uint64_t)t.blok) * (uint64_t)t.block_bytes;
    else
        t.off += elem_off * (uint64_t)dtype_size(t.dtype);
    t.ndim = 2;
    t.dim[0] = rows;
    t.dim[1] = cols;
    t.n_elems = rows * cols;
    return t;
}

/* MoE Qwen4: router softmax top-k (diperbarui norm_topk_prob), expert
 * fused gate_up/down, shared expert dengan gate sigmoid skalar. */
static void q4_moe(Layer *L, const float *mixed, float *out) {
    const int ne = g_cfg.n_embd;
    const int nexp = g_cfg.n_routed_experts;
    const int topk = g_cfg.num_experts_per_tok;
    const int mi = g_cfg.moe_intermediate;
    if (topk > 64) fatal("Qwen4 num_experts_per_tok terlalu besar: %d", topk);
    matvec(L->moe_router, mixed, g_run.router_logits, (uint32_t)nexp, (uint32_t)ne);
    float mx = -1e30f;
    for (int i = 0; i < nexp; i++) if (g_run.router_logits[i] > mx) mx = g_run.router_logits[i];
    double sum = 0.0;
    for (int i = 0; i < nexp; i++) {
        double e = exp((double)g_run.router_logits[i] - mx);
        g_run.router_logits[i] = (float)e;
        sum += e;
    }
    for (int i = 0; i < nexp; i++) g_run.router_logits[i] = (float)(g_run.router_logits[i] / sum);
    int idx[64];
    float wsel[64];
    double wsum = 0.0;
    for (int t = 0; t < topk; t++) {
        int best = -1; float bv = -1.0f;
        for (int i = 0; i < nexp; i++) {
            int dup = 0;
            for (int u = 0; u < t; u++) if (idx[u] == i) { dup = 1; break; }
            if (!dup && g_run.router_logits[i] > bv) { bv = g_run.router_logits[i]; best = i; }
        }
        idx[t] = best;
        wsel[t] = bv;
        wsum += bv;
    }
    if (g_cfg.norm_topk_prob && wsum > 0)
        for (int t = 0; t < topk; t++) wsel[t] = (float)(wsel[t] / wsum);
    memset(out, 0, (size_t)ne * sizeof(float));
    for (int t = 0; t < topk; t++) {
        int e = idx[t];
        Tensor gs = q4_slice_elems(L->moe_gate_up, (uint64_t)e * 2 * mi * ne, mi, ne);
        Tensor us = q4_slice_elems(L->moe_gate_up, (uint64_t)e * 2 * mi * ne + (uint64_t)mi * ne, mi, ne);
        Tensor ds = q4_slice_elems(L->moe_down, (uint64_t)e * ne * mi, ne, mi);
        matvec_gate_up(&gs, &us, mixed, g_run.ff, (uint32_t)mi, (uint32_t)ne);
        matvec(&ds, g_run.ff, g_run.moe_out, (uint32_t)ne, (uint32_t)mi);
        qnm_vec_axpy(g_run.moe_out, wsel[t], out, (size_t)ne);
    }
    int shi = (int)L->sh_gate_t->dim[0];
    matvec_gate_up(L->sh_gate_t, L->sh_up_t, mixed, g_run.ff, (uint32_t)shi, (uint32_t)ne);
    matvec(L->sh_down_t, g_run.ff, g_run.moe_out, (uint32_t)ne, (uint32_t)shi);
    float sg = qnm_vec_dot(L->sh_gate_vec, mixed, (size_t)ne);
    qnm_vec_axpy(g_run.moe_out, q4_sigmoid(sg), out, (size_t)ne);
}

/* PLE Qwen4 untuk satu token: embedding ngram (hash XOR multiplikasi
 * per posisi, modulo ukuran kosakata kepala) -> key/value, gate per
 * stream dari interaksi key-query ternormalisasi, lalu conv pendek
 * dilated. Hasilnya ditambahkan ke semua stream hyper-connection. */
static void q4_ple_apply(Layer *L, float *X, int tok) {
    if (!L->ple_key) return;
    const int hid = g_cfg.n_embd;
    const int hc = g_cfg.hc_count > 0 ? g_cfg.hc_count : 1;
    const int hch = hc * hid;
    const int64_t eos = g_cfg.n_eos > 0 ? g_cfg.eos[g_cfg.n_eos - 1] : 248044;
    float *emb = g_run.q4_ple_emb;
    int64_t t1 = L->ple_seg >= 1 ? L->ple_prev1 : eos;
    int64_t t2 = L->ple_seg >= 2 ? L->ple_prev2 : eos;
    int nheads = (g_cfg.ngram_size - 1) * g_cfg.heads_per_ngram;
    for (int h = 0; h < nheads; h++) {
        int ngram = h / g_cfg.heads_per_ngram + 2;
        uint64_t mixed = (uint64_t)tok * (uint64_t)L->ple_mult[0];
        if (ngram >= 2) mixed ^= (uint64_t)t1 * (uint64_t)L->ple_mult[1];
        if (ngram >= 3) mixed ^= (uint64_t)t2 * (uint64_t)L->ple_mult[2];
        int64_t mi = (int64_t)mixed;
        int64_t sz = L->ple_head_sizes[h];
        int64_t rem = sz > 0 ? ((mi % sz) + sz) % sz : 0;
        int64_t grow = rem + L->ple_head_offsets[h];
        int shard = L->ple_shard_rows > 0 ? (int)(grow / L->ple_shard_rows) : 0;
        int within = L->ple_shard_rows > 0 ? (int)(grow % L->ple_shard_rows) : 0;
        if (shard < 0 || shard >= L->ple_nshards) fatal("PLE shard di luar rentang");
        tensor_row_f32(L->ple_shards[shard], (uint32_t)within,
                       (uint32_t)L->ple_row_dim, emb + (size_t)h * L->ple_row_dim);
    }
    L->ple_prev2 = L->ple_prev1;
    L->ple_prev1 = tok;
    L->ple_seg = ((int64_t)tok == eos) ? 0 : L->ple_seg + 1;

    float *key = g_run.q4_ple_tmp;
    float *value = g_run.proj;
    matvec(L->ple_key, emb, key, (uint32_t)hch, (uint32_t)g_cfg.ple_embed_dim);
    q4_grouped_rms(key, key, L->ple_norm_key_w, hch, hid);
    matvec(L->ple_value, emb, value, (uint32_t)hid, (uint32_t)g_cfg.ple_embed_dim);
    q4_grouped_rms(g_run.q4_up, X, L->ple_norm_query_w, hch, hid);
    float *gated = g_run.q4_normed;
    for (int s = 0; s < hc; s++) {
        double dot = 0.0;
        for (int i = 0; i < hid; i++)
            dot += (double)key[s * hid + i] * g_run.q4_up[s * hid + i];
        double g = dot / sqrt((double)hid);
        double ag = fabs(g);
        if (ag < 1e-6) ag = 1e-6;
        float coeff = q4_sigmoid((float)((g < 0 ? -1.0 : 1.0) * sqrt(ag)));
        for (int i = 0; i < hid; i++) gated[s * hid + i] = coeff * value[i];
    }
    q4_grouped_rms(g_run.q4_up, gated, L->ple_norm_conv_w, hch, hid);
    {
        const int kern = g_cfg.ple_conv_kernel;
        const int dil = g_cfg.ngram_size;
        const int hlen = (kern - 1) * dil;
        for (int c = 0; c < hch; c++) {
            const float *w = &L->ple_conv_w[(size_t)c * kern];
            float *hist = &L->ple_conv_hist[(size_t)c * hlen];
            float acc = w[kern - 1] * g_run.q4_up[c];
            for (int j = 0; j + 1 < kern; j++) acc += w[j] * hist[j * dil];
            X[c] += gated[c] + q4_silu(acc);
            memmove(hist, hist + 1, (size_t)(hlen - 1) * sizeof(float));
            hist[hlen - 1] = g_run.q4_up[c];
        }
    }
}

static void forward_token_qwen4(int tok, int pos, int want_logits) {
    const int ne = g_cfg.n_embd;
    const int hc = g_cfg.hc_count > 0 ? g_cfg.hc_count : 1;
    if (pos == 0) {
        for (int l = 0; l < g_cfg.n_layer; l++) {
            Layer *L = &g_layers[l];
            if (L->lin_state)
                memset(L->lin_state, 0,
                       (size_t)g_cfg.lin_v_heads * g_cfg.lin_k_dim * g_cfg.lin_v_dim * sizeof(float));
            if (L->lin_conv_hist)
                memset(L->lin_conv_hist, 0,
                       (size_t)(2 * g_cfg.lin_k_heads * g_cfg.lin_k_dim +
                                g_cfg.lin_v_heads * g_cfg.lin_v_dim) *
                       (size_t)(g_cfg.lin_conv_kernel - 1) * sizeof(float));
            if (L->ple_conv_hist)
                memset(L->ple_conv_hist, 0,
                       (size_t)hc * ne * (size_t)((g_cfg.ple_conv_kernel - 1) * g_cfg.ngram_size) *
                       sizeof(float));
            if (L->ple_key) {
                int64_t eos = g_cfg.n_eos > 0 ? g_cfg.eos[g_cfg.n_eos - 1] : 248044;
                L->ple_prev1 = eos;
                L->ple_prev2 = eos;
                L->ple_seg = 0;
            }
        }
    }
    tensor_row_f32(g_embed, (uint32_t)tok, (uint32_t)ne, g_emb_row);
    for (int s = 0; s < hc; s++)
        for (int i = 0; i < ne; i++)
            g_run.q4_x[s * ne + i] = g_emb_row[i];

    for (int l = 0; l < g_cfg.n_layer; l++) {
        Layer *L = &g_layers[l];
        if (L->ple_key) q4_ple_apply(L, g_run.q4_x, tok);
        q4_hc_mix(g_run.q4_mixed, g_run.q4_inject, g_run.q4_x,
                  L->q4_hc_attn_down, L->q4_hc_attn_up, L->q4_hc_attn_inject,
                  L->q4_hc_attn_norm_w);
        if (L->is_linear) q4_linear_attn(L, g_run.q4_mixed, g_run.proj);
        else q4_full_attn(L, g_run.q4_mixed, l, pos, g_run.proj);
        for (int s = 0; s < hc; s++)
            qnm_vec_axpy(g_run.proj, g_run.q4_inject[s], &g_run.q4_x[s * ne], (size_t)ne);
        q4_hc_mix(g_run.q4_mixed, g_run.q4_inject, g_run.q4_x,
                  L->q4_hc_mlp_down, L->q4_hc_mlp_up, L->q4_hc_mlp_inject,
                  L->q4_hc_mlp_norm_w);
        q4_moe(L, g_run.q4_mixed, g_run.proj);
        for (int s = 0; s < hc; s++)
            qnm_vec_axpy(g_run.proj, g_run.q4_inject[s], &g_run.q4_x[s * ne], (size_t)ne);
    }
    q4_hc_mix(g_run.q4_mixed, NULL, g_run.q4_x,
              g_q4_final_hc.down, g_q4_final_hc.up, NULL, g_q4_final_hc.norm_w);
    if (!want_logits) return;
    matvec(g_lm_head, g_run.q4_mixed, g_run.logits,
           (uint32_t)g_cfg.n_vocab, (uint32_t)ne);
}

static void forward_token_inner(int tok, int pos, int want_logits) {
    if (pos < 0 || pos >= g_cfg.n_ctx)
        fatal("posisi %d di luar konteks %d", pos, g_cfg.n_ctx);
    if (tok < 0 || tok >= g_cfg.n_vocab)
        fatal("id token %d di luar vocab %d", tok, g_cfg.n_vocab);
    if (g_qwen4) {
        forward_token_qwen4(tok, pos, want_logits);
        return;
    }

    dbg_step("fwd: enter");
    trace_log("[trace] forward tok=%d pos=%d want_logits=%d\n", tok, pos, want_logits);
    const int ne = g_cfg.n_embd;
    const int nh = g_cfg.n_head;
    const int nkv = g_cfg.n_kv;
    const int nrep = nh / nkv;

    dbg_step("fwd: embed row");
    tensor_row_f32(g_embed, (uint32_t)tok, (uint32_t)ne, g_emb_row);
    dbg_step("fwd: embed row done");
    for (int i = 0; i < ne; i++) g_run.x[i] = g_emb_row[i] * g_cfg.embed_scale;

    if (g_gemma4 && g_cfg.ple_dim > 0) {
        int ple_total = g_cfg.n_layer * g_cfg.ple_dim;
        tensor_row_f32(g_embed_ple, (uint32_t)tok, (uint32_t)ple_total, g_run.ple_tok);
        float ple_scale = sqrtf((float)g_cfg.ple_dim);
        for (int i = 0; i < ple_total; i++) g_run.ple_tok[i] *= ple_scale;
        matvec(g_ple_model_proj, g_run.x, g_run.ple_in,
               (uint32_t)ple_total, (uint32_t)ne);
        float proj_scale = 1.0f / sqrtf((float)ne);
        for (int i = 0; i < ple_total; i++) g_run.ple_in[i] *= proj_scale;
        for (int l = 0; l < g_cfg.n_layer; l++)
            gemma_norm(g_run.ple_in + (size_t)l * g_cfg.ple_dim,
                       g_run.ple_in + (size_t)l * g_cfg.ple_dim,
                       g_ple_proj_norm_w, g_cfg.ple_dim);
        for (int i = 0; i < ple_total; i++)
            g_run.ple_in[i] = (g_run.ple_in[i] + g_run.ple_tok[i]) * 0.70710678118654752f;
    }

    dbg_step("fwd: rope_prepare");
    rope_prepare(pos);
    dbg_step("fwd: rope_prepare done");

    for (int l = 0; l < g_cfg.n_layer; l++) {
        if (l < 2 || l == g_cfg.n_layer - 1) { char _b[64]; snprintf(_b,sizeof(_b),"fwd: layer %d",l); dbg_step(_b); }
        Layer *L = &g_layers[l];
        int is_local = layer_is_local(l);
        int hd_i = is_local ? g_cfg.head_dim
                            : (g_gemma4 ? g_cfg.global_head_dim : g_cfg.head_dim);
        int qd_i = nh * hd_i;
        int kvd_i = nkv * hd_i;
        int shared_l = g_gemma4 && (l >= g_first_shared);

        if (l == 0) { dbg_step("fwd: L0 norm+qkv"); trace_log("[trace] L0 norm+qkv\n"); }
        gemma_norm(g_run.normed, g_run.x, L->in_w, ne);
        /* MiniCPM5 gated attention: q_proj menghasilkan [q|gate] per head;
         * pisahkan q ke buffer q dan gate ke attn_gate sebelum RoPE. */
        int gated_l = g_cfg.use_gated_attention && !shared_l;
        if (gated_l) {
            matvec(L->q, g_run.normed, g_run.qgate, (uint32_t)(2 * qd_i), (uint32_t)ne);
            matvec(L->k, g_run.normed, g_run.k, (uint32_t)kvd_i, (uint32_t)ne);
            matvec(L->v, g_run.normed, g_run.v, (uint32_t)kvd_i, (uint32_t)ne);
            for (int h = 0; h < nh; h++) {
                memcpy(g_run.q + (size_t)h * hd_i, g_run.qgate + (size_t)h * 2 * hd_i,
                       (size_t)hd_i * sizeof(float));
                memcpy(g_run.attn_gate + (size_t)h * hd_i,
                       g_run.qgate + (size_t)h * 2 * hd_i + hd_i,
                       (size_t)hd_i * sizeof(float));
            }
        } else if (shared_l) {
            matvec(L->q, g_run.normed, g_run.q, (uint32_t)qd_i, (uint32_t)ne);
        } else {
            matvec_qkv(L->q, L->k, L->v, g_run.normed,
                        g_run.q, g_run.k, g_run.v,
                        (uint32_t)qd_i, (uint32_t)kvd_i, (uint32_t)ne);
        }
        if (l == 0) { dbg_step("fwd: L0 attn"); trace_log("[trace] L0 attn\n"); }

        /* Qwen2: bias proyeksi sebelum q/k norm & RoPE (urutan HF). */
        if (L->q_bias_w) for (int i = 0; i < qd_i; i++) g_run.q[i] += L->q_bias_w[i];
        if (!shared_l && L->k_bias_w) for (int i = 0; i < kvd_i; i++) g_run.k[i] += L->k_bias_w[i];
        if (!shared_l && L->v_bias_w) for (int i = 0; i < kvd_i; i++) g_run.v[i] += L->v_bias_w[i];

        if (L->q_norm_w) {
            for (int h = 0; h < nh; h++)
                gemma_norm_head(g_run.q + (size_t)h * hd_i, L->q_norm_w, hd_i);
        }
        if (!shared_l && L->k_norm_w) {
            for (int h = 0; h < nkv; h++)
                gemma_norm_head(g_run.k + (size_t)h * hd_i, L->k_norm_w, hd_i);
        }

        rope_apply(g_run.q, nh, is_local, hd_i);
        if (!shared_l) {
            rope_apply(g_run.k, nkv, is_local, hd_i);
            if (g_gemma4) {
                for (int h = 0; h < nkv; h++)
                    rms_norm_noscale_head(g_run.v + (size_t)h * hd_i, hd_i);
            }
        }

        if (!shared_l) {
            size_t base = ((size_t)g_cache_slot[l] * (size_t)g_cfg.n_ctx + (size_t)pos) *
                          (size_t)g_cfg.kv_dim;
            memcpy(g_run.k_cache + base, g_run.k, (size_t)kvd_i * sizeof(float));
            memcpy(g_run.v_cache + base, g_run.v, (size_t)kvd_i * sizeof(float));
            if (g_gemma4 && (l == g_prod_sliding || l == g_prod_full)) {
                float *sk = is_local ? g_run.shared_k_s : g_run.shared_k_f;
                float *sv = is_local ? g_run.shared_v_s : g_run.shared_v_f;
                memcpy(sk + (size_t)pos * (size_t)g_cfg.kv_dim, g_run.k,
                       (size_t)kvd_i * sizeof(float));
                memcpy(sv + (size_t)pos * (size_t)g_cfg.kv_dim, g_run.v,
                       (size_t)kvd_i * sizeof(float));
            }
        }

        int start = 0;
        if (is_local) {
            start = pos - g_cfg.sliding_window + 1;
            if (start < 0) start = 0;
        }
        int count = pos - start + 1;

        const float *karr = shared_l ? (is_local ? g_run.shared_k_s : g_run.shared_k_f)
                                     : g_run.k_cache;
        const float *varr = shared_l ? (is_local ? g_run.shared_v_s : g_run.shared_v_f)
                                     : g_run.v_cache;
        size_t koff0 = shared_l ? 0 : (size_t)g_cache_slot[l] * (size_t)g_cfg.n_ctx;
        for (int h = 0; h < nh; h++) {
            int kvh = h / nrep;
            const float *qh = g_run.q + (size_t)h * hd_i;

            for (int t = start; t <= pos; t++) {
                size_t kb = (koff0 + (size_t)t) * (size_t)g_cfg.kv_dim
                          + (size_t)kvh * hd_i;
                float s = qnm_vec_dot(qh, karr + kb, (size_t)hd_i);
                s *= g_cfg.attn_scale;
                if (g_cfg.attn_softcap > 0.0f)
                    s = g_cfg.attn_softcap * tanhf(s / g_cfg.attn_softcap);
                g_run.scores[t - start] = s;
            }
            attention_weights(g_run.scores, count);

            float *ah = g_run.attn + (size_t)h * hd_i;
            memset(ah, 0, (size_t)hd_i * sizeof(float));
            for (int t = start; t <= pos; t++) {
                size_t vb = (koff0 + (size_t)t) * (size_t)g_cfg.kv_dim
                          + (size_t)kvh * hd_i;
                qnm_vec_axpy(varr + vb, g_run.scores[t - start],
                             ah, (size_t)hd_i);
            }
        }

        /* MiniCPM5 gated attention: attn_output *= sigmoid(gate) per elemen. */
        if (gated_l) for (int i = 0; i < qd_i; i++)
            g_run.attn[i] *= 1.0f / (1.0f + expf(-g_run.attn_gate[i]));

        if (l == 0) { dbg_step("fwd: L0 o_proj"); trace_log("[trace] L0 o_proj\n"); }
        matvec(L->o, g_run.attn, g_run.proj, (uint32_t)ne, (uint32_t)qd_i);
        if (g_llama || g_gemma1 || g_qwen2 || g_minicpm5) {
            /* Llama, Gemma 1/CodeGemma, Qwen2 & MiniCPM5 (2 norm/layer):
             * output atensi langsung ke residual; sesudahnya
             * post_attention_layernorm menjadi norm sebelum MLP, dan
             * output MLP langsung ke residual (tanpa norm sesudah). */
            for (int i = 0; i < ne; i++) g_run.x[i] += g_run.proj[i];
            if (l == 0) { dbg_step("fwd: L0 mlp"); trace_log("[trace] L0 mlp\n"); }
            gemma_norm(g_run.normed, g_run.x, L->post_attn_w, ne);
            if (L->is_moe) {
                /* MiniCPM5 MoE: router sigmoid (+correction bias untuk
                 * seleksi top-k), bobot expert ternormalisasi x
                 * routed_scaling_factor, ditambah shared expert. */
                int nexp = L->n_experts, topk = g_cfg.num_experts_per_tok;
                float wsel[64]; int isel[64];
                matvec(L->router, g_run.normed, g_run.router_logits,
                       (uint32_t)nexp, (uint32_t)ne);
                float wsum = 0.0f;
                for (int i = 0; i < nexp; i++) {
                    float s = 1.0f / (1.0f + expf(-g_run.router_logits[i]));
                    g_run.router_scores[i] = s;
                }
                for (int t = 0; t < topk; t++) {
                    int best = -1; float bv = -1e30f;
                    for (int i = 0; i < nexp; i++) {
                        int dup = 0;
                        for (int u = 0; u < t; u++) if (isel[u] == i) { dup = 1; break; }
                        if (dup) continue;
                        float cv = g_run.router_scores[i] + L->router_bias_w[i];
                        if (cv > bv) { bv = cv; best = i; }
                    }
                    isel[t] = best;
                    wsel[t] = g_run.router_scores[best];
                    wsum += wsel[t];
                }
                if (g_cfg.norm_topk_prob) {
                    float inv = 1.0f / (wsum + 1e-20f);
                    for (int t = 0; t < topk; t++) wsel[t] *= inv;
                }
                for (int t = 0; t < topk; t++) wsel[t] *= g_cfg.routed_scaling_factor;
                memset(g_run.proj, 0, (size_t)ne * sizeof(float));
                for (int t = 0; t < topk; t++) {
                    int e = isel[t];
                    matvec_gate_up(L->exp_gate[e], L->exp_up[e], g_run.normed, g_run.ff,
                                   (uint32_t)L->expert_intermediate, (uint32_t)ne);
                    matvec(L->exp_down[e], g_run.ff, g_run.moe_out, (uint32_t)ne,
                           (uint32_t)L->expert_intermediate);
                    qnm_vec_axpy(g_run.moe_out, wsel[t], g_run.proj, (size_t)ne);
                }
                matvec_gate_up(L->sh_gate, L->sh_up, g_run.normed, g_run.ff,
                               (uint32_t)L->sh_intermediate, (uint32_t)ne);
                matvec(L->sh_down, g_run.ff, g_run.moe_out, (uint32_t)ne,
                       (uint32_t)L->sh_intermediate);
                qnm_vec_axpy(g_run.moe_out, 1.0f, g_run.proj, (size_t)ne);
            } else {
                matvec_gate_up(L->gate, L->up, g_run.normed, g_run.ff,
                               (uint32_t)L->intermediate, (uint32_t)ne);
                matvec(L->down, g_run.ff, g_run.proj, (uint32_t)ne,
                       (uint32_t)L->intermediate);
            }
            for (int i = 0; i < ne; i++) g_run.x[i] += g_run.proj[i];
        } else {
            gemma_norm(g_run.normed, g_run.proj, L->post_attn_w, ne);
            for (int i = 0; i < ne; i++) g_run.x[i] += g_run.normed[i];

            if (l == 0) { dbg_step("fwd: L0 mlp"); trace_log("[trace] L0 mlp\n"); }
            gemma_norm(g_run.normed, g_run.x, L->pre_ff_w, ne);
            matvec_gate_up(L->gate, L->up, g_run.normed, g_run.ff,
                           (uint32_t)L->intermediate, (uint32_t)ne);
            matvec(L->down, g_run.ff, g_run.proj, (uint32_t)ne,
                   (uint32_t)L->intermediate);
            gemma_norm(g_run.normed, g_run.proj, L->post_ff_w, ne);
            for (int i = 0; i < ne; i++) g_run.x[i] += g_run.normed[i];
        }

        if (g_gemma4 && g_cfg.ple_dim > 0) {
            memcpy(g_run.proj, g_run.x, (size_t)ne * sizeof(float));
            matvec(L->ple_gate, g_run.x, g_run.ple_gate,
                   (uint32_t)g_cfg.ple_dim, (uint32_t)ne);
            for (int i = 0; i < g_cfg.ple_dim; i++)
                g_run.ple_gate[i] = qnm_gelu_tanh(g_run.ple_gate[i])
                                  * g_run.ple_in[(size_t)l * g_cfg.ple_dim + i];
            matvec(L->ple_proj, g_run.ple_gate, g_run.normed,
                   (uint32_t)ne, (uint32_t)g_cfg.ple_dim);
            gemma_norm(g_run.attn, g_run.normed, L->post_ple_w, ne);
            for (int i = 0; i < ne; i++) g_run.x[i] = g_run.proj[i] + g_run.attn[i];
        }
        if (g_gemma4) {
            float sc = L->layer_scalar;
            for (int i = 0; i < ne; i++) g_run.x[i] *= sc;
        }

        if (g_hidden_dump)
            memcpy(g_hidden_dump + (size_t)l * (size_t)ne, g_run.x,
                   (size_t)ne * sizeof(float));
    }

    if (!want_logits) return;

    dbg_step("fwd: lm_head");
    trace_log("[trace] lm_head\n");
    gemma_norm(g_run.normed, g_run.x, g_final_w, ne);
    matvec(g_lm_head, g_run.normed, g_run.logits,
           (uint32_t)g_cfg.n_vocab, (uint32_t)ne);


    if (g_cfg.logit_softcap > 0.0f) {
        for (int i = 0; i < g_cfg.n_vocab; i++)
            g_run.logits[i] = g_cfg.logit_softcap *
                tanhf(g_run.logits[i] / g_cfg.logit_softcap);
    }
}

static void forward_token(int tok, int pos, int want_logits) {
    forward_token_inner(tok, pos, want_logits);
    if (g_resident_cap) qc_trim_resident();
}

/* ========================================================================
 *  SAMPLING
 * ======================================================================== */
typedef struct {
    float    temp;
    int      top_k;
    float    top_p;
    float    rep_penalty;
    int      rep_window;
    uint64_t rng;
} Sampler;

static Sampler  g_sampler;
static float   *g_sample_buf = NULL;
static uint32_t *g_seen = NULL;
static uint32_t  g_seen_gen = 1;

static uint64_t rng_next(void) {
    uint64_t x = g_sampler.rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_sampler.rng = x;
    return x * 2685821657736338717ULL;
}

static double rng_unit(void) {
    return (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct { float v; int id; } Cand;

static void heap_down(Cand *h, int n, int i) {
    for (;;) {
        int l = 2 * i + 1;
        int r = l + 1;
        int m = i;
        if (l < n && h[l].v < h[m].v) m = l;
        if (r < n && h[r].v < h[m].v) m = r;
        if (m == i) break;
        Cand t = h[i]; h[i] = h[m]; h[m] = t;
        i = m;
    }
}

static int sampler_pick(const int *hist, size_t n_hist) {
    const int nv = g_cfg.n_vocab;
    float *L = g_sample_buf;
    memcpy(L, g_run.logits, (size_t)nv * sizeof(float));

    /* Jangan pernah memilih token kontrol yang tidak diinginkan. */
    for (int i = 0; i < g_n_pieces; i++) {
        if (g_disallow[i]) L[i] = -1e30f;
    }
    /* Token di luar tabel tokenizer (slot gambar/reserved 4B) tidak bisa
     * dicetak oleh tokenizer; blokir agar tidak pernah terpilih. */
    for (int i = g_n_pieces; i < nv; i++) L[i] = -1e30f;

    /* Repetition penalty (hanya token unik di jendela terakhir). */
    if (g_sampler.rep_penalty > 1.0f && g_sampler.rep_window > 0 && n_hist > 0) {
        g_seen_gen++;
        if (g_seen_gen == 0) {
            memset(g_seen, 0, (size_t)nv * sizeof(uint32_t));
            g_seen_gen = 1;
        }
        size_t start = n_hist > (size_t)g_sampler.rep_window
                     ? n_hist - (size_t)g_sampler.rep_window : 0;
        for (size_t i = start; i < n_hist; i++) {
            int id = hist[i];
            if (id < 0 || id >= nv) continue;
            if (g_seen[id] == g_seen_gen) continue;
            g_seen[id] = g_seen_gen;
            float v = L[id];
            if (v > 0.0f) L[id] = v / g_sampler.rep_penalty;
            else          L[id] = v * g_sampler.rep_penalty;
        }
    }

    for (int i = 0; i < nv; i++) if (isnan(L[i])) L[i] = -1e30f;

    /* Greedy. */
    if (g_sampler.temp <= 0.0f) {
        int best = 0;
        float bv = L[0];
        for (int i = 1; i < nv; i++) {
            if (L[i] > bv) { bv = L[i]; best = i; }
        }
        return best;
    }

    float invt = 1.0f / g_sampler.temp;
    for (int i = 0; i < nv; i++) L[i] *= invt;

    int k = g_sampler.top_k;
    if (k <= 0 || k > nv) k = nv;
    if (k > 4096) k = 4096; /* cukup untuk top-p praktis */
    if (k < 1) k = 1;

    Cand *heap = xmalloc((size_t)k * sizeof(Cand));
    for (int i = 0; i < k; i++) {
        heap[i].v = L[i];
        heap[i].id = i;
    }
    for (int i = k / 2 - 1; i >= 0; i--) heap_down(heap, k, i);

    for (int i = k; i < nv; i++) {
        if (L[i] > heap[0].v) {
            heap[0].v = L[i];
            heap[0].id = i;
            heap_down(heap, k, 0);
        }
    }

    Cand *desc = xmalloc((size_t)k * sizeof(Cand));
    int m = k;
    for (int i = 0; i < k; i++) {
        desc[k - 1 - i] = heap[0];
        heap[0] = heap[--m];
        if (m > 0) heap_down(heap, m, 0);
    }
    free(heap);

    double mx = desc[0].v;
    double sum = 0.0;
    for (int i = 0; i < k; i++) {
        double p = exp((double)desc[i].v - mx);
        desc[i].v = (float)p;
        sum += p;
    }
    if (sum <= 0.0) {
        int id = desc[0].id;
        free(desc);
        return id;
    }

    int keep = k;
    if (g_sampler.top_p > 0.0f && g_sampler.top_p < 1.0f) {
        double target = (double)g_sampler.top_p * sum;
        double cum = 0.0;
        keep = 0;
        for (int i = 0; i < k; i++) {
            cum += desc[i].v;
            keep++;
            if (cum >= target) break;
        }
        if (keep < 1) keep = 1;
    }

    double cum = 0.0;
    for (int i = 0; i < keep; i++) cum += desc[i].v;
    if (cum <= 0.0) {
        int id = desc[0].id;
        free(desc);
        return id;
    }

    double r = rng_unit() * cum;
    int pick = desc[keep - 1].id;
    for (int i = 0; i < keep; i++) {
        if (r < desc[i].v) { pick = desc[i].id; break; }
        r -= desc[i].v;
    }
    free(desc);
    return pick;
}

static void sampler_seed(int seed) {
    if (seed == 0) {
        seed = (int)(time(NULL) ^ (qnm_getpid() * 2654435761u));
        if (seed == 0) seed = 1;
    }
    g_sampler.rng = (uint64_t)(uint32_t)seed * 2862933555777941757ULL + 1;
    for (int i = 0; i < 8; i++) rng_next();
}

static void sampler_init(int seed) {
    g_sample_buf = xmalloc((size_t)g_cfg.n_vocab * sizeof(float));
    g_seen = xcalloc((size_t)g_cfg.n_vocab, sizeof(uint32_t));
    sampler_seed(seed);
}

/* ========================================================================
 *  RIWAYAT CHAT + GENERASI
 * ======================================================================== */
typedef struct {
    IdVec   hist;
    size_t *turn_start;
    size_t  n_turn, cap_turn;
    int     n_past;
} Chat;

static Chat g_chat;
static char *g_system = NULL;

/* Transkrip sesi interaktif (untuk perintah /save) dan konteks berkas
 * yang menunggu disuntikkan ke pesan pengguna berikutnya (/read). */
static StrBuf g_transcript;
static char  *g_pending_ctx = NULL;
static char  *g_pending_ctx_name = NULL;

static void chat_reset(void) {
    g_chat.hist.n = 0;
    idvec_push(&g_chat.hist, g_cfg.bos);
    g_chat.n_turn = 0;
    g_chat.n_past = 0;
}

static void chat_turn_record(size_t start) {
    if (g_chat.n_turn == g_chat.cap_turn) {
        g_chat.cap_turn = g_chat.cap_turn ? g_chat.cap_turn * 2 : 16;
        g_chat.turn_start = xrealloc(g_chat.turn_start,
                                     g_chat.cap_turn * sizeof(size_t));
    }
    g_chat.turn_start[g_chat.n_turn++] = start;
}

/* Buang giliran user+asisten paling lama; pertahankan BOS. */
static int chat_drop_oldest(void) {
    Chat *c = &g_chat;
    if (c->n_turn == 0) return 0;

    if (c->n_turn == 1) {
        c->hist.n = c->turn_start[0];
        c->n_turn = 0;
        c->n_past = 0;
        return 1;
    }

    size_t drop = c->turn_start[1];
    if (drop > c->hist.n) drop = c->hist.n;
    size_t keep = c->hist.n - drop;
    memmove(c->hist.v + 1, c->hist.v + drop, keep * sizeof(int));
    c->hist.n = 1 + keep;

    size_t shift = drop - 1;
    for (size_t i = 0; i + 1 < c->n_turn; i++)
        c->turn_start[i] = c->turn_start[i + 1] - shift;
    c->n_turn--;
    c->n_past = 0;
    return 1;
}

static int chat_append_user(const char *user, int max_new, int verbose) {
    g_measure_input_t0 = now_sec();
    Chat *c = &g_chat;
    int first = (c->n_turn == 0);

    const char *ut = user;
    size_t un = strlen(user);
    trim_range(user, un, &ut, &un);

    StrBuf sb;
    sb_init(&sb);
    if (g_gemma4) {
        /* Template Gemma4: <|turn>system\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n */
        if (first && g_system && *g_system) {
            sb_append(&sb, "<|turn>system\n");
            sb_append(&sb, g_system);
            sb_append(&sb, "<turn|>\n");
        }
        sb_append(&sb, "<|turn>user\n");
        sb_append_n(&sb, ut, un);
        sb_append(&sb, "<turn|>\n<|turn>model\n");
    } else if (g_llama) {
        /* Template chat Llama-3 (instruct):
         * <|start_header_id|>system<|end_header_id|>\n\n<sys><|eot_id|>
         * <|start_header_id|>user<|end_header_id|>\n\n<u><|eot_id|>
         * <|start_header_id|>assistant<|end_header_id|>\n\n
         * BOS sudah ditambahkan chat_reset() sebagai token pertama. */
        if (first && g_system && *g_system) {
            sb_append(&sb, "<|start_header_id|>system<|end_header_id|>\n\n");
            sb_append(&sb, g_system);
            sb_append(&sb, "<|eot_id|>");
        }
        sb_append(&sb, "<|start_header_id|>user<|end_header_id|>\n\n");
        sb_append_n(&sb, ut, un);
        sb_append(&sb, "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
    } else if (g_minicpm5) {
        /* ChatML MiniCPM5 (chat_template.jinja): system, lalu user, dan
         * prompt generasi membuka <think>\n (mode thinking default
         * template). BOS <s> sudah dari chat_reset(). Identitas benar
         * selalu dinyatakan di blok system: tanpa itu model cenderung
         * keliru mengaku sebagai asisten Google/Gemma (identity
         * confusion dari data SFT-nya) dan menolak koreksi di pesan user. */
        if (first) {
            sb_append(&sb, "<|im_start|>system\n");
            sb_append(&sb, "Kamu adalah MiniCPM5, model Mixture-of-Experts oleh OpenBMB/ModelBest, bukan Google/Gemma.");
            if (g_system && *g_system) {
                sb_append(&sb, "\n");
                sb_append(&sb, g_system);
            }
            sb_append(&sb, "<|im_end|>\n");
        }
        sb_append(&sb, "<|im_start|>user\n");
        sb_append_n(&sb, ut, un);
        sb_append(&sb, "<|im_end|>\n<|im_start|>assistant\n<think>\n");
    } else if (g_qwen4) {
        /* ChatML Qwen4: system selalu ada (instruksi Bahasa Indonesia
         * wajib di posisi terakhir blok system agar menimpa instruksi
         * bahasa lain dari klien), lalu user. Thinking DIMATIKAN khusus
         * Qwen4: prompt generasi memakai pola enable_thinking=false
         * template resmi (<think> kosong), jadi model langsung menjawab
         * tanpa blok berpikir panjang. */

        if (first) {
            sb_append(&sb, "<|im_start|>system\n");
            if (g_system && *g_system) {
                sb_append(&sb, g_system);
                sb_append(&sb, "\n");
            }
            sb_append(&sb, "Kamu wajib berpikir dan menjawab selalu dalam Bahasa Indonesia. Jangan gunakan bahasa lain dalam bentuk apa pun.");
            sb_append(&sb, "<|im_end|>\n");
        }
        sb_append(&sb, "<|im_start|>user\n");
        sb_append_n(&sb, ut, un);
        sb_append(&sb, "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    } else if (g_qwen2) {
        /* ChatML Qwen2.5: <|im_start|>system\n...<|im_end|>\n
         * <|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n
         * (system default Qwen bila pengguna tidak memberi -s). */
        if (first) {
            sb_append(&sb, "<|im_start|>system\n");
            sb_append(&sb, (g_system && *g_system) ? g_system
                             : "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.");
            sb_append(&sb, "<|im_end|>\n");
        }
        sb_append(&sb, "<|im_start|>user\n");
        sb_append_n(&sb, ut, un);
        sb_append(&sb, "<|im_end|>\n<|im_start|>assistant\n");
    } else {
        sb_append(&sb, "<start_of_turn>user\n");
        if (first && g_system && *g_system) {
            sb_append(&sb, g_system);
            sb_append(&sb, "\n\n");
        }
        sb_append_n(&sb, ut, un);
        sb_append(&sb, "<end_of_turn>\n<start_of_turn>model\n");
    }

    dbg_step("prefill: tokenize start");
    trace_log("[trace] tokenize start (len=%zu)\n", sb.n);
    IdVec tv;
    idvec_init(&tv);
    tokenize_text(sb.s ? sb.s : "", sb.n, &tv);
    sb_free(&sb);
    trace_log("[trace] tokenize done (n=%zu)\n", tv.n);
    dbg_step("prefill: tokenize done");

    /* Tanpa batas (-n 0), sisakan hanya ruang untuk penutup giliran. */
    int reserve = max_new > 0 ? max_new + 8 : 8;
    if (reserve > g_cfg.n_ctx / 2) reserve = g_cfg.n_ctx / 2;
    while ((int)(c->hist.n + tv.n) + reserve > g_cfg.n_ctx &&
           c->n_turn > 0) {
        if (verbose)
            engine_logf("[konteks] memangkas giliran lama\n");
        chat_drop_oldest();
    }

    if ((int)(c->hist.n + tv.n) + reserve > g_cfg.n_ctx) {
        engine_logf("qnm_chat: pesan terlalu panjang untuk konteks %d "
                    "(butuh %zu token + ruang jawaban %d)\n",
                g_cfg.n_ctx, c->hist.n + tv.n, reserve);
        idvec_free(&tv);
        return 0;
    }

    size_t start = c->hist.n;
    for (size_t i = 0; i < tv.n; i++) idvec_push(&c->hist, tv.v[i]);
    idvec_free(&tv);
    chat_turn_record(start);

    size_t pstart = (size_t)c->n_past;
    if (pstart > c->hist.n) pstart = 0;
    dbg_step("prefill: forward loop start");
    for (size_t i = pstart; i < c->hist.n; i++) {
        if (i == pstart) dbg_step("prefill: first forward");
        forward_token(c->hist.v[i], (int)i,
                      i + 1 == c->hist.n);
    }
    dbg_step("prefill: forward loop done");
    c->n_past = (int)c->hist.n;
    return 1;
}

static void chat_finish_turn(void) {
    Chat *c = &g_chat;
    /* Jangan tambahkan token penutup giliran bila token terakhir sudah
     * token stop apa pun (mis. <|end_of_text|> atau EOS config): token
     * penutup ganda akan masuk ke riwayat/KV dan mengotori giliran berikut. */
    int last_tok = c->hist.n ? c->hist.v[c->hist.n - 1] : -1;
    int already_stopped = last_tok >= 0 && last_tok < g_n_pieces &&
                          g_stop_flag && g_stop_flag[last_tok];
    if (!already_stopped) {
        if (c->n_past >= g_cfg.n_ctx) return;
        forward_token(g_end_turn_id, c->n_past, 0);
        idvec_push(&c->hist, g_end_turn_id);
        c->n_past++;
    }
    /* Llama: template langsung <|eot_id|> -> header giliran berikut,
     * tanpa token newline di antaranya. */
    if (!g_llama) {
        for (int i = 0; i < g_n_nl; i++) {
            if (c->n_past >= g_cfg.n_ctx) break;
            forward_token(g_nl_ids[i], c->n_past, 0);
            idvec_push(&c->hist, g_nl_ids[i]);
            c->n_past++;
        }
    }
}

/* Ringkasan kecepatan generasi; selalu tampil di bawah jawaban. */
static void print_gen_stats(int produced, double dt, int verbose,
                            int stopped, int context_full, int max_new,
                            int n_past) {
    double rate = dt > 0.0 ? (double)produced / dt : 0.0;
    engine_logf("[statistik] %d token, %.2f token/detik, %.3f s",
                produced, rate, dt);
    if (verbose) {
        const char *reason = stopped ? "EOS"
                           : context_full ? "konteks"
                           : max_new > 0 ? "-n" : "selesai";
        engine_logf(", stop=%d, alasan=%s, pos=%d/%d",
                    stopped, reason, n_past, g_cfg.n_ctx);
    }
    engine_logf("\n");
}

/* Consumer pipeline token: berjalan di thread compute.c selagi
 * thread utama melanjutkan forward token berikutnya. */
static void chat_pipe_emit(int tok, void *u) {
    (void)u;
    print_token(tok);
    if (!g_token_cb) fflush(stdout);
}

static void chat_generate(int max_new, int verbose, qnm_engine_stats *stats) {
    Chat *c = &g_chat;
    double t0 = now_sec();
    int produced = 0;
    int stopped = 0;
    int context_full = 0;
    int cancelled = 0;
    int limit = max_new > 0 ? max_new : INT_MAX;
    /* Prompt MiniCPM5 membuka <think>\n: generasi dimulai di dalam blok
     * think (penanda [Berpikir] dicetak malas pada token pertama). */
    g_think_open = g_minicpm5 ? 1 : 0; /* Qwen4: thinking dimatikan (prompt <think> kosong) */
    g_think_header = 0;
    g_answer_fresh = 0;
    /* Pipeline bergiliran per token (mode CLI saja): hasil token
     * diantrekan ke thread emit selagi forward token berikutnya
     * berjalan di thread ini. Mode DLL/callback tidak dipipelined
     * karena callback klien diasumsikan sinkron satu thread. */
    QcPipe *pipe = NULL;
    if (!g_token_cb) pipe = qc_pipe_new(chat_pipe_emit, NULL);
    /* Pengukuran probabilitas per token (QNM_CHAT_MEASURE=1): diambil
     * dari logits posisi yang baru selesai dihitung, sebelum token
     * dicetak/diantrekan dan sebelum forward token berikutnya. */
    int measure = 0;
    {
        const char *me = getenv("QNM_CHAT_MEASURE");
        measure = me && *me && strcmp(me, "0") != 0;
    }
    double meas_last = now_sec();
    if (measure)
        fprintf(stderr, "[prob] pengukuran probabilitas per token aktif (cum sejak input pertanyaan)\n");
    dbg_step("chat_generate: start");

    for (;;) {
        if (g_cancel_req) { cancelled = 1; break; }
        if (c->n_past >= g_cfg.n_ctx) {
            context_full = 1;
            break;
        }
        if (produced >= limit) break;

        dbg_step("chat_generate: sampling");
        int tok = sampler_pick(c->hist.v, c->hist.n);
        dbg_step("chat_generate: sampled");
        if (g_stop_flag[tok]) {
            forward_token(tok, c->n_past, 0);
            idvec_push(&c->hist, tok);
            c->n_past++;
            stopped = 1;
            produced++;
            break;
        }

        if (measure) {
            QcProbStats ps;
            float pc = qc_softmax_stats(g_run.logits, (size_t)g_cfg.n_vocab, tok, &ps);
            double tnow = now_sec();
            fprintf(stderr,
                "[prob] tok=%d p=%.6f top1=%d p_top1=%.6f entropy=%.4f dt_ms=%.1f cum_ms=%.1f\n",
                tok, pc, ps.top1, ps.p_top1, ps.entropy,
                (tnow - meas_last) * 1000.0,
                g_measure_input_t0 > 0.0 ? (tnow - g_measure_input_t0) * 1000.0 : 0.0);
            fflush(stderr);
            meas_last = tnow;
        }
        if (pipe) {
            if (qc_pipe_push(pipe, tok) != 0) {
                print_token(tok);
                if (!g_token_cb) fflush(stdout);
            }
        } else {
            print_token(tok);
            /* Flush tiap token juga saat stdout berupa pipe/GUI: tanpa ini,
             * jawaban tidak terlihat sampai buffer penuh atau giliran selesai
             * (terasa seperti hang). Biaya flush dapat diabaikan terhadap
             * waktu forward per token. */
            if (!g_token_cb) fflush(stdout);
        }

        /* Maju hanya jika masih ada ruang untuk satu token berikutnya. */
        int need = (produced + 1 < limit) &&
                   (c->n_past + 1 < g_cfg.n_ctx);
        dbg_step("chat_generate: forward");
        forward_token(tok, c->n_past, need);
        dbg_step("chat_generate: forward done");
        idvec_push(&c->hist, tok);
        c->n_past++;
        produced++;
        if (!need) {
            if (produced < limit) context_full = 1;
            break;
        }
    }

    /* Keringkan pipeline dulu agar urutan cetak tidak tertukar dengan
     * penanda penutup think di bawah. */
    if (pipe) qc_pipe_close(pipe);

    /* Generasi berhenti sebelum </think>: blok think tetap ditutup
     * secara tampilan agar tidak menggantung tanpa penanda akhir. */
    if (g_think_open) think_close_display(0);

    double t1 = now_sec();
    chat_finish_turn();
    if (!g_token_cb) {
        fputc('\n', stdout);
        fflush(stdout);
    }

    if (context_full)
        engine_logf("qnm_chat: batas konteks %d tercapai; "
                    "jawaban dihentikan.\n", g_cfg.n_ctx);

    print_gen_stats(produced, t1 - t0, verbose, stopped, context_full,
                    max_new, c->n_past);

    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->tokens = produced;
        stats->seconds = t1 - t0;
        stats->tokens_per_second = t1 > t0 ? (double)produced / (t1 - t0) : 0.0;
        stats->stop_reason = cancelled ? QNM_STOP_CANCEL
                           : stopped ? QNM_STOP_EOS
                           : context_full ? QNM_STOP_CONTEXT
                           : QNM_STOP_LIMIT;
        stats->n_past = c->n_past;
        stats->context_size = g_cfg.n_ctx;
    }
}

/* ========================================================================
 *  CLI
 * ======================================================================== */
typedef struct {
    const char *model_path;
    const char *prompt;
    const char *system;
    int   max_new;
    int   ctx;
    int   threads;
    int   top_k;
    int   rep_window;
    int   seed;
    AttentionMode attention;
    float temp;
    float top_p;
    float rep_penalty;
    const char *embed_file;    /* --embed-file: batch embedding */
    const char *embed_text;    /* --text: satu teks untuk --embed */
    const char *embed_prefix;  /* --prefix: query: / passage: */
    const char *token_ids;     /* --tokens: ids token dari tokenizer HF */
    int   embed_mode;          /* --embed */
    int   verbose;
    int   stream;              /* --stream: stdout langsung per token */
    int   has_prompt;
} Args;

static void usage(FILE *f, const char *prog) {
    fprintf(f,
"qnm_chat %s - chat Gemma-1/CodeGemma/Gemma-2/Gemma-3/Gemma-4/Llama-3/Qwen2.5/MiniCPM5-MoE/Qwen4-MoE murni C dari berkas .qnm (CPU)\n"
"\n"
"Pemakaian:\n"
"  %s <model.qnm | direktori> [opsi]\n"
"\n"
"Mode:\n"
"  (tanpa -p)              mode chat interaktif\n"
"  -p, --prompt TEKS       jawab satu pertanyaan lalu keluar\n"
"\n"
"Sampling:\n"
"  -n, --max-new N         maksimum token jawaban (default 32000;\n"
"                          tetap dibatasi oleh konteks model)\n"
"  -t, --temp F            temperatur; 0 = greedy (default 0.7)\n"
"  --top-k N               top-k (default 0 = tanpa batas praktis)\n"
"  --top-p F               nucleus (default 0.90)\n"
"  --rep-penalty F         repetition penalty sampler (default 1.0)\n"
"  --rep-window N          jendela repetition penalty (default 256)\n"
"  --seed N                seed RNG (default 42; 0 = acak)\n"
"\n"
"Lainnya:\n"
"  -s, --system TEKS       system prompt (default: Bahasa Indonesia)\n"
"  --ctx N                 ukuran konteks (default 4096)\n"
"  --threads N             jumlah thread matriks (default otomatis)\n"
"  --attention MODE        dr9 (default Gemma) atau softmax (otomatis untuk Llama)\n"
"  --embed                 mode embedding (model .qnm bertipe encoder/E5)\n"
"  --text TEKS             teks yang di-embedding (dengan --embed)\n"
"  --prefix TEKS           awalan, mis. 'query: ' atau 'passage: '\n"
"  --embed-file FILE       batch: tiap baris 'prefix<TAB>teks'\n"
"  --tokens ID,...         gunakan id token dari tokenizer HF (E5)\n"
"  --stream                flush stdout setiap token (untuk streaming UI)\n"
"  -v, --verbose           info tambahan ke stderr\n"
"  -h, --help              bantuan ini\n"
"\n"
"Lingkungan:\n"
"  QNM_CHAT_EXACT=1        dot Q4M x FP32 presisi penuh (lebih lambat)\n"
"  QNM_CHAT_ACT=q8         aktivasi Q8 (kernel batch per blok; default Q16)\n"
"  QNM_CHAT_AFFINITY=0     matikan pin thread pool (default aktif)\n"
"  QNM_CHAT_PRIORITY=high  (Windows) prioritas proses HIGH\n"
"  QNM_CHAT_NO_POPULATE=1  matikan prefault mmap (Linux; model > RAM)\n"
"  QNM_CHAT_POLL=N         level spin thread pool 0..100 (default 50)\n"
"  QNM_CHAT_RESIDENT_CAP_MB N  cap working set (MiB; default tanpa cap)\n"
"  QNM_CHAT_NO_RESIDENT_CAP=1  tanpa cap working set (default)\n"
"\n"
"Contoh:\n"
"  %s /home/witi/data/gemma3-4b-it-text-q4m/model.qnm\n"
"  %s /home/witi/data/gemma3-4b-it-text-q4m -p \"Jelaskan fotosintesis singkat.\"\n"
"  %s /home/witi/data/gemma3-4b-it-text-q4m -p \"Halo\" -t 0.7 --top-p 0.9\n",
    QNM_CHAT_VERSION, prog, prog, prog, prog);
}

static const char *arg_value(int argc, char **argv, int *i,
                             const char *opt, const char *prog) {
    if (*i + 1 >= argc) {
        fprintf(stderr, "qnm_chat: opsi '%s' butuh nilai\n", opt);
        usage(stderr, prog);
        exit(1);
    }
    return argv[++(*i)];
}

static void args_parse(int argc, char **argv, Args *a) {
    memset(a, 0, sizeof(*a));
    a->max_new = 32000;
    a->ctx = 4096;
    a->threads = 0;
    a->top_k = 0;
    a->top_p = 0.90f;
    a->temp = 0.70f;
    a->rep_penalty = 1.0f;
    a->rep_window = 256;
    a->seed = 42;
    a->attention = ATTN_DR9;
    a->system = "Selalu jawab dan berikan respons dalam Bahasa Indonesia.";

    if (argc < 2) { usage(stderr, argv[0]); exit(1); }
    if (!strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
        usage(stdout, argv[0]);
        exit(0);
    }
    if (argv[1][0] == '-') {
        fprintf(stderr, "qnm_chat: argumen pertama harus berkas .qnm "
                        "atau direktori model\n");
        usage(stderr, argv[0]);
        exit(1);
    }
    a->model_path = argv[1];

    for (int i = 2; i < argc; i++) {
        const char *o = argv[i];
        if (!strcmp(o, "-h") || !strcmp(o, "--help")) {
            usage(stdout, argv[0]);
            exit(0);
        } else if (!strcmp(o, "-p") || !strcmp(o, "--prompt")) {
            a->prompt = arg_value(argc, argv, &i, o, argv[0]);
            a->has_prompt = 1;
        } else if (!strcmp(o, "-s") || !strcmp(o, "--system")) {
            a->system = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "-n") || !strcmp(o, "--max-new")) {
            a->max_new = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "-t") || !strcmp(o, "--temp")) {
            a->temp = (float)atof(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--top-k")) {
            a->top_k = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--top-p")) {
            a->top_p = (float)atof(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--rep-penalty")) {
            a->rep_penalty = (float)atof(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--rep-window")) {
            a->rep_window = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--seed")) {
            a->seed = (int)strtol(arg_value(argc, argv, &i, o, argv[0]), NULL, 10);
        } else if (!strcmp(o, "--attention")) {
            const char *v = arg_value(argc, argv, &i, o, argv[0]);
            if (!strcmp(v, "dr9"))
                a->attention = ATTN_DR9;
            else if (!strcmp(v, "softmax"))
                a->attention = ATTN_SOFTMAX;
            else {
                fprintf(stderr,
                    "qnm_chat: mode attention tidak dikenal '%s'\n"
                    "  pilih: dr9, softmax\n", v);
                exit(1);
            }
        } else if (!strcmp(o, "--ctx")) {
            a->ctx = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--threads")) {
            a->threads = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--embed")) {
            a->embed_mode = 1;
        } else if (!strcmp(o, "--text")) {
            a->embed_text = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "--prefix")) {
            a->embed_prefix = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "--embed-file")) {
            a->embed_file = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "--tokens")) {
            a->token_ids = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "-v") || !strcmp(o, "--verbose")) {
            a->verbose = 1;
        } else if (!strcmp(o, "--stream")) {
            a->stream = 1;
        } else {
            fprintf(stderr, "qnm_chat: opsi tidak dikenal '%s'\n", o);
            usage(stderr, argv[0]);
            exit(1);
        }
    }

    if (a->max_new < 0) a->max_new = 0;
    if (a->temp < 0.0f) a->temp = 0.0f;
    if (a->top_p < 0.0f) a->top_p = 0.0f;
    if (a->top_p > 1.0f) a->top_p = 1.0f;
    if (a->rep_penalty < 1.0f) a->rep_penalty = 1.0f;
    if (a->threads < 0) a->threads = 0;
    if (a->threads > MAX_THREADS) a->threads = MAX_THREADS;
}

static void set_default_threads(int user_threads) {
    if (user_threads > 0) {
        g_nthreads = user_threads;
        return;
    }
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    long n = (long)si.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (n < 1) n = 1;
    /* Terukur di i5-1235U (2P+8E): decode model ~2B INT4 jenuh di
     * bandwidth baca memori mulai ~8 thread; lebih dari itu (termasuk
     * semua logical core) tidak menambah dan justru turun sedikit
     * karena E-core/HT berebut daya. Desktop besar: pakai --threads. */
    if (n > 8) n = 8;
    g_nthreads = (int)n;
}

static void print_info(const Args *a) {
    int nspec = 0;
    for (int i = 0; i < g_n_pieces; i++) if (g_is_special[i]) nspec++;

    char batas[64];
    if (a->max_new > 0)
        snprintf(batas, sizeof(batas), "%d token", a->max_new);
    else
        snprintf(batas, sizeof(batas), "tanpa batas (EOS/konteks)");

    int n_qnm_t = 0, n_fp4_t = 0, n_other_t = 0;
    for (int i = 0; i < g_ntensors; i++) {
        if (g_tensors[i].mode == T_QNM) n_qnm_t++;
        else if (g_tensors[i].mode == T_FP4_SPLIT2) n_fp4_t++;
        else n_other_t++;
    }
    (void)n_qnm_t; (void)n_fp4_t; (void)n_other_t;

    char sliding[64];
    if (g_cfg.has_layer_types)
        snprintf(sliding, sizeof(sliding), "%d (layer_types)",
                 g_cfg.sliding_window);
    else if (g_qwen2 && !g_cfg.use_sliding_window)
        snprintf(sliding, sizeof(sliding), "nonaktif (full)");
    else
        snprintf(sliding, sizeof(sliding), "%d/%d",
                 g_cfg.sliding_window, g_cfg.sliding_pattern);

    fprintf(stderr,
        "qnm_chat %s - %s CPU-only\n"
        "  model   : %s\n"
        "  layer   : %d, hidden %d, head %d/%d, head_dim %d, ff %d\n"
        "  vocab   : %d, ctx %d, sliding %s, eps %.1e\n"
        "  rope    : full %.0f (linear /%.0f), local %.0f, attn_scale %.6f\n"
        "  attention: %s\n"
        "  compute : Q4M x %s (tensor: %d qnm, %d fp4-split2, %d lainnya)\n"
        "  tokenizer: %d piece, %d special, byte-fallback %s\n"
        "  jawaban : %s\n"
        "  threads : %d, temp %.2f, top-k %d, top-p %.2f, rep %.2f\n",
        QNM_CHAT_VERSION,
        g_llama ? "Llama-3" : g_qwen2 ? "Qwen2.5" : g_qwen4 ? "Qwen4-MoE" : g_minicpm5 ? "MiniCPM5-MoE" : g_gemma4 ? "Gemma-4"
                : g_gemma1 ? "Gemma-1/CodeGemma"
                 : "Gemma-2/Gemma-3",
        a->model_path,
        g_cfg.n_layer, g_cfg.n_embd, g_cfg.n_head, g_cfg.n_kv,
        g_cfg.head_dim, g_cfg.n_ff,
        g_cfg.n_vocab, g_cfg.n_ctx, sliding, g_cfg.eps,
        g_cfg.rope_theta, g_cfg.rope_linear ? (double)g_cfg.rope_factor : 1.0,
        g_cfg.rope_local, g_cfg.attn_scale,
        attention_name(a->attention),
        g_exact_mode ? "FP32 (exact)" : (g_act_q8 ? "Q8 integer" : "Q16 integer"),
        n_qnm_t, n_fp4_t, n_other_t,
        g_n_pieces, nspec, g_byte_id[0] >= 0 ? "ada" : "tidak",
        batas,
        g_nthreads, g_sampler.temp, g_sampler.top_k,
        g_sampler.top_p, g_sampler.rep_penalty);
}

/* Baca seluruh berkas teks (dibatasi maks byte; byte NUL diganti spasi).
 * NULL bila gagal; *truncated diisi 1 bila isi melebihi maks. */
static char *read_text_file(const char *path, size_t maks, int *truncated) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz_long = ftell(f);
    if (sz_long < 0) { fclose(f); return NULL; }
    size_t sz = (size_t)sz_long;
    *truncated = 0;
    if (sz > maks) { sz = maks; *truncated = 1; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = xmalloc(sz + 1);
    size_t got = sz ? fread(buf, 1, sz, f) : 0;
    fclose(f);
    if (got != sz) { free(buf); return NULL; }
    for (size_t i = 0; i < sz; i++)
        if (buf[i] == '\0') buf[i] = ' ';
    buf[sz] = 0;
    return buf;
}

static int handle_command(const char *line) {
    if (!strcmp(line, "/quit") || !strcmp(line, "/exit") ||
        !strcmp(line, "/keluar")) {
        return 1;
    }
    if (!strcmp(line, "/help") || !strcmp(line, "/bantuan")) {
        printf("Perintah: /reset, /system TEKS, /read PATH, /save PATH, "
               "/temp F, /topk N, /topp F, /penalty F, /help, /quit\n");
        fflush(stdout);
        return 0;
    }
    if (!strcmp(line, "/reset") || !strcmp(line, "/new")) {
        chat_reset();
        printf("Percakapan direset.\n");
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/system ", 8)) {
        free(g_system);
        const char *s = line + 8;
        while (*s == ' ') s++;
        g_system = *s ? xstrdup(s) : NULL;
        chat_reset();
        printf("System prompt diperbarui; percakapan direset.\n");
        fflush(stdout);
        return 0;
    }
    if (!strcmp(line, "/system")) {
        free(g_system);
        g_system = NULL;
        chat_reset();
        printf("System prompt dihapus; percakapan direset.\n");
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/temp ", 6)) {
        g_sampler.temp = (float)atof(line + 6);
        if (g_sampler.temp < 0.0f) g_sampler.temp = 0.0f;
        printf("temp = %.3f\n", g_sampler.temp);
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/topk ", 6)) {
        g_sampler.top_k = atoi(line + 6);
        printf("top-k = %d\n", g_sampler.top_k);
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/topp ", 6)) {
        g_sampler.top_p = (float)atof(line + 6);
        if (g_sampler.top_p < 0.0f) g_sampler.top_p = 0.0f;
        if (g_sampler.top_p > 1.0f) g_sampler.top_p = 1.0f;
        printf("top-p = %.3f\n", g_sampler.top_p);
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/penalty ", 9)) {
        g_sampler.rep_penalty = (float)atof(line + 9);
        if (g_sampler.rep_penalty < 1.0f) g_sampler.rep_penalty = 1.0f;
        printf("repetition penalty = %.3f\n", g_sampler.rep_penalty);
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/read ", 6) || !strcmp(line, "/read")) {
        const char *path = line + 5;
        while (*path == ' ') path++;
        size_t plen = strlen(path);
        while (plen > 0 && isspace((unsigned char)path[plen - 1])) plen--;
        if (plen == 0) {
            printf("Pakai: /read <path>  (isi berkas dimuat sebagai konteks)\n");
            fflush(stdout);
            return 0;
        }
        char *pathbuf = xmalloc(plen + 1);
        memcpy(pathbuf, path, plen);
        pathbuf[plen] = 0;
        int truncated = 0;
        char *content = read_text_file(pathbuf, 1u << 20, &truncated);
        if (!content) {
            printf("Gagal membaca '%s'.\n", pathbuf);
            free(pathbuf);
            fflush(stdout);
            return 0;
        }
        free(g_pending_ctx);
        free(g_pending_ctx_name);
        g_pending_ctx = content;
        g_pending_ctx_name = pathbuf;
        printf("Berkas '%s' dimuat (%zu byte%s) sebagai konteks; "
               "ketik pertanyaan berikutnya.\n",
               pathbuf, strlen(content), truncated ? ", terpotong di 1MB" : "");
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/save ", 6) || !strcmp(line, "/save")) {
        const char *path = line + 5;
        while (*path == ' ') path++;
        size_t plen = strlen(path);
        while (plen > 0 && isspace((unsigned char)path[plen - 1])) plen--;
        if (plen == 0) {
            printf("Pakai: /save <path>  (transkrip ditulis ke berkas)\n");
            fflush(stdout);
            return 0;
        }
        char *pathbuf = xmalloc(plen + 1);
        memcpy(pathbuf, path, plen);
        pathbuf[plen] = 0;
        FILE *f = fopen(pathbuf, "wb");
        if (!f) {
            printf("Gagal menulis '%s'.\n", pathbuf);
            free(pathbuf);
            fflush(stdout);
            return 0;
        }
        if (g_transcript.n) fwrite(g_transcript.s, 1, g_transcript.n, f);
        fclose(f);
        printf("Transkrip (%zu byte) ditulis ke '%s'.\n",
               g_transcript.n, pathbuf);
        free(pathbuf);
        fflush(stdout);
        return 0;
    }
    printf("Perintah tidak dikenal. Ketik /help.\n");
    fflush(stdout);
    return 0;
}


/* Hangatkan model diam-diam: satu token dummy (token 0, posisi 0)
 * tanpa tampilan apa pun ke pengguna. Ini memanaskan page cache
 * bobot yang akan disentuh forward pertama (termasuk lm_head),
 * membangunkan thread pool, dan menaikkan frekuensi CPU, sehingga
 * token pertama pengguna tidak membayar biaya dingin itu.
 * Token dummy ini ditimpa oleh token asli pertama pada posisi 0
 * (chat_reset setelahnya), jadi tidak mengubah jawaban.
 * Nonaktifkan dengan QNM_CHAT_NO_WARMUP=1. */
static void model_warmup(int verbose) {
    forward_token(0, 0, 1);
    if (verbose) engine_logf("[warmup] 1 token dummy selesai\n");
}

static void do_oneshot(const Args *a) {
    if (!a->has_prompt) fatal("mode one-shot membutuhkan --prompt");
    if (!chat_append_user(a->prompt, a->max_new, a->verbose))
        exit(1);
    printf("AI: ");
    fflush(stdout);
    chat_generate(a->max_new, a->verbose, NULL);
}

static void do_interactive(const Args *a) {
    int tty = isatty(STDIN_FILENO);
    sb_init(&g_transcript);
    g_emit_capture = &g_transcript;

    if (tty) {
        fprintf(stderr, "Ketik /help untuk bantuan, /quit untuk keluar.\n");
    }

    char *line = NULL;
    size_t cap = 0;
    for (;;) {
        if (tty) {
            printf("Pengguna: ");
            fflush(stdout);
        }
#ifdef _WIN32
        ssize_t n = witi_getline(&line, &cap, stdin);
#else
        ssize_t n = getline(&line, &cap, stdin);
#endif
        if (n < 0) break;
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r'))
            line[--n] = 0;

        /* Perintah /... dikenali juga dari pipe/file, bukan hanya TTY:
         * kalau tidak, "/quit" dari skrip malah dikirim ke model. */
        if (n > 0 && line[0] == '/') {
            if (handle_command(line)) break;
            continue;
        }
        if (n == 0) continue;

        /* Suntikkan konteks berkas dari /read ke pesan ini. */
        StrBuf combined;
        sb_init(&combined);
        const char *send_line = line;
        if (g_pending_ctx) {
            sb_append(&combined, "Berikut isi berkas ");
            sb_append(&combined, g_pending_ctx_name ? g_pending_ctx_name : "");
            sb_append(&combined, ":\n\n");
            sb_append(&combined, g_pending_ctx);
            sb_append(&combined, "\n\nPertanyaan:\n");
            sb_append(&combined, line);
            send_line = combined.s ? combined.s : line;
        }

        sb_append(&g_transcript, "Pengguna: ");
        sb_append(&g_transcript, line);
        sb_append(&g_transcript, "\n");
        if (g_pending_ctx && g_pending_ctx_name) {
            sb_append(&g_transcript, "[konteks berkas: ");
            sb_append(&g_transcript, g_pending_ctx_name);
            sb_append(&g_transcript, "]\n");
        }

        int appended = chat_append_user(send_line, a->max_new, a->verbose);
        sb_free(&combined);
        free(g_pending_ctx);
        g_pending_ctx = NULL;
        free(g_pending_ctx_name);
        g_pending_ctx_name = NULL;
        if (!appended)
            continue;

        printf("AI: ");
        sb_append(&g_transcript, "AI: ");
        fflush(stdout);
        chat_generate(a->max_new, a->verbose, NULL);
        sb_append(&g_transcript, "\n\n");
    }
    g_emit_capture = NULL;
    sb_free(&g_transcript);
    free(line);
    if (tty && !feof(stdin)) fputc('\n', stderr);
}

/* Terima berkas .qnm langsung atau direktori yang berisi model.qnm. */
static char *resolve_model_path(const char *arg) {
#ifdef _WIN32
    DWORD attr = GetFileAttributesA(arg);
    if (attr == INVALID_FILE_ATTRIBUTES)
        fatal("tidak bisa membuka '%s' (Win32 error %lu)",
              arg, (unsigned long)GetLastError());

    if (attr & FILE_ATTRIBUTE_DIRECTORY) {
        char path[PATH_MAX];
        snprintf(path, sizeof(path), "%s\\model.qnm", arg);
        DWORD pattr = GetFileAttributesA(path);
        if (pattr == INVALID_FILE_ATTRIBUTES || (pattr & FILE_ATTRIBUTE_DIRECTORY))
            fatal("tidak ada model.qnm di direktori '%s'", arg);
        return xstrdup(path);
    }
    return xstrdup(arg);
#else
    struct stat st;
    if (stat(arg, &st) != 0)
        fatal("tidak bisa membuka '%s': %s", arg, strerror(errno));

    if (S_ISREG(st.st_mode))
        return xstrdup(arg);

    if (S_ISDIR(st.st_mode)) {
        char path[PATH_MAX];
        snprintf(path, sizeof(path), "%s/model.qnm", arg);
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode))
            fatal("tidak ada model.qnm di direktori '%s'", arg);
        return xstrdup(path);
    }

    fatal("'%s' bukan berkas .qnm atau direktori model", arg);
    return NULL;
#endif
}

/* ========================================================================
 *  EMBEDDING E5 DI RUNTIME Q4M
 *  ======================================================================== */
static const float *e5_f32(const char *name, uint32_t need) {
    Tensor *t = find_tensor(name);
    if (!t || strcmp(t->dtype, "F32") || t->n_elems < need)
        fatal("tensor F32 '%s' tidak ditemukan di model E5 .qnm", name);
    return (const float *)tensor_data(t);
}

static void e5_row(const Tensor *t, uint64_t row, uint32_t ncol, float *out) {
    if (t->mode == T_RAW) {
        memcpy(out, tensor_data(t) + (size_t)row * ncol * sizeof(float),
               (size_t)ncol * sizeof(float));
        return;
    }
    if (t->mode == T_FP4_SPLIT2 || t->mode == T_FP8_SPLIT2 || t->mode == T_SPLIT4) {
        tensor_row_f32(t, (uint32_t)row, ncol, out);
        return;
    }
    if (t->mode != T_QNM || t->bits != 4 || t->blok != 32 ||
        t->block_bytes != 18)
        fatal("tensor '%s' bukan Q4M blok-32", t->name);
    uint64_t b0 = row * (uint64_t)ncol / (uint64_t)t->blok;
    const uint8_t *base = tensor_data(t) + b0 * (uint64_t)t->block_bytes;
    uint32_t nb = ncol / (uint32_t)t->blok;
    for (uint32_t b = 0; b < nb; b++)
        qnm_deq_q4_block(base + (size_t)b * t->block_bytes, out + b * t->blok);
}

static void e5_ln(const float *x, const float *w, const float *b,
                  float *out, int n, float eps) {
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= (float)n;
    for (int i = 0; i < n; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= (float)n;
    float inv = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < n; i++)
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

static void e5_linear(const Tensor *w, const float *b, const float *x,
                      float *y, uint32_t rows, uint32_t ncol) {
    matvec(w, x, y, rows, ncol);
    if (b) for (uint32_t i = 0; i < rows; i++) y[i] += b[i];
}

static void e5_forward(const char *prefix, const char *text,
                       const char *tokens_csv, float *out, int *outn) {
    const int H = g_cfg.n_embd;
    const int HD = g_cfg.head_dim;
    const int NH = g_cfg.n_head;
    const int FF = g_cfg.n_ff;
    const int N = g_cfg.n_ctx;

    IdVec ids;
    idvec_init(&ids);
    if (tokens_csv && *tokens_csv) {
        /* Tokenizer HF sudah menyertakan <s>/<s>, pakai apa adanya. */
        const char *p = tokens_csv;
        while (*p) {
            while (*p == ' ' || *p == ',') p++;
            if (!*p) break;
            char *end = NULL;
            long id = strtol(p, &end, 10);
            if (end == p) break;
            if (id >= 0 && id < g_cfg.n_vocab) idvec_push(&ids, (int)id);
            p = end;
        }
    } else {
        idvec_push(&ids, g_cfg.bos);
        if (prefix && *prefix) tokenize_text(prefix, strlen(prefix), &ids);
        if (text && *text) tokenize_text(text, strlen(text), &ids);
        idvec_push(&ids, g_cfg.eos[0]);
    }
    if ((int)ids.n > N) ids.n = (size_t)N;
    int T = (int)ids.n;

    float *h  = xmalloc((size_t)T * H * sizeof(float));
    float *q  = xmalloc((size_t)T * H * sizeof(float));
    float *k  = xmalloc((size_t)T * H * sizeof(float));
    float *v  = xmalloc((size_t)T * H * sizeof(float));
    float *ln = xmalloc((size_t)H * sizeof(float));
    float *tmp = xmalloc((size_t)(FF > H ? FF : H) * sizeof(float));
    float *ctx = xmalloc((size_t)H * sizeof(float));

    Tensor *te = require_tensor("embeddings.token");
    Tensor *pe = require_tensor("embeddings.position");
    const float *enw = e5_f32("embeddings.norm.w", H);
    const float *enb = e5_f32("embeddings.norm.b", H);
    const float *ett = e5_f32("embeddings.token_type", H);

    for (int t = 0; t < T; t++) {
        e5_row(te, (uint64_t)ids.v[t], (uint32_t)H, h + (size_t)t * H);
        float pos[4096];
        e5_row(pe, (uint64_t)t, (uint32_t)H, pos);
        for (int j = 0; j < H; j++) h[(size_t)t * H + j] += pos[j] + ett[j];
        e5_ln(h + (size_t)t * H, enw, enb, h + (size_t)t * H, H, 1e-12f);
    }

    for (int l = 0; l < g_cfg.n_layer; l++) {
        char nm[128];
        Tensor *wq, *wk, *wv, *wo, *wu, *wd;
        const float *bq, *bk, *bv, *bo, *bu, *bd;
        const float *ln1w, *ln1b, *ln2w, *ln2b;

#define LT(field, name) snprintf(nm, sizeof(nm), "L%d." name, l)
        LT(0, "q.w"); wq = require_tensor(nm);
        LT(0, "q.b"); bq = e5_f32(nm, H);
        LT(0, "k.w"); wk = require_tensor(nm);
        LT(0, "k.b"); bk = e5_f32(nm, H);
        LT(0, "v.w"); wv = require_tensor(nm);
        LT(0, "v.b"); bv = e5_f32(nm, H);
        LT(0, "o.w"); wo = require_tensor(nm);
        LT(0, "o.b"); bo = e5_f32(nm, H);
        LT(0, "ln1.w"); ln1w = e5_f32(nm, H);
        LT(0, "ln1.b"); ln1b = e5_f32(nm, H);
        LT(0, "ln2.w"); ln2w = e5_f32(nm, H);
        LT(0, "ln2.b"); ln2b = e5_f32(nm, H);
        LT(0, "up.w"); wu = require_tensor(nm);
        LT(0, "up.b"); bu = e5_f32(nm, FF);
        LT(0, "down.w"); wd = require_tensor(nm);
        LT(0, "down.b"); bd = e5_f32(nm, H);
#undef LT

        /* BERT/E5: attention menerima hidden state langsung (tanpa pre-LN). */
        for (int t = 0; t < T; t++) {
            const float *xt = h + (size_t)t * H;
            e5_linear(wq, bq, xt, q + (size_t)t * H, H, H);
            e5_linear(wk, bk, xt, k + (size_t)t * H, H, H);
            e5_linear(wv, bv, xt, v + (size_t)t * H, H, H);
        }

        /* Attention penuh (bidirectional) dengan softmax per head. */
        for (int t = 0; t < T; t++) {
            for (int head = 0; head < NH; head++) {
                int off = head * HD;
                float mx = -1e30f;
                float *sc = xmalloc((size_t)T * sizeof(float));
                for (int s = 0; s < T; s++) {
                    float dot = 0.0f;
                    const float *qt = q + (size_t)t * H + off;
                    const float *ks = k + (size_t)s * H + off;
                    for (int j = 0; j < HD; j++) dot += qt[j] * ks[j];
                    sc[s] = dot * g_cfg.attn_scale;
                    if (sc[s] > mx) mx = sc[s];
                }
                float sum = 0.0f;
                for (int s = 0; s < T; s++) {
                    sc[s] = expf(sc[s] - mx);
                    sum += sc[s];
                }
                for (int s = 0; s < T; s++) sc[s] /= sum;
                for (int j = 0; j < HD; j++) {
                    float acc = 0.0f;
                    for (int s = 0; s < T; s++)
                        acc += sc[s] * v[(size_t)s * H + off + j];
                    ctx[off + j] = acc;
                }
                free(sc);
            }
            float *ht = h + (size_t)t * H;
            e5_linear(wo, bo, ctx, tmp, H, H);
            for (int j = 0; j < H; j++) ht[j] += tmp[j];
            /* Post-LN: LayerNorm setelah residual attention. */
            e5_ln(ht, ln1w, ln1b, ln, H, 1e-12f);
            memcpy(ht, ln, (size_t)H * sizeof(float));
        }

        /* Feed-forward dengan post-LN setelah residual. */
        for (int t = 0; t < T; t++) {
            float *ht = h + (size_t)t * H;
            e5_linear(wu, bu, ht, tmp, FF, H);
            for (int j = 0; j < FF; j++) tmp[j] = qnm_gelu_tanh(tmp[j]);
            e5_linear(wd, bd, tmp, ctx, H, FF);
            for (int j = 0; j < H; j++) ht[j] += ctx[j];
            e5_ln(ht, ln2w, ln2b, ln, H, 1e-12f);
            memcpy(ht, ln, (size_t)H * sizeof(float));
        }
    }

    /* Mean pooling + normalisasi ( SentenceTransformer normalize_embeddings ). */
    for (int j = 0; j < H; j++) {
        float s = 0.0f;
        for (int t = 0; t < T; t++) s += h[(size_t)t * H + j];
        out[j] = s / (float)T;
    }
    float norm = 0.0f;
    for (int j = 0; j < H; j++) norm += out[j] * out[j];
    norm = sqrtf(norm);
    if (norm > 1e-8f) for (int j = 0; j < H; j++) out[j] /= norm;

    idvec_free(&ids);
    free(h); free(q); free(k); free(v); free(ln); free(tmp); free(ctx);
    *outn = H;
}

static void e5_print_vec(const float *v, int n) {
    putchar('[');
    for (int i = 0; i < n; i++) {
        if (i) putchar(',');
        printf("%.7g", v[i]);
    }
    printf("]\n");
}

static int e5_embed_run(const Args *a) {
    if (!g_e5)
        fatal("model '%s' bukan encoder E5 .qnm", a->model_path);
    float *out = xmalloc((size_t)g_cfg.n_embd * sizeof(float));
    int n = 0;

    if (a->embed_file) {
        FILE *f = fopen(a->embed_file, "rb");
        if (!f) fatal("gagal membuka --embed-file '%s'", a->embed_file);
        char *line = NULL;
        size_t cap = 0;
        ssize_t len;
#ifdef _WIN32
        while ((len = witi_getline(&line, &cap, f)) >= 0) {
#else
        while ((len = getline(&line, &cap, f)) >= 0) {
#endif
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r'))
                line[--len] = '\0';
            if (!len) continue;
            char *t1 = strchr(line, '\t');
            char *t2 = t1 ? strchr(t1 + 1, '\t') : NULL;
            const char *prefix = a->embed_prefix ? a->embed_prefix : "";
            const char *tokens = a->token_ids;
            const char *text = line;
            if (t2) {
                *t1 = '\0'; *t2 = '\0';
                prefix = line; tokens = t1 + 1; text = t2 + 1;
            } else if (t1) {
                *t1 = '\0';
                prefix = line; text = t1 + 1;
            }
            e5_forward(prefix, text, tokens, out, &n);
            e5_print_vec(out, n);
        }
        free(line);
        fclose(f);
    } else {
        e5_forward(a->embed_prefix ? a->embed_prefix : "",
                   a->embed_text ? a->embed_text : "",
                   a->token_ids, out, &n);
        e5_print_vec(out, n);
    }
    free(out);
    return 0;
}

/* ========================================================================
 *  API DLL - dipakai WinUI 3 melalui P/Invoke
 * ======================================================================== */

static void engine_copy_err(char *err, int err_cap) {
    if (err && err_cap > 0)
        snprintf(err, (size_t)err_cap, "%s", g_engine_err);
}

static void engine_free_runtime(void) {
    pool_shutdown();

    for (int l = 0; l < g_cfg.n_layer && l < MAX_LAYERS; l++) {
        free(g_layers[l].in_w);
        free(g_layers[l].post_attn_w);
        free(g_layers[l].pre_ff_w);
        free(g_layers[l].post_ff_w);
        free(g_layers[l].q_norm_w);
        free(g_layers[l].k_norm_w);
        free(g_layers[l].q_bias_w);
        free(g_layers[l].k_bias_w);
        free(g_layers[l].v_bias_w);
        free(g_layers[l].router_bias_w);
        free(g_layers[l].exp_gate);
        free(g_layers[l].exp_up);
        free(g_layers[l].exp_down);
        g_layers[l].router_bias_w = NULL;
        g_layers[l].exp_gate = g_layers[l].exp_up = g_layers[l].exp_down = NULL;
        g_layers[l].in_w = g_layers[l].post_attn_w = NULL;
        g_layers[l].pre_ff_w = g_layers[l].post_ff_w = NULL;
        g_layers[l].q_norm_w = g_layers[l].k_norm_w = NULL;
        g_layers[l].q_bias_w = g_layers[l].k_bias_w = g_layers[l].v_bias_w = NULL;
    }
    free(g_final_w);  g_final_w = NULL;
    free(g_emb_row);  g_emb_row = NULL;

    free(g_run.x);        free(g_run.normed);   free(g_run.proj);
    free(g_run.q);        free(g_run.k);        free(g_run.v);
    free(g_run.attn);     free(g_run.ff);       free(g_run.logits);
    free(g_run.scores);   free(g_run.k_cache);  free(g_run.v_cache);
    free(g_run.inv_f);    free(g_run.inv_l);
    free(g_run.rope_cos_f); free(g_run.rope_sin_f);
    free(g_run.rope_cos_l); free(g_run.rope_sin_l);
    memset(&g_run, 0, sizeof(g_run));

    q16_free();
    q2_free();
    q8_free();
    free(g_sample_buf); g_sample_buf = NULL;
    free(g_seen);       g_seen = NULL;

    idvec_free(&g_chat.hist);
    free(g_chat.turn_start);
    g_chat.turn_start = NULL;
    g_chat.n_turn = g_chat.cap_turn = 0;
    g_chat.n_past = 0;

    free(g_system); g_system = NULL;

    free(g_pieces);     g_pieces = NULL;  g_n_pieces = 0;
    free(g_hash);       g_hash = NULL;
    free(g_atomic);     g_atomic = NULL;
    free(g_is_special); g_is_special = NULL;
    free(g_atomic_len); g_atomic_len = NULL;
    free(g_stop_flag);  g_stop_flag = NULL;
    free(g_disallow);   g_disallow = NULL;

    for (int i = 0; i < g_ntensors; i++) {
        free(g_tensors[i].dr9_chunks);
        free(g_tensors[i].dr9_row_c0);
        free(g_tensors[i].dr9_row_q2);
        g_tensors[i].dr9_chunks = NULL;
        g_tensors[i].dr9_row_c0 = NULL;
        g_tensors[i].dr9_row_q2 = NULL;
    }
    g_ntensors = 0;

    qnm_mmap_tutup(&g_model.mm);
    memset(&g_model, 0, sizeof(g_model));

    g_token_cb = NULL;
    g_token_ud = NULL;
    g_engine_ready = 0;
}

int QNM_CALL qnm_engine_init(const qnm_engine_options *o,
                             char *err, int err_cap) {
    if (!o || !o->model_path || !*o->model_path) {
        engine_set_err("model_path wajib diisi");
        engine_copy_err(err, err_cap);
        return -1;
    }
    if (g_engine_ready) {
        engine_set_err("engine sudah diinisialisasi");
        engine_copy_err(err, err_cap);
        return -1;
    }

    g_engine_err[0] = 0;
    g_engine_info[0] = 0;
    g_token_cb = NULL;
    g_token_ud = NULL;
    g_cancel_req = 0;
    g_engine_guard = 1;

    if (setjmp(g_engine_jmp) != 0) {
        g_engine_guard = 0;
        engine_free_runtime();
        engine_copy_err(err, err_cap);
        return -1;
    }

    set_default_threads(o->threads > MAX_THREADS ? MAX_THREADS : o->threads);
    pool_init(g_nthreads);

    /* Terima direktori berisi model.qnm seperti CLI (dulu hanya berkas). */
    char *resolved_path = resolve_model_path(o->model_path);
    model_load(resolved_path);
    free(resolved_path);
    config_load((const char *)g_model.config, g_model.config_n, o->ctx);
    if (g_llama || g_qwen2 || g_minicpm5 || g_qwen4) g_attention_mode = ATTN_SOFTMAX;
    qnm_gelu_init();
    tokenizer_load_any(g_model.tok_kv, g_model.tok_kv_n);
    weights_load();
    run_init();

    g_sampler.temp = o->temp;
    g_sampler.top_k = o->top_k;
    g_sampler.top_p = o->top_p;
    g_sampler.rep_penalty = o->rep_penalty;
    g_sampler.rep_window = o->rep_window;
    {
        unsigned int seed = o->seed ? o->seed : (unsigned int)time(NULL);
        sampler_init((int)seed);
        attention_rng_init((int)seed);
    }

    g_exact_mode = o->exact ? 1 : 0;
    g_act_q8 = o->act_q8 ? 1 : 0;
    g_system = (o->system && *o->system) ? xstrdup(o->system) : NULL;
    chat_reset();

    snprintf(g_engine_info, sizeof(g_engine_info),
             "layers=%d dim=%d heads=%d kv=%d vocab=%d ctx=%d threads=%d",
             g_cfg.n_layer, g_cfg.n_embd, g_cfg.n_head, g_cfg.n_kv,
             g_cfg.n_vocab, g_cfg.n_ctx, g_nthreads);

    g_engine_ready = 1;
    g_engine_guard = 0;
    engine_copy_err(err, err_cap);
    return 0;
}

void QNM_CALL qnm_engine_shutdown(void) {
    if (!g_engine_ready && !g_model.mm.ok) return;
    g_cancel_req = 1;
    engine_free_runtime();
}

int QNM_CALL qnm_engine_generate(const char *prompt_utf8, int max_new,
                                 qnm_token_cb on_token, void *user,
                                 qnm_engine_stats *stats,
                                 char *err, int err_cap) {
    if (!g_engine_ready) {
        engine_set_err("engine belum diinisialisasi");
        engine_copy_err(err, err_cap);
        return -1;
    }
    if (!prompt_utf8) {
        engine_set_err("prompt tidak boleh NULL");
        engine_copy_err(err, err_cap);
        return -1;
    }
    if (stats) memset(stats, 0, sizeof(*stats));

    g_engine_err[0] = 0;
    g_token_cb = on_token;
    g_token_ud = user;
    g_cancel_req = 0;
    g_engine_guard = 1;

    if (setjmp(g_engine_jmp) != 0) {
        g_engine_guard = 0;
        g_token_cb = NULL;
        g_token_ud = NULL;
        if (stats) stats->stop_reason = QNM_STOP_ERROR;
        engine_copy_err(err, err_cap);
        return -1;
    }

    if (!chat_append_user(prompt_utf8, max_new, 0)) {
        g_engine_guard = 0;
        g_token_cb = NULL;
        g_token_ud = NULL;
        engine_set_err("prompt terlalu panjang untuk ukuran konteks");
        if (stats) stats->stop_reason = QNM_STOP_ERROR;
        engine_copy_err(err, err_cap);
        return -1;
    }

    chat_generate(max_new, 0, stats);

    g_engine_guard = 0;
    g_token_cb = NULL;
    g_token_ud = NULL;
    engine_copy_err(err, err_cap);
    return 0;
}

void QNM_CALL qnm_engine_cancel(void) {
    g_cancel_req = 1;
}

void QNM_CALL qnm_engine_reset(void) {
    if (!g_engine_ready) return;
    g_cancel_req = 0;
    chat_reset();
}

int QNM_CALL qnm_engine_set_options(const qnm_engine_options *o,
                                    char *err, int err_cap) {
    if (!g_engine_ready || !o) {
        engine_set_err("engine belum diinisialisasi");
        engine_copy_err(err, err_cap);
        return -1;
    }
    g_sampler.temp = o->temp;
    g_sampler.top_k = o->top_k;
    g_sampler.top_p = o->top_p;
    g_sampler.rep_penalty = o->rep_penalty;
    g_sampler.rep_window = o->rep_window;
    g_exact_mode = o->exact ? 1 : 0;
    g_act_q8 = o->act_q8 ? 1 : 0;
    if (o->system) {
        free(g_system);
        g_system = *o->system ? xstrdup(o->system) : NULL;
    }
    engine_copy_err(err, err_cap);
    return 0;
}

void QNM_CALL qnm_engine_set_log_callback(qnm_log_cb cb, void *user) {
    g_log_cb = cb;
    g_log_ud = user;
}

const char *QNM_CALL qnm_engine_info(void) {
    return g_engine_info;
}

#ifndef QNM_NO_MAIN
/* Keluaran tokenizer sudah UTF-8. Paksa konsol Windows membaca UTF-8 juga,
 * supaya karakter non-ASCII bukan digit tidak berubah jadi mojibake CP437. */
static void setup_console_utf8(void) {
#ifdef _WIN32
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);
#endif
}

int main(int argc, char **argv) {
    setup_console_utf8();
#ifdef _WIN32
    /* QNM_CHAT_PRIORITY=high: naikkan prioritas proses (opsional). */
    {
        const char *pr = getenv("QNM_CHAT_PRIORITY");
        if (pr && !strcmp(pr, "high"))
            SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    }
#endif
    Args args;
    args_parse(argc, argv, &args);
    g_attention_mode = args.attention;
    g_stream = args.stream;

    const char *exact = getenv("QNM_CHAT_EXACT");
    g_exact_mode = exact && *exact && strcmp(exact, "0") != 0;
    const char *act = getenv("QNM_CHAT_ACT");
    g_act_q8 = act && !strcmp(act, "q8");

    char *model_path = resolve_model_path(args.model_path);
    args.model_path = model_path;

    set_default_threads(args.threads);
    pool_init(g_nthreads);

    /* Muat container .qnm lebih dulu: config + tokenizer ada di metadata. */
    model_load(model_path);
    config_load((const char *)g_model.config, g_model.config_n, args.ctx);
    if (g_llama || g_qwen2 || g_minicpm5 || g_qwen4) { g_attention_mode = ATTN_SOFTMAX; args.attention = ATTN_SOFTMAX; }
    qnm_gelu_init();
    tokenizer_load_any(g_model.tok_kv, g_model.tok_kv_n);

    if (g_e5 || args.embed_mode) {
        /* Encoder E5: jalur embedding Q4M, bukan chat Gemma. */
        return e5_embed_run(&args);
    }

    weights_load();
    run_init();

    g_sampler.temp = args.temp;
    g_sampler.top_k = args.top_k;
    g_sampler.top_p = args.top_p;
    g_sampler.rep_penalty = args.rep_penalty;
    g_sampler.rep_window = args.rep_window;
    sampler_init(args.seed);
    attention_rng_init(args.seed);

    g_system = args.system && *args.system ? xstrdup(args.system) : NULL;
    chat_reset();

    if (args.verbose || isatty(STDERR_FILENO)) print_info(&args);

    if (!getenv("QNM_CHAT_NO_WARMUP")) model_warmup(args.verbose);
    if (args.has_prompt) {
        do_oneshot(&args);
    } else {
        do_interactive(&args);
    }

    return 0;
}
#endif /* QNM_NO_MAIN */