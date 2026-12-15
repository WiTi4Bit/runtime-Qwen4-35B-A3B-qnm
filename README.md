# qnm_chat — Pure-C CPU-Only Chat for `.qnm` Models

![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey)

A chat/inference program written in **pure C (no external libraries, no CUDA/GPU)** for `.qnm` model files (the QNM1 container format produced by the Q4M quantization converter). All weights are accessed through *memory mapping* (`mmap` / `MapViewOfFile`), so models larger than RAM can still run.

This runtime is developed by the **Pokdartik Independent AI Research Team**.

## Download the Model

The converted `.qnm` model can be downloaded from Hugging Face:

➡️ **https://huggingface.co/WiTi4Bit/Qwen4-35B-A3B-qnm**

Files in the repository:

| File | Description |
|---|---|
| `model.qnm` | Qwen4-35B-A3B model quantized to Q4M (±29 GiB); a single file already containing the embedded config + tokenizer |

> Please check the model license terms on that Hugging Face repository page before using the file.

Place the file in any folder, e.g.:

```
model/
└── Qwen4-35B-A3B-qnm/
    └── model.qnm
```

## Features

- Pure C11 CPU inference — no library dependencies beyond libc/pthread/libm
- QNM1 container: TLV metadata (embedded config + tokenizer) and a JSON index, tensor payloads 32-byte aligned
- Tokenizer from the embedded QNM KV store (byte-level BPE / SentencePiece); no separate tokenizer file needed
- Supported architectures:
  - Gemma-1 / CodeGemma, Gemma-2, Gemma-3, Gemma-4 (PLE, KV sharing, sliding window, q/k norm)
  - Llama-3.x (llama3 RoPE, GQA, tied lm_head)
  - Qwen2 / Qwen2.5 (including attention biases)
  - MiniCPM5-MoE (gated attention, sigmoid router + shared expert)
  - Qwen4-MoE (hyper-connection, GatedDeltaNet linear attention, full attention, fused MoE + shared expert, PLE n-gram)
  - E5 encoder (embedding mode)
- Attention modes **DR9** (default) or **softmax** (automatic for Llama/Qwen)
- Persistent KV cache across turns in interactive chat mode, with trimming of old turns
- Sampling: temperature, top-k, top-p, repetition penalty
- Q4M × Q16/Q8 integer matvec kernels with runtime dispatch:
  SSE2 compile baseline; AVX2/FMA/F16C kernels are selected automatically when the CPU supports them (CPUID detection), with a scalar fallback
- Interactive chat mode and one-shot mode (`-p`)
- Encoder embedding mode (`--embed`)

## Requirements

| Component | Minimum | Recommended |
|---|---|---|
| OS | 64-bit Windows 10/11 or Linux x86_64 | — |
| CPU | x86_64 with SSE2 | AVX2 + FMA + F16C (fast kernels activate automatically) |
| Compiler | GCC / MinGW-w64 | Latest GCC |
| RAM | Models run via mmap (may exceed RAM) | ≥ 16 GB for Qwen4-35B-A3B-qnm |
| Disk | Space equal to the model file size | NVMe SSD |

## Build

Only three source files are linked: `qnm_chat.c`, `qnm_runtime.c`, `compute.c` (plus their headers). The `-msse2` flag is the minimum baseline; AVX2/FMA/F16C kernels are selected automatically at runtime via CPUID detection, so `-march=avx2` is not required.

### Windows

Use GCC from MSYS2 (the **UCRT64** shell) or a MinGW-w64 already on your `PATH`:

```powershell
gcc -O3 -std=c11 -D_GNU_SOURCE -msse2 -pthread -o qnm_chat.exe qnm_chat.c qnm_runtime.c compute.c -lm
```

> **Windows note:** close any running `qnm_chat.exe` before recompiling — Windows locks an `.exe` file that is currently in use.

### Linux

Install the compiler first:

```bash
# Debian/Ubuntu
sudo apt update && sudo apt install -y gcc libc6-dev

# Fedora/RHEL
sudo dnf install gcc glibc-devel
```

Then compile from the repository folder:

```bash
gcc -O3 -std=c11 -D_GNU_SOURCE -msse2 -pthread -o qnm_chat qnm_chat.c qnm_runtime.c compute.c -lm
```

Run the binary (no `.exe` suffix; invoke it with `./`):

```bash
./qnm_chat ~/model/Qwen4-35B-A3B-qnm/model.qnm
./qnm_chat ~/model/Qwen4-35B-A3B-qnm/model.qnm -p "Explain photosynthesis briefly."
```

Linux-specific notes:

- mmap prefault (`MAP_POPULATE`) is enabled by default on Linux. For models larger than RAM, disable it with `QNM_CHAT_NO_POPULATE=1` so file pages are not forced into RAM all at once at startup.
- `QNM_CHAT_PRIORITY=high` applies only on Windows and is ignored on Linux.
- Optional: `QNM_CHAT_HUGEPAGE=1` copies the file into anonymous memory with `MADV_HUGEPAGE` to reduce TLB misses — but it requires RAM at least as large as the model file.

## Usage

Interactive chat:

```bash
./qnm_chat model/Qwen4-35B-A3B-qnm/model.qnm
```

Ask one question and exit (one-shot):

```bash
./qnm_chat model/Qwen4-35B-A3B-qnm/model.qnm -p "Explain photosynthesis briefly."
```

Full example (greedy, small context, verbose):

```bash
./qnm_chat "F:/model/Qwen4-35B-A3B-qnm/model.qnm" \
  -p "Tell me briefly about the history of computers" \
  -t 0 -n 40 --ctx 1024 -v
```

A model directory is also accepted (the `model.qnm` file inside it is used automatically).

### Options

| Option | Description | Default |
|---|---|---|
| `-p, --prompt TEXT` | Answer one question and exit | — |
| `-n, --max-new N` | Maximum number of answer tokens | 32000 (bounded by context) |
| `-t, --temp F` | Temperature; `0` = greedy | 0.7 |
| `--top-k N` | Top-k sampling (`0` = practically no limit) | 0 |
| `--top-p F` | Nucleus sampling | 0.90 |
| `--rep-penalty F` | Repetition penalty | 1.0 |
| `--rep-window N` | Repetition penalty window | 256 |
| `--seed N` | RNG seed (`0` = random) | 42 |
| `-s, --system TEXT` | System prompt | Indonesian |
| `--ctx N` | Context size | 4096 |
| `--threads N` | Number of matrix threads | Automatic (max. 8) |
| `--attention MODE` | `dr9` or `softmax` | dr9 |
| `--stream` | Flush stdout after every token | — |
| `--embed`, `--text`, `--prefix`, `--embed-file`, `--tokens` | E5 encoder embedding mode | — |
| `-v, --verbose` | Extra info on stderr | — |
| `-h, --help` | Show help | — |

### Interactive mode commands

```
/reset            start a new conversation
/system TEXT      change the system prompt
/read PATH        load context from a text file
/save PATH        save the answer transcript
/temp F           change temperature
/topk N           change top-k
/topp F           change top-p
/penalty F        change repetition penalty
/help             show command help
/quit             exit
```

### Environment variables

| Variable | Description |
|---|---|
| `QNM_CHAT_EXACT=1` | Full-precision Q4M × FP32 dot products (slower) |
| `QNM_CHAT_ACT=q8` | Q8 activations (default Q16) |
| `QNM_CHAT_AFFINITY=0` | Disable thread-pool pinning to logical CPUs (default: enabled) |
| `QNM_CHAT_PRIORITY=high` | (Windows) raise process priority to HIGH |
| `QNM_CHAT_NO_POPULATE=1` | Disable mmap prefault (Linux; for models > RAM) |
| `QNM_CHAT_POLL=N` | Thread-pool spin level 0–100 (default 50) |
| `QNM_CHAT_RESIDENT_CAP_MB=N` | Cap the working set at N MiB (default: no cap) |
| `QNM_CHAT_NO_RESIDENT_CAP=1` | No working-set cap (default) |

## Performance Notes

Measured on a laptop with an Intel Core i5-1235U, 16 GB RAM, using the Qwen4-35B-A3B-qnm model:

- ±4–5 tokens/second during generation (8 threads, greedy) — speed is bounded by the memory data path, not just the ALU
- Optimal thread count is 4–8; beyond that (including all logical cores) throughput does not improve and may drop as E-cores/HT compete for power and bandwidth
- The first run after boot is slower (the OS page cache is cold); run **one instance at a time** — two concurrent instances contend for page cache and bandwidth and each one slows down
- By default there is no hard working-set cap: hot mmap pages are managed by the OS itself (standby/page cache). A hard cap was measured to cut large MoE models' speed significantly.

## File Structure

| File | Contents |
|---|---|
| `qnm_chat.c` | Main program: QNM1 container parser, tokenizer, config, forward passes for all architectures, sampling, CLI + interactive chat |
| `qnm_runtime.c` / `qnm_runtime.h` | File mmap runtime, Q4M/Q8 tensor kernels, vector algebra, thread pool |
| `compute.c` / `compute.h` | `QcSpace` compute space: Q16/Q8 activation quantization, Q4/Q8 dot/matvec kernels (scalar + AVX2 runtime dispatch), resident cap, token pipeline |

## Troubleshooting

- **`gcc is not recognized`** — use the MSYS2 UCRT64 shell, or add `C:\msys64\ucrt64\bin` to your `PATH` on Windows.
- **Compile fails with "being used by another process"** — close the running `qnm_chat` instance first.
- **Very slow first run** — the page cache is cold; subsequent runs are usually much faster. Make sure you have an SSD with enough free space for the file cache.
- **Two instances running at once** — each instance will feel dramatically slower; run one instance per model.

## License and Copyright

Developed by the **Pokdartik Independent AI Research Team**.
Copyright POKDARTIK 2026 — `witiai@pokdartik.or.id`.

The source code in this repository is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license — see https://creativecommons.org/licenses/by-nc/4.0/

**Non-commercial:** selling or using this software for commercial purposes is prohibited without the copyright holder's prior written permission.

This implementation is an independent research engineering effort and is not affiliated with the owners of the supported architectures/models. Model weights follow the respective licenses on their download pages.
