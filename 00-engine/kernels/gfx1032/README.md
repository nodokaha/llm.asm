# AMD RDNA2 (`gfx1032`, RX 6600) — Linux-static engine

Pure x86-64 NASM driver over raw `amdkfd` ioctls plus hand-assembled RDNA2
kernels, and a dense Qwen3 inference engine on top of them. No libc,
libhsakmt, ROCr, or clang. `llvm-mc` is used only to check encodings.

```sh
make            # tests + build/asm-llm-rdna2 (static, ~65 KB), GPU only

make test-hello # queue smoke test on GPU 0 (./build/test_hello <index> for another)
make test-gemv  # Q8_0 GEMV: exact vs CPU, then bandwidth from VRAM and from RAM
make test-gemv-k # Q4_K / Q5_K / Q6_K / IQ4_XS GEMV: exact vs CPU, then bandwidth from VRAM
make bench-bw   # GPU read bandwidth: VRAM vs GTT vs USERPTR
make verify-isa # hand-assembled bytes == llvm-mc -mcpu=gfx1032

build/asm-llm-rdna2 -m Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 32
build/asm-llm-rdna2 -m Qwen3-8B-Q4_K_M.gguf --chat           # fits in VRAM
```

## Engine

`asm-llm-rdna2` is the `sm86/dense` host (CLI, chat, GGUF loader, BPE
tokenizer) linked with this directory's `gpu_model.asm` in place of the
NVIDIA backend. One decode step is a pre-baked chain of about `9 * layers + 5`
barrier-ordered AQL packets behind one doorbell write. The host writes
`{token, pos, cos, sin}` and the token's embedding row (dequantized on the
CPU from the mmapped GGUF) to GTT pages per step and reads back the argmax.
The embedding table therefore never takes VRAM unless it is also the LM head.

Weights are repacked at upload, per tensor, by quant type:

- **Q8_0**: SoA, all quants then all f16 scales. GGUF's packed 34-byte blocks
  put half the blocks at `addr % 4 == 2`; dword loads from there returned
  wrong data on this queue. The SoA copy also lets each lane fetch a block
  with two 16-byte loads.
- **Q4_K / Q5_K / Q6_K** (as mixed in Q4_K_M / Q5_K_M files): every 32-value sub-block keeps
  its low 4 bits in 16 bytes (byte `j` = value `j` | value `16+j` << 4), so a
  lane reads one aligned `dwordx4` and gets 8 bytes of nibbles per mask.
  Scales, mins, the Q5_K/Q6_K high bits and the f16 `d` live in separate
  regions (layouts in `tools/gen_gemv_k.py`). Q4_K costs 4.625 bits per
  weight instead of 4.5, Q5_K 5.625 instead of 5.5; Q6_K keeps 6.5625.
- **IQ4_XS**: its 16-byte nibble groups already have that order, so upload
  copies them and only unpacks the 6-bit scales to one i8 per 32 values
  (4.3125 bits per weight, as in the file). The kernel maps nibbles through
  the non-linear 16-entry table with two `v_perm_b32` and a `v_bfi_b32`.

q, k and v (and gate, up) share one GEMV when their types match; a Q4_K_M
layer with a Q6_K `attn_v` gets a separate GEMV for it.

**VRAM budget.** Free VRAM is the smaller of KFD's `AVAILABLE_MEMORY` and
the card size minus the device-wide `mem_info_vram_used` (which includes the
desktop compositor), and 1 GiB of it is always left free. A model that does
not fit is refused with a message.

Kernels (`*_kernel.inc`, each checked byte-for-byte by `verify-isa`):

| Kernel | Work |
|---|---|
| `gemv_q8` | `y (+)= W x`, one wave per 4 rows, `v_cvt_f32_ubyte` + FMA, 218 GB/s on a 165 MB matrix |
| `gemv_q4k` | same for Q4_K: `d*sc*Σqx - dmin*m*Σx` per sub-block, 201 GB/s on a 77 MB matrix |
| `gemv_q5k` | Q4_K plus bit 4 from one dword per sub-block via `v_and_or_b32`, 204 GB/s on 94 MB |
| `gemv_iq4xs` | IQ4_XS: table lookup by `v_perm_b32`, 197 GB/s on 69 MB |
| `gemv_q6k` | same for Q6_K: top 2 bits merged with `v_and_or_b32`, two i8 scales per sub-block, 205 GB/s on 110 MB |
| `rmsnorm` | one 256-thread group, LDS cross-wave sum |
| `qkrope` | per-head QK-RMSNorm, NeoX RoPE (host cos/sin), K/V append to the cache |
| `attn` | one q head per group: scores in LDS, softmax, `P·V` |
| `swiglu` | `silu(g) * u` with `v_exp_f32` / `v_rcp_f32` |
| `argmax` | two passes, lowest index wins ties |

### Verified (RX 6600, Qwen3-0.6B Q8_0, greedy)

- Token-for-token equal to a NumPy reference of the same GGUF: 8/8 tokens on
  "The capital of France is", 48/48 tokens after a 41-token prompt, 16/16
  after a 712-token prompt.
- 20/20 repeated runs identical.

| Placement | Decode | Prefill (serial) |
|---|---:|---:|
| all 28 layers on GPU | **225 tok/s** (short context), 155 tok/s at 712 tokens | 257 tok/s |

Verified on RX 6600 (`1002:73ff`, Navi 23, 28 CUs, 8 GiB), Linux 7.2, amdgpu/KFD 1.23:

```
[OK] KFD gpu_id=1955 gfx_target_version=100302 CUs=28 VRAM MiB=8176 AQL queue id=0
[PASS] M1: 256/256 work-items exact. out[0]=0x1000 out[last]=0x12fd
[PASS] M2: 65536/65536 work-items exact via VRAM. out[65535]=0x30ffd
```

No root is needed: `/dev/kfd` and `/dev/dri/renderD*` are world-accessible on Arch.

### K-quants and IQ4_XS: Q4_K_M (Q4_K + Q6_K per tensor), Q5_K_M (Q5_K + Q6_K), IQ4_XS

| Model | Placement | Decode | Check vs `tools/qwen3_ref.py` |
|---|---|---:|---|
| Qwen3-0.6B Q4_K_M (397 MB) | 28/28 layers on GPU, 378 MiB weights | 289 tok/s | 16/16 tokens; 48/48 after a 22-token prompt (closest top-2 gap 0.015) |
| Qwen3-0.6B Q5_K_M (444 MB) | 28/28 layers on GPU, 423 MiB weights | 273 tok/s | 32/32 after a 22-token prompt (closest top-2 gap 0.005) |
| Qwen3-0.6B IQ4_XS (368 MB) | 28/28 layers on GPU, 348 MiB weights | 272 tok/s | 32/32 after a 22-token prompt (closest top-2 gap 0.001) |
| Qwen3-8B Q4_K_M (5.0 GB) | 36/36 layers on GPU, 4543 MiB weights, peak VRAM 5.3 of 8 GiB | **35 tok/s** | 16/16 tokens (closest top-2 gap 0.168) |

The 8B Q4_K_M runs 3–5× faster than the 8B Q8_0, which needs 7 layers on
the CPU. Three repeated runs gave identical tokens, and a 200-token
generation stayed coherent at 34.8 tok/s.

### Comparison and the target model

| Model | Weights | Runs on RX 6600 | Decode |
|---|---:|---|---:|
| Qwen3-0.6B Q8_0 | 0.6 GB | all in VRAM | 225 tok/s |
| Qwen3-0.6B Q4_K_M | 0.4 GB | all in VRAM | 289 tok/s |
| Qwen3-8B Q4_K_M | 5.0 GB | all in VRAM | 35 tok/s |
| **Qwen4-35B-A3B** UD-IQ4_XS (the repo's flagship) | ≈ 20 GB + 11 GiB PLE shard | **not yet** | target: 10–25 tok/s (estimate) |

For reference, the flagship runs bare-metal on an RTX 3090 at 145–150 tok/s
with all ~22 GB in VRAM (see the top-level README). On an 8 GiB card it needs
the llama.cpp `--n-cpu-moe` layout that `MEMORY_PLAN.md` describes: attention,
DeltaNet, shared experts, router, norms, KV cache and the LM head in VRAM; the
routed experts in RAM, computed by the CPU. About 3B parameters are active per
token. About 0.9 GB of them are routed experts that the CPU reads from RAM
at 26.5 GB/s (≈ 34 ms), and about 0.8 GB is read from VRAM (≈ 4 ms), so the
ceiling is about 25 tok/s (`MEMORY_PLAN.md`). The lower end allows for
compute, the CPU↔GPU hand-offs and the hyper-connection/PLE overhead. This
is an estimate, not a measurement.

Missing for it on this card:

- GPU kernels for the remaining quant type: BF16 (Q5_K and IQ4_XS are done).
- Gated DeltaNet (linear attention with FP32 recurrent state) and the gated
  256-channel full attention with partial RoPE.
- MoE: GPU router, CPU expert matmuls over Q4_K/Q5_K/IQ4_XS rows, and the
  CPU→GPU hand-off per layer (two PCIe crossings of `x` per MoE layer instead
  of one per token).
- Qwen4 additions: 4-stream hyper-connections, the PLE n-gram gather (already
  x86 in `sm86/qwen35-moe/host_qwen4.asm`; the 11 GiB shard can stay mmapped
  from disk since a token reads only a few KB of it), and optionally MTP.
- RAM: weights plus the PLE shard are ≈ 31 GB against 27 GB in this machine,
  so the experts must stay in the page cache and the PLE shard on disk.


## Files

| File | Role |
|---|---|
| `kfd.asm` | Driver: topology scan, `ACQUIRE_VM`, shared CPU/GPU VA window, BO alloc/map, AQL queue, single dispatch or batched enqueue + one doorbell, signal wait |
| `gpu_model.asm` | Engine backend: GGUF → VRAM upload per quant type, VRAM budget, decode chain, `gpu_forward` |
| `kquant_host.asm` | Q4_K / Q5_K / Q6_K / IQ4_XS repacking for upload, CPU dequantization of one row (the embedding) |
| `kfd_consts.inc` | `kfd_ioctl.h` ioctl numbers, struct offsets, AQL packet constants |
| `rdna2.inc` | NASM macros that emit RDNA2 machine code (SOPP/SOPK/SOP1/SOP2/SOPC/SMEM/VOP1/VOP2/VOPC/VOP3/DS/GLOBAL) and the 64-byte HSA kernel descriptor |
| `*_kernel.inc` / `*_kernel.s` | Hand-assembled kernels and their llvm-mc reference sources |
| `tools/s2inc.py` | Writes a `.inc` from a `.s`: splits llvm-mc's encodings into `rdna2.inc` macro fields |
| `tools/gen_gemv_k.py` | Writes `gemv_q4k/q5k/q6k/iq4xs_kernel.s` (unrolled; documents the layouts) |
| `tools/qwen3_ref.py` | NumPy reference (own GGUF reader, F32/F16/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS) that the token checks compare against |
| `test_hello.asm` | M1 (GTT output) + M2 (VRAM output, GPU copy back) smoke test |
| `test_gemv.asm` | `gemv_q8` exactness (all rows of 4096×2048) + lm_head-shape bandwidth |
| `test_gemv_k.asm` | `gemv_q4k` / `gemv_q5k` / `gemv_q6k` / `gemv_iq4xs` exactness vs a scalar CPU dequantization + bandwidth past the 32 MB Infinity Cache |
| `test_bw.asm` + `bw_kernel.inc` | Read bandwidth by placement: VRAM 219.7 GB/s, GTT/USERPTR 6.8 GB/s (PCIe 3.0 x8) |
| `MEMORY_PLAN.md` | llama.cpp-style RAM/VRAM placement plan built on the measured numbers |

## Queue bring-up notes (learned the hard way)

- Issue one amdgpu DRM ioctl on the render node (`AMDGPU_INFO`) **before** `ACQUIRE_VM`. DRM ioctls take a runtime-PM reference and wake the GPU; KFD's `ACQUIRE_VM`/`ALLOC`/`MAP` do not. Without it, a GPU that had autosuspended (or was left in a bad state by a process that died with a GPU fault) loses our first page-table updates, and the CP takes a "not present" fault (`CPF`, `PERMISSION_FAULTS 0x3`) on the rptr/wptr page as soon as the queue is mapped. ROCr gets this for free from libdrm's device init. Before the fix: 0–90 % pass depending on GPU state. After: 0 faults in 250+ runs, including runs right after a faulted ROCr process.
- `GET_PROCESS_APERTURES_NEW`: first pass `num_of_nodes = 0` to get the count. Any larger value returns `EINVAL`.
- The AQL ring and the EOP buffer must be mapped `EXECUTABLE`. The CP fetcher raises a no-execute fault (`PERMISSION_FAULTS 0x8`) otherwise.
- Fill `amd_queue_t` (the rptr/wptr page) like ROCr does. The CP microcode locates it from the rptr address through `read_dispatch_id_field_base_byte_offset` (+0x88). wptr sits at +0x38 and rptr at +0x80.
- Initialise every ring slot to an INVALID packet (header type 1). A zero header is a VENDOR_SPECIFIC packet.
- The CWSR area is `cwsr_size + ALIGN(CUs * 32 waves * 32 B, 64)`. The kernel checks the exact mapping size, `ctx_save_restore_size == cwsr_size` and `ctl_stack_size` against topology.
- The doorbell is the process's 8 KiB slice, mmapped from `/dev/kfd` at `doorbell_offset & ~8191`. Write the packet index to it after bumping `write_dispatch_id`.
- Keep the queue's rptr/wptr page (`amd_queue_t`) in a GTT BO, not USERPTR as ROCr does. Under memory pressure (an 8.7 GB GGUF in the page cache) the kernel moves or reclaims USERPTR pages, the mapping is dropped and the CP faults.
- **Never fill VRAM to the last few hundred MiB.** The desktop compositor (`kwin_wayland`) also submits work to this card even though the monitor hangs off the Intel iGPU. With 34–35 Qwen3-8B layers in VRAM (≈ 7.9 of 8 GiB), TTM evictions stalled kwin's gfx ring, the driver went through repeated ring and MODE1 resets ("VRAM is lost"), and our queue took CPF faults. Forcing evictions through debugfs (`amdgpu_evict_vram`) while a KFD queue ran froze the desktop entirely. The 1 GiB reserve and the device-wide usage check in the VRAM budget exist because of this.
- A USERPTR page that the GPU maps has to be write-faulted by the CPU first. Otherwise the GPU pins the shared zero page, and the first CPU store (COW) invalidates the mapping.

## Limits and next steps

- Greedy decoding only (`--temp 0`); the GPU top-k sampler is not ported yet.
- Weights: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS. Next: MoE with experts on the CPU (see `MEMORY_PLAN.md`).
- Prefill runs token by token; a batched GEMM would lift it well past 257 tok/s.
- Attention uses one workgroup per head, so long contexts lose speed (155 tok/s at 712 tokens). Splitting over positions is the fix.
- Bare-metal UEFI driver (PSP/SMU/MEC/SDMA firmware, GPUVM) behind `baremetal/hal/gpu_ops.inc`.
