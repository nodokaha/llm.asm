; ============================================================================
; kernels_sm37.asm - Kepler GK210 (SM37, Tesla K80) kernel pack
;
; Assembled by NASM with sass_sm37.inc. Zero nvcc. Zero ptxas.
; The pack includes a smoke kernel and five inference kernels. No driver path.
;
; Kernels (each 256-byte aligned in .rodata, as in the SM86 pack):
;   1. k_smoke   out[i] = i * 3 + base, i = ctaid.x * ntid.x + tid.x
;                A smoke kernel for a first run on a K80. Its instructions
;                and schedule bytes are those CUDA 11.4 ptxas emits for "smoke" in
;                tools/sass-toolchain/sm37_reference.ptx, and its bytes equal
;                tools/sass-toolchain/hello_sm37.sass (make test).
;   2. k_embed_dequant   Q8_0 embedding row -> FP32
;   3. k_rmsnorm         RMSNorm of one FP32 vector
;   4. k_matvec_q8_0     y (+)= W x, Q8_0 weights, FP32 x and y
;   5. k_argmax_p1       per-block argmax of the logits
;   6. k_argmax_p2       argmax of the 64 block winners
;
; Kernels 2-6 were written in PTX (kernels_sm37.ptx), compiled with CUDA
; 11.4.152 ptxas -arch=sm_37, and transcribed to NASM macros. See README.md
; for source credits. The instructions and schedule bytes are ptxas's, and
; test_kernels_sm37.py checks the bytes against ptxas when PTXAS_SM37 is set
; and runs every kernel on the SM37 emulator against NumPy.
; Each computes what its SM86 counterpart computes, with the same parameters
; in the same order, from c[0x0][0x140] instead of c[0x0][0x160].
;
; Constant bank 0 on Kepler: c[0x0][0x28] = ntid.x, c[0x0][0x44] = the stack
; top that ptxas loads into R1, and kernel parameters from c[0x0][0x140].
; ============================================================================

bits 64

%include "sass_sm37.inc"

section .rodata align=256

global sass_kernels_start
global sass_kernels_end
global k_smoke
global k_embed_dequant
global k_rmsnorm
global k_matvec_q8_0
global k_argmax_p1
global k_argmax_p2

sass_kernels_start:

; ----------------------------------------------------------------------------
; k_smoke(u64 out, u32 base)    params: out at c[0x0][0x140], base at 0x148
; ----------------------------------------------------------------------------
k_smoke:
    K_MOV_C0             R1, 0x44, 0x30                 ; R1 = stack top
    K_S2R                R0, SR_CTAID_X, 0x04
    K_MOV32I             R4, 3, 0x23
    K_S2R                R3, SR_TID_X, 0x28
    K_IMAD_C0            R0, R0, 0x28, R3, 0x04         ; i = ctaid.x * ntid.x + tid.x
    K_MOV32I             R3, 4, 0x28
    K_ISCADD_CC_C0       R2, R0, 0x140, 2, 0x20         ; R2 = lo(out + 4 * i)
    K_IMAD_R_C0          R4, R0, R4, 0x148, 0x2b        ; R4 = i * 3 + base
    K_IMAD_U32_HI_X_R_C0 R3, R0, R3, 0x144, 0x28        ; R3 = hi(out + 4 * i)
    K_ST_E               R2, 0, R4, 0x04                ; out[i] = R4
    K_EXIT               0x2e
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_embed_dequant(u64 emb, u64 out, u64 state, u32 dim, u32 row_stride)
;   params: emb 0x140, out 0x148, state 0x150, dim 0x158, row_stride 0x15c
;   out[i] = int8 emb[row][i] * FP16 scale[i / 32], row = state[0]
;   grid = ceil(dim / 256), block = 256
; ----------------------------------------------------------------------------
k_embed_dequant:
    K_MOV_C0               R1, 0x44, 0x30
    K_S2R                  R0, SR_CTAID_X, 0x23
    K_S2R                  R3, SR_TID_X, 0x28
    K_IMAD_I               R0, R0, 0x100, R3, 0x28
    K_ISETP_GE_U32_AND_C0  P0, PT, R0, 0x158, PRED_PT, 0x2c
    K_EXIT                 0x2e, PRED_P0
    K_MOV_C0               R2, 0x150, 0x20
    K_MOV_C0               R3, 0x154, 0x04
    K_SHR_U32_I            R5, R0, 0x5, 0x28
    K_LD_E                 R2, R2, 0x0, 0x04
    K_ISCADD_C0            R6, R5, 0x158, 0x1, 0x20
    K_MOV_C0               R4, 0x15c, 0x3f
    K_IMAD_U32_CC_R_C0     R7, R2, R4, 0x140, 0x2c
    K_IMAD_U32_HI_X_R_C0   R8, R2, R4, 0x144, 0x20
    K_IADD_CC              R4, R0, R7, 0x2c
    K_IADD_X               R5, RZ, R8, 0x04
    K_IADD_CC              R6, R6, R7, 0x2c
    K_IADD_X               R7, RZ, R8, 0x04
    K_LDG_E_S8_T           R4, R4, 0x20
    K_LDG_E_U16_P          R6, R6, 0x31
    K_ISCADD_CC_C0         R2, R0, 0x148, 0x2, 0x20
    K_MOV32I               R3, 0x4, 0x2b
    K_IMAD_U32_HI_X_R_C0   R3, R0, R3, 0x14c, 0x20
    K_TEXDEPBAR            0x1, 0xc2
    K_I2F_F32_S32          R0, R4, 0x20
    K_TEXDEPBAR            0x0, 0x23
    K_F2F_F32_F16          R6, R6, 0x28
    K_FMUL                 R6, R6, R0, 0x28
    K_ST_E                 R2, 0x0, R6, 0x04
    K_EXIT                 0x2f
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_rmsnorm(u64 out, u64 in, u64 w, u32 dim, f32 eps, f32 inv_dim)
;   params: out 0x140, in 0x148, w 0x150, dim 0x158, eps 0x15c, inv_dim 0x160
;   out[i] = (in[i] * rsqrt(sum(in^2) * inv_dim + eps)) * w[i], dim % 4 == 0
;   grid = 1, block = 256, shared = 36 bytes (8 warp sums, then the factor)
; ----------------------------------------------------------------------------
k_rmsnorm:
    K_MOV_C0               R1, 0x44, 0x30
    K_S2R                  R12, SR_TID_X, 0x04
    K_SSY                  .L_00c0, 0x28
    K_MOV                  R5, RZ, 0x04
    K_SHF_L                R4, RZ, 0x2, R12, 0x28
    K_ISETP_GE_U32_AND_C0  P0, PT, R4, 0x158, PRED_PT, 0x2c
    K_NOP_S                0x2f, PRED_P0
    K_MOV                  R0, R4, 0x2f
.L_0050:
    K_ISCADD_CC_C0         R2, R0, 0x148, 0x2, 0x04
    K_MOV32I               R3, 0x4, 0x2c
    K_IMAD_U32_HI_X_R_C0   R3, R0, R3, 0x14c, 0x20
    K_LDG_E_128_P          R8, R2, 0x31
    K_IADD32I              R0, R0, 0x400, 0x28
    K_ISETP_GE_U32_AND_C0  P1, PT, R0, 0x158, PRED_PT, 0x20
    K_TEXDEPBAR            0x0, 0xc2
    K_FFMA                 R5, R8, R8, R5, 0x28
    K_FFMA                 R5, R9, R9, R5, 0x28
    K_FFMA                 R5, R10, R10, R5, 0x28
    K_FFMA                 R5, R11, R11, R5, 0x04
    K_BRA                  .L_0050, 0x2e, PRED_NP1
    K_NOP_S                0x2f
.L_00c0:
    K_SHFL_BFLY_I          PT, R0, R5, 0x10, 0x1f, 0x04
    K_SHF_R                R2, R12, 0x5, RZ, 0x20
    K_SSY                  .L_01e8, 0x27
    K_ISETP_NE_AND         P1, PT, R2, RZ, PRED_PT, 0x2e
    K_FADD                 R3, R0, R5, 0x28
    K_SHF_L                R5, RZ, 0x2, R2, 0x04
    K_SHFL_BFLY_I          PT, R0, R3, 0x8, 0x1f, 0x37
    K_FADD                 R6, R3, R0, 0x28
    K_SHFL_BFLY_I          PT, R0, R6, 0x4, 0x1f, 0x37
    K_FADD                 R7, R6, R0, 0x28
    K_SHFL_BFLY_I          PT, R0, R7, 0x2, 0x1f, 0x37
    K_FADD                 R8, R7, R0, 0x04
    K_LOP32I_AND           R0, R12, 0x1f, 0x28
    K_SHFL_BFLY_I          PT, R9, R8, 0x1, 0x1f, 0x20
    K_ISETP_NE_AND         P2, PT, R0, RZ, PRED_PT, 0x36
    K_FADD                 R9, R8, R9, 0x28
    K_STS                  R5, 0x0, R9, 0x2e, PRED_NP2
    K_BAR_SYNC             0x20
    K_NOP_S                0x2f, PRED_P1
    K_BFI_I                R0, R0, 0x302, RZ, 0x04
    K_MOV_C0               R6, 0x160, 0x28
    K_LDS                  R0, R0, 0x0, 0x37
    K_SHFL_BFLY_I          PT, R3, R0, 0x4, 0x1f, 0x37
    K_FADD                 R3, R0, R3, 0x28
    K_SHFL_BFLY_I          PT, R2, R3, 0x2, 0x1f, 0x37
    K_FADD                 R2, R3, R2, 0x28
    K_SHFL_BFLY_I          PT, R5, R2, 0x1, 0x1f, 0x37
    K_FADD                 R5, R2, R5, 0x28
    K_FFMA_R_C0            R5, R5, R6, 0x15c, 0x28
    K_MUFU_RSQ             R5, R5, 0x28
    K_STS                  RZ, 0x20, R5, 0x04, PRED_NP2
    K_NOP_S                0x2f
.L_01e8:
    K_BAR_SYNC             0x20
    K_EXIT                 0x2f, PRED_P0
    K_LDS                  R0, RZ, 0x20, 0x20
    K_MOV                  R16, R4, 0x2f
.L_0210:
    K_ISCADD_CC_C0         R2, R16, 0x148, 0x2, 0x04
    K_MOV32I               R11, 0x4, 0x2c
    K_IMAD_U32_HI_X_R_C0   R3, R16, R11, 0x14c, 0x20
    K_ISCADD_CC_C0         R4, R16, 0x150, 0x2, 0x2c
    K_IMAD_U32_HI_X_R_C0   R5, R16, R11, 0x154, 0x20
    K_LDG_E_128_T          R12, R2, 0x20
    K_LDG_E_128_P          R4, R4, 0x31
    K_ISCADD_CC_C0         R2, R16, 0x140, 0x2, 0x2c
    K_IMAD_U32_HI_X_R_C0   R3, R16, R11, 0x144, 0x04
    K_IADD32I              R16, R16, 0x400, 0x28
    K_ISETP_GE_U32_AND_C0  P0, PT, R16, 0x158, PRED_PT, 0x20
    K_TEXDEPBAR            0x1, 0xc2
    K_FMUL                 R8, R0, R12, 0x20
    K_FMUL                 R9, R0, R13, 0x20
    K_FMUL                 R10, R0, R14, 0x20
    K_FMUL                 R11, R0, R15, 0x20
    K_TEXDEPBAR            0x0, 0x92
    K_FMUL                 R4, R4, R8, 0x04
    K_FMUL                 R5, R5, R9, 0x20
    K_FMUL                 R6, R6, R10, 0x20
    K_FMUL                 R7, R7, R11, 0x28
    K_ST_E_128             R2, 0x0, R4, 0x04
    K_BRA                  .L_0210, 0x2e, PRED_NP0
    K_MOV                  RZ, RZ, 0x04
    K_EXIT                 0x2f
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_matvec_q8_0(u64 y, u64 w, u64 x, u32 M, u32 K, u32 row_stride, u32 add_res)
;   params: y 0x140, w 0x148, x 0x150, M 0x158, K 0x15c, row_stride 0x160,
;           add_res 0x164
;   y[row] (+)= sum_k w[row][k] * x[k], Q8_0 rows, K % 256 == 0
;   One warp per row: grid = ceil(M / 4), block = 128
; ----------------------------------------------------------------------------
k_matvec_q8_0:
    K_MOV_C0               R1, 0x44, 0x30
    K_S2R                  R14, SR_TID_X, 0x23
    K_S2R                  R3, SR_CTAID_X, 0x24
    K_SHF_R                R0, R14, 0x5, RZ, 0x28
    K_IMAD_I               R0, R3, 0x4, R0, 0x28
    K_ISETP_GE_U32_AND_C0  P0, PT, R0, 0x158, PRED_PT, 0x2c
    K_EXIT                 0x2e, PRED_P0
    K_MOV_C0               R2, 0x15c, 0x04
    K_LOP32I_AND           R14, R14, 0x1f, 0x20
    K_MOV                  R16, RZ, 0x27
    K_PRMT_I               R2, RZ, 0x765, R2, 0x28
    K_ISETP_NE_AND         P0, PT, R2, RZ, PRED_PT, 0x2c
    K_BRA                  .L_0298, 0x2f, PRED_NP0
    K_ISCADD_CC_C0         R18, R14, 0x150, 0x5, 0x20
    K_MOV32I               R3, 0x20, 0x04
    K_MOV                  R15, R2, 0x20
    K_MOV_C0               R23, 0x160, 0x2a
    K_IMAD_U32_HI_X_R_C0   R4, R14, R3, 0x154, 0x20
    K_SHR_U32_I            R3, R14, 0x2, 0x22
    K_IMAD_U32_CC_R_C0     R5, R0, R23, 0x148, 0x25
    K_ISCADD_C0            R3, R3, 0x15c, 0x1, 0x26
    K_IMAD_U32_HI_X_R_C0   R23, R0, R23, 0x14c, 0x23
    K_IMAD_U32_CC_I        R24, R14, 0x8, R5, 0x2c
    K_IMAD_U32_HI_X_I      R25, R14, 0x8, R23, 0x20
    K_IADD_CC              R22, R3, R5, 0x2c
    K_IADD_X               R23, RZ, R23, 0x2f
.L_00f0:
    K_MOV                  R2, R18, 0x04
    K_MOV                  R3, R4, 0x20
    K_MOV                  R4, R24, 0x04
    K_MOV                  R5, R25, 0x22
    K_MOV                  R12, R22, 0x04
    K_MOV                  R13, R23, 0x24
    K_IADD32I_CC           R6, R2, 0x10, 0x2c
    K_IADD_X               R7, RZ, R3, 0x04
    K_LDG_E_64_T           R18, R4, 0x20
    K_LDG_E_128_T          R8, R2, 0x20
    K_LDG_E_128_T          R4, R6, 0x20
    K_LDG_E_U16_P          R12, R12, 0x31
    K_IADD32I              R15, R15, 0xffffffff, 0x28
    K_ISETP_NE_AND         P0, PT, R15, RZ, PRED_PT, 0x20
    K_TEXDEPBAR            0x3, 0xc2
    K_I2F_F32_S8           R17, R18, 0, 0x23
    K_PRMT_I               R13, RZ, 0xfff7, R18, 0x04
    K_I2F_F32_S8           R20, R18, 1, 0x23
    K_I2F_F32_S8           R21, R18, 2, 0x20
    K_TEXDEPBAR            0x2, 0x23
    K_FMUL                 R17, R8, R17, 0x20
    K_FMUL                 R20, R9, R20, 0x04
    K_IADD32I_CC           R18, R2, 0x400, 0x20
    K_I2F_F32_S32          R13, R13, 0x04
    K_PRMT_I               R2, RZ, 0xfff7, R19, 0x23
    K_I2F_F32_S8           R8, R19, 0, 0x22
    K_FFMA                 R17, R10, R21, R17, 0x20
    K_I2F_F32_S8           R9, R19, 1, 0x23
    K_FFMA                 R20, R11, R13, R20, 0x04
    K_I2F_F32_S32          R2, R2, 0x21
    K_TEXDEPBAR            0x1, 0x23
    K_FFMA                 R8, R4, R8, R17, 0x20
    K_IADD_X               R4, RZ, R3, 0x04
    K_IADD32I_CC           R24, R24, 0x100, 0x20
    K_I2F_F32_S8           R19, R19, 2, 0x20
    K_FFMA                 R9, R5, R9, R20, 0x20
    K_TEXDEPBAR            0x0, 0xa2
    K_F2F_F32_F16          R3, R12, 0x04
    K_FFMA                 R2, R7, R2, R9, 0x20
    K_FFMA                 R6, R6, R19, R8, 0x20
    K_IADD_X               R25, RZ, R25, 0x04
    K_IADD32I_CC           R22, R22, 0x10, 0x2c
    K_FADD                 R6, R6, R2, 0x04
    K_IADD_X               R23, RZ, R23, 0x28
    K_FFMA                 R16, R6, R3, R16, 0x04
    K_BRA                  .L_00f0, 0x2e, PRED_P0
.L_0298:
    K_SHFL_BFLY_I          PT, R3, R16, 0x10, 0x1f, 0x20
    K_ISETP_NE_AND         P0, PT, R14, RZ, PRED_PT, 0x36
    K_FADD                 R3, R3, R16, 0x28
    K_SHFL_BFLY_I          PT, R2, R3, 0x8, 0x1f, 0x37
    K_FADD                 R2, R3, R2, 0x28
    K_SHFL_BFLY_I          PT, R4, R2, 0x4, 0x1f, 0x37
    K_FADD                 R4, R2, R4, 0x28
    K_SHFL_BFLY_I          PT, R5, R4, 0x2, 0x1f, 0x37
    K_FADD                 R5, R4, R5, 0x28
    K_SHFL_BFLY_I          PT, R6, R5, 0x1, 0x1f, 0x04
    K_EXIT                 0x2f, PRED_P0
    K_ISCADD_CC_C0         R2, R0, 0x140, 0x2, 0x20
    K_ISETP_NE_AND_C0      P0, PT, RZ, 0x164, PRED_PT, 0x04
    K_FADD                 R6, R5, R6, 0x20
    K_MOV32I               R3, 0x4, 0x2b
    K_IMAD_U32_HI_X_R_C0   R3, R0, R3, 0x144, 0x04
    K_BRA                  .L_0340, 0x2e, PRED_NP0
    K_LD_E                 R0, R2, 0x0, 0x3f
    K_FADD                 R6, R0, R6, 0x2f
.L_0340:
    K_ST_E                 R2, 0x0, R6, 0x04
    K_EXIT                 0x2f
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_argmax_p1(u64 logits, u64 scratch, u32 vocab_size)
;   params: logits 0x140, scratch 0x148, vocab_size 0x150
;   Block b's largest logit and its index (smallest on ties, NaN skipped) to
;   scratch[b] and scratch[64 + b]. vocab_size % 4 == 0.
;   grid = 64, block = 256, shared = 64 bytes (8 values, then 8 indices)
; ----------------------------------------------------------------------------
k_argmax_p1:
    K_MOV_C0               R1, 0x44, 0x30
    K_S2R                  R12, SR_TID_X, 0x04
    K_SSY                  .L_0120, 0x20
    K_MOV32I               R4, 0xff800000, 0x04
    K_MOV                  R5, RZ, 0x22
    K_S2R                  R13, SR_CTAID_X, 0x28
    K_IMAD_I               R0, R13, 0x100, R12, 0x28
    K_SHF_L                R0, RZ, 0x2, R0, 0x28
    K_ISETP_GE_U32_AND_C0  P0, PT, R0, 0x150, PRED_PT, 0x2c
    K_NOP_S                0x2f, PRED_P0
.L_0060:
    K_ISCADD_CC_C0         R2, R0, 0x140, 0x2, 0x04
    K_MOV32I               R3, 0x4, 0x2c
    K_IMAD_U32_HI_X_R_C0   R3, R0, R3, 0x144, 0x20
    K_LDG_E_128_P          R8, R2, 0x31
    K_TEXDEPBAR            0x0, 0xc2
    K_FSETP_GT_AND         P1, PT, R8, R4, PRED_PT, 0x2c
    K_SEL                  R4, R8, R4, PRED_P1, 0x20
    K_SEL                  R5, R0, R5, PRED_P1, 0x27
    K_FSETP_GT_AND         P2, PT, R9, R4, PRED_PT, 0x2c
    K_SEL                  R4, R9, R4, PRED_P2, 0x04
    K_IADD32I              R5, R0, 0x1, 0x28, PRED_P2
    K_FSETP_GT_AND         P0, PT, R10, R4, PRED_PT, 0x2c
    K_SEL                  R4, R10, R4, PRED_P0, 0x28
    K_IADD32I              R5, R0, 0x2, 0x04, PRED_P0
    K_FSETP_GT_AND         P1, PT, R11, R4, PRED_PT, 0x2c
    K_IADD32I              R5, R0, 0x3, 0x04, PRED_P1
    K_IADD32I              R0, R0, 0x10000, 0x20
    K_SEL                  R4, R11, R4, PRED_P1, 0x27
    K_ISETP_GE_U32_AND_C0  P0, PT, R0, 0x150, PRED_PT, 0x2c
    K_BRA                  .L_0060, 0x2e, PRED_NP0
    K_NOP_S                0x2f
.L_0120:
    K_SHFL_BFLY_I          PT, R2, R5, 0x10, 0x1f, 0x04
    K_SSY                  .L_02b0, 0x23
    K_SHFL_BFLY_I          PT, R0, R4, 0x10, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R2, R5, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R0, R4, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R0, R4, PRED_P0, 0x2c
    K_SEL                  R2, R2, R5, PRED_P0, 0x28
    K_SEL                  R0, R0, R4, PRED_P0, 0x04
    K_SHFL_BFLY_I          PT, R6, R2, 0x8, 0x1f, 0x28
    K_SHFL_BFLY_I          PT, R3, R0, 0x8, 0x1f, 0x2e
    K_ISETP_GE_U32_AND     P0, PT, R6, R2, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R3, R0, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R3, R0, PRED_P0, 0x2c
    K_SEL                  R6, R6, R2, PRED_P0, 0x28
    K_SEL                  R3, R3, R0, PRED_P0, 0x04
    K_SHFL_BFLY_I          PT, R5, R6, 0x4, 0x1f, 0x28
    K_SHFL_BFLY_I          PT, R4, R3, 0x4, 0x1f, 0x2e
    K_ISETP_GE_U32_AND     P0, PT, R5, R6, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R4, R3, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R4, R3, PRED_P0, 0x2c
    K_SEL                  R5, R5, R6, PRED_P0, 0x20
    K_SEL                  R4, R4, R3, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R2, R5, 0x2, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R0, R4, 0x2, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R2, R5, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R0, R4, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R0, R4, PRED_P0, 0x2c
    K_SEL                  R6, R2, R5, PRED_P0, 0x04
    K_SHF_R                R2, R12, 0x5, RZ, 0x20
    K_SEL                  R3, R0, R4, PRED_P0, 0x27
    K_LOP32I_AND           R0, R12, 0x1f, 0x04
    K_ISETP_NE_AND         P2, PT, R2, RZ, PRED_PT, 0x20
    K_SHFL_BFLY_I          PT, R8, R6, 0x1, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R7, R3, 0x1, 0x1f, 0x23
    K_ISETP_NE_AND         P1, PT, R0, RZ, PRED_PT, 0x2f
    K_ISETP_GE_U32_AND     P0, PT, R8, R6, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R7, R3, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R7, R3, PRED_P0, 0x2c
    K_SEL                  R7, R7, R3, PRED_P0, 0x21
    K_SEL                  R6, R8, R6, PRED_P0, 0x04
    K_NOP_S                0x2f, PRED_P1
    K_SHF_L                R2, RZ, 0x2, R2, 0x28
    K_STS                  R2, 0x0, R7, 0x2e
    K_STS_S                R2, 0x20, R6, 0x2f
.L_02b0:
    K_BAR_SYNC             0x20
    K_EXIT                 0x2f, PRED_P2
    K_BFI_I                R0, R0, 0x302, RZ, 0x28
    K_LDS                  R3, R0, 0x20, 0x23
    K_LDS                  R2, R0, 0x0, 0x33
    K_SHFL_BFLY_I          PT, R5, R3, 0x4, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R4, R2, 0x4, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R5, R3, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R4, R2, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R4, R2, PRED_P0, 0x2c
    K_SEL                  R5, R5, R3, PRED_P0, 0x20
    K_SEL                  R4, R4, R2, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R6, R5, 0x2, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R7, R4, 0x2, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R6, R5, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R7, R4, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R7, R4, PRED_P0, 0x2c
    K_SEL                  R6, R6, R5, PRED_P0, 0x20
    K_SEL                  R7, R7, R4, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R8, R6, 0x1, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R0, R7, 0x1, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R8, R6, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R0, R7, PRED_NP0, 0x20
    K_EXIT                 0x2f, PRED_P1
    K_ISCADD_CC_C0         R2, R13, 0x148, 0x2, 0x04
    K_MOV32I               R3, 0x4, 0x20
    K_FSETP_GT_OR          P0, PT, R0, R7, PRED_P0, 0x2c
    K_IMAD_U32_HI_X_R_C0   R3, R13, R3, 0x14c, 0x04
    K_SEL                  R6, R8, R6, PRED_P0, 0x20
    K_SEL                  R7, R0, R7, PRED_P0, 0x27
    K_ST_E                 R2, 0x100, R6, 0x2e
    K_ST_E                 R2, 0x0, R7, 0x04
    K_EXIT                 0x2f
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_argmax_p2(u64 scratch, u64 state)
;   params: scratch 0x140, state 0x148
;   One warp reduces k_argmax_p1's 64 winners; the index goes to the u32 at
;   state + 8 bytes. grid = 1, block = 32
; ----------------------------------------------------------------------------
k_argmax_p2:
    K_MOV_C0               R1, 0x44, 0x30
    K_S2R                  R8, SR_TID_X, 0x04
    K_MOV32I               R3, 0x4, 0x28
    K_ISCADD_CC_C0         R2, R8, 0x140, 0x2, 0x2c
    K_IMAD_U32_HI_X_R_C0   R3, R8, R3, 0x144, 0x04
    K_ISETP_NE_AND         P1, PT, R8, RZ, PRED_PT, 0x28
    K_LD_E                 R4, R2, 0x100, 0x23
    K_LD_E                 R7, R2, 0x180, 0x23
    K_LD_E                 R0, R2, 0x0, 0x23
    K_LD_E                 R5, R2, 0x80, 0x3f
    K_ISETP_GE_U32_AND     P0, PT, R7, R4, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R5, R0, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R5, R0, PRED_P0, 0x2c
    K_SEL                  R4, R7, R4, PRED_P0, 0x28
    K_SEL                  R0, R5, R0, PRED_P0, 0x04
    K_SHFL_BFLY_I          PT, R7, R4, 0x10, 0x1f, 0x28
    K_SHFL_BFLY_I          PT, R5, R0, 0x10, 0x1f, 0x2e
    K_ISETP_GE_U32_AND     P0, PT, R7, R4, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R5, R0, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R5, R0, PRED_P0, 0x2c
    K_SEL                  R7, R7, R4, PRED_P0, 0x20
    K_SEL                  R5, R5, R0, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R3, R7, 0x8, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R2, R5, 0x8, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R3, R7, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R2, R5, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R2, R5, PRED_P0, 0x2c
    K_SEL                  R3, R3, R7, PRED_P0, 0x20
    K_SEL                  R2, R2, R5, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R0, R3, 0x4, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R4, R2, 0x4, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R0, R3, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R4, R2, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R4, R2, PRED_P0, 0x2c
    K_SEL                  R0, R0, R3, PRED_P0, 0x20
    K_SEL                  R4, R4, R2, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R6, R0, 0x2, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R5, R4, 0x2, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R6, R0, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R5, R4, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R5, R4, PRED_P0, 0x2c
    K_SEL                  R6, R6, R0, PRED_P0, 0x20
    K_SEL                  R5, R5, R4, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R3, R6, 0x1, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R2, R5, 0x1, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R3, R6, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R2, R5, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R2, R5, PRED_P0, 0x20
    K_EXIT                 0x2f, PRED_P1
    K_SEL                  R6, R3, R6, PRED_P0, 0x04
    K_MOV_C0               R2, 0x148, 0x20
    K_MOV_C0               R3, 0x14c, 0x28
    K_ST_E                 R2, 0x8, R6, 0x04
    K_EXIT                 0x2e
    K_END_KERNEL

sass_kernels_end:
    K_PACK_END
