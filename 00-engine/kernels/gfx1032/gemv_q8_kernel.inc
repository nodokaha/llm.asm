; gemv_q8_kernel.inc - y = W x, Q8_0 weights in SoA layout, f32 activations. RDNA2 (gfx1032).
;
; Q8_0-SoA (what the loader writes to VRAM): GGUF's 34-byte {f16 d, i8 q[32]}
; blocks are split into
;   Wq: N rows x K int8        (row r at Wq + r*K; 16-byte aligned loads)
;   Wd: N rows x K/32 f16      (row r at Wd + r*K/16)
; The packed GGUF layout puts every other block's q at an address = 2 mod 4;
; dword loads from there gave wrong sums on this queue (consistent with the
; low address bits being dropped). Repacking at upload avoids that and lets
; each lane fetch a block with two 16-byte loads. Weights left in RAM for the CPU keep the GGUF layout.
;
;   kernarg +0 Wq, +8 Wd, +16 x (f32[K]), +24 y (f32[N])
;           +32 u32 iters = K / 1024, +36 u32 K
;           +40 u32 acc: 0 -> y = W x, else y += W x (residual add)
; Launch: workgroup 256 (8 waves), grid = N * 8 work-items. Wave w of group g
; owns rows g*32 + w*4 .. +3; lane l walks blocks l, l+32, ...
; Requires N % 32 == 0 and K % 1024 == 0.
; Math per block: q = u - 128 with u = byte ^ 0x80, so
;   sum q*x = sum u*x - 128 * sum x   (v_cvt_f32_ubyteN needs no sign fixup)
; Reference source: gemv_q8_kernel.s (checked by verify_isa.sh).

%define GQ_X        16          ; v16..v47  x block (32 f32)
%define GQ_D        48          ; v48..v51  f16 scale per row
%define GQ_Q        52          ; v52..v83  32 packed quant dwords (4 rows x 8)
%define GQ_SX       84          ; -128 * sum(x block)
%define GQ_S        85          ; row block sum
%define GQ_T        86          ; temp
%define GQ_DF       87          ; f32 scale
%define GQ_ACC      88          ; v88..v91 row accumulators

AMD_KD amd_gemv_q8_kd, amd_gemv_q8_code, 44, 0, RSRC1_GFX10(96), RSRC2_KARG_TGIDX
amd_gemv_q8_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0          ; s4:5 Wq, s6:7 Wd, s8:9 x, s10:11 y
    S_LOAD      SMEM_LOAD_DWORDX2, 12, 0, 32        ; s12 iters, s13 K
    S_LOAD      SMEM_LOAD_DWORD, 39, 0, 40          ; s39 acc
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0       ; v1 = tid >> 5 (wave in group)
    V_VOP1      VOP1_READFIRSTLANE_B32, 14, V(1)    ; s14 = wave
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0          ; v1 = lane
    S_SOP2      SOP2_LSHL_B32, 15, 2, IK(5)         ; s15 = group * 32
    S_SOP2      SOP2_LSHL_B32, 14, 14, IK(2)
    S_SOP2      SOP2_ADD_U32, 14, 15, 14            ; s14 = r0
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(5), 1       ; v2 = lane * 32  (q offset)
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(7), 1       ; v3 = lane * 128 (x offset)
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(1), 1       ; v4 = lane * 2   (scale offset)
%assign k 0
%rep 4
    V_VOP1      VOP1_MOV_B32, GQ_ACC + k, IK(0)
%assign k k+1
%endrep
    S_MOV_B32_LIT 27, 0x80808080
    S_MOVK      28, 32 * 32                         ; q step per iteration
    S_MOVK      29, 32 * 128                        ; x step
    S_MOVK      38, 32 * 2                          ; scale step
    S_WAIT_LGKM0
    S_SOP2      SOP2_MUL_I32, 15, 14, 13            ; s15 = r0 * K
    S_SOP2      SOP2_ADD_U32, 16, 4, 15             ; s16:17 = q row r0
    S_SOP2      SOP2_ADDC_U32, 17, 5, IK(0)
%assign k 1
%rep 3
    S_SOP2      SOP2_ADD_U32, 16 + 2*k, 14 + 2*k, 13
    S_SOP2      SOP2_ADDC_U32, 17 + 2*k, 15 + 2*k, IK(0)
%assign k k+1
%endrep
    S_SOP2      SOP2_LSHR_B32, 26, 13, IK(4)        ; s26 = scale row bytes = K/16
    S_SOP2      SOP2_MUL_I32, 15, 14, 26
    S_SOP2      SOP2_ADD_U32, 30, 6, 15             ; s30:31 = scale row r0
    S_SOP2      SOP2_ADDC_U32, 31, 7, IK(0)
%assign k 1
%rep 3
    S_SOP2      SOP2_ADD_U32, 30 + 2*k, 28 + 2*k, 26
    S_SOP2      SOP2_ADDC_U32, 31 + 2*k, 29 + 2*k, IK(0)
%assign k k+1
%endrep
    S_SOP2      SOP2_LSHL_B32, 26, 14, IK(2)
    S_SOP2      SOP2_ADD_U32, 24, 10, 26            ; s24:25 = &y[r0]
    S_SOP2      SOP2_ADDC_U32, 25, 11, IK(0)
.loop:
%assign j 0
%rep 8
    G_LOADX     GLOBAL_LOAD_DWORDX4, GQ_X + 4*j, 3, 8, 16*j
%assign j j+1
%endrep
%assign k 0
%rep 4
    G_LOADX     GLOBAL_LOAD_USHORT, GQ_D + k, 4, 30 + 2*k, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, GQ_Q + 8*k, 2, 16 + 2*k, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, GQ_Q + 8*k + 4, 2, 16 + 2*k, 16
%assign k k+1
%endrep
    S_WAIT_VM0
    V_VOP2      VOP2_ADD_F32, GQ_SX, V(GQ_X), GQ_X + 1
%assign i 2
%rep 30
    V_VOP2      VOP2_ADD_F32, GQ_SX, V(GQ_X + i), GQ_SX
%assign i i+1
%endrep
    V_VOP2      VOP2_MUL_F32, GQ_SX, LIT, GQ_SX
    dd          0xC3000000                          ; -128.0f
%assign k 0
%rep 4
    V_VOP1      VOP1_MOV_B32, GQ_S, V(GQ_SX)
%assign j 0
%rep 8
    V_VOP2      VOP2_XOR_B32, GQ_Q + 8*k + j, 27, GQ_Q + 8*k + j
%assign n 0
%rep 4
    V_VOP1      VOP1_CVT_F32_UBYTE0 + n, GQ_T, V(GQ_Q + 8*k + j)
    V_VOP2      VOP2_FMAC_F32, GQ_S, V(GQ_T), GQ_X + 4*j + n
%assign n n+1
%endrep
%assign j j+1
%endrep
    V_VOP1      VOP1_CVT_F32_F16, GQ_DF, V(GQ_D + k)
    V_VOP2      VOP2_FMAC_F32, GQ_ACC + k, V(GQ_DF), GQ_S
%assign k k+1
%endrep
    V_VOP2      VOP2_ADD_NC_U32, 2, 28, 2
    V_VOP2      VOP2_ADD_NC_U32, 3, 29, 3
    V_VOP2      VOP2_ADD_NC_U32, 4, 38, 4
    S_SOP2      SOP2_SUB_U32, 12, 12, IK(1)
    S_SOPC      SOPC_CMP_LG_U32, 12, IK(0)
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop
    ; butterfly-reduce the 4 accumulators across the 32 lanes
%assign k 0
%rep 4
%assign m 16
%rep 5
    DS_SWIZZLE  GQ_T, GQ_ACC + k, SWZ_XOR(m)
    S_WAIT_LGKM0
    V_VOP2      VOP2_ADD_F32, GQ_ACC + k, V(GQ_ACC + k), GQ_T
%assign m m/2
%endrep
%assign k k+1
%endrep
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)      ; lane 0 stores y[r0..r0+3]
    V_VOP1      VOP1_MOV_B32, 2, IK(0)
    S_SOPC      SOPC_CMP_EQ_U32, 39, IK(0)
    S_CBRANCH   SOPP_CBRANCH_SCC1, .store
    G_LOADX     GLOBAL_LOAD_DWORDX4, 92, 2, 24, 0   ; residual: y[r0..r0+3] += acc
    S_WAIT_VM0
%assign k 0
%rep 4
    V_VOP2      VOP2_ADD_F32, GQ_ACC + k, V(GQ_ACC + k), 92 + k
%assign k k+1
%endrep
.store:
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, GQ_ACC, 24, 0
    S_ENDPGM
amd_gemv_q8_code_end:
    S_CODE_END_PAD
amd_gemv_q8_end:
%define AMD_GEMV_Q8_SIZE (amd_gemv_q8_end - amd_gemv_q8_kd)
