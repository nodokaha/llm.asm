; attn_kernel.inc - decode attention, one q head per workgroup. RDNA2 (gfx1032).
;   kernarg +0 q (f32 heads of 128), +8 K cache, +16 V cache (layer base, [kvh][max_seq][128]),
;           +24 out (f32 heads of 128), +32 P (+8 u32 n = pos + 1),
;           +40 u32 max_seq (multiple of 8), +44 u32 log2(nq / nkv), +48 f32 1/sqrt(128)
; Launch: nq workgroups of 256; dispatch LDS = 576 + 4 * max_seq bytes
;   LDS: +0 max partials, +32 sum partials, +64 q (later: second-half partial o), +576 scores.
; Phase 1: thread t scores rows t, t+256, ... (rows n..n8-1 get -inf). Phase 2: p = exp(s - max).
; Phase 3: thread (half, d) sums p[t] V[t][d] over t = half, half+2, ...; row index clamped
; to n-1 so unwritten cache rows never feed NaN into 0 * V.
; Generated from attn_kernel.s by the s2inc translator; verify_isa.sh checks the bytes.

AMD_KD amd_attn_kd, amd_attn_code, 52, 0, RSRC1_GFX10(80), RSRC2_KARG_TGIDX
amd_attn_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0                      ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 32                    ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORD, 16, 0, 48                      ; s_load_dword s16, s[0:1], 0x30
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_LOAD      SMEM_LOAD_DWORD, 17, 12, 8                      ; s_load_dword s17, s[12:13], 0x8
    S_SOP2      SOP2_LSHR_B32, 18, 2, 15                        ; s_lshr_b32 s18, s2, s15
    S_SOP2      SOP2_LSHL_B32, 19, 14, IK(9)                    ; s_lshl_b32 s19, s14, 9
    S_SOP2      SOP2_MUL_I32, 18, 18, 19                        ; s_mul_i32 s18, s18, s19
    S_SOP2      SOP2_ADD_U32, 6, 6, 18                          ; s_add_u32 s6, s6, s18
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                      ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_ADD_U32, 8, 8, 18                          ; s_add_u32 s8, s8, s18
    S_SOP2      SOP2_ADDC_U32, 9, 9, IK(0)                      ; s_addc_u32 s9, s9, 0
    S_SOP2      SOP2_LSHL_B32, 19, 2, IK(9)                     ; s_lshl_b32 s19, s2, 9
    S_SOP2      SOP2_ADD_U32, 4, 4, 19                          ; s_add_u32 s4, s4, s19
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                      ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_ADD_U32, 10, 10, 19                        ; s_add_u32 s10, s10, s19
    S_SOP2      SOP2_ADDC_U32, 11, 11, IK(0)                    ; s_addc_u32 s11, s11, 0
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                   ; v_lshlrev_b32 v1, 2, v0
    V_VOP2      VOP2_AND_B32, 2, LIT, 1                         ; v_and_b32 v2, 0x1fc, v1
    dd          0x000001FC
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 2, 4, 0                   ; global_load_dword v3, v2, s[4:5]
    S_WAIT_VM0                                                  ; s_waitcnt vmcnt(0)
    DS_WRITE    DS_WRITE_B32, 2, 3, 64                          ; ds_write_b32 v2, v3 offset:64
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                   ; s_barrier
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_ADD_U32, 20, 17, IK(7)                     ; s_add_u32 s20, s17, 7
    S_SOP2      SOP2_AND_B32, 20, 20, (192 + 8)                 ; s_and_b32 s20, s20, -8
    S_SOP2      SOP2_ADD_U32, 21, 20, LIT                       ; s_add_u32 s21, s20, 0xff
    dd          0x000000FF
    S_SOP2      SOP2_LSHR_B32, 21, 21, IK(8)                    ; s_lshr_b32 s21, s21, 8
    V_VOP1      VOP1_MOV_B32, 4, LIT                            ; v_mov_b32 v4, 0xff800000
    dd          0xFF800000
    V_VOP1      VOP1_MOV_B32, 5, V(0)                           ; v_mov_b32 v5, v0
.score:
    V_VOPC      VOPC_GT_U32, 20, 5                              ; v_cmp_gt_u32 vcc_lo, s20, v5
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 22, R_VCC_LO             ; s_and_saveexec_b32 s22, vcc_lo
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(9), 5                   ; v_lshlrev_b32 v6, 9, v5
    V_VOP1      VOP1_MOV_B32, 7, IK(0)                          ; v_mov_b32 v7, 0
    V_VOP1      VOP1_MOV_B32, 8, IK(64)                         ; v_mov_b32 v8, 64
    S_SOP1      SOP1_MOV_B32, 23, IK(4)                         ; s_mov_b32 s23, 4
.chunk:
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 6, 6, 0                ; global_load_dwordx4 v[16:19], v6, s[6:7] offset:0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 6, 6, 16               ; global_load_dwordx4 v[20:23], v6, s[6:7] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 6, 6, 32               ; global_load_dwordx4 v[24:27], v6, s[6:7] offset:32
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 6, 6, 48               ; global_load_dwordx4 v[28:31], v6, s[6:7] offset:48
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 6, 6, 64               ; global_load_dwordx4 v[32:35], v6, s[6:7] offset:64
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 6, 6, 80               ; global_load_dwordx4 v[36:39], v6, s[6:7] offset:80
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 6, 6, 96               ; global_load_dwordx4 v[40:43], v6, s[6:7] offset:96
    G_LOADX     GLOBAL_LOAD_DWORDX4, 44, 6, 6, 112              ; global_load_dwordx4 v[44:47], v6, s[6:7] offset:112
    DS_READ     DS_READ_B128, 48, 8, 0                          ; ds_read_b128 v[48:51], v8 offset:0
    DS_READ     DS_READ_B128, 52, 8, 16                         ; ds_read_b128 v[52:55], v8 offset:16
    DS_READ     DS_READ_B128, 56, 8, 32                         ; ds_read_b128 v[56:59], v8 offset:32
    DS_READ     DS_READ_B128, 60, 8, 48                         ; ds_read_b128 v[60:63], v8 offset:48
    DS_READ     DS_READ_B128, 64, 8, 64                         ; ds_read_b128 v[64:67], v8 offset:64
    DS_READ     DS_READ_B128, 68, 8, 80                         ; ds_read_b128 v[68:71], v8 offset:80
    DS_READ     DS_READ_B128, 72, 8, 96                         ; ds_read_b128 v[72:75], v8 offset:96
    DS_READ     DS_READ_B128, 76, 8, 112                        ; ds_read_b128 v[76:79], v8 offset:112
    S_WAITCNT   0, WAIT_NONE_EXP, 0                             ; s_waitcnt vmcnt(0) lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 7, V(16), 48                     ; v_fmac_f32 v7, v16, v48
    V_VOP2      VOP2_FMAC_F32, 7, V(17), 49                     ; v_fmac_f32 v7, v17, v49
    V_VOP2      VOP2_FMAC_F32, 7, V(18), 50                     ; v_fmac_f32 v7, v18, v50
    V_VOP2      VOP2_FMAC_F32, 7, V(19), 51                     ; v_fmac_f32 v7, v19, v51
    V_VOP2      VOP2_FMAC_F32, 7, V(20), 52                     ; v_fmac_f32 v7, v20, v52
    V_VOP2      VOP2_FMAC_F32, 7, V(21), 53                     ; v_fmac_f32 v7, v21, v53
    V_VOP2      VOP2_FMAC_F32, 7, V(22), 54                     ; v_fmac_f32 v7, v22, v54
    V_VOP2      VOP2_FMAC_F32, 7, V(23), 55                     ; v_fmac_f32 v7, v23, v55
    V_VOP2      VOP2_FMAC_F32, 7, V(24), 56                     ; v_fmac_f32 v7, v24, v56
    V_VOP2      VOP2_FMAC_F32, 7, V(25), 57                     ; v_fmac_f32 v7, v25, v57
    V_VOP2      VOP2_FMAC_F32, 7, V(26), 58                     ; v_fmac_f32 v7, v26, v58
    V_VOP2      VOP2_FMAC_F32, 7, V(27), 59                     ; v_fmac_f32 v7, v27, v59
    V_VOP2      VOP2_FMAC_F32, 7, V(28), 60                     ; v_fmac_f32 v7, v28, v60
    V_VOP2      VOP2_FMAC_F32, 7, V(29), 61                     ; v_fmac_f32 v7, v29, v61
    V_VOP2      VOP2_FMAC_F32, 7, V(30), 62                     ; v_fmac_f32 v7, v30, v62
    V_VOP2      VOP2_FMAC_F32, 7, V(31), 63                     ; v_fmac_f32 v7, v31, v63
    V_VOP2      VOP2_FMAC_F32, 7, V(32), 64                     ; v_fmac_f32 v7, v32, v64
    V_VOP2      VOP2_FMAC_F32, 7, V(33), 65                     ; v_fmac_f32 v7, v33, v65
    V_VOP2      VOP2_FMAC_F32, 7, V(34), 66                     ; v_fmac_f32 v7, v34, v66
    V_VOP2      VOP2_FMAC_F32, 7, V(35), 67                     ; v_fmac_f32 v7, v35, v67
    V_VOP2      VOP2_FMAC_F32, 7, V(36), 68                     ; v_fmac_f32 v7, v36, v68
    V_VOP2      VOP2_FMAC_F32, 7, V(37), 69                     ; v_fmac_f32 v7, v37, v69
    V_VOP2      VOP2_FMAC_F32, 7, V(38), 70                     ; v_fmac_f32 v7, v38, v70
    V_VOP2      VOP2_FMAC_F32, 7, V(39), 71                     ; v_fmac_f32 v7, v39, v71
    V_VOP2      VOP2_FMAC_F32, 7, V(40), 72                     ; v_fmac_f32 v7, v40, v72
    V_VOP2      VOP2_FMAC_F32, 7, V(41), 73                     ; v_fmac_f32 v7, v41, v73
    V_VOP2      VOP2_FMAC_F32, 7, V(42), 74                     ; v_fmac_f32 v7, v42, v74
    V_VOP2      VOP2_FMAC_F32, 7, V(43), 75                     ; v_fmac_f32 v7, v43, v75
    V_VOP2      VOP2_FMAC_F32, 7, V(44), 76                     ; v_fmac_f32 v7, v44, v76
    V_VOP2      VOP2_FMAC_F32, 7, V(45), 77                     ; v_fmac_f32 v7, v45, v77
    V_VOP2      VOP2_FMAC_F32, 7, V(46), 78                     ; v_fmac_f32 v7, v46, v78
    V_VOP2      VOP2_FMAC_F32, 7, V(47), 79                     ; v_fmac_f32 v7, v47, v79
    V_VOP2      VOP2_ADD_NC_U32, 6, LIT, 6                      ; v_add_nc_u32 v6, 0x80, v6
    dd          0x00000080
    V_VOP2      VOP2_ADD_NC_U32, 8, LIT, 8                      ; v_add_nc_u32 v8, 0x80, v8
    dd          0x00000080
    S_SOP2      SOP2_SUB_U32, 23, 23, IK(1)                     ; s_sub_u32 s23, s23, 1
    S_SOPC      SOPC_CMP_LG_U32, 23, IK(0)                      ; s_cmp_lg_u32 s23, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .chunk                       ; s_cbranch_scc1 .Lchunk
    V_VOP2      VOP2_MUL_F32, 7, 16, 7                          ; v_mul_f32 v7, s16, v7
    V_VOPC      VOPC_GT_U32, 17, 5                              ; v_cmp_gt_u32 vcc_lo, s17, v5
    V_VOP2      VOP2_CNDMASK_B32, 7, LIT, 7                     ; v_cndmask_b32 v7, 0xff800000, v7, vcc_lo
    dd          0xFF800000
    V_VOP2      VOP2_MAX_F32, 4, V(4), 7                        ; v_max_f32 v4, v4, v7
    V_VOP2      VOP2_LSHLREV_B32, 9, IK(2), 5                   ; v_lshlrev_b32 v9, 2, v5
    DS_WRITE    DS_WRITE_B32, 9, 7, 576                         ; ds_write_b32 v9, v7 offset:576
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 22                     ; s_mov_b32 exec_lo, s22
    V_VOP2      VOP2_ADD_NC_U32, 5, LIT, 5                      ; v_add_nc_u32 v5, 0x100, v5
    dd          0x00000100
    S_SOP2      SOP2_SUB_U32, 21, 21, IK(1)                     ; s_sub_u32 s21, s21, 1
    S_SOPC      SOPC_CMP_LG_U32, 21, IK(0)                      ; s_cmp_lg_u32 s21, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .score                       ; s_cbranch_scc1 .Lscore
    DS_SWIZZLE  9, 4, SWZ_XOR(16)                               ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,16)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 9                        ; v_max_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(8)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,8)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 9                        ; v_max_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(4)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,4)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 9                        ; v_max_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(2)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,2)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 9                        ; v_max_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(1)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,1)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 9                        ; v_max_f32 v4, v4, v9
    V_VOP2      VOP2_LSHRREV_B32, 10, IK(5), 0                  ; v_lshrrev_b32 v10, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 10, IK(2), 10                 ; v_lshlrev_b32 v10, 2, v10
    DS_WRITE    DS_WRITE_B32, 10, 4, 0                          ; ds_write_b32 v10, v4
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                   ; s_barrier
    V_VOP1      VOP1_MOV_B32, 11, IK(0)                         ; v_mov_b32 v11, 0
    DS_READ     DS_READ_B128, 12, 11, 0                         ; ds_read_b128 v[12:15], v11
    DS_READ     DS_READ_B128, 16, 11, 16                        ; ds_read_b128 v[16:19], v11 offset:16
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 12, V(12), 13                     ; v_max_f32 v12, v12, v13
    V_VOP2      VOP2_MAX_F32, 12, V(14), 12                     ; v_max_f32 v12, v14, v12
    V_VOP2      VOP2_MAX_F32, 12, V(15), 12                     ; v_max_f32 v12, v15, v12
    V_VOP2      VOP2_MAX_F32, 12, V(16), 12                     ; v_max_f32 v12, v16, v12
    V_VOP2      VOP2_MAX_F32, 12, V(17), 12                     ; v_max_f32 v12, v17, v12
    V_VOP2      VOP2_MAX_F32, 12, V(18), 12                     ; v_max_f32 v12, v18, v12
    V_VOP2      VOP2_MAX_F32, 12, V(19), 12                     ; v_max_f32 v12, v19, v12
    V_VOP1      VOP1_MOV_B32, 4, IK(0)                          ; v_mov_b32 v4, 0
    V_VOP1      VOP1_MOV_B32, 5, V(0)                           ; v_mov_b32 v5, v0
    S_SOP2      SOP2_ADD_U32, 21, 20, LIT                       ; s_add_u32 s21, s20, 0xff
    dd          0x000000FF
    S_SOP2      SOP2_LSHR_B32, 21, 21, IK(8)                    ; s_lshr_b32 s21, s21, 8
.exp:
    V_VOPC      VOPC_GT_U32, 20, 5                              ; v_cmp_gt_u32 vcc_lo, s20, v5
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 22, R_VCC_LO             ; s_and_saveexec_b32 s22, vcc_lo
    V_VOP2      VOP2_LSHLREV_B32, 9, IK(2), 5                   ; v_lshlrev_b32 v9, 2, v5
    DS_READ     DS_READ_B32, 7, 9, 576                          ; ds_read_b32 v7, v9 offset:576
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_SUB_F32, 7, V(7), 12                       ; v_sub_f32 v7, v7, v12
    V_VOP2      VOP2_MUL_F32, 7, LIT, 7                         ; v_mul_f32 v7, 0x3fb8aa3b, v7
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 7, V(7)                           ; v_exp_f32 v7, v7
    V_VOP2      VOP2_ADD_F32, 4, V(4), 7                        ; v_add_f32 v4, v4, v7
    DS_WRITE    DS_WRITE_B32, 9, 7, 576                         ; ds_write_b32 v9, v7 offset:576
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 22                     ; s_mov_b32 exec_lo, s22
    V_VOP2      VOP2_ADD_NC_U32, 5, LIT, 5                      ; v_add_nc_u32 v5, 0x100, v5
    dd          0x00000100
    S_SOP2      SOP2_SUB_U32, 21, 21, IK(1)                     ; s_sub_u32 s21, s21, 1
    S_SOPC      SOPC_CMP_LG_U32, 21, IK(0)                      ; s_cmp_lg_u32 s21, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .exp                         ; s_cbranch_scc1 .Lexp
    DS_SWIZZLE  9, 4, SWZ_XOR(16)                               ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,16)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 9                        ; v_add_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(8)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,8)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 9                        ; v_add_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(4)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,4)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 9                        ; v_add_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(2)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,2)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 9                        ; v_add_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(1)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,1)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 9                        ; v_add_f32 v4, v4, v9
    DS_WRITE    DS_WRITE_B32, 10, 4, 32                         ; ds_write_b32 v10, v4 offset:32
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                   ; s_barrier
    DS_READ     DS_READ_B128, 12, 11, 32                        ; ds_read_b128 v[12:15], v11 offset:32
    DS_READ     DS_READ_B128, 16, 11, 48                        ; ds_read_b128 v[16:19], v11 offset:48
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 12, V(12), 13                     ; v_add_f32 v12, v12, v13
    V_VOP2      VOP2_ADD_F32, 12, V(14), 12                     ; v_add_f32 v12, v14, v12
    V_VOP2      VOP2_ADD_F32, 12, V(15), 12                     ; v_add_f32 v12, v15, v12
    V_VOP2      VOP2_ADD_F32, 12, V(16), 12                     ; v_add_f32 v12, v16, v12
    V_VOP2      VOP2_ADD_F32, 12, V(17), 12                     ; v_add_f32 v12, v17, v12
    V_VOP2      VOP2_ADD_F32, 12, V(18), 12                     ; v_add_f32 v12, v18, v12
    V_VOP2      VOP2_ADD_F32, 12, V(19), 12                     ; v_add_f32 v12, v19, v12
    V_VOP1      VOP1_RCP_F32, 12, V(12)                         ; v_rcp_f32 v12, v12
    V_VOP2      VOP2_AND_B32, 13, LIT, 1                        ; v_and_b32 v13, 0x1fc, v1
    dd          0x000001FC
    V_VOP2      VOP2_LSHRREV_B32, 14, IK(7), 0                  ; v_lshrrev_b32 v14, 7, v0
    S_SOP2      SOP2_SUB_U32, 24, 17, IK(1)                     ; s_sub_u32 s24, s17, 1
    V_VOP1      VOP1_MOV_B32, 4, IK(0)                          ; v_mov_b32 v4, 0
    S_SOP2      SOP2_LSHR_B32, 21, 20, IK(3)                    ; s_lshr_b32 s21, s20, 3
.pv:
    V_VOP2      VOP2_ADD_NC_U32, 20, IK(0), 14                  ; v_add_nc_u32 v20, 0, v14
    V_VOP2      VOP2_LSHLREV_B32, 24, IK(2), 20                 ; v_lshlrev_b32 v24, 2, v20
    V_VOP2      VOP2_MIN_U32, 20, 24, 20                        ; v_min_u32 v20, s24, v20
    V_VOP2      VOP2_LSHLREV_B32, 20, IK(9), 20                 ; v_lshlrev_b32 v20, 9, v20
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 13                  ; v_add_nc_u32 v20, v20, v13
    V_VOP2      VOP2_ADD_NC_U32, 21, IK(2), 14                  ; v_add_nc_u32 v21, 2, v14
    V_VOP2      VOP2_LSHLREV_B32, 25, IK(2), 21                 ; v_lshlrev_b32 v25, 2, v21
    V_VOP2      VOP2_MIN_U32, 21, 24, 21                        ; v_min_u32 v21, s24, v21
    V_VOP2      VOP2_LSHLREV_B32, 21, IK(9), 21                 ; v_lshlrev_b32 v21, 9, v21
    V_VOP2      VOP2_ADD_NC_U32, 21, V(21), 13                  ; v_add_nc_u32 v21, v21, v13
    V_VOP2      VOP2_ADD_NC_U32, 22, IK(4), 14                  ; v_add_nc_u32 v22, 4, v14
    V_VOP2      VOP2_LSHLREV_B32, 26, IK(2), 22                 ; v_lshlrev_b32 v26, 2, v22
    V_VOP2      VOP2_MIN_U32, 22, 24, 22                        ; v_min_u32 v22, s24, v22
    V_VOP2      VOP2_LSHLREV_B32, 22, IK(9), 22                 ; v_lshlrev_b32 v22, 9, v22
    V_VOP2      VOP2_ADD_NC_U32, 22, V(22), 13                  ; v_add_nc_u32 v22, v22, v13
    V_VOP2      VOP2_ADD_NC_U32, 23, IK(6), 14                  ; v_add_nc_u32 v23, 6, v14
    V_VOP2      VOP2_LSHLREV_B32, 27, IK(2), 23                 ; v_lshlrev_b32 v27, 2, v23
    V_VOP2      VOP2_MIN_U32, 23, 24, 23                        ; v_min_u32 v23, s24, v23
    V_VOP2      VOP2_LSHLREV_B32, 23, IK(9), 23                 ; v_lshlrev_b32 v23, 9, v23
    V_VOP2      VOP2_ADD_NC_U32, 23, V(23), 13                  ; v_add_nc_u32 v23, v23, v13
    G_LOADX     GLOBAL_LOAD_DWORD, 28, 20, 8, 0                 ; global_load_dword v28, v20, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 29, 21, 8, 0                 ; global_load_dword v29, v21, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 30, 22, 8, 0                 ; global_load_dword v30, v22, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 31, 23, 8, 0                 ; global_load_dword v31, v23, s[8:9]
    DS_READ     DS_READ_B32, 32, 24, 576                        ; ds_read_b32 v32, v24 offset:576
    DS_READ     DS_READ_B32, 33, 25, 576                        ; ds_read_b32 v33, v25 offset:576
    DS_READ     DS_READ_B32, 34, 26, 576                        ; ds_read_b32 v34, v26 offset:576
    DS_READ     DS_READ_B32, 35, 27, 576                        ; ds_read_b32 v35, v27 offset:576
    S_WAITCNT   0, WAIT_NONE_EXP, 0                             ; s_waitcnt vmcnt(0) lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 4, V(28), 32                     ; v_fmac_f32 v4, v28, v32
    V_VOP2      VOP2_FMAC_F32, 4, V(29), 33                     ; v_fmac_f32 v4, v29, v33
    V_VOP2      VOP2_FMAC_F32, 4, V(30), 34                     ; v_fmac_f32 v4, v30, v34
    V_VOP2      VOP2_FMAC_F32, 4, V(31), 35                     ; v_fmac_f32 v4, v31, v35
    V_VOP2      VOP2_ADD_NC_U32, 14, IK(8), 14                  ; v_add_nc_u32 v14, 8, v14
    S_SOP2      SOP2_SUB_U32, 21, 21, IK(1)                     ; s_sub_u32 s21, s21, 1
    S_SOPC      SOPC_CMP_LG_U32, 21, IK(0)                      ; s_cmp_lg_u32 s21, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .pv                          ; s_cbranch_scc1 .Lpv
    V_VOPC      VOPC_LT_U32, LIT, 0                             ; v_cmp_lt_u32 vcc_lo, 0x7f, v0
    dd          0x0000007F
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 22, R_VCC_LO             ; s_and_saveexec_b32 s22, vcc_lo
    DS_WRITE    DS_WRITE_B32, 13, 4, 64                         ; ds_write_b32 v13, v4 offset:64
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 22                     ; s_mov_b32 exec_lo, s22
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                   ; s_barrier
    V_VOPC      VOPC_GT_U32, LIT, 0                             ; v_cmp_gt_u32 vcc_lo, 0x80, v0
    dd          0x00000080
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 22, R_VCC_LO             ; s_and_saveexec_b32 s22, vcc_lo
    DS_READ     DS_READ_B32, 15, 13, 64                         ; ds_read_b32 v15, v13 offset:64
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 15                       ; v_add_f32 v4, v4, v15
    V_VOP2      VOP2_MUL_F32, 4, V(4), 12                       ; v_mul_f32 v4, v4, v12
    G_STOREX    GLOBAL_STORE_DWORD, 13, 4, 10, 0                ; global_store_dword v13, v4, s[10:11]
    S_ENDPGM                                                    ; s_endpgm
amd_attn_code_end:
    S_CODE_END_PAD
amd_attn_end:
%define AMD_ATTN_SIZE (amd_attn_end - amd_attn_kd)
