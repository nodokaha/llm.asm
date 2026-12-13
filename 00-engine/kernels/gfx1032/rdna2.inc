; ============================================================================
; rdna2.inc - Hand-assembler macros for AMD RDNA2 (gfx10.3, gfx1030..gfx1036)
;
; Each macro emits the raw machine-code dwords of one instruction. Encodings
; follow the "RDNA2 Instruction Set Architecture" reference guide and are
; checked byte-for-byte against `llvm-mc -mcpu=gfx1032` by verify_isa.sh.
;
; Operand conventions (all numeric):
;   SGPR n        -> n            (s0..s105)
;   VCC_LO / EXEC -> 106 / 126    (see R_* below)
;   VGPR n        -> n            (vector-only fields: VDST, VSRC1, ADDR, DATA)
;   VOP SRC0      -> use V(n) for a VGPR, the plain number for an SGPR,
;                    IK(k) for an inline integer 0..64, LIT for a literal.
; ============================================================================

%ifndef RDNA2_INC
%define RDNA2_INC

%define V(n)        (256 + (n))
%define IK(k)       (128 + (k))         ; inline integer constant 0..64
%define LIT         255                 ; 32-bit literal follows the instruction
%define R_VCC_LO    106
%define R_VCC_HI    107
%define R_NULL      125
%define R_EXEC_LO   126
%define R_M0        124

; ---------------------------------------------------------------- SOPP ------
%define SOPP_ENDPGM     0x01
%define SOPP_BRANCH     0x02
%define SOPP_CBRANCH_SCC0 0x04
%define SOPP_CBRANCH_SCC1 0x05
%define SOPP_CBRANCH_VCCNZ 0x07
%define SOPP_BARRIER    0x0A
%define SOPP_WAITCNT    0x0C
%define SOPP_CODE_END   0x1F

%macro S_ENDPGM 0
    dd 0xBF800000 | (SOPP_ENDPGM << 16)
%endmacro

; S_CBRANCH op, label   (branch offset in dwords from the next instruction)
%macro S_CBRANCH 2
    dd 0xBF800000 | ((%1) << 16) | ((((%2) - ($ + 4)) / 4) & 0xFFFF)
%endmacro

%macro S_BARRIER 0
    dd 0xBF800000 | (SOPP_BARRIER << 16)
%endmacro

; S_WAITCNT vmcnt, expcnt, lgkmcnt   (pass 63/7/63 for "don't wait")
%macro S_WAITCNT 3
    dd 0xBF800000 | (SOPP_WAITCNT << 16) | ((%1) & 0xF) | (((%1) >> 4) << 14) | ((%2) << 4) | ((%3) << 8)
%endmacro
%define WAIT_NONE_VM    63
%define WAIT_NONE_EXP   7
%define WAIT_NONE_LGKM  63

%macro S_WAIT_LGKM0 0
    S_WAITCNT WAIT_NONE_VM, WAIT_NONE_EXP, 0
%endmacro
%macro S_WAIT_VM0 0
    S_WAITCNT 0, WAIT_NONE_EXP, WAIT_NONE_LGKM
%endmacro

; Pad with s_code_end: the instruction prefetcher may read up to 3 cache lines
; past the last instruction of a kernel.
%macro S_CODE_END_PAD 0
    times 64 dd 0xBF800000 | (SOPP_CODE_END << 16)
%endmacro

; ---------------------------------------------------------------- SOP1 ------
%define SOP1_MOV_B32            0x03
%define SOP1_AND_SAVEEXEC_B32   0x3C

; S_SOP1 op, sdst, ssrc0
%macro S_SOP1 3
    dd 0xBE800000 | ((%2) << 16) | ((%1) << 8) | (%3)
%endmacro
%macro S_MOV_B32_LIT 2              ; sdst, imm32
    S_SOP1 SOP1_MOV_B32, %1, LIT
    dd %2
%endmacro

; ---------------------------------------------------------------- SOP2 ------
%define SOP2_ADD_U32    0x00
%define SOP2_SUB_U32    0x01
%define SOP2_ADDC_U32   0x04
%define SOP2_CSELECT_B32 0x0A
%define SOP2_CSELECT_B64 0x0B
%define SOP2_AND_B32    0x0E
%define SOP2_OR_B32     0x10
%define SOP2_LSHL_B32   0x1E
%define SOP2_LSHR_B32   0x20
%define SOP2_MUL_I32    0x26

; S_SOP2 op, sdst, ssrc0, ssrc1
%macro S_SOP2 4
    dd 0x80000000 | ((%1) << 23) | ((%2) << 16) | ((%4) << 8) | (%3)
%endmacro

; ---------------------------------------------------------------- SOPK ------
%define SOPK_MOVK_I32   0x00

; S_MOVK sdst, imm16 (sign-extended)
%macro S_MOVK 2
    dd 0xB0000000 | (SOPK_MOVK_I32 << 23) | ((%1) << 16) | ((%2) & 0xFFFF)
%endmacro

; S_SOPK op, sdst, imm16
%macro S_SOPK 3
    dd 0xB0000000 | ((%1) << 23) | ((%2) << 16) | ((%3) & 0xFFFF)
%endmacro

; ---------------------------------------------------------------- SOPC ------
%define SOPC_CMP_EQ_U32 0x06
%define SOPC_CMP_LG_U32 0x07
%define SOPC_CMP_LT_U32 0x0A
%define SOPC_CMP_LG_U64 0x13

; S_SOPC op, ssrc0, ssrc1
%macro S_SOPC 3
    dd 0xBF000000 | ((%1) << 16) | ((%3) << 8) | (%2)
%endmacro

; ---------------------------------------------------------------- SMEM ------
%define SMEM_LOAD_DWORD     0x00
%define SMEM_LOAD_DWORDX2   0x01
%define SMEM_LOAD_DWORDX4   0x02
%define SMEM_LOAD_DWORDX8   0x03

; S_LOAD op, sdst, sbase(even), byte_offset
%macro S_LOAD 4
    dd 0xF4000000 | ((%1) << 18) | ((%2) << 6) | ((%3) >> 1)
    dd (R_NULL << 25) | ((%4) & 0x1FFFFF)
%endmacro

; ---------------------------------------------------------------- VOP1 ------
%define VOP1_MOV_B32    0x01
%define VOP1_READFIRSTLANE_B32 0x02     ; vdst field = SGPR destination
%define VOP1_CVT_F32_I32 0x05
%define VOP1_CVT_F32_U32 0x06
%define VOP1_CVT_F32_F16 0x0B
%define VOP1_EXP_F32    0x25             ; 2^x
%define VOP1_RCP_F32    0x2A
%define VOP1_RSQ_F32    0x2E
%define VOP1_CVT_F32_UBYTE0 0x11
%define VOP1_CVT_F32_UBYTE1 0x12
%define VOP1_CVT_F32_UBYTE2 0x13
%define VOP1_CVT_F32_UBYTE3 0x14

; V_VOP1 op, vdst, src0
%macro V_VOP1 3
    dd 0x7E000000 | ((%2) << 17) | ((%1) << 9) | (%3)
%endmacro

; ---------------------------------------------------------------- VOP2 ------
%define VOP2_CNDMASK_B32    0x01             ; vdst = vcc ? vsrc1 : src0
%define VOP2_ADD_F32        0x03
%define VOP2_SUB_F32        0x04
%define VOP2_MUL_F32        0x08
%define VOP2_MUL_U32_U24    0x0B
%define VOP2_MAX_F32        0x10
%define VOP2_MIN_U32        0x13
%define VOP2_LSHRREV_B32    0x16
%define VOP2_AND_B32        0x1B
%define VOP2_FMAC_F32       0x2B
%define VOP2_LSHLREV_B32    0x1A
%define VOP2_XOR_B32        0x1D
%define VOP2_ADD_NC_U32     0x25
%define VOP2_SUB_NC_U32     0x26

; V_VOP2 op, vdst, src0, vsrc1
%macro V_VOP2 4
    dd ((%1) << 25) | ((%2) << 17) | ((%4) << 9) | (%3)
%endmacro

; ---------------------------------------------------------------- VOPC ------
%define VOPC_EQ_F32     0x02
%define VOPC_GT_F32     0x04
%define VOPC_LT_U32     0xC1
%define VOPC_GT_U32     0xC4
%define VOP3_CMP_LT_U32 0xC1             ; VOPC in VOP3 form: same opcode
%define VOP3_BFE_I32    0x149
%define VOP3_AND_OR_B32 0x371
%define VOP3_BFI_B32    0x14A
%define VOP3_PERM_B32   0x344

; V_VOPC op, src0, vsrc1   (writes VCC_LO in wave32)
%macro V_VOPC 3
    dd 0x7C000000 | ((%1) << 17) | ((%3) << 9) | (%2)
%endmacro

; V_CMP_E64 op, sdst, src0, src1 - VOPC in VOP3 form, result to an SGPR
; src2 is unused and ignored by the hardware; it is set to inline 0 (0x80) as
; LLVM 23 does. Older llvm-mc writes 0 there; verify_isa.sh masks the field.
%macro V_CMP_E64 4
    dd 0xD4000000 | ((%1) << 16) | (%2)
    dd (%3) | ((%4) << 9) | (IK(0) << 18)
%endmacro

; V_VOP3 op(10-bit), vdst, src0, src1, src2, mods_hi, mods_lo
;   mods_hi = encoding bits 15:8 (clamp, op_sel, abs; or sdst for VOP3b)
;   mods_lo = encoding bits 31:27 (neg, omod)
%macro V_VOP3 7
    dd 0xD4000000 | ((%1) << 16) | ((%6) << 8) | (%2)
    dd (%3) | ((%4) << 9) | ((%5) << 18) | ((%7) << 27)
%endmacro

; ------------------------------------------------------- FLAT / GLOBAL -----
%define GLOBAL_LOAD_SBYTE   0x09
%define GLOBAL_LOAD_USHORT  0x0A
%define GLOBAL_LOAD_DWORD   0x0C
%define GLOBAL_LOAD_DWORDX2 0x0D
%define GLOBAL_LOAD_DWORDX4 0x0E
%define GLOBAL_STORE_DWORD  0x1C
%define GLOBAL_STORE_DWORDX4 0x1E

; G_LOADX op, vdst, vaddr(32-bit offset), saddr(even sgpr pair), imm_offset (-2048..2047)
%macro G_LOADX 5
    dd 0xDC000000 | ((%1) << 18) | (2 << 14) | ((%5) & 0xFFF)
    dd ((%2) << 24) | ((%4) << 16) | (%3)
%endmacro

; G_LOAD vdst, vaddr, saddr, imm_offset   (one dword)
%macro G_LOAD 4
    G_LOADX GLOBAL_LOAD_DWORD, %1, %2, %3, %4
%endmacro

; G_STOREX op, vaddr(32-bit offset), vdata, saddr(even sgpr pair), imm_offset
%macro G_STOREX 5
    dd 0xDC000000 | ((%1) << 18) | (2 << 14) | ((%5) & 0xFFF)
    dd ((%4) << 16) | ((%3) << 8) | (%2)
%endmacro

; G_STORE vaddr, vdata, saddr, imm_offset   (one dword)
%macro G_STORE 4
    G_STOREX GLOBAL_STORE_DWORD, %1, %2, %3, %4
%endmacro

; ------------------------------------------------------------------ DS ------
%define DS_WRITE_B32        0x0D
%define DS_SWIZZLE_B32      0x35
%define DS_READ_B32         0x36
%define DS_WRITE_B64        0x4D
%define DS_READ_B128        0xFF
; bit-mask swizzle within 32 lanes: lane' = lane ^ xor_mask
%define SWZ_XOR(m)          (0x1F | ((m) << 10))

; DS_SWIZZLE vdst, vsrc, offset16
%macro DS_SWIZZLE 3
    dd 0xD8000000 | (DS_SWIZZLE_B32 << 18) | ((%3) & 0xFFFF)
    dd ((%1) << 24) | (%2)
%endmacro

; DS_WRITE op, addr, data0, offset16
%macro DS_WRITE 4
    dd 0xD8000000 | ((%1) << 18) | ((%4) & 0xFFFF)
    dd ((%3) << 8) | (%2)
%endmacro

; DS_READ op, vdst, addr, offset16
%macro DS_READ 4
    dd 0xD8000000 | ((%1) << 18) | ((%4) & 0xFFFF)
    dd ((%2) << 24) | (%3)
%endmacro

; DS_OP op, vdst, addr, data0, data1, offset16
%macro DS_OP 6
    dd 0xD8000000 | ((%1) << 18) | ((%6) & 0xFFFF)
    dd ((%2) << 24) | ((%5) << 16) | ((%4) << 8) | (%3)
%endmacro

; S_SOPP op, imm16
%macro S_SOPP 2
    dd 0xBF800000 | ((%1) << 16) | ((%2) & 0xFFFF)
%endmacro

; ------------------------------------------------ HSA kernel descriptor -----
; AMD_KD label, code_label, kernarg_bytes, lds_bytes, rsrc1, rsrc2
; 64-byte descriptor consumed by the CP's AQL packet processor.
%define KCP_KERNARG_PTR     (1 << 3)
%define KCP_WAVE32          (1 << 10)

; rsrc1 for gfx10 wave32: VGPR granule = 8 regs, FP denorms on, DX10 clamp,
; IEEE, WGP mode off, MEM_ORDERED, FWD_PROGRESS.
%define RSRC1_GFX10(vgprs)  (0xE0AC0000 | ((((vgprs) + 7) / 8) - 1))
; rsrc2: USER_SGPR_COUNT=2 (kernarg ptr in s[0:1]), TGID_X_EN (wg id x in s2)
%define RSRC2_KARG_TGIDX    0x00000084

%macro AMD_KD 6
align 256
%1:
    dd %4                   ; group_segment_fixed_size (LDS)
    dd 0                    ; private_segment_fixed_size
    dd %3                   ; kernarg_size
    dd 0
    dq %2 - %1              ; kernel_code_entry_byte_offset
    times 20 db 0
    dd 0                    ; compute_pgm_rsrc3
    dd %5                   ; compute_pgm_rsrc1
    dd %6                   ; compute_pgm_rsrc2
    dw KCP_KERNARG_PTR | KCP_WAVE32
    dw 0
    dd 0
align 256
%endmacro

%endif
