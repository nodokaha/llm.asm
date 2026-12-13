; test_sass_sm37.asm - every sass_sm37.inc macro, with edge-case operands.
; test_sass_sm37.sass lists the same code in the toolchain's text format;
; test_kernels_sm37.py requires the two to give identical bytes.

bits 64

%include "sass_sm37.inc"

section .rodata align=256

global sass_kernels_start
global sass_kernels_end
global k_test_a
global k_test_b
global k_test_c
global k_test_d

sass_kernels_start:

k_test_a:                                           ; group 0 starts here
    K_MOV_C0             R0, 0x0, 0x20
    K_MOV_C0             R254, 0x7ffc, 0xff, PRED_P0
    K_MOV32I             RZ, 0xffffffff, 0x00, PRED_NP6
    K_MOV32I             R7, -2, 0x01
    K_S2R                R8, SR_LANEID, 0x10
    K_S2R                R9, SR_TID_Z, 0x11, PRED_NP3
    K_S2R                R10, SR_CTAID_Y, 0x12
.mid:                                               ; group 1: a group address
    K_IMAD_C0            R11, R12, 0x140, R13, 0x2c, PRED_P6
    K_IMAD_R_C0          R14, R15, R16, 0x8, 0x2d
.inner:                                             ; mid-group: the instruction itself
    K_IMAD_U32_HI_X_R_C0 R17, R18, R19, 0x14c, 0x2e, PRED_NP0
    K_ISCADD_CC_C0       R20, R21, 0x150, 0, 0x2f
    K_ISCADD_CC_C0       R22, R23, 0x154, 31, 0x30
    K_ST_E               R24, 0x10, R25, 0x31
    K_ST_E               R26, -4, R27, 0x32, PRED_P1
    K_BRA                .mid, 0x33                  ; backward, to a group address
    K_BRA                .inner, 0x34, PRED_NP2       ; backward, mid-group
    K_BRA                .fwd, 0x35, PRED_P4          ; forward, to a later group
    K_NOP                0x36
    K_EXIT               0x37, PRED_NP5
    K_EXIT               0x38
    K_NOP                0x39
.fwd:                                               ; group 3
    K_EXIT               0x3a
    K_END_KERNEL                                    ; slot 1: BRA to itself

    K_ALIGN 256                                     ; already aligned: no padding
k_test_b:
    K_MOV_C0             R1, 0x44, 0x30
    K_EXIT               0x2e
    K_MOV_C0             R2, 0x48, 0x30
    K_MOV_C0             R3, 0x4c, 0x30
    K_MOV_C0             R4, 0x50, 0x30
    K_MOV_C0             R5, 0x54, 0x30
    K_MOV_C0             R6, 0x58, 0x30
    K_END_KERNEL                                    ; slot 0: BRA to the group address

    K_ALIGN 256                                     ; two NOP groups
k_test_c:
    K_EXIT               0x2e
    K_END_KERNEL

    K_ALIGN 256
k_test_d:                                           ; step 4b's macros
    K_SSY                .join, 0x00                 ; forward, to a group address
    K_SSY                .mid, 0xff                  ; forward, mid-group
    K_NOP_S              0x2f
    K_NOP_S              0x01, PRED_NP6
    K_BAR_SYNC           0x20
    K_BAR_SYNC           0x21, PRED_P5
    K_TEXDEPBAR          0x0, 0xc2
.join:                                              ; group 1
    K_TEXDEPBAR          63, 0x92, PRED_NP4
    K_MOV                R0, R254, 0x02
    K_MOV                RZ, RZ, 0x03, PRED_P1
    K_SEL                R1, R2, R3, PRED_P0, 0x04
    K_SEL                R254, RZ, R4, PRED_NPT, 0x05, PRED_NP2
.mid:
    K_IADD               R5, R6, R7, 0x06
    K_IADD_CC            R8, R9, RZ, 0x07, PRED_P3
    K_IADD_X             R10, RZ, R11, 0x08
    K_IADD32I            R12, R13, 0xffffffff, 0x09
    K_IADD32I            R14, R15, -0x80000000, 0x0a, PRED_NP0
    K_IADD32I_CC         R16, R17, 0x10, 0x0b
    K_IMAD_I             R18, R19, 0x7ffff, R20, 0x0c
    K_IMAD_I             R21, R22, -0x80000, R23, 0x0d, PRED_P6
    K_IMAD_U32_CC_I      R24, R25, 0x8, R26, 0x0e
    K_IMAD_U32_HI_X_I    R27, R28, -1, RZ, 0x0f
    K_IMAD_U32_CC_R_C0   R29, R30, R31, 0x7ffc, 0x10
    K_ISCADD_C0          R32, R33, 0x0, 0, 0x11
    K_ISCADD_C0          R34, R35, 0x158, 31, 0x12, PRED_NP1
    K_SHR_U32_I          R36, R37, 0x1f, 0x13
    K_SHR_U32_I          R38, R39, -0x80000, 0x14
    K_SHF_L              R40, RZ, 0, R41, 0x15
    K_SHF_L              R42, R43, 63, R44, 0x16, PRED_P2
    K_SHF_R              R45, R46, 0x5, RZ, 0x17
    K_LOP32I_AND         R47, R48, 0x1f, 0x18
    K_LOP32I_AND         R49, R50, 0xffffffff, 0x19, PRED_NP5
    K_PRMT_I             R51, RZ, 0xfff7, R52, 0x1a
    K_PRMT_I             R53, R54, -0x80000, R55, 0x1b
    K_BFI_I              R56, R57, 0x302, RZ, 0x1c
    K_BFI_I              R58, R59, 0x7ffff, R60, 0x1d, PRED_P4
    K_ISETP_NE_AND       P0, PT, R61, RZ, PRED_PT, 0x1e
    K_ISETP_NE_AND       P6, P5, R62, R63, PRED_NP3, 0x1f, PRED_P0
    K_ISETP_NE_AND_C0    P1, P2, RZ, 0x164, PRED_P4, 0x20
    K_ISETP_GE_U32_AND   P3, PT, R64, R65, PRED_NPT, 0x21
    K_ISETP_GE_U32_AND_C0 PT, P4, R66, 0x7ffc, PRED_PT, 0x22, PRED_NP6
    K_FADD               R67, R68, R69, 0x23
    K_FADD               R70, RZ, R71, 0x24, PRED_P1
    K_FMUL               R72, R73, R74, 0x25
    K_FFMA               R75, R76, R77, R78, 0x26
    K_FFMA               R79, R80, R81, RZ, 0x27, PRED_NP2
    K_FFMA_R_C0          R82, R83, R84, 0x15c, 0x28
    K_FSETP_GT_AND       P5, PT, R85, R86, PRED_PT, 0x29
    K_FSETP_GT_OR        P0, P1, R87, R88, PRED_P0, 0x2a
    K_FSETP_EQ_AND       P2, PT, R89, R90, PRED_NP0, 0x2b, PRED_P3
    K_MUFU_RSQ           R91, R92, 0x2c
    K_MUFU_RSQ           R93, RZ, 0x2d, PRED_NP4
    K_I2F_F32_S32        R94, R95, 0x2e
    K_I2F_F32_S8         R96, R97, 0, 0x2f
    K_I2F_F32_S8         R98, R99, 1, 0x30
    K_I2F_F32_S8         R100, R101, 2, 0x31
    K_I2F_F32_S8         R102, R103, 3, 0x32, PRED_P5
    K_F2F_F32_F16        R104, R105, 0x33
    K_F2F_F32_F16        R106, RZ, 0x34, PRED_NP5
    K_LD_E               R107, R108, 0x0, 0x35
    K_LD_E               R109, R110, -4, 0x36, PRED_P6
    K_ST_E_128           R112, 0x10, R116, 0x37
    K_ST_E_128           R120, 0xfffffff0, R248, 0x38, PRED_NP6   ; the last quad
    K_LDG_E_128_P        R124, R126, 0x39
    K_LDG_E_128_T        R128, R130, 0x3a, PRED_P0
    K_LDG_E_64_T         R132, R134, 0x3b
    K_LDG_E_U16_P        R135, R136, 0x3c
    K_LDG_E_S8_T         R137, R138, 0x3d, PRED_NP1
    K_LDS                R139, R140, 0x0, 0x3e
    K_LDS                R141, RZ, 0xffffff, 0x3f, PRED_P2
    K_LDS                R142, R143, -0x800000, 0x40
    K_STS                R144, 0x20, R145, 0x41
    K_STS                RZ, -4, RZ, 0x42, PRED_NP3
    K_STS_S              R146, 0x7fffff, R147, 0x43
    K_SHFL_BFLY_I        PT, R148, R149, 0x10, 0x1f, 0x44
    K_SHFL_BFLY_I        P3, R150, RZ, 31, 0x1fff, 0x45, PRED_P4
    K_SHFL_BFLY_I        P0, R151, R152, 0, 0, 0x46
    K_EXIT               0x47
    K_END_KERNEL

sass_kernels_end:
    K_PACK_END
