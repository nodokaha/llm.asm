#!/usr/bin/env python3
"""gen_gemv_k.py - write gemv_q4k/q5k/q6k/iq4xs_kernel.s (RDNA2 wave32).

  tools/gen_gemv_k.py q4k > gemv_q4k_kernel.s
  tools/gen_gemv_k.py q5k > gemv_q5k_kernel.s
  tools/gen_gemv_k.py q6k > gemv_q6k_kernel.s
  tools/gen_gemv_k.py iq4xs > gemv_iq4xs_kernel.s

All kernels compute y[r] = (acc ? y[r] : 0) + sum_k W[r][k] x[k] with one
wave per 4 rows, 8 waves per 256-thread workgroup (grid = N * 8 work-items).
Each lane owns one 32-value sub-block per iteration, so one iteration covers
1024 columns: K must be a multiple of 1024 and N a multiple of 32.

The weights use repacked K-quant layouts (see gpu_model.asm upload_k*):
every 32-value sub-block s of a row has its 4-bit part in 16 bytes where
byte j holds value j in the low nibble and value 16 + j in the high nibble.

Q4_K  (value = d * sc[s] * q - dmin * m[s], q in 0..15)
  Q  rows of K/2  bytes   16 B per sub-block (nibbles as above)
  S  rows of K/16 bytes   u8 sc, u8 m per sub-block (6-bit values)
  D  rows of K/64 bytes   f16 d | f16 dmin << 16 per 256-value super-block
  kernarg: +0 Q, +8 S, +16 x, +24 y, +32 iters, +36 K, +40 acc, +48 D

Q5_K  (value = d * sc[s] * q - dmin * m[s], q in 0..31)
  Q  rows of K/2  bytes   low 4 bits, nibbles as above
  QH rows of K/8  bytes   1 dword per sub-block: value 4w+b keeps bit 4 at
                          bit 8b + w, value 16+4w+b at bit 8b + 4 + w
  S, D                    as Q4_K
  kernarg: +0 Q, +8 QH, +16 x, +24 y, +32 iters, +36 K, +40 acc, +48 S, +56 D

IQ4_XS (value = d * sc[s] * kvalues_iq4nl[q], q in 0..15, sc = 6-bit - 32)
  Q  rows of K/2   bytes  nibbles as above (GGUF's own order, copied as is)
  SC rows of K/32  bytes  i8 sc per sub-block
  D  rows of K/128 bytes  f16 d per super-block
  kernarg: +0 Q, +8 SC, +16 x, +24 y, +32 iters, +36 K, +40 acc, +48 D
  The 16-entry table is looked up with v_perm_b32 (entries + 128, so bytes
  stay unsigned for v_cvt_f32_ubyte; the bias is removed with -128 * sum x).

Q6_K  (value = d * sc[g] * (q - 32), q in 0..63, g = 16-value group)
  QL rows of K/2   bytes  low 4 bits, nibbles as above
  QH rows of K/4   bytes  2 dwords per sub-block: h0 for values 0..15,
                          h1 for 16..31; value 4w+b (or 16+4w+b) keeps its
                          top 2 bits at bit 8b + 2w
  SC rows of K/16  bytes  i8 scale of values 0..15, i8 scale of 16..31
  D  rows of K/128 bytes  f16 d per super-block
  kernarg: +0 QL, +8 QH, +16 x, +24 y, +32 iters, +36 K, +40 acc, +48 SC, +56 D
"""
import sys

kind = sys.argv[1]
assert kind in ("q4k", "q5k", "q6k", "iq4xs")
o = []
e = o.append

X = 16                     # v16..v47: this lane's 32 x values
ACC = 88                   # v88..v91: one accumulator per row

if kind == "q4k":
    e("// kd: name=gemv_q4k karg=56 lds=0 vgprs=96")
    e("// doc: y[r] (+)= W[r] . x, W in repacked Q4_K (Q nibbles, S sc/m bytes, D f16 d|dmin).")
    e("// doc: kernarg +0 Q, +8 S, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc, +48 D")
    e("// doc: Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.")
    # regions: (kernarg sgpr pair of base, row stride shift: stride = K >> sh, first row sgpr)
    regions = [("Q", 4, 1, 16), ("S", 6, 4, 44), ("D", 40, 6, 52)]
    per_row = 6            # q0..q3, S, D
elif kind == "iq4xs":
    e("// kd: name=gemv_iq4xs karg=56 lds=0 vgprs=96")
    e("// doc: y[r] (+)= W[r] . x, W in repacked IQ4_XS (Q nibbles, SC i8 per 32, D f16 per 256).")
    e("// doc: kernarg +0 Q, +8 SC, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc, +48 D")
    e("// doc: Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.")
    regions = [("Q", 4, 1, 16), ("SC", 6, 5, 44), ("D", 40, 7, 52)]
    per_row = 6            # q0..q3, SC, D
elif kind == "q5k":
    e("// kd: name=gemv_q5k karg=64 lds=0 vgprs=96")
    e("// doc: y[r] (+)= W[r] . x, W in repacked Q5_K (Q nibbles, QH bit 4, S sc/m bytes, D f16 d|dmin).")
    e("// doc: kernarg +0 Q, +8 QH, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc,")
    e("// doc:         +48 S, +56 D")
    e("// doc: Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.")
    regions = [("Q", 4, 1, 16), ("QH", 6, 3, 44), ("S", 40, 4, 52), ("D", 42, 6, 60)]
    per_row = 7            # q0..q3, H, S, D
else:
    e("// kd: name=gemv_q6k karg=64 lds=0 vgprs=96")
    e("// doc: y[r] (+)= W[r] . x, W in repacked Q6_K (QL nibbles, QH top bits, SC i8, D f16).")
    e("// doc: kernarg +0 QL, +8 QH, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc,")
    e("// doc:         +48 SC, +56 D")
    e("// doc: Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.")
    regions = [("QL", 4, 1, 16), ("QH", 6, 2, 44), ("SC", 40, 4, 52), ("D", 42, 7, 60)]
    per_row = 8            # ql0..ql3, h0, h1, SC, D

e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
e("  s_load_dwordx2 s[12:13], s[0:1], 0x20")
e("  s_load_dword s39, s[0:1], 0x28")
if kind in ("q4k", "iq4xs"):
    e("  s_load_dwordx2 s[40:41], s[0:1], 0x30")
elif kind == "q5k":
    e("  s_load_dwordx4 s[40:43], s[0:1], 0x30")
else:
    e("  s_load_dwordx4 s[40:43], s[0:1], 0x30")
# row index s14 = wg * 32 + wave * 4; lane = v1
e("  v_lshrrev_b32 v1, 5, v0")
e("  v_readfirstlane_b32 s14, v1")
e("  v_and_b32 v1, 31, v0")
e("  s_lshl_b32 s15, s2, 5")
e("  s_lshl_b32 s14, s14, 2")
e("  s_add_u32 s14, s15, s14")
# lane offsets: v2 = x (lane*128), v3.. per region
e("  v_lshlrev_b32 v2, 7, v1")
if kind == "q4k":
    e("  v_lshlrev_b32 v3, 4, v1")          # Q: lane*16
    e("  v_lshlrev_b32 v4, 1, v1")          # S: lane*2
    e("  v_lshrrev_b32 v5, 3, v1")
    e("  v_lshlrev_b32 v5, 2, v5")          # D: (lane/8)*4
    lane_regs = {"Q": 3, "S": 4, "D": 5}
    adv = {"Q": 512, "S": 64, "D": 16}
elif kind == "iq4xs":
    e("  v_lshlrev_b32 v3, 4, v1")          # Q: lane*16
    e("  v_mov_b32 v4, v1")                 # SC: lane
    e("  v_lshrrev_b32 v5, 3, v1")
    e("  v_lshlrev_b32 v5, 1, v5")          # D: (lane/8)*2
    lane_regs = {"Q": 3, "SC": 4, "D": 5}
    adv = {"Q": 512, "SC": 32, "D": 8}
    # kvalues_iq4nl + 128, four entries per VGPR (v_perm_b32 table)
    lut = [x + 128 for x in (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)]
    for i in range(4):
        word = sum(lut[4 * i + k] << (8 * k) for k in range(4))
        e(f"  v_mov_b32 v{8 + i}, 0x{word:08x}")
elif kind == "q5k":
    e("  v_lshlrev_b32 v3, 4, v1")          # Q: lane*16
    e("  v_lshlrev_b32 v4, 2, v1")          # QH: lane*4
    e("  v_lshlrev_b32 v5, 1, v1")          # S: lane*2
    e("  v_lshrrev_b32 v6, 3, v1")
    e("  v_lshlrev_b32 v6, 2, v6")          # D: (lane/8)*4
    lane_regs = {"Q": 3, "QH": 4, "S": 5, "D": 6}
    adv = {"Q": 512, "QH": 128, "S": 64, "D": 16}
else:
    e("  v_lshlrev_b32 v3, 4, v1")          # QL: lane*16
    e("  v_lshlrev_b32 v4, 3, v1")          # QH: lane*8
    e("  v_lshlrev_b32 v5, 1, v1")          # SC: lane*2
    e("  v_lshrrev_b32 v6, 3, v1")
    e("  v_lshlrev_b32 v6, 1, v6")          # D: (lane/8)*2
    lane_regs = {"QL": 3, "QH": 4, "SC": 5, "D": 6}
    adv = {"QL": 512, "QH": 256, "SC": 64, "D": 8}
for a in range(4):
    e(f"  v_mov_b32 v{ACC + a}, 0")
e("  s_mov_b32 s27, 0x0f0f0f0f")
if kind == "q5k":
    e("  s_mov_b32 s28, 0x10101010")
if kind == "iq4xs":
    e("  s_mov_b32 s28, 0x07070707")
    e("  s_mov_b32 s29, 0xc3000000")        # -128.0
    e("  s_mov_b32 s30, 0x01010101")
if kind == "q6k":
    e("  s_mov_b32 s28, 0x30303030")
    e("  s_mov_b32 s29, 0xc2000000")        # -32.0
# SGPR map check: row-pointer pairs must not touch the fixed registers
fixed = set(range(0, 16)) | {24, 25, 26, 27, 28, 29, 30, 39} | set(range(32, 32 + len(regions) + 1))
for _n, kp, _sh, first in regions:
    fixed |= {kp, kp + 1}
used = set()
for _n, _kp, _sh, first in regions:
    rng = set(range(first, first + 8))
    assert not (rng & fixed) and not (rng & used), f"SGPR overlap in region {_n}"
    used |= rng
# advance constants
const_sg = {}
nxt = 32
for name, *_ in regions:
    const_sg[name] = nxt
    e(f"  s_movk_i32 s{nxt}, 0x{adv[name]:x}")
    nxt += 1
const_sg["X"] = nxt
e(f"  s_movk_i32 s{nxt}, 0x1000")
e("  s_waitcnt lgkmcnt(0)")
# per-region row bases: 4 pairs starting at first_sgpr
for name, kpair, sh, first in regions:
    e(f"  s_lshr_b32 s26, s13, {sh}")       # stride = K >> sh
    e("  s_mul_i32 s15, s14, s26")
    e(f"  s_add_u32 s{first}, s{kpair}, s15")
    e(f"  s_addc_u32 s{first + 1}, s{kpair + 1}, 0")
    for r in range(1, 4):
        b = first + 2 * r
        e(f"  s_add_u32 s{b}, s{b - 2}, s26")
        e(f"  s_addc_u32 s{b + 1}, s{b - 1}, 0")
# y row pointer s[24:25] = y + row*4
e("  s_lshl_b32 s26, s14, 2")
e("  s_add_u32 s24, s10, s26")
e("  s_addc_u32 s25, s11, 0")

e(".Lloop:")
for i in range(8):
    e(f"  global_load_dwordx4 v[{X + 4 * i}:{X + 4 * i + 3}], v2, s[8:9] offset:{16 * i}")
R = 52 if kind in ("q4k", "iq4xs") else 48


def rbase(r):
    return R + per_row * r


def pair(name, r):
    first = [g for g in regions if g[0] == name][0][3]
    return f"s[{first + 2 * r}:{first + 2 * r + 1}]"


for r in range(4):
    b = rbase(r)
    if kind == "q4k":
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v3, {pair('Q', r)}")
        e(f"  global_load_ushort v{b + 4}, v4, {pair('S', r)}")
        e(f"  global_load_dword v{b + 5}, v5, {pair('D', r)}")
    elif kind == "iq4xs":
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v3, {pair('Q', r)}")
        e(f"  global_load_sbyte v{b + 4}, v4, {pair('SC', r)}")
        e(f"  global_load_ushort v{b + 5}, v5, {pair('D', r)}")
    elif kind == "q5k":
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v3, {pair('Q', r)}")
        e(f"  global_load_dword v{b + 4}, v4, {pair('QH', r)}")
        e(f"  global_load_ushort v{b + 5}, v5, {pair('S', r)}")
        e(f"  global_load_dword v{b + 6}, v6, {pair('D', r)}")
    else:
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v3, {pair('QL', r)}")
        e(f"  global_load_dwordx2 v[{b + 4}:{b + 5}], v4, {pair('QH', r)}")
        e(f"  global_load_ushort v{b + 6}, v5, {pair('SC', r)}")
        e(f"  global_load_ushort v{b + 7}, v6, {pair('D', r)}")
e("  s_waitcnt vmcnt(0)")

if kind in ("q4k", "q5k", "iq4xs"):
    SX, T, C, TMP, TA, TB, TS, TQ = 84, 85, 86, 87, 76, 77, 78, 79
    THI, TM = 80, 81
    e(f"  v_add_f32 v{SX}, v{X}, v{X + 1}")
    for i in range(2, 32):
        e(f"  v_add_f32 v{SX}, v{X + i}, v{SX}")
else:
    SXL, SXH, TL, TH, C, TQ, TS, TN = 80, 81, 82, 83, 84, 85, 86, 87
    e(f"  v_add_f32 v{SXL}, v{X}, v{X + 1}")
    for i in range(2, 16):
        e(f"  v_add_f32 v{SXL}, v{X + i}, v{SXL}")
    e(f"  v_add_f32 v{SXH}, v{X + 16}, v{X + 17}")
    for i in range(18, 32):
        e(f"  v_add_f32 v{SXH}, v{X + i}, v{SXH}")


def dot4(acc, src_reg, xbase):
    for bb in range(4):
        e(f"  v_cvt_f32_ubyte{bb} v{C}, v{src_reg}")
        e(f"  v_fmac_f32 v{acc}, v{C}, v{xbase + bb}")


def iq4_lut(dst):
    """bytes of v{TMP} (nibbles 0..15) -> kvalues_iq4nl + 128 in v{dst}"""
    e(f"  v_and_b32 v{TS}, s28, v{TMP}")             # index 0..7
    e(f"  v_perm_b32 v{dst}, v9, v8, v{TS}")         # entries 0..7
    e(f"  v_perm_b32 v{THI}, v11, v10, v{TS}")       # entries 8..15
    e(f"  v_lshrrev_b32 v{TS}, 3, v{TMP}")
    e(f"  v_and_b32 v{TS}, s30, v{TS}")              # bit 3 per byte
    e(f"  v_lshlrev_b32 v{TM}, 8, v{TS}")
    e(f"  v_sub_nc_u32 v{TM}, v{TM}, v{TS}")         # 0x00 / 0xFF per byte
    e(f"  v_bfi_b32 v{dst}, v{TM}, v{THI}, v{dst}")


for r in range(4):
    b = rbase(r)
    if kind == "iq4xs":
        e(f"  v_mov_b32 v{T}, 0")
        for w in range(4):
            e(f"  v_and_b32 v{TMP}, s27, v{b + w}")
            iq4_lut(TQ)
            dot4(T, TQ, X + 4 * w)
            e(f"  v_lshrrev_b32 v{TMP}, 4, v{b + w}")
            e(f"  v_and_b32 v{TMP}, s27, v{TMP}")
            iq4_lut(TQ)
            dot4(T, TQ, X + 16 + 4 * w)
        e(f"  v_fmac_f32 v{T}, s29, v{SX}")              # remove the +128 bias
        e(f"  v_cvt_f32_i32 v{TA}, v{b + 4}")            # sc (sign-extended byte)
        e(f"  v_cvt_f32_f16 v{TB}, v{b + 5}")            # d
        e(f"  v_mul_f32 v{TA}, v{TA}, v{TB}")
        e(f"  v_fmac_f32 v{ACC + r}, v{TA}, v{T}")
    elif kind in ("q4k", "q5k"):
        sreg, dreg = (b + 4, b + 5) if kind == "q4k" else (b + 5, b + 6)
        e(f"  v_mov_b32 v{T}, 0")
        for w in range(4):
            e(f"  v_and_b32 v{TMP}, s27, v{b + w}")
            if kind == "q5k":                            # bit 4 from QH: 8b + w -> 8b + 4
                e(f"  v_lshlrev_b32 v{TS}, {4 - w}, v{b + 4}")
                e(f"  v_and_or_b32 v{TMP}, v{TS}, s28, v{TMP}")
            dot4(T, TMP, X + 4 * w)
            e(f"  v_lshrrev_b32 v{TMP}, 4, v{b + w}")
            e(f"  v_and_b32 v{TMP}, s27, v{TMP}")
            if kind == "q5k":                            # 8b + 4 + w -> 8b + 4
                hs = b + 4
                if w:
                    e(f"  v_lshrrev_b32 v{TS}, {w}, v{b + 4}")
                    hs = TS
                e(f"  v_and_or_b32 v{TMP}, v{hs}, s28, v{TMP}")
            dot4(T, TMP, X + 16 + 4 * w)
        e(f"  v_cvt_f32_f16 v{TA}, v{dreg}")             # d
        e(f"  v_cvt_f32_ubyte0 v{C}, v{sreg}")           # sc
        e(f"  v_mul_f32 v{TA}, v{TA}, v{C}")
        e(f"  v_fmac_f32 v{ACC + r}, v{TA}, v{T}")
        e(f"  v_lshrrev_b32 v{TB}, 16, v{dreg}")
        e(f"  v_cvt_f32_f16 v{TB}, v{TB}")               # dmin
        e(f"  v_cvt_f32_ubyte1 v{C}, v{sreg}")           # m
        e(f"  v_mul_f32 v{TB}, v{TB}, v{C}")
        e(f"  v_mul_f32 v{TB}, v{TB}, v{SX}")
        e(f"  v_sub_f32 v{ACC + r}, v{ACC + r}, v{TB}")
    else:
        e(f"  v_mov_b32 v{TL}, 0")
        e(f"  v_mov_b32 v{TH}, 0")
        for half, (acc, h, xoff) in enumerate(((TL, b + 4, 0), (TH, b + 5, 16))):
            for w in range(4):
                if half == 0:
                    e(f"  v_and_b32 v{TN}, s27, v{b + w}")
                else:
                    e(f"  v_lshrrev_b32 v{TN}, 4, v{b + w}")
                    e(f"  v_and_b32 v{TN}, s27, v{TN}")
                hs = h
                if w == 0:
                    e(f"  v_lshlrev_b32 v{TS}, 4, v{h}"); hs = TS
                elif w == 1:
                    e(f"  v_lshlrev_b32 v{TS}, 2, v{h}"); hs = TS
                elif w == 3:
                    e(f"  v_lshrrev_b32 v{TS}, 2, v{h}"); hs = TS
                e(f"  v_and_or_b32 v{TQ}, v{hs}, s28, v{TN}")
                dot4(acc, TQ, X + xoff + 4 * w)
        e(f"  v_fmac_f32 v{TL}, s29, v{SXL}")            # sum (q - 32) x
        e(f"  v_fmac_f32 v{TH}, s29, v{SXH}")
        e(f"  v_bfe_i32 v{TS}, v{b + 6}, 0, 8")
        e(f"  v_cvt_f32_i32 v{TS}, v{TS}")
        e(f"  v_mul_f32 v{TL}, v{TS}, v{TL}")
        e(f"  v_bfe_i32 v{TS}, v{b + 6}, 8, 8")
        e(f"  v_cvt_f32_i32 v{TS}, v{TS}")
        e(f"  v_fmac_f32 v{TL}, v{TS}, v{TH}")
        e(f"  v_cvt_f32_f16 v{TS}, v{b + 7}")
        e(f"  v_fmac_f32 v{ACC + r}, v{TS}, v{TL}")

e(f"  v_add_nc_u32 v2, s{const_sg['X']}, v2")
for name, *_ in regions:
    e(f"  v_add_nc_u32 v{lane_regs[name]}, s{const_sg[name]}, v{lane_regs[name]}")
e("  s_sub_u32 s12, s12, 1")
e("  s_cmp_lg_u32 s12, 0")
e("  s_cbranch_scc1 .Lloop")

RED = 86
for a in range(4):
    for m in (16, 8, 4, 2, 1):
        e(f"  ds_swizzle_b32 v{RED}, v{ACC + a} offset:swizzle(SWAP,{m})")
        e("  s_waitcnt lgkmcnt(0)")
        e(f"  v_add_f32 v{ACC + a}, v{ACC + a}, v{RED}")
e("  s_mov_b32 exec_lo, 1")
e("  v_mov_b32 v2, 0")
e("  s_cmp_eq_u32 s39, 0")
e("  s_cbranch_scc1 .Lstore")
e("  global_load_dwordx4 v[92:95], v2, s[24:25]")
e("  s_waitcnt vmcnt(0)")
for a in range(4):
    e(f"  v_add_f32 v{ACC + a}, v{ACC + a}, v{92 + a}")
e(".Lstore:")
e(f"  global_store_dwordx4 v2, v[{ACC}:{ACC + 3}], s[24:25]")
e("  s_endpgm")
print("\n".join(o))
