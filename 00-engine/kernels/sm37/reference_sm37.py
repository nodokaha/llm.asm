"""NumPy replicas of the SM37 kernel pack, for test_kernels_sm37.py.

Each replica does the FP32 operations of its kernel in the kernel's order:
the same multiplies, adds and fused multiply-adds, rounded the same way, and
the same butterfly reductions across lanes and warps. The kernels' results on
the SM37 emulator (tools/sass-toolchain/kepler_emu.py) must equal these bit
for bit. The tests compare both with float64 sums as well, as a check of the
maths rather than of the order.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "tools" / "sass-toolchain"))
import kepler_emu as ke  # noqa: E402

F32 = np.float32


def f32(bits):
    return np.asarray(bits, np.uint32).view(F32)


def bits(x):
    return np.asarray(x, F32).view(np.uint32)


def fma(a, b, c):
    """a * b + c, rounded once, as FFMA."""
    return f32(ke.fma_f32(bits(a), bits(b), bits(c)))


def mul(a, b):
    return f32(ke.round_f32(np.asarray(a, F32).astype(np.float64) * np.asarray(b, F32)))


def add(a, b):
    return f32(ke.round_f32(np.asarray(a, F32).astype(np.float64) + np.asarray(b, F32)))


def rsqrt(x):
    """1 / sqrt(x), correctly rounded, as the emulator computes MUFU.RSQ. It
    also flushes denormals, which k_rmsnorm's input (a sum times inv_dim plus
    eps) never is. The K80's own MUFU.RSQ is approximate; the emulator does
    not model its error (tools/sass-toolchain/README.md)."""
    x = np.asarray(x, F32).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return f32(ke.round_f32(np.where(x == 0, np.copysign(np.inf, x), 1.0 / np.sqrt(x))))


def butterfly(v, offsets, combine):
    """v[..., 32], one value per lane: v[l] = combine(v[l], v[l ^ off]) for
    each offset in turn, as SHFL.BFLY and an add."""
    lanes = np.arange(32)
    for off in offsets:
        v = combine(v, v[..., lanes ^ off])
    return v


def q8_rows(rng, rows, k):
    """Random Q8_0 rows as the kernels read them: k int8 weights, then one
    FP16 scale for each 32 of them. Returns (bytes [rows, k + k / 16], q, s)."""
    q = rng.integers(-128, 128, (rows, k), dtype=np.int8)
    s = (rng.standard_normal((rows, k // 32)) * 0.02).astype(np.float16)
    data = np.concatenate([q.view(np.uint8), s.view(np.uint8)], axis=1)
    return np.ascontiguousarray(data), q, s


def embed(q, s, token, dim):
    """k_embed_dequant: out[i] = q[token][i] * s[token][i / 32]."""
    w = q[token, :dim].astype(F32)
    sc = s[token, np.arange(dim) // 32].astype(F32)
    return mul(w, sc)


def rmsnorm(x, w, eps, inv_dim, threads=256):
    """k_rmsnorm: thread t sums x[4t..4t+3], then x[4t + 1024..], ... with one
    FMA each; each warp adds its 32 sums in a butterfly, then warp 0 adds the
    8 warp sums the same way."""
    dim = len(x)
    ss = np.zeros(threads, F32)
    for base in range(0, dim, 4 * threads):
        idx = base + 4 * np.arange(threads)
        live = idx < dim
        for j in range(4):
            v = np.where(live, x[np.minimum(idx + j, dim - 1)], F32(0))
            ss = np.where(live, fma(v, v, ss), ss)
    warps = butterfly(ss.reshape(threads // 32, 32), (16, 8, 4, 2, 1), add)[:, 0]
    total = butterfly(warps[np.arange(32) & 7], (4, 2, 1), add)[0]
    r = rsqrt(fma(total, inv_dim, eps))
    return mul(mul(x, r), w)


def matvec(q, s, x, y_old=None):
    """k_matvec_q8_0: each pass, lane l takes the 8 weights from
    256 * pass + 8 * l; two partial sums, a and b, alternate over the 8
    products, and (a + b) * scale is added to the lane's sum with one FMA.
    The warp then adds its 32 sums; add_res adds the old y last."""
    rows, k = q.shape
    acc = np.zeros((rows, 32), F32)
    lanes = np.arange(32)
    for p in range(k // 256):
        kk = 256 * p + 8 * lanes[:, None] + np.arange(8)          # [32, 8]
        qv = q[:, kk].astype(F32)                                 # [rows, 32, 8]
        xv = x[kk]                                                # [32, 8]
        a = mul(qv[..., 0], xv[:, 0])
        b = mul(qv[..., 1], xv[:, 1])
        for j in range(2, 8, 2):
            a = fma(qv[..., j], xv[:, j], a)
            b = fma(qv[..., j + 1], xv[:, j + 1], b)
        scale = s[:, 8 * p + (lanes >> 2)].astype(F32)
        acc = fma(add(a, b), scale, acc)
    y = butterfly(acc, (16, 8, 4, 2, 1), add)[:, 0]
    return y if y_old is None else add(y, y_old)


def argmax(logits):
    """The index of the largest logit, the smallest such index on ties. NaN
    logits are skipped; if none is larger than -inf the result is 0."""
    v = np.where(np.isnan(logits), -np.inf, logits)
    if not len(v) or v.max() == -np.inf:
        return 0
    return int(np.flatnonzero(v == v.max())[0])


def argmax_blocks(logits, blocks=64, threads=256):
    """k_argmax_p1's output: block b's winner (value, index), or (-inf, 0).
    Thread t of block b reads logits[4n..4n+3] for n = threads * b + t, then
    n + threads * blocks, ..."""
    i = np.arange(len(logits))
    owner = (i // 4) % (threads * blocks) // threads
    vals, idxs = np.full(blocks, -np.inf, F32), np.zeros(blocks, np.uint32)
    for b in range(blocks):
        sel = i[owner == b]
        if len(sel):
            k = argmax(logits[sel])
            if logits[sel][k] > -np.inf:
                vals[b], idxs[b] = logits[sel][k], sel[k]
    return vals, idxs
