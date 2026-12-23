"""Clover verify recurrence with one FP32 SSM snapshot per consumed input."""

import triton
import triton.language as tl


@triton.jit
def snapshot_kernel(
    Q,
    K,
    V,
    Decay,
    Beta,
    Initial,
    Y,
    Final,
    T,
    KH: tl.constexpr,
    VH: tl.constexpr,
    KD: tl.constexpr,
    VD: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    group = tl.program_id(1)
    batch = group // VH
    head = group % VH
    kh = head // (VH // KH)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    # Eight partials per dot, each accumulating sixteen consecutive components.
    col = tl.arange(0, 8) * 16
    addr = (group * VD + row[:, None]) * 128 + col[None, :]
    state = ()
    for i in tl.static_range(16):
        state += (tl.load(Initial + addr + i),)
    for t in range(T):
        bt = batch * T + t
        bh = bt * VH + head
        key = (bt * KH + kh) * 128 + col
        decay = tl.load(Decay + bh)
        value = tl.load(V + bh * VD + row).to(tl.float32)
        beta = tl.load(Beta + bh).to(tl.float32)
        acc = tl.full((ROWS, 8), 0.0, tl.float32)
        decayed = ()
        keys = ()
        for i in tl.static_range(16):
            s = state[i] * decay
            k = tl.load(K + key + i)
            acc = tl.fma(s, k[None, :], acc)
            decayed += (s,)
            keys += (k,)
        delta = (value - tl.sum(acc, 1)) * beta
        acc = tl.full((ROWS, 8), 0.0, tl.float32)
        updated = ()
        for i in tl.static_range(16):
            s = decayed[i] + delta[:, None] * keys[i][None, :]
            acc = tl.fma(s, tl.load(Q + key + i)[None, :], acc)
            updated += (s,)
        state = updated
        tl.store(Y + bh * VD + row, tl.sum(acc, 1))
        for i in tl.static_range(16):
            tl.store(
                Final + (t * VH + group) * VD * 128 + row[:, None] * 128 + col[None, :] + i,
                state[i],
            )
