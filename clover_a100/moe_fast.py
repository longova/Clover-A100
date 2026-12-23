"""Inference-only grouped routed experts for the pinned Clover SM80 checkpoint."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _project(
    X,
    W,
    Ends,
    Tiles,
    Perm,
    Y,
    Scale,
    E: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    SLOTS: tl.constexpr,
    DOWN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + E - 1):
        return
    low = 0
    for level in tl.static_range(8):
        step = E >> (level + 1)
        candidate = low + step
        low += tl.where(tl.load(Tiles + candidate - 1) <= tile, step, 0)
    expert = low
    first = tl.load(Ends + expert - 1, expert > 0, 0)
    first_tile = tl.load(Tiles + expert - 1, expert > 0, 0)
    rows = first + (tile - first_tile) * BM + tl.arange(0, BM)
    valid = rows < tl.load(Ends + expert)
    route = tl.load(Perm + rows, valid, 0).to(tl.int32)
    if DOWN:
        source = rows
    else:
        source = route // SLOTS
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    base = W + expert * (N * K)
    for block in range(K // BK):
        offset = block * BK + k
        a = tl.load(X + source[:, None] * K + offset[None, :], valid[:, None], 0)
        b = tl.load(base + col[:, None] * K + offset[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    if DOWN:
        acc *= tl.load(Scale + route, valid, 0)[:, None]
        rows = route
    tl.store(Y + rows[:, None] * N + col[None, :], acc, valid[:, None])


@triton.jit
def _combine(Y, Order, Out, H: tl.constexpr, S: tl.constexpr, WIDTH: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    acc = tl.full((WIDTH,), 0, tl.float32)
    for step in tl.static_range(S):
        slot = tl.load(Order + token * S + step).to(tl.int32)
        acc += tl.load(Y + (token * S + slot) * H + col).to(tl.float32)
    tl.store(Out + token * H + col, acc)


def _chunk(layer, x, ids, weights):
    experts, twice_mid, hidden = layer.gate_up_proj.shape
    tokens, slots = ids.shape
    routes = tokens * slots
    sorted_ids, perm = ids.flatten().sort(stable=True)
    ends = torch.searchsorted(
        sorted_ids, torch.arange(experts, device=x.device), right=True, out_int32=True
    )
    bm, bn, bk = 16, 64, 32
    counts = ends - F.pad(ends[:-1], (1, 0))
    tiles = ((counts + bm - 1) // bm).cumsum(0, dtype=torch.int32)
    grid_m = min(routes, triton.cdiv(routes, bm) + experts - 1)
    gate_up = x.new_empty((routes, twice_mid))
    routed = x.new_empty((routes, hidden))
    scale = weights.contiguous()
    _project[(grid_m, twice_mid // bn)](
        x.contiguous(),
        layer.gate_up_proj,
        ends,
        tiles,
        perm,
        gate_up,
        scale,
        experts,
        hidden,
        twice_mid,
        slots,
        False,
        bm,
        bn,
        bk,
    )
    gate, up = gate_up.chunk(2, -1)
    activated = (F.silu(gate.float()) * up.float()).to(x.dtype)
    _project[(grid_m, hidden // bn)](
        activated,
        layer.down_proj,
        ends,
        tiles,
        perm,
        routed,
        scale,
        experts,
        twice_mid // 2,
        hidden,
        slots,
        True,
        bm,
        bn,
        bk,
    )
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    _combine[(tokens, hidden // 256)](routed, ids.argsort(-1), out, hidden, slots, 256)
    return out


def install(module):
    native = module.CloverExperts.forward

    def forward(layer, x, ids, weights):
        if (
            torch.is_grad_enabled()
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or x.numel() == 0
            or layer.gate_up_proj.shape != (256, 1024, 2048)
            or ids.shape != (x.shape[0], 8)
        ):
            return native(layer, x, ids, weights)
        with torch.cuda.device(x.device):
            if x.shape[0] <= 4096:
                return _chunk(layer, x, ids, weights)
            return torch.cat(
                [
                    _chunk(layer, a, b, c)
                    for a, b, c in zip(x.split(4096), ids.split(4096), weights.split(4096))
                ]
            )

    module.CloverExperts.forward = forward
    return native
