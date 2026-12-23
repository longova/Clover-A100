"""All-valid GDN commit, with native preprocessing and FP32 recurrent state."""

import functools
import torch
import triton
from .gdn_exact import kernel


def install(module):
    original = module.recurrent_commit_torch

    @functools.wraps(original)
    def fast(q, k, v, g, beta, state, valid):
        b, t, h, vd = v.shape
        kh, kd = k.shape[-2:]
        if (
            not v.is_cuda
            or (torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, g, beta, state)))
            or q.shape != k.shape
            or h % kh
            or kd > 256
            or t == 0
            or (
                kd != 128
                or vd != 128
                or b != 1
                or h != 32
                or torch.cuda.get_device_capability(v.device) != (8, 0)
            )
            or not bool(valid.all())
        ):
            return original(q, k, v, g, beta, state, valid)

        def normalize(x):
            f = x.float()
            return f * torch.rsqrt(f.square().sum(-1, keepdim=True) + 1e-6)

        with torch.cuda.device(v.device):
            q = (normalize(q) / kd**0.5).contiguous()
            k = normalize(k).contiguous()
            decay = g.float().exp().contiguous()
            y = torch.empty(v.shape, device=v.device, dtype=v.dtype)
            final = torch.empty(state.shape, device=v.device, dtype=torch.float32)

            rows = 8
            kernel[(triton.cdiv(vd, rows), b * h)](
                q,
                k,
                v.contiguous(),
                decay,
                beta.contiguous(),
                state.float().contiguous(),
                y,
                final,
                t,
                kh,
                h,
                kd,
                vd,
                rows,
                triton.next_power_of_2(kd),
                num_warps=1,
                enable_fp_fusion=False,
            )
        return y, final

    module.recurrent_commit_torch = fast
    return original
