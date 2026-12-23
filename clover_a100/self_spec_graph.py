"""Process-local SM80 verify snapshots and fixed-shape layer graphs for B=1."""

import torch
import torch.nn.functional as F

from . import gdn_fast, moe_fast
from .self_spec_kernel import snapshot_kernel


def verify_gdn(attn, module, x, conv, ssm):
    # The engine dispatches only compact, all-valid B=1 candidate chains here.
    _, width, _ = x.shape
    raw = attn.in_proj_qkv(x)
    joined = torch.cat((conv, raw.transpose(1, 2)), -1)
    mixed = module.causal_conv_silu(joined, attn.conv1d.weight).transpose(1, 2)
    q, k, v = mixed.split((attn.kh * attn.kd, attn.kh * attn.kd, attn.vh * attn.vd), -1)

    def normalized(tensor):
        tensor = tensor.reshape(1, width, attn.kh, attn.kd).float()
        return tensor * torch.rsqrt(tensor.square().sum(-1, keepdim=True) + 1e-6)

    q = (normalized(q) / attn.kd**0.5).contiguous()
    k = normalized(k).contiguous()
    v = v.reshape(1, width, attn.vh, attn.vd).contiguous()
    g = -attn.A_log.float().exp() * F.softplus(attn.in_proj_a(x).float() + attn.dt_bias.float())
    beta = attn.in_proj_b(x).sigmoid().contiguous()
    history = ssm.new_empty((width, *ssm.shape))
    y = torch.empty_like(v)
    with torch.cuda.device(x.device):
        snapshot_kernel[(attn.vd // 8, attn.vh)](
            q,
            k,
            v,
            g.exp().contiguous(),
            beta,
            ssm.contiguous(),
            y,
            history,
            width,
            attn.kh,
            attn.vh,
            attn.kd,
            attn.vd,
            8,
            128,
            num_warps=1,
            enable_fp_fusion=False,
        )
    z = attn.in_proj_z(x).reshape_as(y)
    y = attn.out_proj(attn.norm(y, z).reshape(1, width, -1))
    return y, joined, history


class Graph:
    """Static outputs borrowed until next replay. Cache promotion copies the chosen state."""

    def __init__(self, fn):
        self.fn = fn
        self.graph = None

    def __call__(self, *values):
        with torch.cuda.device(values[0].device):
            if self.graph is None:
                self.inputs = tuple(v.contiguous().clone() for v in values)
                stream = torch.cuda.Stream(device=values[0].device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    self.fn(*self.inputs)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.result = self.fn(*self.inputs)
            for dst, src in zip(self.inputs, values):
                dst.copy_(src)
            self.graph.replay()
            return self.result


class Runtime:
    def __init__(self, model, module, *, graphs):
        self.graphs = graphs
        self.speculating = False
        gdn_fast.install(module)
        moe_fast.install(module)
        for layer in model.model.layers:
            experts = layer.mlp.experts
            if hasattr(experts, "_hf_hook"):
                experts._old_forward = module.CloverExperts.forward.__get__(experts)
            target = layer if hasattr(layer, "linear_attn") else layer.mlp
            attr = "_old_forward" if hasattr(target, "_hf_hook") else "forward"
            original = getattr(target, attr)
            fixed = (
                self.wrap_gdn(layer, module, original)
                if target is layer
                else self.wrap_mlp(original)
            )
            setattr(target, attr, fixed)

    def dispatch(self, bank, key, fn, *args):
        if not self.graphs:
            return fn(*args)
        if key not in bank:
            bank[key] = Graph(fn)
        return bank[key](*args)

    def wrap_gdn(self, layer, module, native):
        bank = {}

        def preview_fn(x, valid, conv, ssm):
            return native(x, {"conv": conv, "ssm": ssm}, valid, None, None, True)[0]

        def verify_fn(x, valid, conv, ssm):
            hidden, joined, steps = verify_gdn(
                layer.linear_attn, module, layer.input_layernorm(x), conv, ssm
            )
            residual = x + hidden
            return (
                residual + layer.mlp(layer.post_attention_layernorm(residual), valid, False),
                joined,
                steps,
            )

        def forward(x, cache, valid, prefix_valid, positions, preview):
            if not self.speculating:
                return native(x, cache, valid, prefix_valid, positions, preview)
            args = (x, valid, cache["conv"], cache["ssm"])
            key = (x.shape[1], preview)
            if preview:
                return self.dispatch(bank, key, preview_fn, *args), cache
            output, joined, steps = self.dispatch(bank, key, verify_fn, *args)
            return output, {"joined": joined, "steps": steps}

        return forward

    def wrap_mlp(self, native):
        bank = {}

        def forward(x, valid, preview):
            if not self.speculating:
                return native(x, valid, preview)
            return self.dispatch(
                bank, (x.shape[1], preview), lambda a, b: native(a, b, preview), x, valid
            )

        return forward
