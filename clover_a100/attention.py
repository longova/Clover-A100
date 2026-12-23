# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from Clover modeling_clover_moe.py. Split only the query axis in
# causal prefill and avoid expanding the padding mask on compact prompts.
"""Bound SDPA mask memory while retaining the entire key/value sequence."""

import types
import torch
import torch.nn.functional as F


def install(model, *, compact_mask, chunk_size=4096):
    assert chunk_size > 0
    for layer in model.model.layers:
        if not hasattr(layer, "self_attn"):
            continue
        attn = layer.self_attn
        original = attn.forward
        if attn.config.attention_backend != "sdpa":
            raise ValueError("Expected SDPA")

        def bind(native):
            def forward(self, x, cache, valid, prefix_valid, positions, preview):
                b, t, _ = x.shape
                c = self.config
                if preview or t <= chunk_size:
                    return native(x, cache, valid, prefix_valid, positions, preview)
                if torch.is_grad_enabled():
                    raise RuntimeError("Query chunk candidate is inference-only")
                q, gate = (
                    self.q_proj(x).view(b, t, c.num_attention_heads, 2 * c.head_dim).chunk(2, -1)
                )
                q = self.rotary(self.q_norm(q).transpose(1, 2), positions)
                k = self.rotary(
                    self.k_norm(
                        self.k_proj(x).view(b, t, c.num_key_value_heads, c.head_dim)
                    ).transpose(1, 2),
                    positions,
                )
                v = self.v_proj(x).view(b, t, c.num_key_value_heads, c.head_dim).transpose(1, 2)
                if cache is not None:
                    k = torch.cat((cache["key"], k), 2)
                    v = torch.cat((cache["value"], v), 2)
                next_state = {"key": k, "value": v}
                prefix = prefix_valid.shape[-1]
                key_valid = torch.cat((prefix_valid, valid), 1)
                k = k.repeat_interleave(c.num_attention_heads // c.num_key_value_heads, 1)
                v = v.repeat_interleave(c.num_attention_heads // c.num_key_value_heads, 1)
                y = torch.empty_like(q)
                keys = torch.arange(prefix + t, device=x.device)[None, :]
                all_valid = compact_mask and bool(key_valid.all())
                for start in range(0, t, chunk_size):
                    end = min(start + chunk_size, t)
                    allow = key_valid[:, None, None, :].expand(b, 1, end - start, prefix + t)
                    causal = keys <= prefix + torch.arange(start, end, device=x.device)[:, None]
                    if all_valid:
                        allow = causal[None, None].expand(b, 1, -1, -1)
                    else:
                        allow = allow & causal[None, None]
                        allow = allow & valid[:, None, start:end, None]
                    y[:, :, start:end, :] = F.scaled_dot_product_attention(
                        q[:, :, start:end, :], k, v, attn_mask=allow, dropout_p=0.0
                    )
                y = y.transpose(1, 2).reshape(b, t, -1) * gate.reshape(b, t, -1).sigmoid()
                return self.o_proj(y), next_state

            return forward

        attn.forward = types.MethodType(bind(original), attn)
