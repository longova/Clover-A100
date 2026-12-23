# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from DiffuSpace's CloverMoeModelLM.generate for one compact
# request. Use fixed-shape device updates and omit optional HF outputs.
"""32-token LowConfidence decoding with a read-only preview cache."""

from copy import deepcopy
import torch

WIDTH = 32
THRESHOLD = 0.95


class Engine:
    def __init__(self, model, module):
        self.model = model
        self.module = module

    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens, **settings):
        model = self.model
        if input_ids.shape[0] != 1 or not input_ids.numel() or max_new_tokens < 1:
            raise ValueError("Expected one compact prompt and a positive output budget")
        blocks = (max_new_tokens + WIDTH - 1) // WIDTH
        if input_ids.shape[1] + blocks * WIDTH > model.config.max_position_embeddings:
            raise ValueError("No room for full preview blocks")
        gen = deepcopy(model.generation_config)
        for key, value in settings.items():
            setattr(gen, key, value)
        self.module.validate_penalties(gen, model.config.vocab_size)
        eos = set(gen.eos_token_id) | set(gen.stop_token_ids)
        mask_id = model.config.mask_token_id
        penalties = self.module.CloverPenaltyState(
            gen, model.config.vocab_size, input_ids.device, sorted(eos) + [gen.pad_token_id]
        )
        cache = model.model(input_ids, use_cache=True).past_key_values
        positions = torch.arange(WIDTH, device=input_ids.device)
        response = []
        for _ in range(blocks):
            block = input_ids.new_full((1, WIDTH), mask_id)
            valid = torch.ones_like(block, dtype=torch.bool)
            pending = valid.clone()
            for _ in range(WIDTH):
                out = model(
                    block, attention_mask=valid, past_key_values=cache, use_cache=True, preview=True
                )
                logits = out.logits[0].float()
                logits[:, mask_id] = -torch.inf
                penalties.apply(logits, block, mask_id)
                prediction, confidence = self.module.predict_with_confidence(logits, gen)
                confidence = confidence.masked_fill(~pending[0], -torch.inf)
                take = (confidence > THRESHOLD) & pending[0]
                take = take | ((~take.any()) & (positions == confidence.argmax()))
                block[0].copy_(torch.where(take, prediction, block[0]))
                pending[0].logical_and_(~take)
                if not bool(pending.any()):
                    break
            else:
                raise RuntimeError("Unresolved diffusion block")
            # A partial output budget still requires decoding the entire block.
            new = block[0, : max_new_tokens - len(response)]
            for i, token in enumerate(new.tolist()):
                response.append(token)
                if token in eos:
                    break
            penalties.commit(new[: i + 1])
            if response[-1] in eos or len(response) == max_new_tokens:
                break
            cache = model.model(
                new.view(1, -1), past_key_values=cache, use_cache=True
            ).past_key_values
        return torch.cat((input_ids, input_ids.new_tensor([response])), dim=1)
