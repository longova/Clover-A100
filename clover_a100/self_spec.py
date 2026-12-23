"""Clover self-speculation on the pinned SM80 model. Only B=1 unpadded requests are admitted."""

from copy import deepcopy
from time import perf_counter

import torch


def correct(scores, candidates, ratio, delta):
    """Count the continuous prefix of accepted drafts after the pending token."""
    rows = scores[:-1]
    proposal = candidates[0, 1:]
    probs = rows.float().softmax(-1)
    p = probs.gather(-1, proposal[:, None]).squeeze(-1)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
    keep = (p > 0) & (p >= (delta * torch.exp(-entropy)).clamp(max=ratio))
    return int(keep.int().cumprod(0).sum())


class Penalties:
    def __init__(self, config, stops, vocab, device):
        self.config = config
        self.stops = sorted(stops)
        self.counts = torch.zeros(vocab, device=device, dtype=torch.int32)
        self.length = 0

    def commit(self, tokens):
        tokens = tokens.flatten()
        self.counts.index_add_(0, tokens, torch.ones_like(tokens, dtype=self.counts.dtype))
        self.length += tokens.numel()

    def apply(self, logits, tokens, preview):
        scores = logits[0].to(torch.float32, copy=True)
        gen = self.config
        seen = self.counts > 0
        additive = -(self.counts.float() * gen.frequency_penalty + seen * gen.presence_penalty)
        scores.add_(additive)
        if gen.repetition_penalty != 1:
            scale = torch.where(seen, gen.repetition_penalty, 1.0)
            scores = torch.where(scores > 0, scores / scale, scores * scale)
        first = self.length + int(not preview)
        width = scores.shape[0]
        if (
            self.stops
            and gen.dllm_length_penalty
            and first + width - 1 > gen.dllm_length_penalty_start
        ):
            ramp = [
                gen.dllm_length_penalty
                * min(
                    1.0,
                    max(0.0, (p - gen.dllm_length_penalty_start) / gen.dllm_length_penalty_window),
                )
                for p in range(first, first + width)
            ]
            scores[:, self.stops] += scores.new_tensor(ramp)[:, None]
        close = gen.dllm_think_end_token_id
        j = max(int(preview), gen.dllm_think_end_start + 1 - first)
        if gen.dllm_think_end_bias and close is not None and j < width:
            enabled = ~seen[close]
            if preview:
                enabled = enabled & ~(tokens == close).any()
            bias = gen.dllm_think_end_bias * min(
                1.0, (first + j - gen.dllm_think_end_start) / gen.dllm_think_end_window
            )
            scores[j, close] += enabled * bias
        return scores


def sample(scores, temperature, top_p, top_k):
    if temperature == 0:
        return scores.argmax().reshape(1)
    scaled = scores / temperature
    if top_k and 0 < top_k < scaled.numel():
        scaled = scaled.masked_fill(scaled < scaled.topk(top_k).values[-1], -torch.inf)
    if top_p < 1:
        values, order = scaled.sort(descending=True)
        probs = values.softmax(-1)
        values.masked_fill_(probs.cumsum(0) - probs >= top_p, -torch.inf)
        scaled = torch.empty_like(scaled).scatter_(0, order, values)
    return torch.multinomial(scaled.softmax(-1), 1)


def promote(scratch, prefix, accepted, width):
    length = prefix + accepted
    layers = []
    for state in scratch.layers:
        if "steps" in state:
            joined = state["joined"]
            window = joined.shape[-1] - width
            layers.append(
                {
                    "conv": joined[..., accepted : accepted + window].clone(),
                    "ssm": state["steps"][accepted - 1].clone(),
                }
            )
        else:
            layers.append({key: value[:, :, :length] for key, value in state.items()})
    return type(scratch)(layers, scratch.attention_mask[:, :length])


class Engine:
    def __init__(self, model, module, runtime):
        self.model, self.module, self.runtime = model, module, runtime
        self.width, self.rule, self.ratio, self.delta = 16, "threshold", 1.0, 0.6
        self.metrics = {}

    @torch.inference_mode()
    def generate(
        self,
        input_ids,
        max_new_tokens,
        attention_mask=None,
        streamer=None,
        do_sample=False,
        temperature=None,
        top_p=1.0,
        top_k=None,
        stop_token_ids=(),
        **penalties,
    ):
        if (
            input_ids.shape[0] != 1
            or max_new_tokens < 1
            or (attention_mask is not None and not bool(attention_mask.all()))
        ):
            raise ValueError(
                "self-speculation requires one compact prompt and a positive output budget"
            )
        context = self.model.config.max_position_embeddings
        if input_ids.shape[1] + max_new_tokens > context:
            raise ValueError("Prompt plus requested output exceeds the context limit")
        temp = (1.0 if temperature is None else temperature) if do_sample else 0.0
        if temp < 0 or not 0 < top_p <= 1:
            raise ValueError("Invalid boundary sampling parameters")
        gen = deepcopy(self.model.generation_config)
        for key, value in penalties.items():
            if key not in self.module.PENALTY_DEFAULTS:
                raise TypeError(key)
            setattr(gen, key, value)
        gen.stop_token_ids = list(set(stop_token_ids) | set(getattr(gen, "stop_token_ids", ())))
        self.module.validate_penalties(gen, self.model.config.vocab_size)
        eos = gen.eos_token_id
        stops = set([eos] if isinstance(eos, int) else eos or []) | set(gen.stop_token_ids)
        if streamer:
            streamer.put(input_ids.cpu())
        begin = perf_counter()
        out = self.model.model(input_ids=input_ids, use_cache=True, preview=False)
        cache = out.past_key_values
        logits = self.model.lm_head(out.last_hidden_state[:, -1:])[0, 0].to(
            input_ids.device, torch.float32
        )
        del out
        bonus = sample(logits, temp, top_p, top_k)
        history = Penalties(gen, stops, logits.numel(), logits.device)
        history.commit(bonus)
        tokens = bonus.tolist()
        if streamer:
            streamer.put(bonus.cpu())
        decode_start = perf_counter()
        accepted, preview_s, verify_s = [], [], []
        first_round_s = None
        self.runtime.speculating = True
        try:
            while len(tokens) < max_new_tokens and tokens[-1] not in stops:
                start = perf_counter()
                prefix = cache.get_seq_length()
                room = min(self.width, context - prefix)
                preview_kw = {}
                verify_kw = {}
                if room < self.width:
                    # Ignore physically unavailable proposal slots in preview and acceptance.
                    # Causal padding cannot affect earlier valid rows in verify.
                    offsets = torch.arange(self.width, device=input_ids.device)[None, :]
                    preview_kw["attention_mask"] = offsets < room
                    verify_kw["position_ids"] = (prefix + offsets).clamp(max=context - 1)
                block = input_ids.new_full((1, self.width), self.model.config.mask_token_id)
                block[0, 0] = bonus[0]
                out = self.model(
                    block, past_key_values=cache, preview=True, use_cache=True, **preview_kw
                )
                scores = history.apply(out.logits, block, True)
                candidates = scores.argmax(-1)[None, :]
                candidates[:, 0] = bonus
                del out, scores
                for device in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(device)
                middle = perf_counter()
                out = self.model(
                    candidates, past_key_values=cache, preview=False, use_cache=True, **verify_kw
                )
                scores = history.apply(out.logits, candidates, False)
                n = correct(scores[:room], candidates[:, :room], self.ratio, self.delta)
                bonus = sample(scores[n], temp, top_p, top_k)
                chunk = torch.cat((candidates[0, 1 : n + 1], bonus))
                visible = chunk[: max_new_tokens - len(tokens)].tolist()
                for j, token in enumerate(visible):
                    if token in stops:
                        visible = visible[: j + 1]
                        break
                chunk = chunk[: len(visible)]
                history.commit(chunk)
                tokens.extend(visible)
                if streamer:
                    streamer.put(chunk.cpu())
                if tokens[-1] not in stops and len(tokens) < max_new_tokens:
                    cache = promote(out.past_key_values, prefix, n + 1, self.width)
                del out, scores
                for device in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(device)
                end = perf_counter()
                preview_s.append(middle - start)
                verify_s.append(end - middle)
                accepted.append(n + 1)
                if first_round_s is None:
                    first_round_s = end - start
        finally:
            self.runtime.speculating = False
        elapsed = perf_counter() - decode_start
        if streamer:
            streamer.end()
        self.metrics = dict(
            spec_width=self.width,
            accept_rule=self.rule,
            ratio=self.ratio,
            delta=self.delta,
            steps=len(accepted),
            output_tokens=len(tokens),
            accept_lens=accepted,
            mean_accept_len=sum(accepted) / len(accepted) if accepted else None,
            prefill_s=decode_start - begin,
            decode_s=elapsed,
            first_round_s=first_round_s,
            tok_per_s=(len(tokens) - 1) / elapsed if elapsed else None,
            preview_stage_s=preview_s,
            verify_and_commit_stage_s=verify_s,
        )
        return torch.cat((input_ids, input_ids.new_tensor([tokens])), dim=-1)
