"""CPU checks. Optional --model-dir also exercises the pinned HF decoder on synthetic logits."""

import argparse
import json
import os
import sys
from types import SimpleNamespace as NS

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from clover_a100 import chat, checkpoint, diffusion, self_spec

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "stock",
            "parameters": {
                "type": "object",
                "properties": {"sku": {"type": "string"}, "count": {"type": "integer"}},
            },
        },
    }
]


def check_chat():
    user = {"role": "user", "content": "Look up item 007."}
    raw = (
        "Check stock.</think>\n<tool_call>\n<function=stock>\n"
        "<parameter=sku>\n007\n</parameter>\n<parameter=count>\n2\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    choice = chat.completion(raw, TOOLS, True, 10, 5)["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    msg = choice["message"]
    history = chat.history(
        [user, msg, {"role": "tool", "content": "7", "tool_call_id": msg["tool_calls"][0]["id"]}]
    )
    assert history[1]["tool_calls"][0]["function"]["arguments"] == {"sku": "007", "count": 2}
    assert isinstance(msg["tool_calls"][0]["function"]["arguments"], str)
    for malformed in (raw[:-1], raw.replace("</think>", ""), raw.replace("stock>", "other>")):
        result = chat.completion(malformed, TOOLS, True, 1, 1)["choices"][0]
        assert "tool_calls" not in result["message"]
    for mode in checkpoint.MODES:
        settings = chat.request({"messages": [user]}, mode)[-1]
        assert settings["do_sample"] == (mode == "self-speculative")
    return history


class Cache:
    def __init__(self, layers, attention_mask):
        self.layers, self.attention_mask = layers, attention_mask

    def get_seq_length(self):
        return self.attention_mask.shape[1]


class Toy:
    """Predict 1, 2, ... and optionally force a first-draft rejection."""

    config = NS(
        vocab_size=36,
        mask_token_id=35,
        max_position_embeddings=100,
        block_size=32,
        denoising_config={"block_size": 32, "threshold": 0.95},
    )
    generation_config = NS(
        eos_token_id=[34],
        stop_token_ids=[],
        frequency_penalty=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        dllm_length_penalty=0.0,
        dllm_think_end_token_id=None,
        dllm_think_end_start=4096,
        dllm_think_end_bias=0.0,
    )

    def model(self, input_ids, **kwargs):
        return NS(
            last_hidden_state=torch.tensor([[[0.0]]]),
            past_key_values=Cache([], torch.ones_like(input_ids)),
        )

    def lm_head(self, hidden):
        return torch.nn.functional.one_hot(torch.tensor([[1]]), 36).float() * 20

    def __call__(self, block, past_key_values, preview, use_cache, **kw):
        n = past_key_values.get_seq_length()
        ids = torch.arange(block.shape[1])[None, :] + block[0, 0] + int(not preview)
        if preview and self.reject:
            ids[:, 1] = 31
        if n + block.shape[1] > self.config.max_position_embeddings:
            assert ("attention_mask" if preview else "position_ids") in kw
        return NS(
            logits=torch.nn.functional.one_hot(ids % 35, 36).float() * 20,
            past_key_values=Cache([], torch.ones(1, n + block.shape[1])),
        )


def check_spec():
    count = 0
    for reject in (False, True):
        for stop in (1, 2, 7, 17, 34):
            for cap in (1, 2, 15, 16, 17, 21):
                model = Toy()
                model.reject = reject
                model.config.max_position_embeddings = cap + 1
                engine = self_spec.Engine(
                    model, NS(PENALTY_DEFAULTS={}, validate_penalties=lambda *_: None), NS()
                )
                ids = engine.generate(torch.tensor([[0]]), cap, stop_token_ids=[stop])
                assert ids[0, 1:].tolist() == list(range(1, min(cap, stop) + 1))
                count += 1
    scratch = Cache(
        [{"joined": torch.arange(19), "steps": torch.arange(16)}, {"key": torch.ones(1, 1, 24, 1)}],
        torch.ones(1, 24),
    )
    for n in range(1, 17):
        saved = self_spec.promote(scratch, 8, n, 16)
        assert saved.layers[0]["ssm"].item() == n - 1
        assert saved.layers[0]["conv"].tolist() == [n, n + 1, n + 2]
        assert saved.layers[1]["key"].shape[2] == saved.get_seq_length() == 8 + n
    return count


def check_snapshot(root, history):
    from transformers import AutoTokenizer, GenerationConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from clover_a100 import backend

    assert backend.load_engine
    root = checkpoint.verify(root)
    tok = AutoTokenizer.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    prompt = tok.apply_chat_template(
        history,
        tools=TOOLS,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
        preserve_thinking=True,
    )
    assert (
        "Check stock." in prompt
        and "<parameter=sku>\n007" in prompt
        and prompt.endswith("<think>\n")
    )
    cls = get_class_from_dynamic_module(
        "modeling_clover_moe.CloverMoeModelLM", str(root), local_files_only=True
    )
    module = sys.modules[cls.__module__]

    class Predictor(Toy):
        def __call__(self, block, **kwargs):
            # Mix high confidence positions and below-threshold fallback.
            logits = torch.randn(1, 32, 36)
            logits[:, ::3, 4] += 15
            logits[:, :, 34] = -torch.inf
            return NS(logits=logits)

    model = Predictor()
    model.config.max_position_embeddings = 128
    model.generation_config = GenerationConfig(
        eos_token_id=[34],
        pad_token_id=34,
        top_k=None,
        presence_penalty=0.9,
        repetition_penalty=1.05,
        frequency_penalty=0.0,
    )
    engine = diffusion.Engine(model, module)
    ids = torch.tensor([[3, 5, 7]])
    count = 0
    for cap in (1, 31, 32, 33, 65):
        for sample in (False, True):
            kwargs = dict(
                max_new_tokens=cap, do_sample=sample, temperature=1.0, top_p=1.0, top_k=None
            )
            torch.manual_seed(42)
            reference = cls.generate(model, input_ids=ids, block_size=32, threshold=0.95, **kwargs)
            torch.manual_seed(42)
            output = engine.generate(ids, **kwargs)
            assert torch.equal(reference, output) and output.shape[-1] == ids.shape[-1] + cap
            count += 1
    return count


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run checks without Python optimization")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir")
    args = p.parse_args()
    torch.set_num_threads(1)
    history = check_chat()
    report = {
        "chat": "ok",
        "spec_synthetic": check_spec(),
        "cache_lengths": 16,
        "gpu_inference": False,
    }
    if args.model_dir:
        report["hf_synthetic_matches"] = check_snapshot(args.model_dir, history)
        report["template"] = "ok"
    print(json.dumps(report, indent=2))
