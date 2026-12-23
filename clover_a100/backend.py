"""One model, one decoding mode, one in-flight request per process."""

import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from jinja2 import TemplateError
from . import attention, chat, checkpoint


def load_engine(mode, model):
    # Accelerate wraps forward on sharded models. Replace the wrapped callable
    # without removing the hook that transfers inputs between devices.
    module = sys.modules[type(model).__module__]
    attention.install(model, compact_mask=(mode == "diffusion"))
    if mode == "diffusion":
        from . import gdn_fast, moe_fast, decode_graph, diffusion

        gdn_fast.install(module)
        moe_fast.install(module)
        for layer in model.model.layers:
            experts = layer.mlp.experts
            if hasattr(experts, "_hf_hook"):
                experts._old_forward = module.CloverExperts.forward.__get__(experts)
        decode_graph.install(model)
        return diffusion.Engine(model, module)
    from . import self_spec, self_spec_graph

    runtime = self_spec_graph.Runtime(model, module, graphs=True)
    return self_spec.Engine(model, module, runtime)


class Backend:
    def __init__(self, mode, directory):
        root = checkpoint.verify(directory)
        if mode not in checkpoint.MODES:
            raise ValueError("Invalid mode")
        if torch.cuda.device_count() != 2:
            raise RuntimeError("Expose exactly two GPUs with CUDA_VISIBLE_DEVICES")
        for i in range(2):
            if (
                torch.cuda.get_device_capability(i) != (8, 0)
                or torch.cuda.get_device_properties(i).total_memory < 75 * 2**30
            ):
                raise RuntimeError("Requires two SM80 GPUs with 80 GB each")
        self.mode = mode
        self.width = 32 if mode == "diffusion" else 16
        opts = dict(local_files_only=True, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(root, **opts)
        model = AutoModelForCausalLM.from_pretrained(
            root, **opts, dtype=torch.bfloat16, device_map="balanced", use_safetensors=True
        ).eval()
        if set(model.hf_device_map.values()) != {0, 1}:
            raise RuntimeError("Expected balanced placement on GPUs 0 and 1 without offloading")
        self.engine = load_engine(mode, model)
        self.limit = model.config.max_position_embeddings
        self.stops = set(model.generation_config.eos_token_id)

    @torch.inference_mode()
    def __call__(self, body):
        messages, tools, limit, seed, kwargs = chat.request(body, self.mode)
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
                preserve_thinking=True,
            )
        except TemplateError as exc:
            raise ValueError("Invalid conversation for the Clover chat template") from exc
        ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(
            "cuda:0"
        )
        size = ids.shape[1]
        room = ((self.limit - size) // self.width) * self.width
        if room <= 0:
            raise ValueError("Context exhausted. No room for a full block")
        torch.manual_seed(seed)
        output = self.engine.generate(ids, max_new_tokens=min(room, limit or room), **kwargs)
        tokens = output[0, size:].tolist()
        ended = bool(tokens and tokens[-1] in self.stops)
        text = self.tokenizer.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False)
        return chat.completion(text, tools, ended, size, len(tokens))
