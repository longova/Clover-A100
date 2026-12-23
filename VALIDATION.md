# Checks and limitations

Both modes were tested on two NVIDIA A100-SXM4-80GB GPUs with Python 3.10.12, PyTorch 2.11.0+cu128, Triton 3.6.0 and Transformers 5.19.0. The checks used an existing environment and local weights.

## Check your installation

Run these commands from the repository root with the virtual environment active.

```bash
python check.py
python check.py --model-dir models/clover-35b-a3b-preview
```

The first command runs CPU checks. The second also checks the pinned tokenizer, chat template and diffusion loop. With a server running, use `python smoke.py` to try a two-turn tool call and a longer prompt.

## Output differences

In replay tests, diffusion with optimized mixture-of-experts (MoE) kernels often produced different token sequences than diffusion with the original MoE implementation. Tool names or arguments also differed in some responses. Validate calls before executing them.

Self-speculative decoding follows the [SGLang entropy acceptance rule](https://github.com/sgl-project/sglang/pull/46927). Cached states differed numerically from full causal recomputation in strict comparisons. Bitwise equivalence is not guaranteed.
