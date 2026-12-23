# Clover-A100

**Accelerated Diffusion and Self-Speculative Inference for Clover on NVIDIA A100 GPUs**

Run [Clover-35B-A3B-Preview](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) in BF16 on **two A100 80 GB GPUs**. This unofficial server supports thinking and multi-turn tool calls through an OpenAI-compatible chat endpoint. Both modes use Triton kernels and CUDA Graphs.

| Mode | Decoding | Default sampling | Greedy throughput (T=0, tokens/s) |
| --- | --- | --- | ---: |
| `diffusion` (default) | 32-token blocks, confidence threshold 0.95 | Greedy | 21.84 |
| `self-speculative` | Width 16, entropy threshold with ratio 1.0 and delta 0.6 | Temperature 1, top-p 1 | 38.72 |

Both measurements used greedy decoding (`temperature=0`) with the earlier research implementation on two A100 80 GB GPUs, BF16, batch size 1. We timed the same fixed requests after warm-up, including prefill. Self-speculative mode defaults to `temperature=1`, so its default throughput may differ.

## Quick start

Use Linux x86-64, Python 3.10 with venv and development headers, GCC and a CUDA 12.8-compatible driver. Allow about 70 GB for the model plus space for dependencies and caches.

```bash
bash install.sh
source .venv/bin/activate
python download.py
CUDA_VISIBLE_DEVICES=0,1 python serve.py --mode diffusion
```

If you have the [pinned snapshot](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview/tree/d7fc9c15baa685238a559e8823621abd609c2593), skip the download and add `--model-dir /path/to/snapshot`. Use a trusted directory because the server loads local model code with `trust_remote_code=True`.

To switch modes, stop the server with Ctrl+C and run the following command.

```bash
CUDA_VISIBLE_DEVICES=0,1 python serve.py --mode self-speculative
```

## Send a request

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"clover-35b-a3b-preview","messages":[{"role":"user","content":"What is 17 times 23?"}],"max_tokens":1024}'
```

- The server listens only on `127.0.0.1` (default port 8000, configurable with `--port`). It has no authentication and handles one non-streaming text request at a time.
- Thinking counts toward the token budget. If the response ends with `length` and empty content, increase `max_tokens` within the 131,072-token context window.
- For tool calls, validate arguments in your client and return the full assistant message with the tool result. See [smoke.py](smoke.py) for an example.

## Numerical differences

Our optimized inference kernels may introduce small numerical differences compared with the reference Hugging Face implementation. These differences can lead to changes in generated text, denoising order, and tool calls.

Self-speculative decoding uses entropy-based acceptance and does not guarantee the same output distribution as standard autoregressive sampling. See [checks and limitations](VALIDATION.md).

## License

[Apache-2.0](LICENSE) · [Upstream credits](NOTICE). Model assets are distributed separately by [DiffuSpace](https://github.com/DiffuSpace/Clover-35B-A3B-Preview).
