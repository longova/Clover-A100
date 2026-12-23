"""Fixed-shape CUDA Graphs for GDN decoder layers and attention-layer MoEs.

The attention KV remains owned by the caller. Only the 32-token read-only preview
uses the graphs. Each replay refreshes every input, including conv and SSM.
"""

import torch


class PreviewGraph:
    def __init__(self, fn):
        self.fn = fn
        self.graph = None

    def __call__(self, *values):
        with torch.cuda.device(values[0].device):
            if self.graph is None:
                self.buffers = tuple(x.contiguous().clone() for x in values)
                stream = torch.cuda.Stream(device=values[0].device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    self.fn(*self.buffers)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self.fn(*self.buffers)
            for dest, src in zip(self.buffers, values):
                dest.copy_(src)
            self.graph.replay()
            return self.output.clone()


def _gdn(layer, fn):
    def body(x, valid, conv, ssm):
        # The linear-attention branch ignores positions and prefix_valid.
        return fn(x, {"conv": conv, "ssm": ssm}, valid, None, None, True)[0]

    graph = PreviewGraph(body)

    def forward(x, cache, valid, prefix_valid, positions, preview):
        if preview and x.shape[:2] == (1, 32) and cache is not None:
            return graph(x, valid, cache["conv"], cache["ssm"]), cache
        return fn(x, cache, valid, prefix_valid, positions, preview)

    return forward


def _mlp(fn):
    graph = PreviewGraph(lambda x, v: fn(x, v, True))

    def forward(x, valid, preview):
        if preview and x.shape[:2] == (1, 32):
            return graph(x, valid)
        return fn(x, valid, preview)

    return forward


def install(model):
    for layer in model.model.layers:
        sub = layer if hasattr(layer, "linear_attn") else layer.mlp
        attr = "_old_forward" if hasattr(sub, "_hf_hook") else "forward"
        fn = getattr(sub, attr)
        setattr(sub, attr, _gdn(layer, fn) if sub is layer else _mlp(fn))
