"""Pinned model source and tokenizer. Never fetch code during server startup."""

from hashlib import sha256
from pathlib import Path
import json

REPO = "Diffuspace/Clover-35B-A3B-Preview"
REVISION = "d7fc9c15baa685238a559e8823621abd609c2593"
NAME = "clover-35b-a3b-preview"
MODES = ("diffusion", "self-speculative")
FILES = {
    "configuration_clover_moe.py": "f593baeba289a1f54987904f7782f4cfa7b22f9dfc75112768c189108f041d0d",
    "modeling_clover_moe.py": "246c92ee73dbfd52b6a6fb272d2389cdd74958046b8021d45bfbd86fedbda0ee",
    "sampling_clover_moe.py": "56768a0b23c4c7c26dc3b6f075741761ffada7d5fc2ff745c6aea5e3cc88011c",
    "config.json": "e07639edf658af63dbbb52b6eb488d72d1a2f194f15638539b02e3e94b76ecf5",
    "generation_config.json": "4e5bac9359cb9f9ddefefb302e529c8351c919c4b27bb8f139157246cab58335",
    "model.safetensors.index.json": "6270f95c35739b2c40db0026e8683fb84544c258fa637cd88a3b4887a79fd063",
    "tokenizer.json": "7c62ba7d8bb13291c94459896cd27537858beb58a88a037b09a150e213420988",
    "tokenizer_config.json": "3399c8d380151f9c1bf562257c0063665b74def51735f4d0b01086e63266950e",
    "chat_template.jinja": "01094df7cd8905d1220ea8b31e4f1086dc9bedf0305d3c2fa6578b5fa33b6815",
}


def verify(directory):
    root = Path(directory)
    for name, digest in FILES.items():
        path = root / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} missing or modified. Expected {REPO}@{REVISION}")
    index = json.loads((root / "model.safetensors.index.json").read_text())
    for shard in sorted(set(index["weight_map"].values())):
        if not (root / shard).is_file():
            raise ValueError(f"Missing checkpoint shard: {shard}")
    if (root / "model.safetensors").exists():
        raise ValueError("Unexpected unsharded file. Use a clean snapshot directory.")
    return root
