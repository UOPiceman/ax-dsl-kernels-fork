"""Write the Babelfish-30B-A3B manifest.json from the compiled axmodel IO tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx

ROLES = {
    "prefill": "{prefix}_prefill4096.axmodel",
    "decode": "{prefix}_decode1.axmodel",
    "audio.enc": "{prefix}_audio_enc.axmodel",
}

DTYPE = {1: 3, 2: 1, 6: 6, 16: 9, 17: 11, 23: 15}
SIZE = {1: 1, 3: 4, 6: 4, 9: 2, 11: 1, 15: 0.5}


def entry(path: Path):
    graph = onnx.load(str(path), load_external_data=False).graph

    def items(values):
        out = []
        for value in values:
            shape = [int(d.dim_value) for d in value.type.tensor_type.shape.dim]
            dtype = DTYPE[value.type.tensor_type.elem_type]
            count = 1
            for dim in shape:
                count *= dim
            out.append({
                "name": value.name,
                "bytes": int(count * SIZE[dtype]),
                "dtype": dtype,
                "shape": shape,
            })
        return out

    return {"file": path.name, "in": items(graph.input), "out": items(graph.output)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kernel_dir", type=Path)
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--prefix", default="babelfish")
    parser.add_argument("--model", default="babelfish")
    parser.add_argument("--allow-partial", action="store_true",
                        help="skip missing roles instead of aborting")
    args = parser.parse_args()
    kernels = {}
    for role, pattern in ROLES.items():
        name = pattern.format(prefix=args.prefix)
        path = args.kernel_dir / name
        if not path.exists():
            if args.allow_partial:
                continue
            raise FileNotFoundError(path)
        kernels[role] = entry(path)
    manifest = {
        "format": 1,
        "model": args.model,
        "context": args.context,
        "cores": 4,
        "params": {},
        "kv_format": "bf16",
        "kv_scale": 1,
        "kernels": kernels,
    }
    out_path = args.kernel_dir / "manifest.json"
    out_path.write_text(json.dumps(manifest, indent=1) + "\n")
    for role, value in kernels.items():
        print(role, value["file"], len(value["in"]), len(value["out"]))


if __name__ == "__main__":
    main()
