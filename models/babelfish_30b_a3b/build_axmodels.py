"""Compile Babelfish-30B-A3B axmodels (text prefill/decode + audio encoder) with random weights.

No real model weights are required: all shapes come from Babelfish-30B-A3B/config.json
(or built-in defaults) and weights are runtime inputs populated by llama.cpp (ggml-axera).

Examples:
  python build_axmodels.py ./out --target audio --compile-only
  python build_axmodels.py ./out --target decode --compile-only
  python build_axmodels.py ./out --target prefill --compile-only
  python build_axmodels.py ./out --target all --compile-only
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import axnn.dsl as ax  # noqa: E402
from babelfish_audio_kernel import (  # noqa: E402
    ABI as AUDIO_ABI,
    AudioConfig,
    build_kernel as build_audio_kernel,
    key_mask as audio_key_mask,
    padded_rows as audio_padded_rows,
    random_weights as audio_random_weights,
)
from babelfish_text_kernel import (  # noqa: E402
    TOPK as CHUNK_TOP,
    TOPK_CHUNKS as CHUNK_N,
    create_babelfish_kernel,
    enable_nonzero_padding,
    prefixed_group_arguments,
)

# Babelfish-30B-A3B text_config exact dimensions
H = 2048
HQ = 32
KVH = 4
HD = 128
E = 128
MI = 768
TOPK_EXPERTS = 8
VOCAB = 152064
ROPE_THETA = 1000000.0
# 256 pages (65536 context) + 16 headroom pages written by 4096-row prefill past the tail
DEFAULT_CONTEXT_PAGES = 256
HEADROOM_PAGES = 16
HEAD_ROWS_PREFILL = 256
HEAD_ROWS_DECODE = 1
GROUPS = 8
GROUP_LAYERS = 6
ROT = HD

DEFAULT_HF_DIR = HERE.parents[2] / "Babelfish-SimulST" / "Babelfish-30B-A3B"


def rope_tables(rows: int):
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
    ang = torch.arange(rows, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos().contiguous(), ang.sin().contiguous()


def nv(n: int, k: int, rng: torch.Generator):
    q = torch.randint(0, 256, (n, k // 2), generator=rng, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = torch.randint(120, 126, (n, k // 16), generator=rng, dtype=torch.uint8).view(torch.float8_e4m3fn)
    return q, s


def attn_weights(rng: torch.Generator):
    w = {
        "w_norm_attn": torch.ones(H, dtype=torch.float32),
        "w_norm_q": torch.ones(HD, dtype=torch.float32),
        "w_norm_k": torch.ones(HD, dtype=torch.float32),
    }
    for name, (n, k) in (("q", (HQ * HD, H)), ("k", (KVH * HD, H)), ("v", (KVH * HD, H)), ("o", (H, HQ * HD))):
        w["w_" + name], w["w_scale_" + name] = nv(n, k, rng)
        w["w_scale2_" + name] = torch.ones(1, dtype=torch.float32)
        w["w_zeropoint_" + name] = torch.zeros(1, dtype=torch.bfloat16)
    return w


def moe_weights(rng: torch.Generator):
    w = {
        "input_norm_w": torch.ones(H, dtype=torch.float32),
        "add_residual": True,
        "shared_expert_gate": None,
        "w_shared_expert_mlp_gate": None,
        "w_scale_shared_expert_mlp_gate": None,
        "w_scale2_shared_expert_mlp_gate": None,
        "w_shared_expert_mlp_up": None,
        "w_scale_shared_expert_mlp_up": None,
        "w_scale2_shared_expert_mlp_up": None,
        "w_shared_expert_mlp_down": None,
        "w_scale_shared_expert_mlp_down": None,
        "w_scale2_shared_expert_mlp_down": None,
        "norm_eps": 1e-6,
        "top_k": TOPK_EXPERTS,
        "num_experts": E,
        "norm_topk_prob": True,
        "fused_gate_up": True,
        "w_route": torch.zeros((E, H), dtype=torch.bfloat16),
        "w_scale_route": torch.ones((E, 1), dtype=torch.float32),
        "w_scale2_route": torch.ones(1, dtype=torch.float32),
    }
    q, s = nv(E * 2 * MI, H, rng)
    q = q.reshape(E, 2 * MI, H // 2)
    s = s.reshape(E, 2 * MI, H // 16)
    s2 = torch.ones(E, 2, dtype=torch.float32)
    w["w_gate"], w["w_scale_gate"], w["w_scale2_gate"] = q, s, s2
    w["w_up"], w["w_scale_up"], w["w_scale2_up"] = q, s, s2
    q, s = nv(E * H, MI, rng)
    w["w_down"] = q.reshape(E, H, MI // 2)
    w["w_scale_down"] = s.reshape(E, H, MI // 16)
    w["w_scale2_down"] = torch.ones(E, dtype=torch.float32)
    return w


def head_weights(rng: torch.Generator):
    q, s = nv(VOCAB, H, rng)
    return {
        "head_norm": torch.ones(H, dtype=torch.float32),
        "head_w": q,
        "head_s": s,
        "head_s2": torch.ones(1, dtype=torch.float32),
    }


def make_layouts(group_count: int, pages: int, rng: torch.Generator):
    xs = []
    tensors = {}
    for gi in range(group_count):
        kv_dummy = torch.zeros((1, 1, HD), dtype=torch.bfloat16)
        layers = [(kv_dummy, attn_weights(rng), moe_weights(rng)) for _ in range(GROUP_LAYERS)]
        layout, weights = prefixed_group_arguments(layers, prefix=f"g{gi}_")
        for j in range(GROUP_LAYERS):
            weights[f"g{gi}_kv{j}"] = torch.empty((pages, 2, KVH, 256, HD), dtype=torch.bfloat16)
        xs.append(layout)
        tensors.update(weights)
        print(f"group {gi}: {GROUP_LAYERS} moe layers, {len(weights)} banks", flush=True)
    return tuple(xs), tensors


def build_audio(out: Path, hf_dir: Path, n_chunks: int, compile_only: bool):
    cfg = AudioConfig.from_model_dir(hf_dir)
    P = audio_padded_rows(n_chunks)
    cache_dir = out / "cache_audio"
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kernel, _ = build_audio_kernel(
        cfg, n=n_chunks, run_mode="CRUN", cache_path=cache_dir, dump_path=out / "artifacts_audio"
    )
    w = audio_random_weights(cfg)
    mel = torch.randn(n_chunks * 100, 128).to(torch.bfloat16).contiguous()
    kmask = audio_key_mask(P, 13 * n_chunks)
    out_buf = torch.zeros((P, cfg.output_dim), dtype=torch.float32)
    args = {"mel": mel, "kmask": kmask, "out": out_buf, **w}
    ordered = [args[name] for name in AUDIO_ABI]
    print(
        f"[audio] compiling H={cfg.d_model} heads={cfg.encoder_attention_heads} "
        f"F={cfg.encoder_ffn_dim} L={cfg.encoder_layers} O={cfg.output_dim} n={n_chunks} ...",
        flush=True,
    )
    if compile_only:
        compiled = Path(kernel[4, 4].compile(*ordered))
    else:
        kernel[4, 4](*ordered)
        cands = sorted(cache_dir.glob("*.compiled.axmodel"), key=lambda p: p.stat().st_mtime)
        compiled = cands[-1]
    dest = out / "babelfish_audio_enc.axmodel"
    shutil.copyfile(compiled, dest)
    print(f"[audio] DONE {time.time() - t0:.1f}s -> {dest} ({dest.stat().st_size} bytes)", flush=True)


def build_text(out: Path, rows: int, pages: int, compile_only: bool):
    rng = torch.Generator().manual_seed(20261210)
    group_count = GROUPS if rows <= 256 else 1
    lay, bank_weights = make_layouts(group_count, pages, rng)
    weights = dict(head_weights(rng))
    weights.update(bank_weights)
    cos, sin = rope_tables(max(rows, 1))
    if rows > 256:
        enable_nonzero_padding()
    hr = HEAD_ROWS_PREFILL if rows != 1 else HEAD_ROWS_DECODE
    tag = "prefill4096" if rows == 4096 else "prefill256" if rows == 256 else "decode1"
    cache_dir = out / f"cache_{tag}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    kernel = create_babelfish_kernel(
        sorted(weights.keys()),
        wrapper_dir=cache_dir,
        func_name=f"forward_babelfish_{tag}",
        run_mode=ax.RunMode.CRUN,
        enable_cache=True,
        cache_path=cache_dir,
        dump_path=out / f"artifacts_{tag}",
    )
    x = (torch.randn(rows, H, generator=rng) * 0.03).bfloat16()
    output = torch.empty_like(x)
    pos = torch.arange(rows, dtype=torch.int32)
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.zeros(pages, dtype=torch.int32)
    last = torch.tensor([rows], dtype=torch.int32)
    loc = torch.tensor([0, 0], dtype=torch.int32)
    vt = torch.tensor([rows], dtype=torch.int32) if rows != 1 else None
    head_rows = (
        torch.arange(rows - hr, rows, dtype=torch.int32)
        if rows > hr
        else torch.arange(hr, dtype=torch.int32)
    )
    head_run = torch.ones((1,), dtype=torch.int32)
    head_x = torch.empty((hr, H), dtype=torch.bfloat16)
    head_logits = torch.empty((hr, VOCAB), dtype=torch.float32)
    head_ids = torch.empty((hr,), dtype=torch.int32)
    topk_v = torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.float32)
    topk_i = torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.int32)
    vmax = torch.empty((1,), dtype=torch.float32)
    sumexp = torch.empty((1,), dtype=torch.float32)

    t0 = time.time()
    print(
        f"[text/{tag}] compiling rows={rows} groups={group_count} pages={pages} "
        f"vocab={VOCAB} head_rows={hr} ...",
        flush=True,
    )
    args = (
        x, pos, indptr, indices, last, loc, output,
        head_x, head_rows, head_run, head_logits, head_ids,
        topk_v, topk_i, vmax, sumexp, cos, sin, lay, vt,
    )
    if compile_only:
        compiled = Path(kernel[4, 4].compile(*args, **weights))
    else:
        kernel[4, 4](*args, **weights)
        cands = sorted(cache_dir.glob("*.compiled.axmodel"), key=lambda p: p.stat().st_mtime)
        compiled = cands[-1]
    dest = out / f"babelfish_{tag}.axmodel"
    shutil.copyfile(compiled, dest)
    print(f"[text/{tag}] DONE {time.time() - t0:.1f}s -> {dest} ({dest.stat().st_size} bytes)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--target", choices=("audio", "prefill", "decode", "all"), default="all")
    ap.add_argument("--hf-dir", type=Path, default=DEFAULT_HF_DIR)
    ap.add_argument("--context-pages", type=int, default=DEFAULT_CONTEXT_PAGES,
                    help="context pages (256 cells/page); 256 -> 65536 context")
    ap.add_argument("--audio-chunks", type=int, default=8)
    ap.add_argument("--compile-only", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    ax.init(chip_num=1)
    pages = a.context_pages + HEADROOM_PAGES
    if a.target in ("audio", "all"):
        build_audio(a.out, a.hf_dir, a.audio_chunks, a.compile_only)
    if a.target in ("prefill", "all"):
        build_text(a.out, 4096, pages, a.compile_only)
    if a.target in ("decode", "all"):
        build_text(a.out, 1, pages, a.compile_only)


if __name__ == "__main__":
    main()
