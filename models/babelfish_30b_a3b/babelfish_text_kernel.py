"""Babelfish-30B-A3B (Qwen3-Omni-MoE text tower) graph for AX8860 (4 cores).

Architecture (Babelfish-30B-A3B/config.json -> thinker_config.text_config):
  hidden_size = 2048, num_hidden_layers = 48 (all MoE, no dense layer, no shared expert),
  num_attention_heads = 32, num_key_value_heads = 4, head_dim = 128, use_qk_norm = True,
  num_experts = 128, num_experts_per_tok = 8, moe_intermediate_size = 768,
  norm_topk_prob = True, rms_norm_eps = 1e-6, vocab_size = 152064,
  mrope_interleaved = True, mrope_section = [24, 20, 20], rope_theta = 1000000.

Matches llama.cpp/ggml/src/ggml-axera/models/moe_gqa/moe_gqa.cpp (manifest model: babelfish):
  - Eight 6-layer MoE groups (48 = 8 * 6), per-layer paged BF16 KV pools g<i>_kv<j>
    sized from -c at runtime.
  - Prefill (4096 rows): one reusable 6-layer MoE bank launched 8x by the host,
    plus final RMSNorm + NVFP4 LM head (256 rows) + NPU argmax + chunked top-K.
  - Decode (1 row): all 8 six-layer banks in one launch + gated 1-row LM head +
    NPU argmax + chunked top-K.
  - No deepstack planes (Babelfish has no vision tower).
"""
from __future__ import annotations

import importlib.util
import math
import pickle
from pathlib import Path

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.attention.flash_attn import decode_attention, prefill_attention
from ax_kernels.models.common.lm_head import rmsnorm_gemm
from ax_kernels.models.weights import block_arguments, block_layer, block_stages
from ax_kernels.moe.m_qwen3 import moe_experts

TOPK = 1024
TOPK_CHUNKS = 32
ARGMAX_VOCAB_ALIGN = 65536


def enable_nonzero_padding():
    """Pad 1D int32 nonzero(counts) by 1 zero slot for 4096-row MoE prefill."""
    if getattr(ax.dsl, "_babelfish_nonzero_padded", False):
        return
    original = ax.dsl.nonzero

    def padded_nonzero(x, *args, **kwargs):
        if len(getattr(x, "shape", ())) == 1 and getattr(x, "dtype", None) == ax.int32:
            x = ax.dsl.concat(x, ax.dsl.zeros((1,), ax.int32), dim=0)
        return original(x, *args, **kwargs)

    ax.dsl.nonzero = padded_nonzero
    ax.dsl._babelfish_nonzero_padded = True


def _rename_layout_expr(val, rename_map: dict[str, str]):
    if isinstance(val, str):
        return rename_map.get(val, val)
    if isinstance(val, tuple):
        if len(val) == 2 and isinstance(val[0], str):
            return (rename_map.get(val[0], val[0]), val[1])
        if len(val) == 3 and isinstance(val[0], str):
            return (rename_map.get(val[0], val[0]), val[1], val[2])
    return val


def prefixed_group_arguments(layers, prefix: str):
    """Wrap ax_kernels.models.weights.block_arguments with group prefix g<i>_."""
    raw_layout_bytes, raw_tensors = block_arguments(layers, "moe", layers_per_block=1)
    rename_map = {}
    prefixed_tensors = {}
    for k, v in raw_tensors.items():
        nk = f"{prefix}b0_kv" if k == "kv_pool" else f"{prefix}{k}"
        rename_map[k] = nk
        prefixed_tensors[nk] = v
    raw_layout = pickle.loads(raw_layout_bytes)
    new_layout = tuple(
        (
            _rename_layout_expr(kv, rename_map),
            {name: _rename_layout_expr(val, rename_map) for name, val in attn.items()},
            {name: _rename_layout_expr(val, rename_map) for name, val in mlp.items()},
        )
        for kv, attn, mlp in raw_layout
    )
    return pickle.dumps(new_layout, protocol=5), prefixed_tensors


def _argmax_rows(logits, output_ids):
    """4-core vocabulary ArgMax over [M, V] FP32 logits -> [M] INT32 token IDs."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == 4
    rows, vocab = logits.shape
    max_id = vocab - 1
    chunk_count = max(4, math.ceil(vocab / ARGMAX_VOCAB_ALIGN))
    chunk_width = math.ceil(vocab / chunk_count)
    chunk_count = math.ceil(vocab / chunk_width)
    row_tile = min(rows, 4)

    for r0 in range(0, rows, row_tile):
        r1 = min(rows, r0 + row_tile)
        rm = r1 - r0
        r_slice = slice(r0, r1)
        shared_vals = ax.dsl.create_tensor(
            (rm, chunk_count), logits.dtype, ax.MemoryType.SHARED_OCM, name=f"bf_argmax_vals_{r0}"
        )
        shared_idxs = ax.dsl.create_tensor(
            (rm, chunk_count), ax.int32, ax.MemoryType.SHARED_OCM, name=f"bf_argmax_idxs_{r0}"
        )
        for chunk_id in range(core_id, chunk_count, core_num):
            v0 = chunk_id * chunk_width
            v1 = min(vocab, v0 + chunk_width)
            tile = ax.dsl.load(logits[r_slice, v0:v1])
            dest_idx = shared_idxs[:, chunk_id : chunk_id + 1]
            idx = ax.dsl.argmax(tile, dim=1, keepdim=1)
            ax.dsl.gather(tile, idx, dim=1, r=shared_vals[:, chunk_id : chunk_id + 1])
            if v0 != 0:
                ax.dsl.add(idx, ax.dsl.full(shape=(1,), dtype=ax.int32, fill_value=v0), r=dest_idx)
            else:
                ax.dsl.move(idx, r=dest_idx)
        axd.pub(shared_vals)
        axd.pub(shared_idxs)
        axd.sub(shared_vals)
        axd.sub(shared_idxs)
        if core_id == 0:
            winner = ax.dsl.argmax(shared_vals, dim=1, keepdim=1)
            result = ax.dsl.gather(shared_idxs, winner, dim=1).reshape(rm)
            result = ax.dsl.clip(result, min=0, max=max_id)
            ax.dsl.store(r=output_ids[r_slice], x=result)
    axd.pub(output_ids)
    axd.sub(output_ids)


def _topk_chunks(logits, values, ids, vmax, sumexp):
    """Chunked exact top-K over one row of logits (vocab=152064 -> 32 chunks x 4752)."""
    vocab = logits.shape[1]
    k = TOPK
    ch = TOPK_CHUNKS
    cw = vocab // ch
    assert vocab % ch == 0 and cw >= k
    cand_v = ax.dsl.create_tensor((1, ch * k), ax.fp32, ax.MemoryType.OCM, name="head_cand_v")
    cand_i = ax.dsl.create_tensor((1, ch * k), ax.int32, ax.MemoryType.OCM, name="head_cand_i")
    cmin = ax.dsl.create_tensor((1, ch), ax.fp32, ax.MemoryType.OCM, name="head_chunk_min")
    csum = ax.dsl.create_tensor((1, ch), ax.fp32, ax.MemoryType.OCM, name="head_chunk_sum")
    for c in range(ch):
        tile = ax.dsl.load(logits[:, c * cw : (c + 1) * cw])
        ax.dsl.topk(
            tile, k=k, dim=-1,
            r_values=cand_v[:, c * k : (c + 1) * k],
            r_indices=cand_i[:, c * k : (c + 1) * k],
        )
        ax.dsl.add(
            cand_i[:, c * k : (c + 1) * k],
            ax.dsl.full((1, 1), ax.int32, c * cw),
            r=cand_i[:, c * k : (c + 1) * k],
        )
        cmax = ax.dsl.max(tile, dim=-1, keepdim=True)
        ax.dsl.max(cmax, dim=-1, keepdim=True, r=cmin[:, c : c + 1])
        ex = ax.dsl.exp(ax.dsl.sub(tile, cmax, output_dtype=ax.fp32), output_dtype=ax.fp32)
        ax.dsl.sum(ex, dim=-1, keepdim=True, r=csum[:, c : c + 1])
    ax.dsl.store(cand_v, r=values)
    ax.dsl.store(cand_i, r=ids)
    gmax = ax.dsl.max(cmin, dim=-1, keepdim=True)
    ax.dsl.store(gmax.reshape(1), r=vmax)
    acc = ax.dsl.zeros((1, 1), ax.fp32)
    for c in range(ch):
        scale = ax.dsl.exp(ax.dsl.sub(cmin[:, c : c + 1], gmax, output_dtype=ax.fp32), output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(csum[:, c : c + 1], scale, output_dtype=ax.fp32), output_dtype=ax.fp32)
    ax.dsl.store(acc.reshape(1), r=sumexp)
    return values, ids, vmax, sumexp


def _attention(
    current, attn, kv, rows, position_ids, indptr, indices, last_page_len,
    cache_location, activation, banks, cos, sin, valid_tokens=None,
):
    common = dict(
        position_ids=position_ids,
        paged_kv_cache=kv,
        indptr=indptr,
        indices=indices,
        cache_location=cache_location,
        x_norm_w=attn["w_norm_attn"],
        w_q=attn["w_q"], w_scale_q=attn["w_scale_q"], w_scale2_q=attn["w_scale2_q"], w_zeropoint_q=attn["w_zeropoint_q"],
        q_norm_w=attn["w_norm_q"],
        w_k=attn["w_k"], w_scale_k=attn["w_scale_k"], w_scale2_k=attn["w_scale2_k"], w_zeropoint_k=attn["w_zeropoint_k"],
        k_norm_w=attn["w_norm_k"],
        w_v=attn["w_v"], w_scale_v=attn["w_scale_v"], w_scale2_v=attn["w_scale2_v"], w_zeropoint_v=attn["w_zeropoint_v"],
        w_o=attn["w_o"], w_scale_o=attn["w_scale_o"], w_scale2_o=attn["w_scale2_o"], w_zeropoint_o=attn["w_zeropoint_o"],
        cos=cos, sin=sin,
        output=activation.reshape(1, rows, current.shape[-1]),
        has_mrope=False,
        partial_rotary_factor=1.0,
        attn_output_gate=False,
        apply_qk_norm=True,
        banks=banks,
    )
    if rows == 1:
        decode_attention(
            current.reshape(1, rows, current.shape[-1]),
            last_page_len=last_page_len,
            k_cache_out=None,
            v_cache_out=None,
            PAGE_SIZE=256,
            **common,
        )
    else:
        prefill_attention(
            current.reshape(1, rows, current.shape[-1]),
            valid_tokens=valid_tokens,
            kv_write_page_cursor=None,
            kv_page_out=None,
            **common,
        )


def _forward_babelfish_impl(
    x,
    position_ids,
    indptr,
    indices,
    last_page_len,
    cache_location,
    output,
    head_x,
    head_rows,
    head_run,
    head_logits,
    head_ids,
    head_topk_v,
    head_topk_i,
    head_vmax,
    head_sumexp,
    cos,
    sin,
    layouts,
    valid_tokens,
    weights,
):
    input_banks = {value.name: value for value in weights.values() if hasattr(value, "name")}
    rows, hidden_dim = x.shape
    assert rows in (1, 256, 4096) and x.shape == output.shape
    assert rows == 1 or valid_tokens is not None
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    assert cores == 4
    width = hidden_dim // cores
    owned = slice(core * width, (core + 1) * width)

    current = x
    for gi, layout in enumerate(layouts):
        stages = block_stages(layout, weights)
        blocks = stages[0][1]["w_q"].shape[0]
        assert blocks == 6
        for bi in range(blocks):
            layer_index = ax.dsl.full((1,), ax.int32, bi)
            (_, attn, mlp), banks = block_layer(stages[0], layer_index, input_banks)
            kv = weights[f"g{gi}_kv{bi}"]
            _attention(
                current, attn, kv, rows, position_ids, indptr, indices, last_page_len,
                cache_location, output, banks, cos, sin, valid_tokens=valid_tokens,
            )
            axd.pub(output)
            axd.sub(output)
            moe_experts(output, output_ax=current, banks=banks, **mlp)
            axd.pub(current)
            axd.sub(current)

    ax.dsl.move(current[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)

    hr = head_x.shape[0]
    tile_m = min(hr, 8)

    def head_body():
        idx = ax.dsl.load(head_rows)
        ax.dsl.index_select(output, idx, dim=0, r=head_x)
        axd.pub(head_x)
        axd.sub(head_x)
        rmsnorm_gemm(
            head_x,
            norm_weight=weights["head_norm"],
            b_t=weights["head_w"],
            b_scale=weights["head_s"],
            b_scale2=weights["head_s2"],
            bias=None,
            output=head_logits,
            normalized_ddr=head_x,
            eps=1e-6,
            tile_size=(tile_m, 256, tile_m),
        )
        axd.pub(head_logits)
        axd.sub(head_logits)
        _argmax_rows(head_logits, head_ids)
        _topk_chunks(
            head_logits[hr - 1 : hr],
            head_topk_v[0:1],
            head_topk_i[0:1],
            head_vmax[0:1],
            head_sumexp[0:1],
        )

    if rows == 1:
        head_index = ax.dsl.zeros((1,), ax.int32)
        head_state = ax.dsl.zeros((1,), ax.int32)
        head_stop = ax.dsl.load(head_run)
        head_zero = ax.dsl.zeros((1,), ax.int32)
        head_one = ax.dsl.full((1,), ax.int32, 1)

        def head_step(_, state):
            head_body()
            return (state,)

        ax.dsl.range(head_index, head_zero, head_stop, head_one, head_step, head_state, unroll_factor=1)
    else:
        head_body()
    return output


def create_babelfish_kernel(
    weight_names: list[str],
    wrapper_dir: Path,
    func_name: str,
    *,
    run_mode=ax.RunMode.CRUN,
    enable_cache: bool = True,
    cache_path: Path | None = None,
    dump_path: Path | None = None,
):
    """Generate a static-signature wrapper module compatible with ax.builder AST inspection."""
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    fixed = [
        "x", "position_ids", "indptr", "indices", "last_page_len", "cache_location",
        "output", "head_x", "head_rows", "head_run", "head_logits", "head_ids",
        "head_topk_v", "head_topk_i", "head_vmax", "head_sumexp",
        "cos", "sin", "layouts", "valid_tokens=None",
    ]
    kw_params = [f"    {n}=None," for n in weight_names]
    kw_dict = [f'        "{n}": {n},' for n in weight_names]
    src = "\n".join([
        "from babelfish_text_kernel import _forward_babelfish_impl",
        "",
        f"def {func_name}(",
        *[f"    {p}," for p in fixed],
        "    *,",
        *kw_params,
        "):",
        "    _weights = {",
        *kw_dict,
        "    }",
        "    output = _forward_babelfish_impl(",
        "        x, position_ids, indptr, indices, last_page_len, cache_location,",
        "        output, head_x, head_rows, head_run, head_logits, head_ids,",
        "        head_topk_v, head_topk_i, head_vmax, head_sumexp,",
        "        cos, sin, layouts, valid_tokens, _weights,",
        "    )",
        "    return output",
        "",
    ])
    mod_path = wrapper_dir / f"_gen_{func_name}.py"
    mod_path.write_text(src)
    spec = importlib.util.spec_from_file_location(f"_gen_{func_name}", str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, func_name)
    kwargs = dict(run_mode=run_mode, enable_cache=enable_cache)
    if cache_path is not None:
        kwargs["cache_path"] = cache_path
    if dump_path is not None:
        kwargs["dump_path"] = dump_path
    return ax.builder(**kwargs)(fn)
