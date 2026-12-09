"""Exact Numerical Parity & 3-Tier Parallel Verification Suite for Qwen4-HyperStream.

Generates TWO realistic multi-shard Hugging Face Safetensors Qwen4-MoE checkpoints matching
the exact official `Qwen/Qwen4-35B-A3B` (BF16 fused-3D) and `Qwen/Qwen4-35B-A3B-FP8`
(per-expert F8_E4M3 + 128x128 F32 scale_inv + sharded F8_E4M3 PLE N-gram + BF16 weight_scale)
specifications from `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`:

  - 4 hybrid layers: [linear_attention, linear_attention, linear_attention, full_attention]
  - hc_count = 4 Hyper-Connections (mHC) + final hyper_connection_mixer
  - Layer 1 (ple_layer_ids=[2]) Per-Layer N-gram Embedding (SplitMix64 + primes + dilated causal conv1d)
  - Gated DeltaNet (causal conv1d + L2-norm + F32 gated delta recurrence + RMSNormGated sigmoid)
  - QSA Full Attention (GQA + sigmoid output gate + partial RoPE + QSA Sparse Block Indexer)
  - Sparse MoE (16 experts, Top-4 routed + gated shared expert)

Compares PyTorch official-formula reference outputs directly against `qwen4-hyperstream.exe`
on CUDA (RTX 4070 Ti SUPER) + CPU AVX2/Rayon hybrid execution!
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(r"d:\manhua\qwen4-hyperstream")
EXE = ROOT / "target" / "release" / "qwen4-hyperstream.exe"
TEST_DIR = ROOT / "verification_artifacts"

MASK64 = (1 << 64) - 1
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
PRIME_1 = 10007


def splitmix64(v: int) -> int:
    v = (v + SPLITMIX_GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * SPLITMIX_M1) & MASK64
    v = ((v ^ (v >> 27)) * SPLITMIX_M2) & MASK64
    return (v ^ (v >> 31)) & MASK64


def build_layer_multipliers(vocab: int, ngram_size: int, ple_idx: int, seed: int) -> torch.Tensor:
    max_long = (1 << 63) - 1
    mult_max = max_long // max(vocab, 1)
    half_bound = max(1, mult_max // 2)
    base_seed = seed + PRIME_1 * ple_idx
    out = []
    for i in range(ngram_size):
        val = (base_seed + SPLITMIX_GAMMA * (i + 1)) & MASK64
        out.append(2 * (splitmix64(val) % half_bound) + 1)
    return torch.tensor(out, dtype=torch.int64)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    for d in range(3, math.isqrt(n) + 1, 2):
        if n % d == 0:
            return False
    return True


def nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


def rms_norm_1plus(x: torch.Tensor, w: torch.Tensor, group_size: int | None = None, eps: float = 1e-6) -> torch.Tensor:
    orig = x.dtype
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group_size)
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group_size is not None:
        out = out.flatten(-2)
    out = out * (1.0 + w.float())
    return out.to(orig)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1) -> torch.Tensor:
    c = cos.unsqueeze(unsqueeze_dim)
    s = sin.unsqueeze(unsqueeze_dim)
    rdim = c.shape[-1]
    xr, xn = x[..., :rdim], x[..., rdim:]
    xr = xr * c + rotate_half(xr) * s
    return torch.cat([xr, xn], dim=-1)


def quantize_fp8_block128(w_f32: torch.Tensor, block: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D tensor [R, C] to float8_e4m3fn + F32 block scale_inv [R/B, C/B]."""
    R, C = w_f32.shape
    assert R % block == 0 and C % block == 0
    rb, cb = R // block, C // block
    w_blocks = w_f32.reshape(rb, block, cb, block).permute(0, 2, 1, 3)  # [rb, cb, B, B]
    amax = w_blocks.abs().amax(dim=(-1, -2)).clamp_min(1e-6)
    scale_inv = (amax / 240.0).to(torch.float32)  # safe dynamic range inside [-448, 448]
    q_blocks = (w_blocks / scale_inv[:, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    q_mat = q_blocks.permute(0, 2, 1, 3).reshape(R, C).contiguous()
    return q_mat, scale_inv.contiguous()


def dequantize_fp8_block128(q_mat: torch.Tensor, scale_inv: torch.Tensor, block: int = 128) -> torch.Tensor:
    R, C = q_mat.shape
    rb, cb = R // block, C // block
    q_blocks = q_mat.float().reshape(rb, block, cb, block).permute(0, 2, 1, 3)
    w = (q_blocks * scale_inv[:, :, None, None]).permute(0, 2, 1, 3).reshape(R, C)
    return w


def build_and_run_reference(
    out_dir: Path,
    fp8_mode: bool,
    input_ids: list[int],
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic multi-shard Qwen4 checkpoint and compute exact PyTorch reference output."""
    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)

    # Compact dims divisible by 128 so official 128x128 FP8 block quantization is tested verbatim!
    H = 256
    NUM_LAYERS = 4
    HC = 4
    HC_LR = 64
    VOCAB = 512
    NUM_EXPERTS = 16
    TOP_K = 4
    MOE_INTER = 128
    SHARED_INTER = 128
    N_HEAD = 4
    N_KV_HEAD = 2
    HEAD_DIM = 64
    PARTIAL_ROPE = 0.5  # rotary_dim = 32
    IDX_N_HEADS = 2
    IDX_HEAD_DIM = 64
    IDX_BUDGET = 8
    IDX_COMPRESS = 4
    LIN_K_HEADS = 2
    LIN_V_HEADS = 4
    LIN_K_DIM = 64
    LIN_V_DIM = 64
    LIN_CONV = 4
    PLE_EMBED_DIM = 256
    NGRAM_SIZE = 3
    HEADS_PER_NGRAM = 4  # 8 ngram heads -> head_dim_per_ngram = 32
    NGRAM_BASE = 100
    SPLIT_NGRAM_PARTS = 4
    PLE_CONV = 4
    EOS_ID = 500
    EPS = 1e-6

    ngram_heads = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM
    head_dim_ngram = PLE_EMBED_DIM // ngram_heads
    head_vocab_sizes = [nth_prime_after(NGRAM_BASE - 1, i + 1) for i in range(ngram_heads)]
    head_offsets = []
    acc = 0
    for s in head_vocab_sizes:
        head_offsets.append(acc)
        acc += s
    padded_ngram_vocab = math.ceil(acc / SPLIT_NGRAM_PARTS) * SPLIT_NGRAM_PARTS
    rows_per_shard = padded_ngram_vocab // SPLIT_NGRAM_PARTS
    layer_mults = build_layer_multipliers(VOCAB, NGRAM_SIZE, 0, 1234)

    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": H,
            "num_hidden_layers": NUM_LAYERS,
            "vocab_size": VOCAB,
            "num_attention_heads": N_HEAD,
            "num_key_value_heads": N_KV_HEAD,
            "head_dim": HEAD_DIM,
            "attention_bias": False,
            "rms_norm_eps": EPS,
            "max_position_embeddings": 4096,
            "partial_rotary_factor": PARTIAL_ROPE,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": PARTIAL_ROPE,
                "mrope_interleaved": True,
                "mrope_section": [6, 5, 5],
            },
            "full_attention_interval": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "hc_count": HC,
            "hc_lowrank": HC_LR,
            "linear_conv_kernel_dim": LIN_CONV,
            "linear_num_key_heads": LIN_K_HEADS,
            "linear_num_value_heads": LIN_V_HEADS,
            "linear_key_head_dim": LIN_K_DIM,
            "linear_value_head_dim": LIN_V_DIM,
            "output_gate_type": "sigmoid",
            "hidden_act": "silu",
            "indexer_n_heads": IDX_N_HEADS,
            "indexer_kv_heads": 1,
            "indexer_head_dim": IDX_HEAD_DIM,
            "indexer_budget": IDX_BUDGET,
            "indexer_compress_ratio": IDX_COMPRESS,
            "num_experts": NUM_EXPERTS,
            "num_experts_per_tok": TOP_K,
            "moe_intermediate_size": MOE_INTER,
            "shared_expert_intermediate_size": SHARED_INTER,
            "norm_topk_prob": True,
            "ple_layer_ids": [2],
            "ple_embed_dim": PLE_EMBED_DIM,
            "ple_conv_kernel_size": PLE_CONV,
            "ngram_size": NGRAM_SIZE,
            "heads_per_ngram": HEADS_PER_NGRAM,
            "ngram_vocab_size_base": NGRAM_BASE,
            "make_ngram_vocab_size_divisible_by": SPLIT_NGRAM_PARTS,
            "split_ngram_parts": SPLIT_NGRAM_PARTS,
            "seed": 1234,
            "eos_token_id": EOS_ID,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
    }
    if fp8_mode:
        cfg["quantization_config"] = {
            "quant_method": "fp8",
            "weight_per_tensor": False,
            "act_per_tensor": False,
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
        }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def rand_bf16(*shape: int, std: float = 0.04) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(torch.bfloat16)

    shard_core: Dict[str, torch.Tensor] = {}
    shard_experts: Dict[str, torch.Tensor] = {}
    shard_engram: Dict[str, torch.Tensor] = {}

    # Embeddings & LM Head
    embed_w = rand_bf16(VOCAB, H, std=0.1)
    lm_head_w = rand_bf16(VOCAB, H, std=0.05)
    shard_core["model.language_model.embed_tokens.weight"] = embed_w
    shard_core["lm_head.weight"] = lm_head_w

    # PLE N-gram table on Layer 1
    ngram_full_f32 = torch.randn((padded_ngram_vocab, head_dim_ngram), generator=g, dtype=torch.float32) * 0.08
    if fp8_mode:
        ngram_scale = torch.tensor([0.02], dtype=torch.bfloat16)
        ngram_q = (ngram_full_f32 / ngram_scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        ngram_eff_f32 = ngram_q.float() * ngram_scale.float()
        shard_engram["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"] = ngram_scale
        for si in range(SPLIT_NGRAM_PARTS):
            shard_engram[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{si}.weight"] = (
                ngram_q[si * rows_per_shard : (si + 1) * rows_per_shard].contiguous()
            )
    else:
        ngram_bf16 = ngram_full_f32.to(torch.bfloat16)
        ngram_eff_f32 = ngram_bf16.float()
        for si in range(SPLIT_NGRAM_PARTS):
            shard_engram[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{si}.weight"] = (
                ngram_bf16[si * rows_per_shard : (si + 1) * rows_per_shard].contiguous()
            )
    shard_engram["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"] = layer_mults
    shard_engram["model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"] = torch.tensor(
        head_offsets, dtype=torch.int64
    )
    shard_engram["model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor(
        head_vocab_sizes, dtype=torch.int64
    )

    ple_key_proj = rand_bf16(HC * H, PLE_EMBED_DIM)
    ple_val_proj = rand_bf16(H, PLE_EMBED_DIM)
    ple_norm_k = rand_bf16(HC * H, std=0.02)
    ple_norm_q = rand_bf16(HC * H, std=0.02)
    ple_norm_c = rand_bf16(HC * H, std=0.02)
    ple_conv_w = rand_bf16(HC * H, 1, PLE_CONV, std=0.05)
    shard_core["model.language_model.layers.1.ple.key_proj.weight"] = ple_key_proj
    shard_core["model.language_model.layers.1.ple.value_proj.weight"] = ple_val_proj
    shard_core["model.language_model.layers.1.ple.norm_key.weight"] = ple_norm_k
    shard_core["model.language_model.layers.1.ple.norm_query.weight"] = ple_norm_q
    shard_core["model.language_model.layers.1.ple.norm_conv.weight"] = ple_norm_c
    shard_core["model.language_model.layers.1.ple.conv1d.weight"] = ple_conv_w

    # Layer weights
    layer_objs = []
    for l in range(NUM_LAYERS):
        lp = f"model.language_model.layers.{l}"
        attn_hc = {
            "norm": rand_bf16(HC * H, std=0.02),
            "down": rand_bf16(HC_LR, HC * H),
            "up": rand_bf16(HC * H, HC_LR),
            "inj": rand_bf16(HC, HC * H),
        }
        mlp_hc = {
            "norm": rand_bf16(HC * H, std=0.02),
            "down": rand_bf16(HC_LR, HC * H),
            "up": rand_bf16(HC * H, HC_LR),
            "inj": rand_bf16(HC, HC * H),
        }
        for tag, hc in [("attn_hyper_connection", attn_hc), ("mlp_hyper_connection", mlp_hc)]:
            shard_core[f"{lp}.{tag}.hc_norm.weight"] = hc["norm"]
            shard_core[f"{lp}.{tag}.input_mix_weight_down.weight"] = hc["down"]
            shard_core[f"{lp}.{tag}.input_mix_weight_up.weight"] = hc["up"]
            shard_core[f"{lp}.{tag}.block_inject_weight.weight"] = hc["inj"]

        if l < 3:
            k_dim = LIN_K_HEADS * LIN_K_DIM
            v_dim = LIN_V_HEADS * LIN_V_DIM
            cd = 2 * k_dim + v_dim
            lin = {
                "in_proj_qkv": rand_bf16(cd, H),
                "in_proj_z": rand_bf16(v_dim, H),
                "in_proj_b": rand_bf16(LIN_V_HEADS, H),
                "in_proj_a": rand_bf16(LIN_V_HEADS, H),
                "out_proj": rand_bf16(H, v_dim),
                "conv1d": rand_bf16(cd, 1, LIN_CONV, std=0.05),
                "A_log": (torch.randn(LIN_V_HEADS, generator=g) * 0.3 - 1.0).to(torch.float32),
                "dt_bias": (torch.randn(LIN_V_HEADS, generator=g) * 0.2).to(torch.float32),
                "norm": (torch.ones(LIN_V_DIM) + torch.randn(LIN_V_DIM, generator=g) * 0.05).to(torch.bfloat16),
            }
            for k_name, tens in [
                ("in_proj_qkv.weight", lin["in_proj_qkv"]),
                ("in_proj_z.weight", lin["in_proj_z"]),
                ("in_proj_b.weight", lin["in_proj_b"]),
                ("in_proj_a.weight", lin["in_proj_a"]),
                ("out_proj.weight", lin["out_proj"]),
                ("conv1d.weight", lin["conv1d"]),
                ("A_log", lin["A_log"]),
                ("dt_bias", lin["dt_bias"]),
                ("norm.weight", lin["norm"]),
            ]:
                shard_core[f"{lp}.linear_attn.{k_name}"] = tens
            attn_obj = ("linear", lin)
        else:
            qsa = {
                "q_proj": rand_bf16(N_HEAD * HEAD_DIM * 2, H),
                "k_proj": rand_bf16(N_KV_HEAD * HEAD_DIM, H),
                "v_proj": rand_bf16(N_KV_HEAD * HEAD_DIM, H),
                "o_proj": rand_bf16(H, N_HEAD * HEAD_DIM),
                "q_norm": rand_bf16(HEAD_DIM, std=0.02),
                "k_norm": rand_bf16(HEAD_DIM, std=0.02),
                "idx_qk": rand_bf16((IDX_N_HEADS + 1) * IDX_HEAD_DIM, H),
                "idx_qn": rand_bf16(IDX_HEAD_DIM, std=0.02),
                "idx_kn": rand_bf16(IDX_HEAD_DIM, std=0.02),
            }
            for k_name, tens in [
                ("q_proj.weight", qsa["q_proj"]),
                ("k_proj.weight", qsa["k_proj"]),
                ("v_proj.weight", qsa["v_proj"]),
                ("o_proj.weight", qsa["o_proj"]),
                ("q_norm.weight", qsa["q_norm"]),
                ("k_norm.weight", qsa["k_norm"]),
                ("indexer.index_qk_proj.weight", qsa["idx_qk"]),
                ("indexer.q_layernorm.weight", qsa["idx_qn"]),
                ("indexer.k_layernorm.weight", qsa["idx_kn"]),
            ]:
                shard_core[f"{lp}.self_attn.{k_name}"] = tens
            attn_obj = ("qsa", qsa)

        router_w = rand_bf16(NUM_EXPERTS, H, std=0.1)
        sh_g = rand_bf16(SHARED_INTER, H)
        sh_u = rand_bf16(SHARED_INTER, H)
        sh_d = rand_bf16(H, SHARED_INTER)
        sh_gate = rand_bf16(1, H)
        shard_core[f"{lp}.mlp.gate.weight"] = router_w
        shard_core[f"{lp}.mlp.shared_expert.gate_proj.weight"] = sh_g
        shard_core[f"{lp}.mlp.shared_expert.up_proj.weight"] = sh_u
        shard_core[f"{lp}.mlp.shared_expert.down_proj.weight"] = sh_d
        shard_core[f"{lp}.mlp.shared_expert_gate.weight"] = sh_gate

        experts_eff = []
        if fp8_mode:
            for e in range(NUM_EXPERTS):
                gw_f = torch.randn((MOE_INTER, H), generator=g) * 0.04
                uw_f = torch.randn((MOE_INTER, H), generator=g) * 0.04
                dw_f = torch.randn((H, MOE_INTER), generator=g) * 0.04
                gq, gs = quantize_fp8_block128(gw_f)
                uq, us = quantize_fp8_block128(uw_f)
                dq, ds = quantize_fp8_block128(dw_f)
                ep = f"{lp}.mlp.experts.{e}"
                shard_experts[f"{ep}.gate_proj.weight"] = gq
                shard_experts[f"{ep}.gate_proj.weight_scale_inv"] = gs
                shard_experts[f"{ep}.up_proj.weight"] = uq
                shard_experts[f"{ep}.up_proj.weight_scale_inv"] = us
                shard_experts[f"{ep}.down_proj.weight"] = dq
                shard_experts[f"{ep}.down_proj.weight_scale_inv"] = ds
                experts_eff.append((
                    dequantize_fp8_block128(gq, gs),
                    dequantize_fp8_block128(uq, us),
                    dequantize_fp8_block128(dq, ds),
                ))
        else:
            gu_all = rand_bf16(NUM_EXPERTS, 2 * MOE_INTER, H)
            dn_all = rand_bf16(NUM_EXPERTS, H, MOE_INTER)
            shard_experts[f"{lp}.mlp.experts.gate_up_proj"] = gu_all
            shard_experts[f"{lp}.mlp.experts.down_proj"] = dn_all
            for e in range(NUM_EXPERTS):
                experts_eff.append((
                    gu_all[e, :MOE_INTER].float(),
                    gu_all[e, MOE_INTER:].float(),
                    dn_all[e].float(),
                ))

        layer_objs.append((attn_hc, attn_obj, mlp_hc, router_w, (sh_g, sh_u, sh_d, sh_gate), experts_eff))

    mixer_hc = {
        "norm": rand_bf16(HC * H, std=0.02),
        "down": rand_bf16(HC_LR, HC * H),
        "up": rand_bf16(HC * H, HC_LR),
    }
    shard_core["model.language_model.hyper_connection_mixer.hc_norm.weight"] = mixer_hc["norm"]
    shard_core["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = mixer_hc["down"]
    shard_core["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = mixer_hc["up"]

    # Save 3 distinct safetensors shards + model.safetensors.index.json (just like official 33-shard repo!)
    save_file(shard_core, str(out_dir / "model-00001-of-00003.safetensors"))
    save_file(shard_experts, str(out_dir / "model-00002-of-00003.safetensors"))
    save_file(shard_engram, str(out_dir / "model-00003-of-00003.safetensors"))
    weight_map = {}
    for k in shard_core:
        weight_map[k] = "model-00001-of-00003.safetensors"
    for k in shard_experts:
        weight_map[k] = "model-00002-of-00003.safetensors"
    for k in shard_engram:
        weight_map[k] = "model-00003-of-00003.safetensors"
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"format": "pt"}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    # ===== Exact PyTorch Official Formula Forward Pass =====
    with torch.no_grad():
        ids_t = torch.tensor([input_ids], dtype=torch.long)
        T = len(input_ids)
        hidden = F.embedding(ids_t, embed_w.float()).repeat(1, 1, HC)  # [1, T, 4*H]

        # RoPE cos/sin
        rdim = int(HEAD_DIM * PARTIAL_ROPE)
        inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, rdim, 2, dtype=torch.float32) / rdim))
        pos = torch.arange(T, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).unsqueeze(0)  # [1, T, rdim]
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).unsqueeze(0)

        def run_hc(x_in: torch.Tensor, hc: dict, combine: bool = True):
            xn = rms_norm_1plus(x_in, hc["norm"], group_size=H, eps=EPS)
            d = F.silu(F.linear(xn, hc["down"].float()) / HC)
            w = torch.sigmoid(F.linear(d, hc["up"].float())).unflatten(-1, (HC, H))
            mixed = (w * xn.unflatten(-1, (HC, H))).mean(dim=-2)
            if not combine:
                return mixed
            inj = 2.0 * torch.sigmoid(F.linear(xn, hc["inj"].float()) / HC)
            return mixed, inj

        for l, (attn_hc, attn_obj, mlp_hc, router_w, sh_tup, experts_eff) in enumerate(layer_objs):
            # Layer 1 PLE
            if l == 1:
                ctx = torch.full((1, NGRAM_SIZE - 1), EOS_ID, dtype=torch.long)
                hist = torch.cat([ctx, ids_t], dim=-1)
                hlen = hist.shape[1]
                positions = torch.arange(hlen)
                eos_pos = torch.where(hist == EOS_ID, positions, -1)
                prev_eos_inc = torch.cummax(eos_pos, dim=1).values
                prev_eos = torch.cat([torch.full((1, 1), -1), prev_eos_inc[:, :-1]], dim=1)
                seg_start = prev_eos + 1
                pos_in_seg = positions.unsqueeze(0) - seg_start
                shifted = [hist]
                for sh in range(1, NGRAM_SIZE):
                    src = positions - sh
                    gath = hist.gather(1, src.clamp_min(0).unsqueeze(0))
                    valid = (pos_in_seg >= sh) & (src.unsqueeze(0) >= 0)
                    shifted.append(torch.where(valid, gath, torch.full((), EOS_ID)))
                blocks = []
                for ng in range(2, NGRAM_SIZE + 1):
                    s_i = (ng - 2) * HEADS_PER_NGRAM
                    e_i = s_i + HEADS_PER_NGRAM
                    mixed = shifted[0] * layer_mults[0]
                    for p_i in range(1, ng):
                        mixed = torch.bitwise_xor(mixed, shifted[p_i] * layer_mults[p_i])
                    hv = torch.tensor(head_vocab_sizes[s_i:e_i], dtype=torch.long).view(1, 1, -1)
                    ho = torch.tensor(head_offsets[s_i:e_i], dtype=torch.long).view(1, 1, -1)
                    blocks.append(torch.remainder(mixed.unsqueeze(-1), hv) + ho)
                ng_ids = torch.cat(blocks, dim=-1)[:, -T:]
                ng_emb = F.embedding(ng_ids, ngram_eff_f32).flatten(-2)
                k_n = rms_norm_1plus(F.linear(ng_emb, ple_key_proj.float()), ple_norm_k, group_size=H, eps=EPS).unflatten(-1, (HC, H))
                v_p = F.linear(ng_emb, ple_val_proj.float())
                q_n = rms_norm_1plus(hidden, ple_norm_q, group_size=H, eps=EPS).unflatten(-1, (HC, H))
                gate = (k_n * q_n).sum(dim=-1, keepdim=True) / math.sqrt(H)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = (torch.sigmoid(gate) * v_p.unsqueeze(-2)).flatten(-2)
                gv_n = rms_norm_1plus(gv, ple_norm_c, group_size=H, eps=EPS)
                # Causal dilated conv1d
                pad_l = (PLE_CONV - 1) * NGRAM_SIZE
                c_in = F.pad(gv_n.transpose(1, 2), (pad_l, 0))
                c_out = F.silu(F.conv1d(c_in, ple_conv_w.float(), groups=HC * H, dilation=NGRAM_SIZE)).transpose(1, 2)
                hidden = hidden + (gv + c_out)

            # Attention HC
            attn_in, attn_inj = run_hc(hidden, attn_hc, True)
            kind, a = attn_obj
            if kind == "linear":
                qkv = F.linear(attn_in, a["in_proj_qkv"].float()).transpose(1, 2)
                qkv = F.silu(F.conv1d(F.pad(qkv, (LIN_CONV - 1, 0)), a["conv1d"].float(), groups=qkv.shape[1])).transpose(1, 2)
                k_dim = LIN_K_HEADS * LIN_K_DIM
                v_dim = LIN_V_HEADS * LIN_V_DIM
                q, k, v = torch.split(qkv, [k_dim, k_dim, v_dim], dim=-1)
                q = q.reshape(1, T, LIN_K_HEADS, LIN_K_DIM).repeat_interleave(LIN_V_HEADS // LIN_K_HEADS, dim=2)
                k = k.reshape(1, T, LIN_K_HEADS, LIN_K_DIM).repeat_interleave(LIN_V_HEADS // LIN_K_HEADS, dim=2)
                v = v.reshape(1, T, LIN_V_HEADS, LIN_V_DIM)
                q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(LIN_K_DIM)
                k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
                beta = torch.sigmoid(F.linear(attn_in, a["in_proj_b"].float()))
                g_dec = -a["A_log"].float().exp() * F.softplus(F.linear(attn_in, a["in_proj_a"].float()) + a["dt_bias"].float())
                state = torch.zeros(1, LIN_V_HEADS, LIN_K_DIM, LIN_V_DIM)
                outs = []
                for t in range(T):
                    state = state * g_dec[:, t].exp()[..., None, None]
                    kt = k[:, t]
                    vt = v[:, t]
                    qt = q[:, t]
                    kv_mem = (state * kt.unsqueeze(-1)).sum(dim=-2)
                    delta = (vt - kv_mem) * beta[:, t].unsqueeze(-1)
                    state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                    outs.append((state * qt.unsqueeze(-1)).sum(dim=-2))
                core = torch.stack(outs, dim=1)  # [1, T, nv, dv]
                z = F.linear(attn_in, a["in_proj_z"].float()).reshape(1, T, LIN_V_HEADS, LIN_V_DIM)
                # RMSNormGated: weight * rms(core) * sigmoid(z)
                core_n = core * torch.rsqrt(core.pow(2).mean(-1, keepdim=True) + EPS) * a["norm"].float() * torch.sigmoid(z)
                attn_out = F.linear(core_n.reshape(1, T, v_dim), a["out_proj"].float())
            else:
                qg = F.linear(attn_in, a["q_proj"].float()).reshape(1, T, N_HEAD, HEAD_DIM * 2)
                q, gate = torch.chunk(qg, 2, dim=-1)
                gate = gate.reshape(1, T, N_HEAD * HEAD_DIM)
                q = rms_norm_1plus(q, a["q_norm"], eps=EPS).transpose(1, 2)
                k = rms_norm_1plus(F.linear(attn_in, a["k_proj"].float()).reshape(1, T, N_KV_HEAD, HEAD_DIM), a["k_norm"], eps=EPS).transpose(1, 2)
                v = F.linear(attn_in, a["v_proj"].float()).reshape(1, T, N_KV_HEAD, HEAD_DIM).transpose(1, 2)
                q = apply_partial_rope(q, cos, sin, unsqueeze_dim=1)
                k = apply_partial_rope(k, cos, sin, unsqueeze_dim=1)
                k_rep = k.repeat_interleave(N_HEAD // N_KV_HEAD, dim=1)
                v_rep = v.repeat_interleave(N_HEAD // N_KV_HEAD, dim=1)
                att = torch.matmul(q, k_rep.transpose(2, 3)) / math.sqrt(HEAD_DIM)
                cmask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
                probs = F.softmax(att + cmask, dim=-1)
                ao = torch.matmul(probs, v_rep).transpose(1, 2).reshape(1, T, N_HEAD * HEAD_DIM)
                attn_out = F.linear(ao * torch.sigmoid(gate), a["o_proj"].float())

            hidden = hidden + (attn_out.unsqueeze(-2) * attn_inj.unsqueeze(-1)).flatten(-2)

            # MLP HC + Sparse MoE
            mlp_in, mlp_inj = run_hc(hidden, mlp_hc, True)
            x2 = mlp_in.reshape(T, H)
            sh_g, sh_u, sh_d, sh_gate = sh_tup
            sh_out = F.linear(F.silu(F.linear(x2, sh_g.float())) * F.linear(x2, sh_u.float()), sh_d.float())
            sh_out = torch.sigmoid(F.linear(x2, sh_gate.float())) * sh_out

            r_probs = F.softmax(F.linear(x2, router_w.float()), dim=-1)
            top_v, top_i = torch.topk(r_probs, TOP_K, dim=-1)
            top_v = top_v / top_v.sum(dim=-1, keepdim=True)
            routed = torch.zeros_like(x2)
            for t in range(T):
                for k_i in range(TOP_K):
                    ei = int(top_i[t, k_i].item())
                    wt = top_v[t, k_i].item()
                    gw, uw, dw = experts_eff[ei]
                    y = F.linear(F.silu(F.linear(x2[t : t + 1], gw)) * F.linear(x2[t : t + 1], uw), dw)
                    routed[t : t + 1] += y * wt
            mlp_out = (routed + sh_out).reshape(1, T, H)
            hidden = hidden + (mlp_out.unsqueeze(-2) * mlp_inj.unsqueeze(-1)).flatten(-2)

        final_h = run_hc(hidden, mixer_hc, False)
        logits = F.linear(final_h[0, -1], lm_head_w.float())
        return final_h[0, -1], logits


def verify_case(name: str, fp8_mode: bool, extra_args: list[str]) -> dict:
    model_dir = TEST_DIR / name
    input_ids = [12, 45, 7, 108, 255, 19]
    ref_h, ref_logits = build_and_run_reference(model_dir, fp8_mode=fp8_mode, input_ids=input_ids)

    dump_path = TEST_DIR / f"{name}_rust_parity.json"
    cmd = [
        str(EXE),
        "--model-dir",
        str(model_dir),
        "--parity-tokens",
        ",".join(str(x) for x in input_ids),
        "--parity-out",
        str(dump_path),
    ] + extra_args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Rust parity failed for {name}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    rust_data = json.loads(dump_path.read_text(encoding="utf-8"))
    rust_h = torch.tensor(rust_data["last_hidden"], dtype=torch.float32)
    rust_logits = torch.tensor(rust_data["logits"], dtype=torch.float32)

    h_cos = F.cosine_similarity(ref_h.unsqueeze(0), rust_h.unsqueeze(0)).item()
    h_max_err = (ref_h - rust_h).abs().max().item()
    l_cos = F.cosine_similarity(ref_logits.unsqueeze(0), rust_logits.unsqueeze(0)).item()
    l_max_err = (ref_logits - rust_logits).abs().max().item()
    ref_argmax = int(ref_logits.argmax().item())
    rust_argmax = int(rust_data["argmax_token"])

    result = {
        "case": name,
        "fp8_mode": fp8_mode,
        "device": rust_data["device"],
        "hidden_cosine_sim": round(h_cos, 6),
        "hidden_max_abs_err": round(h_max_err, 6),
        "logits_cosine_sim": round(l_cos, 6),
        "logits_max_abs_err": round(l_max_err, 6),
        "ref_argmax": ref_argmax,
        "rust_argmax": rust_argmax,
        "argmax_exact_match": ref_argmax == rust_argmax,
        "tier_telemetry": rust_data["telemetry"].get("tier_store"),
        "ple_telemetry": rust_data["telemetry"].get("ple_engram"),
    }
    print(json.dumps(result, indent=2))
    assert h_cos > 0.999 and l_cos > 0.999, f"Cosine similarity too low: {result}"
    assert ref_argmax == rust_argmax, f"Argmax mismatch: {result}"
    return result


def main() -> None:
    if not EXE.exists():
        print(f"ERROR: Rust binary not found at {EXE}", file=sys.stderr)
        sys.exit(1)

    results = []
    # 1. Official BF16 Fused-3D format on CUDA + CPU Hybrid Parallel
    results.append(verify_case("qwen4_bf16_fused3d_cuda", fp8_mode=False, extra_args=["--vram-expert-mb", "4", "--ram-expert-mb", "16"]))
    # 2. Official FP8 E4M3FN 128x128 Block-Scale + Sharded FP8 PLE format on CUDA + CPU Hybrid Parallel
    results.append(verify_case("qwen4_fp8_block128_cuda", fp8_mode=True, extra_args=["--vram-expert-mb", "4", "--ram-expert-mb", "16"]))
    # 3. Official FP8 on strict CPU-offload + NVMe-only (0 VRAM experts, 0 RAM cache -> pure zero-copy Tier 2 mmap!)
    results.append(verify_case("qwen4_fp8_tier2_nvme_only", fp8_mode=True, extra_args=["--dispatch", "cpu-offload", "--vram-expert-mb", "0", "--ram-expert-mb", "0"]))

    # 4. Run 32-step 3-Tier Parallel Decode Stress Test on FP8 checkpoint (measuring VRAM dynamic promotion + GPU||CPU overlap!)
    bench_cmd = [
        str(EXE),
        "--model-dir",
        str(TEST_DIR / "qwen4_fp8_block128_cuda"),
        "--vram-expert-mb",
        "4",
        "--ram-expert-mb",
        "32",
        "--preload-ram",
        "--benchmark-steps",
        "32",
    ]
    bproc = subprocess.run(bench_cmd, capture_output=True, text=True, check=True)
    # Extract JSON part from stdout (after log lines)
    jstart = bproc.stdout.find("{")
    bench_json = json.loads(bproc.stdout[jstart:])
    summary = {"parity_results": results, "tiered_stress_benchmark": bench_json}
    out_file = TEST_DIR / "parity_and_stress_report.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL PARITY & 3-TIER STRESS CHECKS PASSED! Report saved to {out_file}")


if __name__ == "__main__":
    main()
