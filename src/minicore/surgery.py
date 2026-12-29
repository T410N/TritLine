"""EXAONE 4.0 & Qwen3 -> TritLine v0.3 Organ-Transplant Surgery Pipeline.

Converts HuggingFace EXAONE 4.0 (`qk_reorder_ln`) or Qwen3 (`pre_ln` + `qk_norm`,
mixed `gla_head_dim != gqa_head_dim`, tied -> untied `lm_head`, exact 6144 SwiGLU split)
state_dicts into a 3-Tier `CPUNativeLM` (`TritLine v0.3` / `B3`) with:
1. Optional 48K lossless vocab slicing (`vocab_map.json`).
2. Hybrid mixer mapping (exact GQA copy + head-group KV expansion & QK-Norm folding for GLA).
3. SwiGLU importance-ranked split into Tier 0 Shared Spine + Tier 1 Sparse Micro-Blocks.
4. `zero_values` Tier 2 PKM attachment (Step 0 residual strictly 0.0).
5. Explicit `lm_head` untie via `.clone()` for Qwen3 so INT4 Hot-4K quantization never
   corrupts input `tok_emb`.
"""

from __future__ import annotations

import gc
import json
import math
import struct
from pathlib import Path
from typing import Any, BinaryIO

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import MiniCoreConfig
from .ffn import SparseMicroBlockFFN
from .mixers import GatedLinearAttention, RotaryEmbedding, SlidingWindowGQA
from .model import CPUNativeLM
from .quant import RMSNorm


_SAFETENSORS_DTYPE_MAP: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "BOOL": torch.bool,
}


class SafeTensorsReader:
    """Zero-dependency streaming `.safetensors` reader for low-RAM (<18 GB) 1.2B surgery.

    Reads only the JSON header at open time and streams individual tensors on demand via
    `seek` + `read`, preventing the full 2.56 GB file from occupying RAM simultaneously with
    the converted student model.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh: BinaryIO = open(self.path, "rb")
        hdr_len = struct.unpack("<Q", self._fh.read(8))[0]
        raw_hdr = self._fh.read(hdr_len)
        self._data_start = 8 + hdr_len
        parsed = json.loads(raw_hdr.decode("utf-8"))
        self.metadata: dict[str, Any] = parsed.pop("__metadata__", {})
        self.entries: dict[str, dict[str, Any]] = parsed

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> SafeTensorsReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def keys(self) -> list[str]:
        return list(self.entries.keys())

    def __contains__(self, key: str) -> bool:
        return key in self.entries

    def get_info(self, key: str) -> dict[str, Any]:
        return self.entries[key]

    def get_tensor(self, key: str) -> Tensor:
        info = self.entries[key]
        dtype_str = info["dtype"]
        if dtype_str not in _SAFETENSORS_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype '{dtype_str}' for key '{key}'.")
        dtype = _SAFETENSORS_DTYPE_MAP[dtype_str]
        shape = tuple(int(s) for s in info["shape"])
        off0, off1 = info["data_offsets"]
        nbytes = int(off1) - int(off0)

        self._fh.seek(self._data_start + int(off0))
        buf = bytearray(nbytes)
        read_bytes = self._fh.readinto(buf)
        if read_bytes != nbytes:
            raise IOError(f"Short read for safetensors key '{key}': expected {nbytes}, got {read_bytes}")

        t = torch.frombuffer(buf, dtype=dtype).reshape(shape)
        return t


class ShardedSafeTensorsReader:
    """Zero-dependency streaming reader for sharded HF `.safetensors` directories.

    Accepts a HF checkpoint directory containing either `model.safetensors.index.json`
    (e.g. `Qwen/Qwen3-1.7B` 2-shard checkpoint) or a single `model.safetensors` file.
    Lazily opens shards and keeps at most one open file handle at a time for low RSS.
    """

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        if p.is_file():
            self._base_dir = p.parent
            self._single_file: Path | None = p
            self._weight_map: dict[str, str] = {}
            self._active_shard: str | None = p.name
            self._active_reader: SafeTensorsReader | None = SafeTensorsReader(p)
            self._all_keys: set[str] = set(self._active_reader.keys())
            return

        if not p.is_dir():
            raise FileNotFoundError(f"Checkpoint path does not exist: {p}")
        self._base_dir = p
        self._single_file = None
        self._active_shard = None
        self._active_reader = None

        index_path = p / "model.safetensors.index.json"
        single_path = p / "model.safetensors"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                idx_data = json.load(f)
            self._weight_map = {str(k): str(v) for k, v in idx_data["weight_map"].items()}
            self._all_keys = set(self._weight_map.keys())
        elif single_path.exists():
            self._single_file = single_path
            self._weight_map = {}
            self._active_shard = single_path.name
            self._active_reader = SafeTensorsReader(single_path)
            self._all_keys = set(self._active_reader.keys())
        else:
            st_files = sorted(p.glob("*.safetensors"))
            if not st_files:
                raise FileNotFoundError(f"No .safetensors files found in {p}")
            self._weight_map = {}
            for stf in st_files:
                with SafeTensorsReader(stf) as r:
                    for k in r.keys():
                        self._weight_map[k] = stf.name
            self._all_keys = set(self._weight_map.keys())

    def close(self) -> None:
        if self._active_reader is not None:
            self._active_reader.close()
            self._active_reader = None
            self._active_shard = None

    def __enter__(self) -> ShardedSafeTensorsReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def keys(self) -> list[str]:
        return sorted(self._all_keys)

    def __contains__(self, key: str) -> bool:
        return key in self._all_keys

    def get_tensor(self, key: str) -> Tensor:
        if key not in self._all_keys:
            raise KeyError(f"Key '{key}' not found in safetensors checkpoint at {self._base_dir}")
        shard_name = self._single_file.name if self._single_file is not None else self._weight_map[key]
        if self._active_shard != shard_name or self._active_reader is None:
            if self._active_reader is not None:
                self._active_reader.close()
            self._active_reader = SafeTensorsReader(self._base_dir / shard_name)
            self._active_shard = shard_name
        return self._active_reader.get_tensor(key)


def _adapt_qk_norm_weight(w_norm: Tensor, target_dim: int) -> Tensor:
    """Map QK-Norm vector from source `gqa_head_dim` (e.g. 128) to `gla_head_dim` (e.g. 64).

    When a source GQA head of dim `src_dim = factor * target_dim` is split into `factor`
    contiguous GLA sub-heads sharing one `[target_dim]` RMSNorm weight, the exact
    least-squares shared vector is `w_norm.view(factor, target_dim).mean(dim=0)`.
    """
    src_dim = int(w_norm.numel())
    w_f32 = w_norm.detach().float().reshape(-1)
    if src_dim == target_dim:
        return w_f32.clone()
    if src_dim > target_dim and (src_dim % target_dim == 0):
        factor = src_dim // target_dim
        return w_f32.view(factor, target_dim).mean(dim=0).contiguous()
    if target_dim > src_dim and (target_dim % src_dim == 0):
        factor = target_dim // src_dim
        return w_f32.repeat(factor).contiguous()
    return F.interpolate(
        w_f32.view(1, 1, src_dim), size=target_dim, mode="linear", align_corners=False
    ).view(target_dim).contiguous()


def _load_vocab_indices(vocab_map: dict[str, Any] | str | Path | None) -> list[int] | None:
    if vocab_map is None:
        return None
    if isinstance(vocab_map, (str, Path)):
        with open(vocab_map, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = vocab_map
    if "new_to_old" not in data:
        raise ValueError("vocab_map must contain 'new_to_old' list.")
    return [int(i) for i in data["new_to_old"]]


def _expand_gqa_kv_to_mha(w_kv: Tensor, n_kv_heads: int, n_heads: int, head_dim: int) -> Tensor:
    """Expand GQA KV projection `[n_kv_heads * hd, D]` -> `[n_heads * hd, D]` for GLA."""
    d_model = w_kv.shape[1]
    n_rep = n_heads // n_kv_heads
    if n_rep == 1:
        return w_kv.clone()
    return (
        w_kv.view(n_kv_heads, head_dim, d_model)
        .repeat_interleave(n_rep, dim=0)
        .reshape(n_heads * head_dim, d_model)
        .contiguous()
    )


def _split_swiglu_to_spine_and_blocks(
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    d_shared: int,
    n_blocks: int,
    block_size: int,
    seed: int = 42,
) -> tuple[Tensor | None, Tensor | None, Tensor, Tensor, Tensor]:
    """Split dense SwiGLU `(gate, up, down)` into Tier 0 Spine + Tier 1 Sparse Micro-Blocks.

    Ranks source intermediate neurons by combined L2 energy `||up||*||down|| + ||gate||*||down||`,
    assigns top `d_shared` backbone neurons to Tier 0 Spine, and distributes remaining neurons
    into `n_blocks x block_size` contiguous micro-blocks (with clean symmetry-broken tiling
    when `src_d_ff - d_shared < n_blocks * block_size`).
    """
    src_d_ff, d_model = w_up.shape
    device = w_up.device
    dtype = w_up.dtype

    # Effective ReLU^2 proxy direction combining SwiGLU gate and up branches
    up_eff = 0.5 * (w_up.float() + w_gate.float())  # [src_d_ff, D]
    down_eff = w_down.float()  # [D, src_d_ff]

    imp = (
        w_up.float().norm(dim=1) + w_gate.float().norm(dim=1)
    ) * down_eff.norm(dim=0)
    order = torch.argsort(imp, descending=True)

    spine_up: Tensor | None = None
    spine_down: Tensor | None = None
    if d_shared > 0:
        if d_shared > src_d_ff:
            raise ValueError(f"d_shared ({d_shared}) exceeds source SwiGLU d_ff ({src_d_ff}).")
        top_idx = order[:d_shared]
        spine_up = up_eff.index_select(0, top_idx).to(dtype).contiguous()
        spine_down = down_eff.index_select(1, top_idx).to(dtype).contiguous()
        rem_idx = order[d_shared:]
    else:
        rem_idx = order

    tier1_total = n_blocks * block_size
    n_rem = int(rem_idx.numel())
    if n_rem == 0:
        rem_idx = order
        n_rem = int(rem_idx.numel())

    if n_rem >= tier1_total:
        chosen = rem_idx[:tier1_total]
        blk_up = up_eff.index_select(0, chosen)
        blk_down = down_eff.index_select(1, chosen)
    else:
        # Non-twin permuted tiling + mild symmetry-breaking jitter so replicated experts specialize
        # (EXAONE-4.0-1.2B has intermediate_size=4096 -> n_rem=3840=30*128; naive repeat() aligns
        # block b and b+30 neuron-for-neuron into 0.99998-cosine twin clones!)
        reps = math.ceil(tier1_total / n_rem)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        idx_parts = [rem_idx]
        for _ in range(reps - 1):
            perm = torch.randperm(n_rem, generator=gen, device="cpu").to(device)
            idx_parts.append(rem_idx.index_select(0, perm))
        tiled_idx = torch.cat(idx_parts, dim=0)[:tier1_total]
        blk_up = up_eff.index_select(0, tiled_idx)
        blk_down = down_eff.index_select(1, tiled_idx) / math.sqrt(float(reps))
        jitter_up = torch.randn(blk_up.shape, generator=gen).to(device) * (blk_up.std().clamp(min=1e-4) * 1e-2)
        jitter_down = torch.randn(blk_down.shape, generator=gen).to(device) * (blk_down.std().clamp(min=1e-4) * 1e-2)
        blk_up = blk_up + jitter_up
        blk_down = blk_down + jitter_down

    w_up_blocks = blk_up.view(n_blocks, block_size, d_model).to(dtype).contiguous()
    w_down_blocks = (
        blk_down.t().contiguous().view(n_blocks, block_size, d_model).transpose(1, 2).to(dtype).contiguous()
    )

    # Initialize router rows from L2-normalized mean direction of each micro-block
    block_centers = F.normalize(w_up_blocks.float().mean(dim=1), p=2, dim=-1, eps=1e-6)
    router_w = (block_centers * 0.05).to(dtype).contiguous()
    return spine_up, spine_down, w_up_blocks, w_down_blocks, router_w


@torch.no_grad()
def load_and_convert_exaone4(
    source: dict[str, Tensor] | SafeTensorsReader | str | Path,
    target_cfg: MiniCoreConfig,
    vocab_map: dict[str, Any] | str | Path | None = None,
    seed: int = 42,
) -> tuple[CPUNativeLM, dict[str, Any]]:
    """Perform EXAONE 4.0 -> TritLine v0.3 organ-transplant weight surgery.

    Supports either an in-memory `state_dict` dict, an open `SafeTensorsReader`, or a path
    to a `.safetensors` file (streamed tensor-by-tensor with aggressive intermediate cleanup
    so 1.2B surgery stays well below 18 GB RAM on 32 GB laptops).
    """
    owned_reader: SafeTensorsReader | None = None
    if isinstance(source, (str, Path)):
        owned_reader = SafeTensorsReader(source)
        reader_or_dict: dict[str, Tensor] | SafeTensorsReader = owned_reader
    else:
        reader_or_dict = source

    try:
        student = CPUNativeLM(target_cfg)
        new_to_old = _load_vocab_indices(vocab_map)

        def _has(key: str) -> bool:
            if key in reader_or_dict:
                return True
            alt = key.removeprefix("model.")
            return alt in reader_or_dict

        def _get(key: str) -> Tensor:
            if key in reader_or_dict:
                if isinstance(reader_or_dict, SafeTensorsReader):
                    return reader_or_dict.get_tensor(key)
                return reader_or_dict[key]
            alt = key.removeprefix("model.")
            if alt in reader_or_dict:
                if isinstance(reader_or_dict, SafeTensorsReader):
                    return reader_or_dict.get_tensor(alt)
                return reader_or_dict[alt]
            raise KeyError(f"Expected EXAONE-4.0 key '{key}' in checkpoint.")

        # 1. Embeddings & lm_head (with optional 48K vocab pruning slice)
        src_emb_raw = _get("model.embed_tokens.weight")
        src_vocab_size = int(src_emb_raw.shape[0])
        if new_to_old is not None:
            if len(new_to_old) != target_cfg.vocab_size:
                raise ValueError(
                    f"vocab_map length ({len(new_to_old)}) != target_cfg.vocab_size ({target_cfg.vocab_size})."
                )
            idx_t = torch.tensor(new_to_old, dtype=torch.long, device=src_emb_raw.device)
            student.tok_emb.weight.copy_(src_emb_raw.index_select(0, idx_t).float())
            del src_emb_raw
            if not target_cfg.tie_embeddings and _has("lm_head.weight"):
                lm_raw = _get("lm_head.weight")
                student.lm_head.weight.copy_(lm_raw.index_select(0, idx_t).float())
                del lm_raw
            del idx_t
        else:
            if src_vocab_size < target_cfg.vocab_size:
                raise ValueError(
                    f"Source vocab ({src_vocab_size}) < target_cfg.vocab_size ({target_cfg.vocab_size})."
                )
            student.tok_emb.weight.copy_(src_emb_raw[: target_cfg.vocab_size].float())
            del src_emb_raw
            if not target_cfg.tie_embeddings and _has("lm_head.weight"):
                lm_raw = _get("lm_head.weight")
                student.lm_head.weight.copy_(lm_raw[: target_cfg.vocab_size].float())
                del lm_raw

        # 2. Final RMSNorm
        norm_w = _get("model.norm.weight").float()
        student.norm_f.weight.copy_(norm_w)
        del norm_w

        # 3. Layer-by-layer surgery (with immediate intermediate deallocation)
        gla_expanded = 0
        gqa_copied = 0
        spine_layers = 0
        pkm_attached = False

        for i, block in enumerate(student.blocks):
            p = f"model.layers.{i}"

            # Norms (EXAONE 4.0 QK-Reorder-LN: post_attention_layernorm & post_feedforward_layernorm)
            post_attn_ln = _get(f"{p}.post_attention_layernorm.weight").float()
            post_ffn_ln = _get(f"{p}.post_feedforward_layernorm.weight").float()
            if block.norm_placement == "qk_reorder_ln":
                assert block.post_mixer_norm is not None and block.post_ffn_norm is not None
                block.post_mixer_norm.weight.copy_(post_attn_ln)
                block.post_ffn_norm.weight.copy_(post_ffn_ln)
            else:
                assert block.norm1 is not None and block.norm2 is not None
                block.norm1.weight.copy_(post_attn_ln)
                block.norm2.weight.copy_(post_ffn_ln)
            del post_attn_ln, post_ffn_ln

            # Mixers (q, k, v, o + q_norm, k_norm + optional GLA sub_ln)
            w_q = _get(f"{p}.self_attn.q_proj.weight").float()
            w_k = _get(f"{p}.self_attn.k_proj.weight").float()
            w_v = _get(f"{p}.self_attn.v_proj.weight").float()
            w_o = _get(f"{p}.self_attn.o_proj.weight").float()

            block.mixer.q_proj.weight.copy_(w_q)
            block.mixer.o_proj.weight.copy_(w_o)
            if block.mixer.sub_ln is not None:
                block.mixer.sub_ln.weight.fill_(1.0)

            if block.mixer.q_norm is not None and _has(f"{p}.self_attn.q_norm.weight"):
                qn = _get(f"{p}.self_attn.q_norm.weight").float()
                block.mixer.q_norm.weight.copy_(qn)
                del qn
            if block.mixer.k_norm is not None and _has(f"{p}.self_attn.k_norm.weight"):
                kn = _get(f"{p}.self_attn.k_norm.weight").float()
                block.mixer.k_norm.weight.copy_(kn)
                del kn

            if isinstance(block.mixer, SlidingWindowGQA):
                block.mixer.k_proj.weight.copy_(w_k)
                block.mixer.v_proj.weight.copy_(w_v)
                gqa_copied += 1
            else:
                assert isinstance(block.mixer, GatedLinearAttention)
                # Expand GQA KV -> GLA MHA KV
                w_k_exp = _expand_gqa_kv_to_mha(
                    w_k, target_cfg.n_kv_heads, target_cfg.n_heads, target_cfg.head_dim
                )
                w_v_exp = _expand_gqa_kv_to_mha(
                    w_v, target_cfg.n_kv_heads, target_cfg.n_heads, target_cfg.head_dim
                )
                block.mixer.k_proj.weight.copy_(w_k_exp)
                block.mixer.v_proj.weight.copy_(w_v_exp)
                del w_k_exp, w_v_exp
                nn.init.normal_(block.mixer.decay_proj.weight, mean=0.0, std=1e-3)
                nn.init.constant_(block.mixer.decay_proj.bias, target_cfg.gla_decay_bias_init)
                gla_expanded += 1
            del w_q, w_k, w_v, w_o

            # Dense SwiGLU -> Tier 0 Shared Spine + Tier 1 Sparse Micro-Blocks
            w_gate = _get(f"{p}.mlp.gate_proj.weight").float()
            w_up = _get(f"{p}.mlp.up_proj.weight").float()
            w_down = _get(f"{p}.mlp.down_proj.weight").float()

            assert isinstance(block.ffn, SparseMicroBlockFFN)
            sp_up, sp_down, blk_up, blk_down, r_w = _split_swiglu_to_spine_and_blocks(
                w_gate=w_gate,
                w_up=w_up,
                w_down=w_down,
                d_shared=target_cfg.d_shared,
                n_blocks=target_cfg.n_blocks,
                block_size=target_cfg.block_size,
                seed=seed + i,
            )
            del w_gate, w_up, w_down

            if block.ffn.shared_up is not None and block.ffn.shared_down is not None:
                assert sp_up is not None and sp_down is not None
                block.ffn.shared_up.weight.copy_(sp_up)
                block.ffn.shared_down.weight.copy_(sp_down)
                spine_layers += 1
            del sp_up, sp_down

            block.ffn.w_up.copy_(blk_up)
            block.ffn.w_down.copy_(blk_down)
            block.ffn.router.weight.copy_(r_w)
            del blk_up, blk_down, r_w
            if block.ffn.router_bias is not None:
                block.ffn.router_bias.zero_()

            if block.pkm_memory is not None:
                # Ensure zero_values PKM guarantees exact 0.0 Step 0 residual
                block.pkm_memory.reset_parameters()
                pkm_attached = True

            if target_cfg.d_model >= 1024:
                gc.collect()

        report = {
            "model_name": target_cfg.model_name,
            "src_vocab_size": src_vocab_size,
            "dst_vocab_size": target_cfg.vocab_size,
            "vocab_pruned": new_to_old is not None,
            "n_layers": target_cfg.n_layers,
            "gla_expanded_layers": gla_expanded,
            "gqa_copied_layers": gqa_copied,
            "tier0_spine_layers": spine_layers,
            "pkm_attached": pkm_attached,
            "pkm_init_mode": target_cfg.pkm_init_mode,
            "norm_placement": target_cfg.norm_placement,
            "gqa_sub_ln": target_cfg.effective_gqa_sub_ln,
            "rope_scaling": target_cfg.rope_scaling,
        }
        return student, report
    finally:
        if owned_reader is not None:
            owned_reader.close()


# ---------------------------------------------------------------------------
# Synthetic EXAONE 4.0 Teacher (for CPU dry-run & unit testing without 2.5GB download)
# ---------------------------------------------------------------------------

class _Exaone4Layer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        rope_theta: float,
        eps: float,
        rope_scaling: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.self_attn.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.self_attn.k_norm = RMSNorm(self.head_dim, eps=eps)

        self.rope = RotaryEmbedding(self.head_dim, theta=rope_theta, rope_scaling=rope_scaling)
        self.post_attention_layernorm = RMSNorm(d_model, eps=eps)
        self.post_feedforward_layernorm = RMSNorm(d_model, eps=eps)

        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward_attention(self, x: Tensor) -> Tensor:
        """Exact HF Exaone4Attention forward (q/k_norm -> RoPE -> GQA -> o_proj)."""
        bsz, seq_len, _ = x.shape
        q = self.self_attn.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.self_attn.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.self_attn.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.self_attn.q_norm(q)
        k = self.self_attn.k_norm(k)
        pos = torch.arange(seq_len, device=x.device, dtype=torch.long)
        q = self.rope.apply(q, pos)
        k = self.rope.apply(k, pos)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        y = torch.matmul(attn, v.float()).to(x.dtype).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.self_attn.o_proj(y)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.post_attention_layernorm(self.forward_attention(x))
        h = F.silu(self.mlp.gate_proj(x)) * self.mlp.up_proj(x)
        x = x + self.post_feedforward_layernorm(self.mlp.down_proj(h))
        return x


class SyntheticExaone4Teacher(nn.Module):
    """Exact HF Exaone4ForCausalLM-compatible teacher for CPU dry-run & Stage A MSE alignment."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        rope_theta: float = 10000.0,
        eps: float = 1e-5,
        rope_scaling: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList(
            [
                _Exaone4Layer(d_model, n_heads, n_kv_heads, d_ff, rope_theta, eps, rope_scaling=rope_scaling)
                for _ in range(n_layers)
            ]
        )
        self.model.norm = RMSNorm(d_model, eps=eps)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

        for p in self.parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)

    @torch.no_grad()
    def forward_with_hiddens(self, input_ids: Tensor) -> tuple[Tensor, list[Tensor]]:
        x = self.model.embed_tokens(input_ids)
        hiddens: list[Tensor] = []
        for layer in self.model.layers:
            x = layer(x)
            hiddens.append(x)
        logits = self.lm_head(self.model.norm(x))
        return logits, hiddens


# ---------------------------------------------------------------------------
# Qwen3 -> TritLine v0.3 B3 Surgery (`Pre-LN` + `QK-Norm` + Mixed head_dim + Untied lm_head)
# ---------------------------------------------------------------------------

@torch.no_grad()
def load_and_convert_qwen3(
    source: dict[str, Tensor] | SafeTensorsReader | ShardedSafeTensorsReader | str | Path,
    target_cfg: MiniCoreConfig,
    vocab_map: dict[str, Any] | str | Path | None = None,
    seed: int = 42,
    untie_lm_head: bool = True,
) -> tuple[CPUNativeLM, dict[str, Any]]:
    """Perform Qwen3 (`Qwen/Qwen3-1.7B`) -> TritLine v0.3 B3 organ-transplant weight surgery.

    Resolves all 3 Qwen3 surgical traps:
    1. Mixed `head_dim` (`gla_head_dim=64` != `gqa_head_dim=128`):
       - GQA layers (`[6, 13, 20, 27]`) copy `[16H/8KV x 128]` and `q_norm/k_norm [128]` 1:1.
       - GLA layers (24L) expand source K/V `[8*128, D] -> [16*128, D]` aligned channel-for-channel
         with `q_proj` so reshaping into `32H x 64` pairs each 64-dim Q sub-head with its exact
         source KV sub-head, and mean-folds `q_norm/k_norm [128 -> 64]`.
    2. Dynamic `n_blocks` (e.g. `47 x 128 + 128 = 6144` exact lossless split of Qwen3 SwiGLU).
    3. Untied `lm_head`: clones `tok_emb.weight` into an independent `nn.Parameter` on `lm_head`
       so INT4 Hot-4K `TwoStageLMHead` quantization never corrupts input embeddings.
    """
    owned_reader: ShardedSafeTensorsReader | None = None
    if isinstance(source, (str, Path)):
        owned_reader = ShardedSafeTensorsReader(source)
        reader_or_dict: dict[str, Tensor] | SafeTensorsReader | ShardedSafeTensorsReader = owned_reader
    else:
        reader_or_dict = source

    try:
        if untie_lm_head and target_cfg.tie_embeddings:
            target_cfg.tie_embeddings = False

        student = CPUNativeLM(target_cfg)
        new_to_old = _load_vocab_indices(vocab_map)

        def _has(key: str) -> bool:
            if key in reader_or_dict:
                return True
            alt = key.removeprefix("model.")
            return alt in reader_or_dict

        def _get(key: str) -> Tensor:
            if key in reader_or_dict:
                if isinstance(reader_or_dict, (SafeTensorsReader, ShardedSafeTensorsReader)):
                    return reader_or_dict.get_tensor(key)
                return reader_or_dict[key]
            alt = key.removeprefix("model.")
            if alt in reader_or_dict:
                if isinstance(reader_or_dict, (SafeTensorsReader, ShardedSafeTensorsReader)):
                    return reader_or_dict.get_tensor(alt)
                return reader_or_dict[alt]
            raise KeyError(f"Expected Qwen3 key '{key}' in checkpoint.")

        # 1. Embeddings & explicitly untied lm_head (with optional 48K vocab pruning slice)
        src_emb_raw = _get("model.embed_tokens.weight")
        src_vocab_size = int(src_emb_raw.shape[0])
        if new_to_old is not None:
            if len(new_to_old) != target_cfg.vocab_size:
                raise ValueError(
                    f"vocab_map length ({len(new_to_old)}) != target_cfg.vocab_size ({target_cfg.vocab_size})."
                )
            idx_t = torch.tensor(new_to_old, dtype=torch.long, device=src_emb_raw.device)
            emb_sliced = src_emb_raw.index_select(0, idx_t).float()
            student.tok_emb.weight.copy_(emb_sliced)
            del src_emb_raw
            if not student.cfg.tie_embeddings:
                if _has("lm_head.weight"):
                    lm_raw = _get("lm_head.weight")
                    lm_sliced = lm_raw.index_select(0, idx_t).float().clone()
                    del lm_raw
                else:
                    lm_sliced = emb_sliced.detach().clone()
                if student.lm_head.weight.data_ptr() == student.tok_emb.weight.data_ptr():
                    student.lm_head.weight = nn.Parameter(lm_sliced)
                else:
                    student.lm_head.weight.copy_(lm_sliced)
                del lm_sliced
            del emb_sliced, idx_t
        else:
            if src_vocab_size < target_cfg.vocab_size:
                raise ValueError(
                    f"Source vocab ({src_vocab_size}) < target_cfg.vocab_size ({target_cfg.vocab_size})."
                )
            emb_sliced = src_emb_raw[: target_cfg.vocab_size].float()
            student.tok_emb.weight.copy_(emb_sliced)
            del src_emb_raw
            if not student.cfg.tie_embeddings:
                if _has("lm_head.weight"):
                    lm_raw = _get("lm_head.weight")
                    lm_sliced = lm_raw[: target_cfg.vocab_size].float().clone()
                    del lm_raw
                else:
                    lm_sliced = emb_sliced.detach().clone()
                if student.lm_head.weight.data_ptr() == student.tok_emb.weight.data_ptr():
                    student.lm_head.weight = nn.Parameter(lm_sliced)
                else:
                    student.lm_head.weight.copy_(lm_sliced)
                del lm_sliced
            del emb_sliced

        if untie_lm_head:
            assert student.lm_head.weight.data_ptr() != student.tok_emb.weight.data_ptr(), (
                "Qwen3 surgery failed to untie lm_head from tok_emb!"
            )

        # 2. Final RMSNorm
        norm_w = _get("model.norm.weight").float()
        student.norm_f.weight.copy_(norm_w)
        del norm_w

        # 3. Layer-by-layer surgery
        gla_expanded = 0
        gqa_copied = 0
        spine_layers = 0
        pkm_attached = False

        for i, block in enumerate(student.blocks):
            p = f"model.layers.{i}"

            # Qwen3 is Pre-LN: input_layernorm (pre-mixer) & post_attention_layernorm (pre-FFN)
            in_ln = _get(f"{p}.input_layernorm.weight").float()
            post_attn_ln = _get(f"{p}.post_attention_layernorm.weight").float()
            if block.norm_placement == "pre_ln":
                assert block.norm1 is not None and block.norm2 is not None
                block.norm1.weight.copy_(in_ln)
                block.norm2.weight.copy_(post_attn_ln)
            else:
                assert block.post_mixer_norm is not None and block.post_ffn_norm is not None
                block.post_mixer_norm.weight.copy_(in_ln)
                block.post_ffn_norm.weight.copy_(post_attn_ln)
            del in_ln, post_attn_ln

            # Mixers (q, k, v, o + per-head q_norm, k_norm)
            w_q = _get(f"{p}.self_attn.q_proj.weight").float()
            w_k = _get(f"{p}.self_attn.k_proj.weight").float()
            w_v = _get(f"{p}.self_attn.v_proj.weight").float()
            w_o = _get(f"{p}.self_attn.o_proj.weight").float()

            block.mixer.q_proj.weight.copy_(w_q)
            block.mixer.o_proj.weight.copy_(w_o)
            if block.mixer.sub_ln is not None:
                block.mixer.sub_ln.weight.fill_(1.0)

            qn = _get(f"{p}.self_attn.q_norm.weight").float() if _has(f"{p}.self_attn.q_norm.weight") else None
            kn = _get(f"{p}.self_attn.k_norm.weight").float() if _has(f"{p}.self_attn.k_norm.weight") else None

            if isinstance(block.mixer, SlidingWindowGQA):
                block.mixer.k_proj.weight.copy_(w_k)
                block.mixer.v_proj.weight.copy_(w_v)
                if block.mixer.q_norm is not None and qn is not None:
                    block.mixer.q_norm.weight.copy_(_adapt_qk_norm_weight(qn, block.mixer.head_dim))
                if block.mixer.k_norm is not None and kn is not None:
                    block.mixer.k_norm.weight.copy_(_adapt_qk_norm_weight(kn, block.mixer.head_dim))
                gqa_copied += 1
            else:
                assert isinstance(block.mixer, GatedLinearAttention)
                # Source Qwen3 GQA KV has shape [src_kv_heads * src_hd, D] (e.g. [8*128, 2048]).
                # Expanding each KV head across its paired Q heads gives [src_n_heads * src_hd, D] = [D, D],
                # which cleanly splits into [gla_n_heads, gla_head_dim, D] (32 x 64 x 2048) channel-aligned with Q!
                src_hd = int(w_k.shape[0]) // target_cfg.n_kv_heads
                src_n_heads = target_cfg.d_model // src_hd
                w_k_exp = _expand_gqa_kv_to_mha(w_k, target_cfg.n_kv_heads, src_n_heads, src_hd)
                w_v_exp = _expand_gqa_kv_to_mha(w_v, target_cfg.n_kv_heads, src_n_heads, src_hd)
                block.mixer.k_proj.weight.copy_(w_k_exp)
                block.mixer.v_proj.weight.copy_(w_v_exp)
                del w_k_exp, w_v_exp

                if block.mixer.q_norm is not None and qn is not None:
                    block.mixer.q_norm.weight.copy_(_adapt_qk_norm_weight(qn, block.mixer.head_dim))
                if block.mixer.k_norm is not None and kn is not None:
                    block.mixer.k_norm.weight.copy_(_adapt_qk_norm_weight(kn, block.mixer.head_dim))

                nn.init.normal_(block.mixer.decay_proj.weight, mean=0.0, std=1e-3)
                nn.init.constant_(block.mixer.decay_proj.bias, target_cfg.gla_decay_bias_init)
                gla_expanded += 1

            del w_q, w_k, w_v, w_o, qn, kn

            # Dense SwiGLU (6144) -> Tier 0 Spine (128) + Tier 1 Sparse Micro-Blocks (47 x 128 = 6016)
            w_gate = _get(f"{p}.mlp.gate_proj.weight").float()
            w_up = _get(f"{p}.mlp.up_proj.weight").float()
            w_down = _get(f"{p}.mlp.down_proj.weight").float()

            assert isinstance(block.ffn, SparseMicroBlockFFN)
            sp_up, sp_down, blk_up, blk_down, r_w = _split_swiglu_to_spine_and_blocks(
                w_gate=w_gate,
                w_up=w_up,
                w_down=w_down,
                d_shared=target_cfg.d_shared,
                n_blocks=target_cfg.n_blocks,
                block_size=target_cfg.block_size,
                seed=seed + i,
            )
            del w_gate, w_up, w_down

            if block.ffn.shared_up is not None and block.ffn.shared_down is not None:
                assert sp_up is not None and sp_down is not None
                block.ffn.shared_up.weight.copy_(sp_up)
                block.ffn.shared_down.weight.copy_(sp_down)
                spine_layers += 1
            del sp_up, sp_down

            block.ffn.w_up.copy_(blk_up)
            block.ffn.w_down.copy_(blk_down)
            block.ffn.router.weight.copy_(r_w)
            del blk_up, blk_down, r_w
            if block.ffn.router_bias is not None:
                block.ffn.router_bias.zero_()

            if block.pkm_memory is not None:
                block.pkm_memory.reset_parameters()
                pkm_attached = True

            if target_cfg.d_model >= 1024:
                gc.collect()

        report = {
            "base_arch": "qwen3",
            "model_name": target_cfg.model_name,
            "src_vocab_size": src_vocab_size,
            "dst_vocab_size": target_cfg.vocab_size,
            "vocab_pruned": new_to_old is not None,
            "untied_lm_head": (student.lm_head.weight.data_ptr() != student.tok_emb.weight.data_ptr()),
            "n_layers": target_cfg.n_layers,
            "gla_expanded_layers": gla_expanded,
            "gqa_copied_layers": gqa_copied,
            "gla_n_heads": target_cfg.resolved_gla_n_heads,
            "gla_head_dim": target_cfg.resolved_gla_head_dim,
            "gqa_n_heads": target_cfg.resolved_gqa_n_heads,
            "gqa_head_dim": target_cfg.resolved_gqa_head_dim,
            "n_blocks": target_cfg.n_blocks,
            "block_size": target_cfg.block_size,
            "d_shared": target_cfg.d_shared,
            "tier0_spine_layers": spine_layers,
            "pkm_attached": pkm_attached,
            "pkm_init_mode": target_cfg.pkm_init_mode,
            "norm_placement": target_cfg.norm_placement,
            "qk_norm": target_cfg.effective_qk_norm,
            "gqa_sub_ln": target_cfg.effective_gqa_sub_ln,
        }
        return student, report
    finally:
        if owned_reader is not None:
            owned_reader.close()


class _Qwen3Layer(nn.Module):
    """Exact HF Qwen3DecoderLayer (Pre-LN + per-head QK-Norm + GQA + SwiGLU)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        rope_theta: float = 1000000.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.input_layernorm = RMSNorm(d_model, eps=eps)
        self.post_attention_layernorm = RMSNorm(d_model, eps=eps)

        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.self_attn.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.self_attn.k_norm = RMSNorm(self.head_dim, eps=eps)

        self.rope = RotaryEmbedding(self.head_dim, theta=rope_theta)

        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward_attention(self, x_normed: Tensor) -> Tensor:
        bsz, seq_len, _ = x_normed.shape
        q = self.self_attn.q_proj(x_normed).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.self_attn.k_proj(x_normed).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.self_attn.v_proj(x_normed).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.self_attn.q_norm(q)
        k = self.self_attn.k_norm(k)
        pos = torch.arange(seq_len, device=x_normed.device, dtype=torch.long)
        q = self.rope.apply(q, pos)
        k = self.rope.apply(k, pos)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.ones(seq_len, seq_len, device=x_normed.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        y = torch.matmul(attn, v.float()).to(x_normed.dtype).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.self_attn.o_proj(y)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.forward_attention(self.input_layernorm(x))
        h_in = self.post_attention_layernorm(x)
        h = F.silu(self.mlp.gate_proj(h_in)) * self.mlp.up_proj(h_in)
        x = x + self.mlp.down_proj(h)
        return x


class SyntheticQwen3Teacher(nn.Module):
    """Exact HF Qwen3ForCausalLM-compatible teacher (Pre-LN + QK-Norm + tied lm_head) for CPU tests."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        rope_theta: float = 1000000.0,
        eps: float = 1e-6,
        tie_word_embeddings: bool = True,
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList(
            [
                _Qwen3Layer(d_model, n_heads, n_kv_heads, d_ff, rope_theta=rope_theta, eps=eps)
                for _ in range(n_layers)
            ]
        )
        self.model.norm = RMSNorm(d_model, eps=eps)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        for p in self.parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)

    @torch.no_grad()
    def forward_with_hiddens(self, input_ids: Tensor) -> tuple[Tensor, list[Tensor]]:
        x = self.model.embed_tokens(input_ids)
        hiddens: list[Tensor] = []
        for layer in self.model.layers:
            x = layer(x)
            hiddens.append(x)
        logits = self.lm_head(self.model.norm(x))
        return logits, hiddens
