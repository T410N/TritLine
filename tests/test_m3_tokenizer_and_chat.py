"""Milestone M3 automated verification tests:
1. Flat binary TVOC0001 vocab.bin exporter determinism & metadata integrity.
2. C++20 BBPE tokenizer 100% exact parity vs Python `pruned_tokenizer.json` across 4 domains
   + adversarial stress cases (including >256-byte min-heap BPE chunks & UTF-8 streaming).
3. End-to-End 16-token `--greedy` generation parity: C++ `main_chat` vs Python `CPUNativeLM.generate()`
   on `runs/v03_12b/tritline_v03_mini.trit` (crossing SlidingWindowGQA wrap-around window_size=32).
4. `main_chat` sampler determinism (`--temp`, `--top-p`, `--rep-penalty`, `--seed`) and `--interactive` REPL.
"""

from __future__ import annotations

import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_tokenizers import load_hf_tokenizer
from export_tokenizer_bin import TFIX_MAGIC, TVOC_MAGIC, export_tokenizer_bin
from minicore.config import MiniCoreConfig
from minicore.surgery import SyntheticExaone4Teacher, load_and_convert_exaone4

PRUNED_TOK_JSON = ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k" / "pruned_tokenizer.json"
VOCAB_BIN = ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k" / "vocab.bin"
PARITY_FIXTURE = ROOT / "runs" / "v03_prep" / "pruned_exaone4_48k" / "tokenizer_parity_fixture.bin"
MINI_TRIT = ROOT / "runs" / "v03_12b" / "tritline_v03_mini.trit"
MINI_GOLDEN = ROOT / "runs" / "v03_12b" / "golden_v03_mini.bin"
MAIN_VERIFY = ROOT / "runtime" / "build" / "main_verify"
MAIN_CHAT = ROOT / "runtime" / "build" / "main_chat"


def _build_v03_mini_student(seed: int = 42):
    """Deterministically reconstruct the exact v0.3 mini CPUNativeLM matching `tritline_v03_mini.trit`."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = MiniCoreConfig.from_yaml(ROOT / "configs" / "tritline_v03_mini_dryrun.yaml")
    cfg.rope_theta = 1000000.0
    cfg.rope_scaling = {
        "rope_type": "llama3",
        "factor": 16.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
    }
    cfg.bitlinear_alpha = 1.0

    teacher = SyntheticExaone4Teacher(
        vocab_size=cfg.vocab_size + 128,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        d_ff=cfg.d_model * 3,
        rope_theta=cfg.rope_theta,
        eps=cfg.norm_eps,
        rope_scaling=cfg.rope_scaling,
    ).eval()
    with torch.no_grad():
        for lyr in teacher.model.layers:
            lyr.self_attn.q_norm.weight.uniform_(0.6, 1.4)
            lyr.self_attn.k_norm.weight.uniform_(0.6, 1.4)
            lyr.post_attention_layernorm.weight.uniform_(0.6, 1.4)
            lyr.post_feedforward_layernorm.weight.uniform_(0.6, 1.4)

    vocab_map = {"new_to_old": list(range(cfg.vocab_size)), "hot_vocab_size": cfg.hot_vocab_size}
    student, _ = load_and_convert_exaone4(teacher.state_dict(), cfg, vocab_map=vocab_map, seed=seed)
    with torch.no_grad():
        for b in student.blocks:
            if getattr(b.ffn, "router_bias", None) is not None:
                b.ffn.router_bias.copy_(torch.linspace(-0.25, 0.25, cfg.n_blocks))
            if b.pkm_memory is not None:
                b.pkm_memory.values.weight.normal_(mean=0.0, std=0.05)
                b.pkm_memory.gate.fill_(1.0)
    student.eval()
    student.set_bitlinear_alpha(1.0)
    return student, cfg


def _parse_gen_ids(stdout: str) -> list[int]:
    m = re.search(r"\[gen_ids:\s*([0-9,\s]+)\]", stdout)
    assert m is not None, f"Missing [gen_ids: ...] in output:\n{stdout}"
    return [int(x.strip()) for x in m.group(1).split(",") if x.strip()]


def test_export_tokenizer_bin_determinism_and_header(tmp_path: Path) -> None:
    assert PRUNED_TOK_JSON.exists(), f"Missing {PRUNED_TOK_JSON}"
    assert VOCAB_BIN.exists(), f"Missing {VOCAB_BIN}"

    tmp_out = tmp_path / "vocab.bin"
    info = export_tokenizer_bin(PRUNED_TOK_JSON, tmp_out)

    assert info["vocab_size"] == 49152
    assert info["num_merges"] == 48534
    assert info["num_added_tokens"] == 362
    assert info["bos_id"] == 1
    assert info["eos_id"] == 361
    assert info["alt_eos_id"] == 2
    assert info["pad_id"] == 0
    assert info["unk_id"] == 3

    # Exact byte-for-byte determinism vs checked-in artifact
    assert tmp_out.read_bytes() == VOCAB_BIN.read_bytes()

    # Validate binary header & 256 byte-fallback entries
    raw = VOCAB_BIN.read_bytes()
    hdr = struct.unpack("<8sIIIIiiiiiiIIII", raw[:64])
    assert hdr[0] == TVOC_MAGIC
    assert hdr[1] == 1
    assert hdr[2] == 49152
    byte_table = struct.unpack("<256I", raw[64 : 64 + 1024])
    assert len(set(byte_table)) == 256
    assert all(0 <= tid < 49152 for tid in byte_table)


def test_cpp_tokenizer_4domain_and_adversarial_100pct_parity(tmp_path: Path) -> None:
    assert MAIN_VERIFY.exists(), f"Missing compiled {MAIN_VERIFY}"
    assert VOCAB_BIN.exists() and PARITY_FIXTURE.exists()

    # 1. Primary 4-domain fixture gate
    res = subprocess.run(
        [str(MAIN_VERIFY), "--tokenizer", str(VOCAB_BIN), str(PARITY_FIXTURE)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "4/4 domains passed" in res.stdout
    assert "100.00% exact match" in res.stdout
    for domain in ("korean_tech_chat", "english_gre_reading", "c_verilog_rtl", "edge_unicode_math"):
        assert domain in res.stdout
        assert "ids=100% EXACT" in res.stdout
        assert "decode=100% EXACT" in res.stdout

    # 2. Extra adversarial fixture covering >256-byte heap BPE chunks, empty string, ZWJ emoji, etc.
    tok = load_hf_tokenizer(PRUNED_TOK_JSON)
    adv_cases = [
        ("empty_string", ""),
        ("long_ascii_400", "a" * 400 + " " + "b" * 310),
        ("long_hangul_300", "가나다" * 100),
        ("space_tab_bounds", " " * 35 + "\t" * 12 + "  \n  \r\n "),
        ("contractions_mix", "don't won't I'm I've we'll he'd 's 't 're 've 'm 'll 'd 'S 'RE 'T"),
        ("special_and_emoji", "[|system|]👨‍👩‍👧‍👦🇰🇷[|user|]∑αβγ[|endofturn|]<think>123</think>"),
    ]
    adv_fix = tmp_path / "adv_fixture.bin"
    with open(adv_fix, "wb") as f:
        f.write(struct.pack("<8sII", TFIX_MAGIC, 1, len(adv_cases)))
        for name, text in adv_cases:
            ids = [int(i) for i in tok.encode(text, add_special_tokens=False).ids]
            dec_full = tok.decode(ids, skip_special_tokens=False)
            dec_skip = tok.decode(ids, skip_special_tokens=True)
            nb, tb, dfb, dsb = (
                name.encode("utf-8"),
                text.encode("utf-8"),
                dec_full.encode("utf-8"),
                dec_skip.encode("utf-8"),
            )
            f.write(struct.pack("<IIIII", len(nb), len(tb), len(ids), len(dfb), len(dsb)))
            f.write(nb)
            f.write(tb)
            if ids:
                f.write(struct.pack(f"<{len(ids)}i", *ids))
            f.write(dfb)
            f.write(dsb)

    res2 = subprocess.run(
        [str(MAIN_VERIFY), "--tokenizer", str(VOCAB_BIN), str(adv_fix)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"{len(adv_cases)}/{len(adv_cases)} domains passed" in res2.stdout
    assert "100.00% exact match" in res2.stdout


def test_v03_mini_main_chat_greedy_16tok_exact_python_parity() -> None:
    assert MAIN_CHAT.exists(), f"Missing compiled {MAIN_CHAT}"
    assert MINI_TRIT.exists() and VOCAB_BIN.exists()

    student, cfg = _build_v03_mini_student(seed=42)
    tok = load_hf_tokenizer(PRUNED_TOK_JSON)

    # Prompt whose vocab.bin IDs are all strictly < 512 (mini vocab_size), 23 tokens total;
    # generating 16 tokens reaches pos=39 > window_size=32 (exercises SlidingGQA ring wrap-around!).
    prompt = "[|user|]1234567890   !@#$   a  b  c[|assistant|]"
    prompt_ids = [int(i) for i in tok.encode(prompt, add_special_tokens=False).ids]
    assert len(prompt_ids) == 23
    assert max(prompt_ids) < cfg.vocab_size

    inp = torch.tensor([prompt_ids], dtype=torch.long)
    out = student.generate(inp, max_new_tokens=16, temperature=0.0, eos_token_id=None)
    py_gen_ids = out[0, len(prompt_ids) :].tolist()
    assert len(py_gen_ids) == 16

    # Check BOTH exact FP32 lm_head AND default M2 INT4_HOT_INT8_COLD mode!
    for lm_mode in ("fp32", "int4_hot_int8_cold"):
        cmd = [
            str(MAIN_CHAT),
            "--model",
            str(MINI_TRIT),
            "--tokenizer",
            str(VOCAB_BIN),
            "--prompt",
            prompt,
            "--max-tokens",
            "16",
            "--greedy",
            "--lm-mode",
            lm_mode,
            "--print-ids",
            "--quiet",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        cpp_gen_ids = _parse_gen_ids(res.stdout)
        assert cpp_gen_ids == py_gen_ids, (
            f"Greedy 16-token mismatch ({lm_mode}):\n"
            f"  Python: {py_gen_ids}\n"
            f"  C++   : {cpp_gen_ids}"
        )
        # Verify exact telemetry format
        tel_m = re.search(
            r"\[prefill:\s+[0-9.]+\s+tok/s\s+\(23 tok\)\s+\|\s+decode:\s+[0-9.]+\s+tok/s\s+\(16 tok\)\s+\|\s+hot_lm_hit:\s+[0-9.]+%\s+\|\s+l3_state:\s+[0-9.]+\s+MiB\]",
            res.stdout,
        )
        assert tel_m is not None, f"Telemetry line missing or malformed:\n{res.stdout}"


def test_main_chat_sampler_reproducibility_and_interactive_repl() -> None:
    assert MAIN_CHAT.exists() and MINI_TRIT.exists() and VOCAB_BIN.exists()
    prompt = "[|user|]123456   a  b[|assistant|]"

    def _run_sampled(seed: int) -> list[int]:
        res = subprocess.run(
            [
                str(MAIN_CHAT),
                "--model",
                str(MINI_TRIT),
                "--tokenizer",
                str(VOCAB_BIN),
                "--prompt",
                prompt,
                "--max-tokens",
                "12",
                "--temp",
                "0.9",
                "--top-p",
                "0.9",
                "--rep-penalty",
                "1.25",
                "--seed",
                str(seed),
                "--ignore-eos",
                "--print-ids",
                "--quiet",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return _parse_gen_ids(res.stdout)

    ids_s1a = _run_sampled(12345)
    ids_s1b = _run_sampled(12345)
    ids_s2 = _run_sampled(98765)
    assert len(ids_s1a) == 12
    assert ids_s1a == ids_s1b, "Same seed must produce deterministic identical samples"
    assert ids_s1a != ids_s2, "Different seeds should diverge under temp=0.9, top-p=0.9"

    # Interactive multi-turn REPL with /reset and /quit
    repl_input = "12345\n/reset\n67890\n/quit\n"
    res_repl = subprocess.run(
        [
            str(MAIN_CHAT),
            "--model",
            str(MINI_TRIT),
            "--tokenizer",
            str(VOCAB_BIN),
            "--interactive",
            "--max-tokens",
            "6",
            "--greedy",
            "--quiet",
        ],
        input=repl_input,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_repl.stdout.count("[prefill:") == 2
    assert "[State reset:" in res_repl.stdout
