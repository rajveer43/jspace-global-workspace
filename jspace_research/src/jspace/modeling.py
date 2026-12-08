"""Model loading, checkpoint verification, numerics checks and text helpers.

The real study loads the original ``Qwen/Qwen3-1.7B`` safetensors checkpoint in
FP16. No quantized checkpoint is ever substituted: :func:`verify_model` fails
loudly if quantization is detected or the architecture does not match.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import torch
from torch import nn

from jspace.config import TINY_MODEL_ID
from jspace.env import resolve_device

logger = logging.getLogger("jspace")

_DTYPES = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}
_QUANT_CLASS_HINTS = ("Linear4bit", "Linear8bitLt", "QuantLinear", "GPTQ", "AWQ", "QLinear")


# --------------------------------------------------------------------------- tiny model
def build_tiny_tokenizer(texts: list[str]):
    """Word-level fast tokenizer (Metaspace) with a Qwen-like chat template.

    Only for offline tests: the real study always uses the checkpoint tokenizer.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    specials = ["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    pre = pre_tokenizers.Sequence([pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always"),
                                   pre_tokenizers.Punctuation(behavior="isolated"),
                                   pre_tokenizers.Digits(individual_digits=True)])
    vocab: dict[str, int] = {s: i for i, s in enumerate(specials)}
    for text in texts:
        for piece, _ in pre.pre_tokenize_str(text):
            for variant in (piece, piece.replace("▁", "")):
                if variant and variant not in vocab:
                    vocab[variant] = len(vocab)
    for d in "0123456789":
        vocab.setdefault(d, len(vocab))
        vocab.setdefault("▁" + d, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre
    tk.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<|im_end|>",
                                   pad_token="<|endoftext|>", additional_special_tokens=specials[2:4])
    fast.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    return fast


def build_tiny_model(vocab_size: int, n_layers: int = 4, d_model: int = 64, seed: int = 0) -> nn.Module:
    """Random-weight ``Qwen3ForCausalLM`` with the same module layout as Qwen3-1.7B."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab_size, hidden_size=d_model, intermediate_size=2 * d_model,
                      num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=d_model // 4, tie_word_embeddings=True, max_position_embeddings=1024)
    return Qwen3ForCausalLM(cfg).eval()


# --------------------------------------------------------------------------- loading
def load_model(cfg: dict) -> tuple[nn.Module, Any, dict]:
    """Load the model + tokenizer described in ``cfg['model']``.

    Returns:
        ``(model, tokenizer, info)``; ``info`` records id, revision, resolved
        commit, dtype, device, parameter count and architecture fields.
    """
    mcfg = cfg["model"]
    device = resolve_device(mcfg["device"])
    dtype = _DTYPES[mcfg["dtype"]]
    if dtype == torch.float16 and device.type == "cpu":
        logger.warning("FP16 on CPU is slow/unsupported for some ops; using float32 on CPU.")
        dtype = torch.float32

    if mcfg["model_id"] == TINY_MODEL_ID:
        from jspace.tasks import all_task_texts
        from jspace.data import FALLBACK_PASSAGES

        tok = build_tiny_tokenizer(all_task_texts() + FALLBACK_PASSAGES + _TINY_EXTRA)
        model = build_tiny_model(len(tok), seed=cfg["seed"]).to(device=device, dtype=dtype)
        commit = "tiny-random"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(mcfg["model_id"], revision=mcfg["revision"])
        model = AutoModelForCausalLM.from_pretrained(
            mcfg["model_id"], revision=mcfg["revision"], dtype=dtype,
            attn_implementation=mcfg["attn_implementation"], low_cpu_mem_usage=True,
            use_safetensors=True,
        ).to(device)
        model.eval()
        commit = getattr(model.config, "_commit_hash", None) or _resolve_commit(mcfg)

    info = describe_model(model)
    info.update({"model_id": mcfg["model_id"], "revision": mcfg["revision"], "commit": commit,
                 "device": str(device), "requested_dtype": mcfg["dtype"]})
    return model, tok, info


_TINY_EXTRA = ["Answer in one word .", "Think of a", "step by step", "concepts , thinking about"]


def _resolve_commit(mcfg: dict) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(mcfg["model_id"], revision=mcfg["revision"]).sha
    except Exception as exc:  # offline
        logger.warning("could not resolve commit sha: %s", exc)
        return None


def checkpoint_file_listing(model_id: str, revision: str) -> dict[str, Any]:
    """List repo files to confirm the checkpoint is plain safetensors (no GGUF/GPTQ/AWQ)."""
    if model_id == TINY_MODEL_ID:
        return {"files": [], "safetensors": True, "quantized_files": []}
    try:
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(model_id, revision=revision)
    except Exception as exc:
        return {"error": str(exc)}
    quant = [f for f in files if re.search(r"(gguf|gptq|awq|int4|int8|4bit|8bit)", f, re.I)]
    return {"files": files, "safetensors": any(f.endswith(".safetensors") for f in files),
            "quantized_files": quant}


def describe_model(model: nn.Module) -> dict[str, Any]:
    """Architecture, parameter count and dtype summary."""
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    params = list(model.parameters())
    unique = {p.data_ptr(): p for p in params}  # tied embeddings counted once
    dtypes = sorted({str(p.dtype) for p in unique.values()})
    return {
        "architecture": type(model).__name__,
        "model_type": getattr(cfg, "model_type", None),
        "n_params": int(sum(p.numel() for p in unique.values())),
        "param_dtypes": dtypes,
        "num_hidden_layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": getattr(cfg, "intermediate_size", None),
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": getattr(cfg, "num_key_value_heads", None),
        "head_dim": getattr(cfg, "head_dim", None),
        "vocab_size": cfg.vocab_size,
        "tie_word_embeddings": getattr(model.config, "tie_word_embeddings", None),
        "quantization_config": str(getattr(model.config, "quantization_config", None)),
    }


def verify_model(model: nn.Module, cfg: dict) -> list[str]:
    """Hard checks that the loaded model is the intended, unquantized checkpoint.

    Returns a list of human-readable check results; raises ``AssertionError``
    on any failure.
    """
    mcfg = cfg["model"]
    info = describe_model(model)
    checks = []
    assert getattr(model.config, "quantization_config", None) is None, "quantization_config present"
    bad = [n for n, m in model.named_modules() if any(h in type(m).__name__ for h in _QUANT_CLASS_HINTS)]
    assert not bad, f"quantized modules found: {bad[:5]}"
    checks.append("no quantization_config and no quantized Linear modules")
    want = {"float16": "torch.float16", "float32": "torch.float32", "bfloat16": "torch.bfloat16"}[mcfg["dtype"]]
    if next(model.parameters()).device.type == "cpu" and want == "torch.float16":
        want = "torch.float32"
    assert info["param_dtypes"] == [want], f"param dtypes {info['param_dtypes']} != {want}"
    checks.append(f"all parameters are {want}")
    if mcfg["model_id"] != TINY_MODEL_ID:
        for key, val in mcfg["expected"].items():
            assert info.get(key) == val, f"{key}={info.get(key)} expected {val}"
            checks.append(f"{key} == {val}")
        lo, hi = mcfg["expected_param_range"]
        assert lo <= info["n_params"] <= hi, f"param count {info['n_params']:,} outside [{lo:.2e},{hi:.2e}]"
        checks.append(f"param count {info['n_params']:,} within expected range")
    return checks


@torch.no_grad()
def fp16_numerics_check(model: nn.Module, tok: Any, prompts: list[str], cfg: dict) -> dict[str, Any]:
    """Check FP16 logits are finite and (optionally) agree with an FP32 reference.

    The FP32 copy is loaded on ``cuda:1`` when a second GPU exists (it is used
    only for this validation and freed afterwards), otherwise on CPU.
    """
    device = next(model.parameters()).device
    out: dict[str, Any] = {"finite": True, "max_abs_residual": 0.0}
    logits16 = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids.to(device)
        o = model(ids, output_hidden_states=True)
        lg = o.logits[0, -1].float()
        out["finite"] &= bool(torch.isfinite(o.logits).all())
        out["max_abs_residual"] = max(out["max_abs_residual"],
                                      max(float(h.abs().max()) for h in o.hidden_states))
        logits16.append(lg.cpu())
    out["fp16_headroom"] = 65504.0 / max(out["max_abs_residual"], 1e-6)
    if not cfg["model"]["fp32_reference_check"] or cfg["model"]["model_id"] == TINY_MODEL_ID:
        return out
    from transformers import AutoModelForCausalLM

    ref_dev = torch.device("cuda:1") if torch.cuda.device_count() > 1 else torch.device("cpu")
    ref = AutoModelForCausalLM.from_pretrained(cfg["model"]["model_id"], revision=cfg["model"]["revision"],
                                               dtype=torch.float32, use_safetensors=True).to(ref_dev).eval()
    agree, maxdiff = 0, 0.0
    for p, lg16 in zip(prompts, logits16):
        ids = tok(p, return_tensors="pt").input_ids.to(ref_dev)
        lg32 = ref(ids).logits[0, -1].float().cpu()
        agree += int(lg32.argmax() == lg16.argmax())
        maxdiff = max(maxdiff, float((lg32 - lg16).abs().max()))
    del ref
    from jspace.env import free_memory

    free_memory()
    out.update({"fp32_ref_device": str(ref_dev), "top1_agreement": agree / len(prompts),
                "max_logit_abs_diff": maxdiff})
    return out


# --------------------------------------------------------------------------- text helpers
def chat_prompt(tok: Any, messages: list[dict], *, add_generation_prompt: bool = True,
                continue_final: bool = False, enable_thinking: bool = False) -> str:
    """Render a chat with the tokenizer's template (Qwen3 thinking disabled by default)."""
    kwargs: dict[str, Any] = {"tokenize": False}
    if continue_final:
        kwargs["continue_final_message"] = True
    else:
        kwargs["add_generation_prompt"] = add_generation_prompt
    try:
        return tok.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs)
    except TypeError:
        return tok.apply_chat_template(messages, **kwargs)


def encode(tok: Any, text: str, device: torch.device) -> torch.Tensor:
    """Tokenize without adding special tokens beyond the tokenizer default -> ``[1, T]``."""
    return tok(text, return_tensors="pt").input_ids.to(device)


@torch.no_grad()
def generate_text(model: nn.Module, tok: Any, prompt: str, *, max_new_tokens: int = 32,
                  do_sample: bool = False, seed: int = 0, temperature: float = 0.7) -> tuple[str, torch.Tensor]:
    """Generate a continuation (KV-cached HF ``generate``; no interventions)."""
    device = next(model.parameters()).device
    ids = encode(tok, prompt, device)
    if do_sample:
        torch.manual_seed(seed)
    kw: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": do_sample,
                          "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}
    if do_sample:
        kw.update({"temperature": temperature, "top_p": 0.95})
    else:
        kw.update({"temperature": None, "top_p": None, "top_k": None})
    out = model.generate(ids, attention_mask=torch.ones_like(ids), **kw)
    new = out[0, ids.shape[1]:]
    return tok.decode(new, skip_special_tokens=True), out[0]


@torch.no_grad()
def next_token_logprobs(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Log-probabilities of the next token after ``input_ids`` (``[V]`` fp32 CPU)."""
    logits = model(input_ids, use_cache=False).logits[0, -1].float()
    return torch.log_softmax(logits, -1).cpu()
