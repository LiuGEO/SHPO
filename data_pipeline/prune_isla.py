#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable: Iterable[Any], **_: Any) -> Iterable[Any]:
        return iterable

try:
    from generate_deepmath_step_dpo_basic import answers_match, clean_text
except ImportError:
    def clean_text(value: Any) -> str:
        if value is None:
            return ""
        return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()

    def answers_match(predicted: str, gold: str) -> bool:
        return clean_text(predicted).lower() == clean_text(gold).lower()

LOGGER = logging.getLogger("prune_deepmath_step_dpo_isla")

PROMPT_TEMPLATES = {
    "qwen2-boxed": (
        "<|im_start|>system\n"
        "You are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n"
        "{instruction}\n"
        "Please reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    "deepseek-math": (
        "User: {instruction}\n"
        "Please reason step by step, and put your final answer within \\boxed{{}}.\n\n"
        "Assistant:"
    ),
    "alpaca": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:"
    ),
}


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def get_nested(config: Dict[str, Any], path: str, default: Any = None) -> Any:
    node: Any = config
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def require_nested(config: Dict[str, Any], path: str) -> Any:
    value = get_nested(config, path, None)
    if value is None:
        raise KeyError(f"Missing required config key: {path}")
    return value


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield row


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return list(iter_jsonl(path))


def append_jsonl(handle: Any, row: Dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    ensure_parent(path)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def shard_path(base_path: Path, num_shards: int, shard_id: int) -> Path:
    return base_path.with_name(
        f"{base_path.stem}.shard{shard_id:05d}-of-{num_shards:05d}{base_path.suffix}"
    )


def score_cache_path(config: Dict[str, Any], num_shards: int = 1, shard_id: Optional[int] = None) -> Path:
    base_path = Path(require_nested(config, "output.score_cache_path"))
    if shard_id is None or num_shards == 1:
        return base_path
    return shard_path(base_path, num_shards, shard_id)


def validate_shard_args(num_shards: int, shard_id: Optional[int]) -> None:
    if num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if shard_id is None:
        if num_shards != 1:
            raise ValueError("--shard-id is required when --num-shards > 1")
        return
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError(f"--shard-id must be in [0, {num_shards})")


def env_int(names: Sequence[str], default: Optional[int] = None) -> Optional[int]:
    for name in names:
        value = os.environ.get(name)
        if value is None or value == "":
            continue
        try:
            return int(value)
        except ValueError:
            continue
    return default


def distributed_context() -> Tuple[int, int, int]:
    world_size = env_int(["WORLD_SIZE", "ACCELERATE_NUM_PROCESSES"], 1) or 1
    rank = env_int(["RANK", "ACCELERATE_PROCESS_INDEX"], 0) or 0
    local_rank = env_int(["LOCAL_RANK", "ACCELERATE_LOCAL_PROCESS_INDEX"], rank) or 0
    return world_size, rank, local_rank


def configure_process_device(local_rank: int) -> None:
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)


def init_distributed_if_needed(world_size: int) -> None:
    if world_size <= 1:
        return
    if torch.distributed.is_available() and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="gloo")


def distributed_barrier(world_size: int) -> None:
    if world_size <= 1:
        return
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def is_rank0(rank: int) -> bool:
    return rank == 0


def row_key(row: Dict[str, Any], fallback_index: int) -> str:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    problem_id = meta.get("problem_id", meta.get("question_id"))
    step_index = meta.get("step_index")
    if problem_id is not None and step_index is not None:
        return f"{problem_id}:{step_index}"
    payload = "\n".join(
        clean_text(row.get(key, ""))
        for key in ("prompt", "context", "chosen", "rejected")
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"row{fallback_index}:{digest}"


def final_answer(row: Dict[str, Any]) -> str:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    return clean_text(meta.get("final_answer") or meta.get("answer") or row.get("answer"))


def validate_triple_row(row: Dict[str, Any], index: int) -> List[str]:
    missing = []
    for key in ["prompt", "chosen", "rejected"]:
        if not clean_text(row.get(key)):
            missing.append(key)
    if not final_answer(row):
        missing.append("meta.final_answer")
    return missing


def render_base_prompt(question: str, prompt_name: str) -> str:
    if prompt_name not in PROMPT_TEMPLATES:
        supported = ", ".join(sorted(PROMPT_TEMPLATES))
        raise ValueError(f"Unsupported prompt.name={prompt_name!r}. Supported: {supported}")
    return PROMPT_TEMPLATES[prompt_name].format(instruction=clean_text(question))


def build_context_prompt(row: Dict[str, Any], config: Dict[str, Any], include_chosen: bool) -> str:
    prompt_name = str(get_nested(config, "prompt.name", "qwen2-boxed"))
    prompt = render_base_prompt(clean_text(row.get("prompt")), prompt_name)
    context = clean_text(row.get("context"))
    if context:
        prompt += context + "\n\n"
    if include_chosen:
        chosen = clean_text(row.get("chosen"))
        if chosen:
            prompt += chosen + "\n\n"
    return prompt


def load_model_and_tokenizer(config: Dict[str, Any]) -> Tuple[Any, Any]:
    model_path = require_nested(config, "model.path")
    trust_remote_code = bool(get_nested(config, "model.trust_remote_code", True))
    dtype_name = str(get_nested(config, "model.torch_dtype", "bfloat16"))
    device_map = get_nested(config, "model.device_map", "auto")
    world_size, _, local_rank = distributed_context()
    if world_size > 1 and torch.cuda.is_available():
        configure_process_device(local_rank)
        if device_map == "auto":
            device_map = {"": local_rank}

    if dtype_name == "auto":
        torch_dtype: Any = "auto"
    else:
        if not hasattr(torch, dtype_name):
            raise ValueError(f"Unsupported model.torch_dtype={dtype_name!r}")
        torch_dtype = getattr(torch, dtype_name)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        use_fast=bool(get_nested(config, "model.use_fast_tokenizer", True)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )
    model.eval()
    return model, tokenizer


def model_input_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.inference_mode()
def generate_batch_texts(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    batch_size: int,
) -> List[str]:
    if not prompts:
        return []

    texts: List[str] = []
    device = model_input_device(model)
    batch_size = max(1, int(batch_size))
    start = 0
    while start < len(prompts):
        current_batch_size = min(batch_size, len(prompts) - start)
        while True:
            prompt_batch = list(prompts[start : start + current_batch_size])
            inputs = None
            outputs = None
            try:
                inputs = tokenizer(
                    prompt_batch,
                    return_tensors="pt",
                    add_special_tokens=False,
                    padding=True,
                )
                inputs = {key: value.to(device) for key, value in inputs.items()}
                input_len = int(inputs["input_ids"].shape[-1])
                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": int(max_new_tokens),
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                    "num_return_sequences": 1,
                    "do_sample": bool(do_sample),
                }
                if do_sample:
                    gen_kwargs["temperature"] = float(temperature)
                    gen_kwargs["top_p"] = float(top_p)
                outputs = model.generate(**inputs, **gen_kwargs)
                texts.extend(
                    tokenizer.decode(output[input_len:], skip_special_tokens=True).strip()
                    for output in outputs
                )
                break
            except torch.OutOfMemoryError:
                del inputs
                del outputs
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if current_batch_size <= 1:
                    raise
                new_batch_size = max(1, current_batch_size // 2)
                LOGGER.warning(
                    "CUDA OOM at generation start=%d batch=%d; retrying with batch=%d",
                    start,
                    current_batch_size,
                    new_batch_size,
                )
                current_batch_size = new_batch_size
                batch_size = min(batch_size, current_batch_size)
        start += current_batch_size
    return texts


def generate_texts(
    model: Any,
    tokenizer: Any,
    prompt: str,
    num_sequences: int,
    gen_cfg: Dict[str, Any],
    batch_size: int,
) -> List[str]:
    prompts = [prompt] * int(num_sequences)
    return generate_batch_texts(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        max_new_tokens=int(gen_cfg.get("max_new_tokens", 768)),
        temperature=float(gen_cfg.get("temperature", 0.7)),
        top_p=float(gen_cfg.get("top_p", 0.95)),
        do_sample=bool(gen_cfg.get("do_sample", True)),
        batch_size=batch_size,
    )


@torch.inference_mode()
def average_logprob(model: Any, tokenizer: Any, prompt: str, completion: str) -> Optional[float]:
    prompt = "" if prompt is None else str(prompt).replace("\r\n", "\n").replace("\r", "\n")
    completion = clean_text(completion)
    if not prompt or not completion:
        return None

    full_text = prompt + completion
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    full = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)
    if full["input_ids"].shape[-1] <= len(prompt_ids):
        return None

    device = model_input_device(model)
    full = {key: value.to(device) for key, value in full.items()}
    input_ids = full["input_ids"]
    logits = model(**full).logits
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    start = max(len(prompt_ids) - 1, 0)
    if start >= shift_labels.shape[-1]:
        return None
    target_logits = shift_logits[:, start:, :]
    target_labels = shift_labels[:, start:]
    log_probs = torch.log_softmax(target_logits, dim=-1)
    token_log_probs = log_probs.gather(-1, target_labels.unsqueeze(-1)).squeeze(-1)
    if token_log_probs.numel() == 0:
        return None
    return float(token_log_probs.mean().item())


def estimate_accuracy(
    model: Any,
    tokenizer: Any,
    prompt: str,
    gold_answer: str,
    config: Dict[str, Any],
) -> Tuple[Optional[float], int, int]:
    if not gold_answer:
        return None, 0, 0
    gen_cfg = get_nested(config, "generation.reacc", {})
    num_samples = int(gen_cfg.get("num_samples", 1))
    batch_size = int(gen_cfg.get("batch_size", get_nested(config, "generation.batch_size", 1)))
    texts = generate_texts(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        num_sequences=num_samples,
        gen_cfg=gen_cfg,
        batch_size=batch_size,
    )
    correct = sum(1 for text in texts if answers_match(text, gold_answer))
    return correct / max(num_samples, 1), correct, num_samples


def score_one_row(
    row: Dict[str, Any],
    index: int,
    model: Any,
    tokenizer: Any,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    use_logp = bool(get_nested(config, "selection.use_logp", True))
    use_reacc = bool(get_nested(config, "selection.use_reacc", True))
    key = row_key(row, index)
    scored = dict(row)
    meta = dict(scored.get("meta") or {})

    before_prompt = build_context_prompt(row, config, include_chosen=False)
    after_prompt = build_context_prompt(row, config, include_chosen=True)

    avg_logp: Optional[float] = None
    if use_logp:
        avg_logp = average_logprob(model, tokenizer, before_prompt, clean_text(row.get("chosen")))

    acc_before: Optional[float] = None
    acc_after: Optional[float] = None
    before_correct = before_samples = after_correct = after_samples = 0
    if use_reacc:
        gold = final_answer(row)
        acc_before, before_correct, before_samples = estimate_accuracy(model, tokenizer, before_prompt, gold, config)
        acc_after, after_correct, after_samples = estimate_accuracy(model, tokenizer, after_prompt, gold, config)

    reacc: Optional[float] = None
    if acc_before is not None and acc_after is not None:
        reacc = acc_after - acc_before

    scored["score_key"] = key
    scored["avg_logp"] = avg_logp
    scored["acc_before"] = acc_before
    scored["acc_after"] = acc_after
    scored["reacc"] = reacc
    scored["before_correct"] = before_correct
    scored["before_samples"] = before_samples
    scored["after_correct"] = after_correct
    scored["after_samples"] = after_samples
    meta["isla_score_key"] = key
    scored["meta"] = meta
    return scored


def compute_logp_clip_tau(logps: Sequence[Optional[float]], config: Dict[str, Any]) -> Optional[float]:
    values = sorted(v for v in logps if v is not None and math.isfinite(float(v)))
    if not values:
        return None
    if len(values) < 3:
        return min(values)

    clip_cfg = get_nested(config, "selection.logp_clip", {})
    if not bool(clip_cfg.get("enabled", True)):
        return min(values)

    multiplier = float(clip_cfg.get("cdf_slope_multiplier", 5.0))
    eps = 1e-12
    slopes: List[Tuple[int, float]] = []
    n = len(values)
    for idx in range(1, n):
        dx = max(values[idx] - values[idx - 1], eps)
        slopes.append((idx, 1.0 / (n * dx)))
    slope_values = sorted(slope for _, slope in slopes)
    median_slope = slope_values[len(slope_values) // 2]
    for idx, slope in slopes:
        if slope > multiplier * median_slope:
            return values[idx]

    lower_quantile = float(clip_cfg.get("fallback_lower_quantile", 0.01))
    q_index = max(0, min(n - 1, int(lower_quantile * (n - 1))))
    return values[q_index]


def add_scores(records: Sequence[Dict[str, Any]], config: Dict[str, Any]) -> List[Dict[str, Any]]:
    use_logp = bool(get_nested(config, "selection.use_logp", True))
    use_reacc = bool(get_nested(config, "selection.use_reacc", True))
    min_reacc = get_nested(config, "selection.min_reacc", 0.0)
    min_score = get_nested(config, "selection.min_score", None)
    tau = compute_logp_clip_tau([row.get("avg_logp") for row in records], config)

    scored: List[Dict[str, Any]] = []
    for row in records:
        avg_logp = row.get("avg_logp")
        reacc = row.get("reacc")
        if use_logp and avg_logp is None:
            continue
        if use_reacc and reacc is None:
            continue
        if min_reacc is not None and reacc is not None and float(reacc) < float(min_reacc):
            continue

        reacc_component = float(reacc) if use_reacc else 1.0
        if use_logp:
            clipped_logp = max(float(avg_logp), float(tau)) if tau is not None else float(avg_logp)
            uncertainty = -clipped_logp
        else:
            clipped_logp = None
            uncertainty = 1.0
        score = reacc_component * uncertainty
        if min_score is not None and score < float(min_score):
            continue

        out = dict(row)
        out["logp_clip_tau"] = tau
        out["clipped_avg_logp"] = clipped_logp
        out["uncertainty"] = uncertainty
        out["score"] = score
        scored.append(out)

    scored.sort(
        key=lambda item: (
            float(item.get("score", float("-inf"))),
            float(item.get("reacc") if item.get("reacc") is not None else float("-inf")),
            -float(item.get("avg_logp") if item.get("avg_logp") is not None else 0.0),
            str(item.get("score_key", "")),
        ),
        reverse=True,
    )
    return scored


def selected_count(total: int, config: Dict[str, Any]) -> int:
    top_k = get_nested(config, "selection.top_k", None)
    if top_k is not None:
        return max(0, min(total, int(top_k)))
    keep_ratio = get_nested(config, "selection.keep_ratio", None)
    if keep_ratio is not None:
        return max(0, min(total, math.ceil(total * float(keep_ratio))))
    return total


def format_training_row(row: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    include_metadata = bool(get_nested(config, "output.include_metadata", True))
    out: Dict[str, Any] = {
        "prompt": row.get("prompt", ""),
        "context": row.get("context", ""),
        "chosen": row.get("chosen", ""),
        "rejected": row.get("rejected", ""),
        "meta": dict(row.get("meta") or {}),
    }
    if include_metadata:
        out["meta"]["isla"] = {
            "score_key": row.get("score_key"),
            "score": row.get("score"),
            "reacc": row.get("reacc"),
            "acc_before": row.get("acc_before"),
            "acc_after": row.get("acc_after"),
            "before_correct": row.get("before_correct"),
            "before_samples": row.get("before_samples"),
            "after_correct": row.get("after_correct"),
            "after_samples": row.get("after_samples"),
            "avg_logp": row.get("avg_logp"),
            "clipped_avg_logp": row.get("clipped_avg_logp"),
            "uncertainty": row.get("uncertainty"),
            "logp_clip_tau": row.get("logp_clip_tau"),
        }
    return out


def summarize_scores(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    def stats(key: str) -> Dict[str, Optional[float]]:
        vals = [float(row[key]) for row in rows if row.get(key) is not None]
        if not vals:
            return {"min": None, "max": None, "mean": None}
        return {"min": min(vals), "max": max(vals), "mean": sum(vals) / len(vals)}

    return {
        "score": stats("score"),
        "reacc": stats("reacc"),
        "avg_logp": stats("avg_logp"),
        "uncertainty": stats("uncertainty"),
    }


def write_selected_outputs(selected_rows: Sequence[Dict[str, Any]], all_scored_count: int, config: Dict[str, Any]) -> None:
    output_path = Path(require_nested(config, "output.selected_path"))
    metrics_path = Path(require_nested(config, "output.metrics_path"))
    formatted = [format_training_row(row, config) for row in selected_rows]
    write_jsonl(output_path, formatted)

    summary = {
        "input_triples_path": str(require_nested(config, "input.triples_path")),
        "score_cache_path": str(require_nested(config, "output.score_cache_path")),
        "selected_path": str(output_path),
        "all_scored_rows": all_scored_count,
        "selected_rows": len(selected_rows),
        "selection": get_nested(config, "selection", {}),
        "model_path": get_nested(config, "model.path", None),
        "score_stats_selected": summarize_scores(list(selected_rows)),
    }
    ensure_parent(metrics_path)
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Wrote %d selected rows to %s", len(selected_rows), output_path)
    LOGGER.info("Wrote metrics to %s", metrics_path)


def inspect_input(config: Dict[str, Any]) -> None:
    triples_path = Path(require_nested(config, "input.triples_path"))
    total = 0
    missing_counts: Dict[str, int] = {}
    problem_ids = set()
    for index, row in enumerate(iter_jsonl(triples_path)):
        total += 1
        for key in validate_triple_row(row, index):
            missing_counts[key] = missing_counts.get(key, 0) + 1
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        if meta.get("problem_id") is not None:
            problem_ids.add(str(meta.get("problem_id")))

    report = {
        "triples_path": str(triples_path),
        "triples_rows": total,
        "triples_problem_ids": len(problem_ids),
        "missing_required_fields": missing_counts,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def run_score(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    validate_shard_args(args.num_shards, args.shard_id)
    input_path = Path(require_nested(config, "input.triples_path"))
    cache_path = score_cache_path(config, args.num_shards, args.shard_id)
    ensure_parent(cache_path)

    existing: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists() and not args.force:
        for row in read_jsonl(cache_path):
            key = row.get("score_key")
            if key is not None:
                existing[str(key)] = row
        LOGGER.info("Loaded %d existing score rows from %s", len(existing), cache_path)

    mode = "w" if args.force else "a"
    model, tokenizer = load_model_and_tokenizer(config)
    started = time.time()
    written = 0
    skipped_existing = 0
    skipped_schema = 0

    with cache_path.open(mode, encoding="utf-8") as writer:
        for index, row in enumerate(tqdm(iter_jsonl(input_path), desc="Scoring triples")):
            if args.num_shards > 1 and index % args.num_shards != args.shard_id:
                continue
            key = row_key(row, index)
            if key in existing and not args.force:
                skipped_existing += 1
                continue
            missing = validate_triple_row(row, index)
            if missing:
                skipped_schema += 1
                LOGGER.warning("Skipping row %d key=%s missing=%s", index, key, missing)
                continue
            scored = score_one_row(row, index, model, tokenizer, config)
            append_jsonl(writer, scored)
            written += 1
            if args.limit is not None and written >= args.limit:
                break

    LOGGER.info(
        "Score stage done: wrote=%d skipped_existing=%d skipped_schema=%d elapsed=%.1fs cache=%s",
        written,
        skipped_existing,
        skipped_schema,
        time.time() - started,
        cache_path,
    )


def merge_shard_scores(config: Dict[str, Any], num_shards: int) -> None:
    base_path = score_cache_path(config)
    merged_by_key: Dict[str, Dict[str, Any]] = {}
    for shard_id in range(num_shards):
        path = shard_path(base_path, num_shards, shard_id)
        if not path.exists():
            LOGGER.warning("Shard score cache missing, skipping: %s", path)
            continue
        for row in iter_jsonl(path):
            key = str(row.get("score_key"))
            merged_by_key.setdefault(key, row)
    rows = list(merged_by_key.values())
    rows.sort(key=lambda row: str(row.get("score_key", "")))
    write_jsonl(base_path, rows)
    LOGGER.info("Merged %d score rows into %s", len(rows), base_path)


def run_select(config: Dict[str, Any]) -> None:
    cache_path = score_cache_path(config)
    records = read_jsonl(cache_path)
    if not records:
        raise FileNotFoundError(f"No score rows found in {cache_path}; run --stage score first")
    scored = add_scores(records, config)
    keep = selected_count(len(scored), config)
    selected = scored[:keep]
    LOGGER.info("Selected %d / %d usable scored rows", len(selected), len(scored))
    write_selected_outputs(selected, all_scored_count=len(scored), config=config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ISLA-style information-theoretic pruning for existing Step-DPO triples.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument(
        "--stage",
        choices=["inspect", "score", "merge", "select", "all"],
        default="all",
        help=(
            "inspect validates input only; score computes logp/ReAcc; merge combines shard caches; "
            "select writes final pruned data; all runs score and then select, using accelerate ranks as shards when launched distributed."
        ),
    )
    parser.add_argument("--num-shards", type=int, default=1, help="Total score shards.")
    parser.add_argument("--shard-id", type=int, default=None, help="Current score shard id.")
    parser.add_argument("--limit", type=int, default=None, help="Score at most this many new rows for smoke tests.")
    parser.add_argument("--force", action="store_true", help="Overwrite the current score cache instead of resuming it.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    config = load_yaml(Path(args.config))
    world_size, rank, local_rank = distributed_context()
    if world_size > 1:
        init_distributed_if_needed(world_size)
        if args.num_shards not in (1, world_size):
            raise ValueError(
                f"accelerate WORLD_SIZE={world_size}, but --num-shards={args.num_shards}. "
                "Omit --num-shards or set it equal to WORLD_SIZE."
            )
        if args.shard_id is not None and args.shard_id != rank:
            raise ValueError(
                f"accelerate RANK={rank}, but --shard-id={args.shard_id}. "
                "Omit --shard-id when using accelerate launch."
            )
        args.num_shards = world_size
        args.shard_id = rank
        configure_process_device(local_rank)

    seed = int(get_nested(config, "run.seed", 42))
    random.seed(seed + (args.shard_id or 0))
    torch.manual_seed(seed + (args.shard_id or 0))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if args.stage == "inspect":
        if is_rank0(rank):
            inspect_input(config)
        return
    if args.stage == "score":
        run_score(args, config)
        return
    if args.stage == "merge":
        if is_rank0(rank):
            merge_shard_scores(config, args.num_shards)
        return
    if args.stage == "select":
        if is_rank0(rank):
            run_select(config)
        return
    if args.stage == "all":
        if world_size > 1:
            run_score(args, config)
            distributed_barrier(world_size)
            if is_rank0(rank):
                merge_shard_scores(config, args.num_shards)
                run_select(config)
            distributed_barrier(world_size)
            return
        if args.num_shards != 1:
            raise ValueError("--stage all runs serial scoring; use --stage score per shard, then --stage merge/select.")
        if args.shard_id is not None:
            raise ValueError("--stage all does not accept --shard-id")
        run_score(args, config)
        run_select(config)
        return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted")
        sys.exit(130)
