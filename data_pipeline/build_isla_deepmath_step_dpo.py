#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency
    def tqdm(iterable: Iterable[Any], **_: Any) -> Iterable[Any]:
        return iterable

LOGGER = logging.getLogger("build_isla_deepmath_step_dpo")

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

@dataclass
class DeepMathExample:
    question_id: str
    question: str
    answer: str
    solution: str
    solution_column: str
    difficulty: Optional[float]
    topic: str

def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_nested(config: Dict[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = config
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur

def require_nested(config: Dict[str, Any], path: str) -> Any:
    value = get_nested(config, path, None)
    if value is None:
        raise KeyError(f"Missing required config key: {path}")
    return value

def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    ensure_parent(path)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def step_candidate_path(config: Dict[str, Any]) -> Path:
    return Path(require_nested(config, "cache.step_candidate_path"))

def shard_candidate_path(base_path: Path, num_shards: int, shard_index: int) -> Path:
    return base_path.with_name(
        f"{base_path.stem}.shard{shard_index:05d}-of-{num_shards:05d}{base_path.suffix}"
    )

def validate_shard_args(num_shards: int, shard_index: int) -> None:
    if num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard_index < num_shards")

def visible_cuda_devices() -> List[str]:
    env_value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env_value:
        devices = [item.strip() for item in env_value.split(",") if item.strip()]
        return [item for item in devices if item != "-1"]
    if torch.cuda.is_available():
        return [str(index) for index in range(torch.cuda.device_count())]
    return []

def load_deepmath_examples(config: Dict[str, Any]) -> List[DeepMathExample]:
    data_dir = Path(require_nested(config, "input.deepmath_data_dir"))
    question_col = get_nested(config, "input.question_column", "question")
    answer_col = get_nested(config, "input.answer_column", "final_answer")
    solution_cols = get_nested(
        config,
        "input.solution_columns",
        ["r1_solution_1", "r1_solution_2", "r1_solution_3"],
    )
    strategy = get_nested(config, "input.gold_solution_strategy", "shortest")
    seed = int(get_nested(config, "run.seed", 42))
    max_source_examples = get_nested(config, "input.max_source_examples", None)

    if strategy not in {"shortest", "longest", "random"}:
        raise ValueError(
            "input.gold_solution_strategy must be one of: shortest, longest, random"
        )

    parquet_files = sorted(data_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {data_dir}")

    examples: List[DeepMathExample] = []
    for shard_idx, parquet_file in enumerate(parquet_files):
        df = pd.read_parquet(parquet_file)
        for row_idx, row in df.iterrows():
            question = clean_text(row.get(question_col, ""))
            answer = clean_text(row.get(answer_col, ""))
            if not question or not answer:
                continue

            candidates: List[Tuple[str, str]] = []
            for col in solution_cols:
                value = clean_text(row.get(col, ""))
                if value:
                    candidates.append((col, value))
            if not candidates:
                continue

            if strategy == "shortest":
                solution_col, solution = min(candidates, key=lambda item: len(item[1]))
            elif strategy == "longest":
                solution_col, solution = max(candidates, key=lambda item: len(item[1]))
            else:
                rng = random.Random(seed + shard_idx * 1_000_000 + int(row_idx))
                solution_col, solution = rng.choice(candidates)

            difficulty = row.get("difficulty", None)
            if pd.isna(difficulty):
                difficulty = None
            topic = clean_text(row.get("topic", ""))
            question_id = f"{parquet_file.stem}:{row_idx}"
            examples.append(
                DeepMathExample(
                    question_id=question_id,
                    question=question,
                    answer=answer,
                    solution=solution,
                    solution_column=solution_col,
                    difficulty=float(difficulty) if difficulty is not None else None,
                    topic=topic,
                )
            )
            if max_source_examples is not None and len(examples) >= int(max_source_examples):
                LOGGER.info("Reached input.max_source_examples=%s", max_source_examples)
                return examples
    return examples

def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()

def split_reasoning_steps(solution: str, config: Dict[str, Any]) -> List[str]:
    min_step_chars = int(get_nested(config, "step_splitter.min_step_chars", 20))
    max_steps = get_nested(config, "step_splitter.max_steps_per_solution", None)
    solution = clean_text(solution)
    if not solution:
        return []
    parts = [p.strip() for p in re.split(r"\n\s*\n+", solution) if p.strip()]
    if len(parts) <= 1:
        marker_pattern = (
            r"(?m)(?=^\s*(?:Step\s*\d+|"
            r"\d+\s*[.)]|"
            r"(?:First|Second|Third|Next|Then|Finally)[,:])\s+)"
        )
        parts = [p.strip() for p in re.split(marker_pattern, solution) if p.strip()]

    if len(parts) <= 1:
        lines = [line.strip() for line in solution.split("\n") if line.strip()]
        parts = lines if len(lines) > 1 else parts

    if len(parts) <= 1:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\\])", solution)
        parts = merge_short_parts([s.strip() for s in sentences if s.strip()], min_step_chars)

    parts = merge_short_parts(parts, min_step_chars)
    if max_steps is not None:
        parts = parts[: int(max_steps)]
    return parts

def merge_short_parts(parts: Sequence[str], min_chars: int) -> List[str]:
    merged: List[str] = []
    buffer = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if buffer:
            buffer = f"{buffer}\n\n{part}"
        else:
            buffer = part
        if len(buffer) >= min_chars:
            merged.append(buffer)
            buffer = ""
    if buffer:
        if merged:
            merged[-1] = f"{merged[-1]}\n\n{buffer}"
        else:
            merged.append(buffer)
    return merged

def format_steps(steps: Sequence[str]) -> str:
    return "\n\n".join(step.strip() for step in steps if step.strip()).strip()

def build_problem_prompt(question: str, config: Dict[str, Any]) -> str:
    prompt_name = require_nested(config, "prompt.name")
    if prompt_name not in PROMPT_TEMPLATES:
        supported = ", ".join(sorted(PROMPT_TEMPLATES))
        raise ValueError(f"Unsupported prompt.name={prompt_name!r}. Supported: {supported}")
    template = PROMPT_TEMPLATES[prompt_name]
    return template.format(instruction=question)

def build_context_prompt(question: str, prefix_steps: Sequence[str], config: Dict[str, Any]) -> str:
    prompt = build_problem_prompt(question, config)
    prefix = format_steps(prefix_steps)
    if prefix:
        prompt = prompt + prefix + "\n\n"
    return prompt

def build_next_step_prompt(question: str, prefix_steps: Sequence[str], config: Dict[str, Any]) -> str:
    prompt = build_context_prompt(question, prefix_steps, config)
    instruction = get_nested(config, "prompt.next_step_instruction", "What is the next step?")
    if instruction:
        prompt += instruction.strip() + "\n"
    return prompt

def load_model_and_tokenizer(config: Dict[str, Any]) -> Tuple[Any, Any]:
    model_path = require_nested(config, "model.selection_model_path")
    trust_remote_code = bool(get_nested(config, "model.trust_remote_code", True))
    torch_dtype_name = get_nested(config, "model.torch_dtype", "bfloat16")
    device_map = get_nested(config, "model.device_map", "auto")

    if torch_dtype_name == "auto":
        torch_dtype = "auto"
    else:
        torch_dtype = getattr(torch, torch_dtype_name)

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
    """Generate texts with adaptive OOM fallback.

    `generation.batch_size` is an optimistic upper bound. Some DeepMath examples
    produce much longer prefixes than others, so a fixed batch that works for most
    examples can still OOM on a long-prefix batch. On CUDA OOM, this function
    halves the current micro-batch and retries instead of killing the shard.
    """
    if not prompts:
        return []

    outputs_text: List[str] = []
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
                inputs = {k: v.to(device) for k, v in inputs.items()}
                input_len = int(inputs["input_ids"].shape[-1])

                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                    "num_return_sequences": 1,
                    "do_sample": do_sample,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = top_p

                outputs = model.generate(**inputs, **gen_kwargs)
                outputs_text.extend(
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
                    LOGGER.exception(
                        "CUDA OOM even with micro-batch size 1. "
                        "prompt_tokens≈%s, max_new_tokens=%s. "
                        "Consider lowering max_new_tokens or truncating/skipping very long solutions.",
                        (len(tokenizer(prompt_batch[0], add_special_tokens=False).input_ids)
                         if prompt_batch else None),
                        max_new_tokens,
                    )
                    raise

                new_batch_size = max(1, current_batch_size // 2)
                LOGGER.warning(
                    "CUDA OOM in generate_batch_texts: start=%d, batch_size=%d, "
                    "max_new_tokens=%d. Retrying with micro-batch size %d.",
                    start,
                    current_batch_size,
                    max_new_tokens,
                    new_batch_size,
                )
                current_batch_size = new_batch_size
                batch_size = min(batch_size, current_batch_size)

        start += current_batch_size

    return outputs_text

@torch.inference_mode()
def generate_texts(
    model: Any,
    tokenizer: Any,
    prompt: str,
    num_sequences: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    batch_size: int = 1,
) -> List[str]:
    return generate_batch_texts(
        model=model,
        tokenizer=tokenizer,
        prompts=[prompt] * num_sequences,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=do_sample,
        batch_size=batch_size,
    )

def generation_batch_size(config: Dict[str, Any], section_config: Optional[Dict[str, Any]] = None) -> int:
    if section_config and section_config.get("batch_size") is not None:
        return max(1, int(section_config["batch_size"]))
    return max(1, int(get_nested(config, "generation.batch_size", 1)))

def generate_rejected_step(
    model: Any,
    tokenizer: Any,
    example: DeepMathExample,
    prefix: Sequence[str],
    chosen: str,
    config: Dict[str, Any],
) -> str:
    gen_cfg = get_nested(config, "generation.rejected_step", {})
    attempts = int(gen_cfg.get("max_attempts", 2))
    skip_same = bool(gen_cfg.get("skip_same_as_chosen", True))
    prompt = build_next_step_prompt(example.question, prefix, config)
    for _ in range(attempts):
        texts = generate_texts(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            num_sequences=1,
            max_new_tokens=int(gen_cfg.get("max_new_tokens", 256)),
            temperature=float(gen_cfg.get("temperature", 0.7)),
            top_p=float(gen_cfg.get("top_p", 0.95)),
            do_sample=bool(gen_cfg.get("do_sample", True)),
            batch_size=generation_batch_size(config, gen_cfg),
        )
        pieces = split_reasoning_steps(texts[0], config)
        rejected = pieces[0].strip() if pieces else texts[0].strip()
        if rejected and (not skip_same or normalize_answer(rejected) != normalize_answer(chosen)):
            return rejected
    return ""

def generate_rejected_steps_batch(
    model: Any,
    tokenizer: Any,
    example: DeepMathExample,
    steps: Sequence[str],
    step_indices: Sequence[int],
    config: Dict[str, Any],
) -> Dict[int, str]:
    gen_cfg = get_nested(config, "generation.rejected_step", {})
    attempts = int(gen_cfg.get("max_attempts", 2))
    skip_same = bool(gen_cfg.get("skip_same_as_chosen", True))
    batch_size = generation_batch_size(config, gen_cfg)

    results: Dict[int, str] = {}
    remaining = list(step_indices)
    for _ in range(attempts):
        if not remaining:
            break
        prompts = [
            build_next_step_prompt(example.question, steps[:step_index], config)
            for step_index in remaining
        ]
        texts = generate_batch_texts(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=int(gen_cfg.get("max_new_tokens", 256)),
            temperature=float(gen_cfg.get("temperature", 0.7)),
            top_p=float(gen_cfg.get("top_p", 0.95)),
            do_sample=bool(gen_cfg.get("do_sample", True)),
            batch_size=batch_size,
        )

        retry: List[int] = []
        for step_index, text in zip(remaining, texts):
            pieces = split_reasoning_steps(text, config)
            rejected = pieces[0].strip() if pieces else text.strip()
            chosen = steps[step_index]
            if rejected and (not skip_same or normalize_answer(rejected) != normalize_answer(chosen)):
                results[step_index] = rejected
            else:
                retry.append(step_index)
        remaining = retry
    return results

@torch.inference_mode()
def average_logprob(model: Any, tokenizer: Any, prompt: str, completion: str) -> Optional[float]:
    full_text = prompt + completion
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    full = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)
    if full["input_ids"].shape[-1] <= len(prompt_ids):
        return None

    device = model_input_device(model)
    full = {k: v.to(device) for k, v in full.items()}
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

def extract_boxed_answer(text: str) -> str:
    text = clean_text(text)
    marker = r"\boxed{"
    starts = [m.start() for m in re.finditer(re.escape(marker), text)]
    if starts:
        start = starts[-1] + len(marker)
        depth = 1
        chars: List[str] = []
        for ch in text[start:]:
            if ch == "{":
                depth += 1
                chars.append(ch)
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return "".join(chars).strip()
                chars.append(ch)
            else:
                chars.append(ch)

    patterns = [
        r"(?:final answer|answer is|answer:)\s*([^\n.]+)",
        r"=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?)\s*$",
        r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?)\s*$",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""

def normalize_answer(answer: Any) -> str:
    value = clean_text(answer)
    value = extract_boxed_answer(value) or value
    replacements = {
        "\\left": "",
        "\\right": "",
        "\\,": "",
        "\\!": "",
        "\\ ": "",
        "$": "",
        "{": "",
        "}": "",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    value = re.sub(r"\\(?:text|mathrm)\s*", "", value)
    value = re.sub(r"\s+", "", value)
    value = value.strip(".,;:")
    return value.lower()

def numeric_value(answer: str) -> Optional[float]:
    text = normalize_answer(answer)
    frac = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)/([+-]?\d+(?:\.\d+)?)", text)
    try:
        if frac:
            denom = float(frac.group(2))
            if denom == 0:
                return None
            return float(frac.group(1)) / denom
        return float(text)
    except ValueError:
        return None

def answers_match(prediction: str, gold: str) -> bool:
    pred_norm = normalize_answer(prediction)
    gold_norm = normalize_answer(gold)
    if not pred_norm or not gold_norm:
        return False
    if pred_norm == gold_norm:
        return True
    pred_num = numeric_value(pred_norm)
    gold_num = numeric_value(gold_norm)
    if pred_num is not None and gold_num is not None:
        return abs(pred_num - gold_num) <= 1e-6 * max(1.0, abs(gold_num))
    return False

def estimate_accuracy(
    model: Any,
    tokenizer: Any,
    prompt: str,
    gold_answer: str,
    gen_cfg: Dict[str, Any],
    batch_size: int = 1,
) -> float:
    num_samples = int(gen_cfg.get("num_samples", 8))
    texts = generate_texts(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        num_sequences=num_samples,
        max_new_tokens=int(gen_cfg.get("max_new_tokens", 768)),
        temperature=float(gen_cfg.get("temperature", 0.7)),
        top_p=float(gen_cfg.get("top_p", 0.95)),
        do_sample=bool(gen_cfg.get("do_sample", True)),
        batch_size=batch_size,
    )
    correct = sum(1 for text in texts if answers_match(text, gold_answer))
    return correct / max(num_samples, 1)

def estimate_accuracies(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    gold_answers: Sequence[str],
    gen_cfg: Dict[str, Any],
    batch_size: int,
) -> List[float]:
    if len(prompts) != len(gold_answers):
        raise ValueError("prompts and gold_answers must have the same length")
    if not prompts:
        return []

    num_samples = int(gen_cfg.get("num_samples", 8))
    expanded_prompts: List[str] = []
    owners: List[int] = []
    for idx, prompt in enumerate(prompts):
        expanded_prompts.extend([prompt] * num_samples)
        owners.extend([idx] * num_samples)

    texts = generate_batch_texts(
        model=model,
        tokenizer=tokenizer,
        prompts=expanded_prompts,
        max_new_tokens=int(gen_cfg.get("max_new_tokens", 768)),
        temperature=float(gen_cfg.get("temperature", 0.7)),
        top_p=float(gen_cfg.get("top_p", 0.95)),
        do_sample=bool(gen_cfg.get("do_sample", True)),
        batch_size=batch_size,
    )

    correct_counts = [0 for _ in prompts]
    for owner, text in zip(owners, texts):
        if answers_match(text, gold_answers[owner]):
            correct_counts[owner] += 1
    return [count / max(num_samples, 1) for count in correct_counts]

def hard_filter_examples(
    examples: Sequence[DeepMathExample],
    model: Any,
    tokenizer: Any,
    config: Dict[str, Any],
    allow_generation: bool = True,
) -> List[DeepMathExample]:
    filter_cfg = get_nested(config, "question_filter", {})
    if not bool(filter_cfg.get("enabled", True)):
        return list(examples)

    cache_path = Path(require_nested(config, "cache.hard_filter_path"))
    cached_rows = read_jsonl(cache_path)
    cached = {row["question_id"]: row for row in cached_rows}

    keep_if_num_correct_lte = int(filter_cfg.get("keep_if_num_correct_lte", 0))
    max_kept_questions = filter_cfg.get("max_kept_questions", None)
    kept: List[DeepMathExample] = []
    missing_cache = 0
    pending: List[DeepMathExample] = []
    hard_filter_batch_size = generation_batch_size(config, filter_cfg)

    def flush_pending() -> None:
        nonlocal pending, kept
        if not pending:
            return

        num_samples = int(filter_cfg.get("num_samples", 8))
        prompts: List[str] = []
        owners: List[int] = []
        for idx, pending_example in enumerate(pending):
            prompt = build_problem_prompt(pending_example.question, config)
            prompts.extend([prompt] * num_samples)
            owners.extend([idx] * num_samples)

        texts = generate_batch_texts(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=int(filter_cfg.get("max_new_tokens", 1024)),
            temperature=float(filter_cfg.get("temperature", 0.7)),
            top_p=float(filter_cfg.get("top_p", 0.95)),
            do_sample=bool(filter_cfg.get("do_sample", True)),
            batch_size=hard_filter_batch_size,
        )

        correct_counts = [0 for _ in pending]
        for owner, text in zip(owners, texts):
            if answers_match(text, pending[owner].answer):
                correct_counts[owner] += 1

        for pending_example, num_correct in zip(pending, correct_counts):
            row = {
                "question_id": pending_example.question_id,
                "num_samples": num_samples,
                "num_correct": num_correct,
                "kept": num_correct <= keep_if_num_correct_lte,
            }
            cached[pending_example.question_id] = row
            append_jsonl(cache_path, row)
            if bool(row.get("kept", False)):
                if max_kept_questions is None or len(kept) < int(max_kept_questions):
                    kept.append(pending_example)

        pending = []

    for example in tqdm(examples, desc="Hard question filtering"):
        if max_kept_questions is not None and len(kept) >= int(max_kept_questions):
            break
        row = cached.get(example.question_id)
        if row is None:
            if not allow_generation:
                missing_cache += 1
                continue
            pending.append(example)
            if len(pending) >= hard_filter_batch_size:
                flush_pending()
            continue

        if bool(row.get("kept", False)):
            kept.append(example)
            if max_kept_questions is not None and len(kept) >= int(max_kept_questions):
                break

    if pending and (max_kept_questions is None or len(kept) < int(max_kept_questions)):
        flush_pending()

    if missing_cache and not allow_generation:
        LOGGER.warning(
            "Skipped %d examples without hard-filter cache rows. This is expected "
            "when max_kept_questions stopped the hard-filter stage early; otherwise "
            "run --stage hard_filter first.",
            missing_cache,
        )

    LOGGER.info("Hard filtering kept %d / %d examples", len(kept), len(examples))
    return kept

def build_step_records(
    examples: Sequence[DeepMathExample],
    model: Any,
    tokenizer: Any,
    config: Dict[str, Any],
    candidate_path: Optional[Path] = None,
    skip_candidate_paths: Optional[Sequence[Path]] = None,
) -> List[Dict[str, Any]]:
    if candidate_path is None:
        candidate_path = step_candidate_path(config)
    existing_rows = read_jsonl(candidate_path)
    existing = {row["step_key"]: row for row in existing_rows}
    for skip_path in skip_candidate_paths or []:
        if skip_path == candidate_path:
            continue
        for row in read_jsonl(skip_path):
            existing.setdefault(row["step_key"], row)
    records: List[Dict[str, Any]] = list(existing_rows)

    use_logp = bool(get_nested(config, "selection.use_logp", True))
    use_reacc = bool(get_nested(config, "selection.use_reacc", True))
    reacc_cfg = get_nested(config, "generation.reacc", {})
    reacc_batch_size = generation_batch_size(config, reacc_cfg)

    for example in tqdm(examples, desc="Building step candidates"):
        steps = split_reasoning_steps(example.solution, config)
        if len(steps) < int(get_nested(config, "step_splitter.min_steps_per_solution", 2)):
            continue

        pending_indices = [
            step_index
            for step_index in range(len(steps))
            if f"{example.question_id}:{step_index}" not in existing
        ]
        if not pending_indices:
            continue

        rejected_by_index = generate_rejected_steps_batch(
            model=model,
            tokenizer=tokenizer,
            example=example,
            steps=steps,
            step_indices=pending_indices,
            config=config,
        )

        pending_items: List[Dict[str, Any]] = []
        for step_index in pending_indices:
            step_key = f"{example.question_id}:{step_index}"
            rejected = rejected_by_index.get(step_index, "")
            if not rejected:
                continue
            chosen = steps[step_index]
            prefix_steps = steps[:step_index]
            prefix_text = format_steps(prefix_steps)
            output_prefix = f"{prefix_text}\n\n" if prefix_text else ""
            context_prompt = build_context_prompt(example.question, prefix_steps, config)

            avg_logp: Optional[float] = None
            if use_logp:
                avg_logp = average_logprob(model, tokenizer, context_prompt, chosen)

            full_chosen = format_steps(steps[step_index:])
            pending_items.append({
                "step_key": step_key,
                "dataset": get_nested(config, "output.dataset_name", "DeepMath-103K"),
                "prompt": example.question,
                "initial_reason_steps": output_prefix,
                "chosen": chosen,
                "rejected": rejected,
                "full_chosen": full_chosen,
                "full_rejected": rejected,
                "answer": example.answer,
                "question_id": example.question_id,
                "step_index": step_index,
                "num_steps": len(steps),
                "solution_column": example.solution_column,
                "difficulty": example.difficulty,
                "topic": example.topic,
                "avg_logp": avg_logp,
                "acc_before": None,
                "acc_after": None,
                "reacc": None,
                "_before_prompt": build_context_prompt(example.question, prefix_steps, config),
                "_after_prompt": build_context_prompt(example.question, steps[: step_index + 1], config),
            })

        if use_reacc and pending_items:
            before_prompts = [item["_before_prompt"] for item in pending_items]
            after_prompts = [item["_after_prompt"] for item in pending_items]
            answers = [example.answer for _ in pending_items]
            acc_before_values = estimate_accuracies(
                model=model,
                tokenizer=tokenizer,
                prompts=before_prompts,
                gold_answers=answers,
                gen_cfg=reacc_cfg,
                batch_size=reacc_batch_size,
            )
            acc_after_values = estimate_accuracies(
                model=model,
                tokenizer=tokenizer,
                prompts=after_prompts,
                gold_answers=answers,
                gen_cfg=reacc_cfg,
                batch_size=reacc_batch_size,
            )
            for item, acc_before, acc_after in zip(pending_items, acc_before_values, acc_after_values):
                item["acc_before"] = acc_before
                item["acc_after"] = acc_after
                item["reacc"] = acc_after - acc_before

        for row in pending_items:
            row.pop("_before_prompt", None)
            row.pop("_after_prompt", None)
            append_jsonl(candidate_path, row)
            records.append(row)
            existing[row["step_key"]] = row

    LOGGER.info("Prepared %d step candidate rows", len(records))
    return records

def merge_shard_candidate_caches(config: Dict[str, Any], num_shards: int) -> List[Dict[str, Any]]:
    base_path = step_candidate_path(config)
    source_paths = [base_path] + [
        shard_candidate_path(base_path, num_shards, shard_index)
        for shard_index in range(num_shards)
    ]

    merged_by_key: Dict[str, Dict[str, Any]] = {}
    for path in source_paths:
        if not path.exists():
            LOGGER.warning("Candidate cache not found, skipping: %s", path)
            continue
        rows = read_jsonl(path)
        LOGGER.info("Read %d rows from %s", len(rows), path)
        for row in rows:
            key = row.get("step_key")
            if key is None:
                continue
            merged_by_key.setdefault(key, row)

    rows = list(merged_by_key.values())
    rows.sort(key=lambda row: (str(row.get("question_id", "")), int(row.get("step_index", 0))))
    ensure_parent(base_path)
    tmp_path = base_path.with_name(base_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, base_path)
    LOGGER.info("Merged %d unique candidate rows into %s", len(rows), base_path)
    return rows

def run_auto_multi_gpu(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    devices = visible_cuda_devices()
    if args.num_shards > 1:
        num_workers = args.num_shards
    else:
        num_workers = len(devices)

    if num_workers <= 1:
        LOGGER.info("Only one visible GPU/device; falling back to serial --stage all.")
        run_serial_all(args, config)
        return

    if not devices:
        devices = [str(index) for index in range(num_workers)]
    if num_workers > len(devices):
        raise ValueError(
            f"Requested {num_workers} shards but only {len(devices)} visible CUDA devices: {devices}"
        )

    examples = load_deepmath_examples(config)
    LOGGER.info("Loaded %d DeepMath examples", len(examples))

    cached_hard_examples = hard_filter_examples(
        examples,
        model=None,
        tokenizer=None,
        config=config,
        allow_generation=False,
    )
    max_kept_questions = get_nested(config, "question_filter.max_kept_questions", None)
    enough_cached = (
        max_kept_questions is not None
        and len(cached_hard_examples) >= int(max_kept_questions)
    )
    if not enough_cached:
        LOGGER.info("Hard-filter cache is not complete enough; building it before shard workers.")
        model, tokenizer = load_model_and_tokenizer(config)
        hard_filter_examples(examples, model, tokenizer, config, allow_generation=True)
        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        LOGGER.info("Reusing existing hard-filter cache with %d kept examples.", len(cached_hard_examples))

    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    config_path = Path(args.config).resolve()
    processes: List[Tuple[int, str, subprocess.Popen[Any], Any, Path]] = []

    for shard_index in range(num_workers):
        device = devices[shard_index]
        log_path = logs_dir / f"isla_auto_shard{shard_index}.log"
        cmd = [
            sys.executable,
            "-u",
            str(script_path),
            "--config",
            str(config_path),
            "--stage",
            "build_candidates",
            "--num-shards",
            str(num_workers),
            "--shard-index",
            str(shard_index),
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = device
        env["PYTHONUNBUFFERED"] = "1"
        log_file = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(Path.cwd()),
        )
        processes.append((shard_index, device, process, log_file, log_path))
        LOGGER.info(
            "Started shard %d/%d on CUDA_VISIBLE_DEVICES=%s, log=%s",
            shard_index,
            num_workers,
            device,
            log_path,
        )

    failed: List[Tuple[int, int, Path]] = []
    try:
        for shard_index, device, process, log_file, log_path in processes:
            return_code = process.wait()
            log_file.close()
            if return_code != 0:
                failed.append((shard_index, return_code, log_path))
            LOGGER.info(
                "Shard %d on device %s finished with return code %s",
                shard_index,
                device,
                return_code,
            )
    finally:
        for _, _, process, log_file, _ in processes:
            if process.poll() is None:
                process.terminate()
            if not log_file.closed:
                log_file.close()

    if failed:
        details = "; ".join(
            f"shard {shard_index} rc={return_code} log={log_path}"
            for shard_index, return_code, log_path in failed
        )
        raise RuntimeError(f"One or more shard workers failed: {details}")

    records = merge_shard_candidate_caches(config, num_workers)
    selected = score_and_select(records, config)
    write_outputs(selected, config)

def compute_logp_clip_tau(logps: Sequence[float], config: Dict[str, Any]) -> Optional[float]:
    values = sorted(v for v in logps if v is not None and math.isfinite(v))
    if len(values) < 3:
        return min(values) if values else None
    clip_cfg = get_nested(config, "selection.logp_clip", {})
    if not bool(clip_cfg.get("enabled", True)):
        return min(values)

    multiplier = float(clip_cfg.get("cdf_slope_multiplier", 5.0))
    eps = 1e-12
    slopes: List[Tuple[int, float]] = []
    n = len(values)
    for i in range(1, n):
        dx = max(values[i] - values[i - 1], eps)
        slopes.append((i, 1.0 / (n * dx)))
    slope_values = sorted(s for _, s in slopes)
    median_slope = slope_values[len(slope_values) // 2]
    for idx, slope in slopes:
        if slope > multiplier * median_slope:
            return values[idx]

    lower_quantile = float(clip_cfg.get("fallback_lower_quantile", 0.01))
    q_index = max(0, min(n - 1, int(lower_quantile * (n - 1))))
    return values[q_index]

def score_and_select(records: Sequence[Dict[str, Any]], config: Dict[str, Any]) -> List[Dict[str, Any]]:
    use_reacc = bool(get_nested(config, "selection.use_reacc", True))
    use_logp = bool(get_nested(config, "selection.use_logp", True))
    top_k = get_nested(config, "selection.top_k", 6000)
    min_reacc = get_nested(config, "selection.min_reacc", None)

    if not use_reacc and not use_logp:
        scored = [dict(row, score=0.0) for row in records]
        return scored if top_k is None else scored[: int(top_k)]

    tau = compute_logp_clip_tau(
        [row.get("avg_logp") for row in records if row.get("avg_logp") is not None],
        config,
    )

    scored: List[Dict[str, Any]] = []
    for row in records:
        reacc = row.get("reacc")
        logp = row.get("avg_logp")

        if use_reacc and reacc is None:
            continue
        if use_logp and logp is None:
            continue
        if min_reacc is not None and reacc is not None and reacc < float(min_reacc):
            continue

        if use_reacc:
            reacc_component = float(reacc)
        else:
            reacc_component = 1.0

        if use_logp:
            clipped_logp = max(float(logp), float(tau)) if tau is not None else float(logp)
            uncertainty_component = -clipped_logp
        else:
            uncertainty_component = 1.0

        score = reacc_component * uncertainty_component
        scored.append(dict(row, score=score, logp_clip_tau=tau))

    scored.sort(key=lambda row: row["score"], reverse=True)
    if top_k is not None:
        scored = scored[: int(top_k)]
    LOGGER.info("Selected %d / %d rows", len(scored), len(records))
    return scored

def strip_internal_fields(row: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    include_metadata = bool(get_nested(config, "output.include_metadata", True))
    output = {
        "dataset": row["dataset"],
        "prompt": row["prompt"],
        "initial_reason_steps": row["initial_reason_steps"],
        "chosen": row["chosen"],
        "rejected": row["rejected"],
        "full_chosen": row["full_chosen"],
        "full_rejected": row["full_rejected"],
        "answer": row["answer"],
    }
    if include_metadata:
        for key in [
            "question_id",
            "step_index",
            "num_steps",
            "solution_column",
            "difficulty",
            "topic",
            "avg_logp",
            "acc_before",
            "acc_after",
            "reacc",
            "score",
            "logp_clip_tau",
        ]:
            output[key] = row.get(key)
    return output

def write_outputs(selected_rows: Sequence[Dict[str, Any]], config: Dict[str, Any]) -> None:
    output_path = Path(require_nested(config, "output.data_path"))
    ensure_parent(output_path)
    rows = [strip_internal_fields(row, config) for row in selected_rows]
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    LOGGER.info("Wrote %d training rows to %s", len(rows), output_path)

    metrics_path = get_nested(config, "output.metrics_path", None)
    if metrics_path:
        path = Path(metrics_path)
        ensure_parent(path)
        summary = {
            "num_rows": len(rows),
            "use_reacc": get_nested(config, "selection.use_reacc", True),
            "use_logp": get_nested(config, "selection.use_logp", True),
            "top_k": get_nested(config, "selection.top_k", None),
            "gold_solution_strategy": get_nested(config, "input.gold_solution_strategy", None),
            "selection_model_path": get_nested(config, "model.selection_model_path", None),
        }
        if rows:
            scores = [row["score"] for row in rows if row.get("score") is not None]
            if scores:
                summary["score_min"] = min(scores)
                summary["score_max"] = max(scores)
                summary["score_mean"] = sum(scores) / len(scores)
        with path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        LOGGER.info("Wrote metrics to %s", path)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "hard_filter", "build_candidates", "merge_shards", "select"],
        help=(
            "all: hard filter, build candidates, then select; hard_filter: only build "
            "the hard-question cache; build_candidates: build candidate cache only; "
            "merge_shards: merge shard candidate caches; select: read candidate cache "
            "and write final data."
        ),
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Number of data shards for parallel build_candidates workers.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Current shard index for build_candidates. Must be in [0, num_shards).",
    )
    parser.add_argument(
        "--disable-auto-multi-gpu",
        action="store_true",
        help="Disable automatic multi-GPU sharding for the default --stage all run.",
    )
    return parser.parse_args()

def run_serial_all(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    examples = load_deepmath_examples(config)
    LOGGER.info("Loaded %d DeepMath examples", len(examples))
    model, tokenizer = load_model_and_tokenizer(config)
    hard_examples = hard_filter_examples(examples, model, tokenizer, config)
    records = build_step_records(hard_examples, model, tokenizer, config)
    selected = score_and_select(records, config)
    write_outputs(selected, config)

def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    config = load_yaml(Path(args.config))
    validate_shard_args(args.num_shards, args.shard_index)
    seed = int(get_nested(config, "run.seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    if args.stage == "all" and not args.disable_auto_multi_gpu:
        run_auto_multi_gpu(args, config)
        return

    if args.stage == "all" and args.num_shards != 1:
        raise ValueError("--stage all with --disable-auto-multi-gpu requires --num-shards 1.")

    if args.stage == "merge_shards":
        records = merge_shard_candidate_caches(config, args.num_shards)
        LOGGER.info("Merged cache is ready for --stage select: %d rows", len(records))
        return

    if args.stage == "select":
        records = read_jsonl(step_candidate_path(config))
        selected = score_and_select(records, config)
        write_outputs(selected, config)
        return

    examples = load_deepmath_examples(config)
    LOGGER.info("Loaded %d DeepMath examples", len(examples))
    model, tokenizer = load_model_and_tokenizer(config)
    allow_hard_filter_generation = args.stage == "hard_filter" or args.num_shards == 1
    hard_examples = hard_filter_examples(
        examples,
        model,
        tokenizer,
        config,
        allow_generation=allow_hard_filter_generation,
    )

    if args.stage == "hard_filter":
        LOGGER.info("Stopping after hard-filter cache build.")
        return

    candidate_path = step_candidate_path(config)
    if args.num_shards > 1:
        hard_examples = list(hard_examples)[args.shard_index :: args.num_shards]
        shard_path = shard_candidate_path(candidate_path, args.num_shards, args.shard_index)
        LOGGER.info(
            "Shard %d/%d building %d hard examples into %s",
            args.shard_index,
            args.num_shards,
            len(hard_examples),
            shard_path,
        )
        records = build_step_records(
            hard_examples,
            model,
            tokenizer,
            config,
            candidate_path=shard_path,
            skip_candidate_paths=[candidate_path],
        )
    else:
        records = build_step_records(hard_examples, model, tokenizer, config)

    if args.stage == "build_candidates":
        LOGGER.info("Stopping after candidate cache build.")
        return

    selected = score_and_select(records, config)
    write_outputs(selected, config)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted")
        sys.exit(130)
