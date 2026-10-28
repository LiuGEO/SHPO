#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
import yaml

DEEP_MATH_COLUMNS = [
    "question",
    "final_answer",
    "difficulty",
    "topic",
    "r1_solution_1",
    "r1_solution_2",
    "r1_solution_3",
]

QWEN2_BOXED_PROMPT = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n{instruction}\n"
    "Please reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
    "<|im_start|>assistant\n"
)

QWEN2_STEP_PROMPT = (
    "<|im_start|>system\n"
    "You are a helpful assistant. "
    "Write only one complete next reasoning step. "
    "Do not restate the problem, do not repeat previous steps, and do not solve the full problem."
    "<|im_end|>\n"
    "<|im_start|>user\n{instruction}\n\n"
    "What is the next step? Output only one complete reasoning step."
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
)

def read_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data

def cfg_get(config: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def open_jsonl(path: Path):
    ensure_dir(path.parent)
    return path.open("w", encoding="utf-8")

def write_jsonl(handle, item: Dict[str, Any]) -> None:
    handle.write(json.dumps(item, ensure_ascii=False) + "\n")

def shard_suffix(shard_id: Optional[int], num_shards: int) -> str:
    if shard_id is None:
        return ""
    return f".shard{shard_id:05d}-of-{num_shards:05d}"

def add_suffix_to_path(path: Path, suffix: str) -> Path:
    if not suffix:
        return path
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")

def output_path(output_dir: Path, filename: str, shard_id: Optional[int], num_shards: int) -> Path:
    return add_suffix_to_path(output_dir / filename, shard_suffix(shard_id, num_shards))

def validate_shard_args(shard_id: Optional[int], num_shards: int) -> None:
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if shard_id is None:
        return
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError(f"shard_id must be in [0, {num_shards}), got {shard_id}")

def split_gpu_ids(raw: Any) -> List[str]:
    if raw is None:
        return ["0", "1", "2", "3"]
    if isinstance(raw, str):
        return [item.strip() for item in raw.split(",") if item.strip()]
    if isinstance(raw, Sequence):
        return [str(item) for item in raw]
    raise TypeError(f"Unsupported gpu_ids value: {raw!r}")

def clean_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def choose_gold_solution(row: Dict[str, Any], fields: Sequence[str], strategy: str) -> Tuple[str, str]:
    nonempty: List[Tuple[str, str]] = []
    for field in fields:
        value = clean_text(row.get(field))
        if value:
            nonempty.append((field, value))
    if not nonempty:
        return "", ""
    if strategy == "longest":
        return max(nonempty, key=lambda item: len(item[1]))
    if strategy == "random":
        return random.choice(nonempty)
    return nonempty[0]

def iter_deepmath_rows(
    data_dir: Path,
    batch_size: int,
    max_examples: Optional[int],
    shard_id: Optional[int] = None,
    num_shards: int = 1,
) -> Iterator[Tuple[int, Dict[str, Any]]]:
    import pyarrow.dataset as ds
    validate_shard_args(shard_id, num_shards)
    dataset = ds.dataset(str(data_dir), format="parquet")
    scanner = dataset.scanner(columns=DEEP_MATH_COLUMNS, batch_size=batch_size)
    seen = 0
    for batch in scanner.to_batches():
        for row in batch.to_pylist():
            if max_examples is not None and seen >= max_examples:
                return
            if shard_id is None or seen % num_shards == shard_id:
                yield seen, row
            seen += 1

def render_screen_prompt(question: str, prompt_name: str) -> str:
    if prompt_name != "qwen2-boxed":
        raise ValueError(f"Unsupported prompt template: {prompt_name}")
    return QWEN2_BOXED_PROMPT.format(instruction=question)

def render_step_prompt(question: str, previous_steps: Sequence[str]) -> Tuple[str, str]:
    """
    Build a Qwen2-style prompt for rejected-step generation.

    For the first step:
        context = ""

    For later steps:
        context = "Step 1: ...\n\nStep 2: ..."

    The prompt intentionally avoids labels such as "Problem:" or "Previous steps:"
    because the model may copy those labels into rejected outputs.
    """
    question = clean_text(question)

    cleaned_previous = [clean_text(step) for step in previous_steps if clean_text(step)]
    if cleaned_previous:
        context = "\n\n".join(
            f"Step {idx + 1}: {step}"
            for idx, step in enumerate(cleaned_previous)
        )
        instruction = (
            f"{question}\n\n"
            f"{context}\n\n"
            "Continue from the last written step. "
            "Do not restart the solution. "
            "Do not restate the problem or copy any previous step."
        )
    else:
        context = ""
        instruction = (
            f"{question}\n\n"
            "Start the solution directly. "
            "Do not restate the problem."
        )

    prompt = QWEN2_STEP_PROMPT.format(instruction=instruction)
    return prompt, context

def find_boxed_spans(text: str) -> List[str]:
    spans: List[str] = []
    token = "\\boxed"
    start = 0
    while True:
        pos = text.find(token, start)
        if pos < 0:
            break
        brace = text.find("{", pos + len(token))
        if brace < 0:
            start = pos + len(token)
            continue
        depth = 0
        for idx in range(brace, len(text)):
            char = text[idx]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    spans.append(text[brace + 1 : idx])
                    start = idx + 1
                    break
        else:
            break
    return spans

def extract_answer(text: str) -> str:
    text = clean_text(text)
    if not text:
        return ""
    boxed = find_boxed_spans(text)
    if boxed:
        return boxed[-1].strip()

    patterns = [
        r"(?:final answer|answer is|therefore|thus)\s*[:：]?\s*(.+)$",
        r"=+\s*([^\n]+)$",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            candidate = match.group(1).strip()
            candidate = candidate.split("\n")[-1].strip()
            if candidate:
                return candidate

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def strip_outer_braces(text: str) -> str:
    text = text.strip()
    changed = True
    while changed and len(text) >= 2 and text[0] == "{" and text[-1] == "}":
        changed = False
        depth = 0
        balanced_outer = True
        for idx, char in enumerate(text):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0 and idx != len(text) - 1:
                    balanced_outer = False
                    break
        if balanced_outer:
            text = text[1:-1].strip()
            changed = True
    return text


def normalize_answer(answer: str) -> str:
    text = clean_text(answer).lower()
    boxed = find_boxed_spans(text)
    if boxed:
        text = boxed[-1]
    text = re.sub(r"\\(?:left|right|,|;|!|mathrm|text|operatorname)", "", text)
    text = text.replace("$", "")
    text = text.replace("\\%", "%")
    text = text.replace("\\cdot", "*")
    text = text.replace("\\times", "*")
    text = text.replace("\\dfrac", "\\frac")
    text = re.sub(r"\\boxed\s*", "", text)
    text = re.sub(r"\\\(|\\\)|\\\[|\\\]", "", text)
    text = re.sub(r"(?i)^(the\s+)?(final\s+)?answer\s+(is|=)\s*", "", text)
    text = strip_outer_braces(text)
    text = text.strip().rstrip(".。")
    text = re.sub(r"\s+", "", text)
    text = text.replace(",", "")
    return text


def numeric_match(a: str, b: str) -> bool:
    def to_float(value: str) -> Optional[float]:
        value = normalize_answer(value)
        value = value.replace("\\pi", str(math.pi))
        value = value.replace("^", "**")
        if not re.fullmatch(r"[-+*/().0-9eE]+", value):
            return None
        try:
            return float(eval(value, {"__builtins__": {}}, {}))
        except Exception:
            return None

    av = to_float(a)
    bv = to_float(b)
    if av is None or bv is None:
        return False
    return math.isclose(av, bv, rel_tol=1e-6, abs_tol=1e-8)


def answers_match(predicted: str, gold: str) -> bool:
    pred_norm = normalize_answer(predicted)
    gold_norm = normalize_answer(gold)
    if not pred_norm or not gold_norm:
        return False
    if pred_norm == gold_norm:
        return True
    return numeric_match(predicted, gold)


def create_llm(config: Dict[str, Any]):
    from vllm import LLM

    model_cfg = cfg_get(config, "model", {})
    kwargs: Dict[str, Any] = {
        "model": model_cfg["path"],
        "trust_remote_code": bool(model_cfg.get("trust_remote_code", True)),
        "tensor_parallel_size": int(model_cfg.get("tensor_parallel_size", 1)),
        "gpu_memory_utilization": float(model_cfg.get("gpu_memory_utilization", 0.9)),
        "dtype": model_cfg.get("dtype", "auto"),
    }
    if model_cfg.get("max_model_len") is not None:
        kwargs["max_model_len"] = int(model_cfg["max_model_len"])
    if model_cfg.get("enforce_eager") is not None:
        kwargs["enforce_eager"] = bool(model_cfg["enforce_eager"])
    return LLM(**kwargs)


def make_sampling_params(section: Dict[str, Any]):
    from vllm import SamplingParams

    kwargs: Dict[str, Any] = {
        "temperature": float(section.get("temperature", 0.7)),
        "top_p": float(section.get("top_p", 0.95)),
        "max_tokens": int(section.get("max_tokens", 512)),
    }
    if section.get("n") is not None:
        kwargs["n"] = int(section["n"])
    if section.get("stop"):
        kwargs["stop"] = list(section["stop"])
    if section.get("seed") is not None:
        kwargs["seed"] = int(section["seed"])
    return SamplingParams(**kwargs)


def generate_texts(llm, prompts: Sequence[str], sampling_params) -> List[List[str]]:
    outputs = llm.generate(list(prompts), sampling_params, use_tqdm=False)
    by_prompt: List[List[str]] = []
    for output in outputs:
        by_prompt.append([item.text.strip() for item in output.outputs])
    return by_prompt


def has_balanced_latex(text: str) -> bool:
    """
    Lightweight balance checks for common LaTeX delimiters.
    """
    text = clean_text(text)
    if text.count("\\[") != text.count("\\]"):
        return False
    if text.count("\\(") != text.count("\\)"):
        return False
    if text.count("{") != text.count("}"):
        return False
    return True


def ends_like_incomplete_fragment(text: str) -> bool:
    """
    Whether a fragment looks syntactically incomplete.

    This is used to avoid creating chosen/context steps such as:
    - "obtained by"
    - "But"
    - "using a substitution."
    - "Hmm,"
    """
    t = clean_text(text)
    if not t:
        return True

    lower = t.lower().strip()
    weak_endings = (
        " by", " with", " to", " into", " from", " of", " for",
        " and", " or", " but", " because", " since", " so", " then",
        " where", " which", " that", " as", " if", " when",
        " is", " are", " was", " were", " be", " becomes", " become",
        " gives", " equals", " using", " replacing", " obtained by",
        " let's", " let me", " first,", " hmm,", " but",
    )
    if lower.endswith(weak_endings):
        return True

    if lower.endswith((",", ";", "-", "–", "—", "+", "=", "\\", "/", "(")):
        return True

    if not has_balanced_latex(t):
        return True

    return False


def split_sentences_conservatively(text: str) -> List[str]:
    """
    Split text into complete sentence-like units.

    Unlike the previous splitter, this function does not split before markers like
    "Let", "Using", "Replacing", "But", etc. inside a sentence. That avoids broken
    chosen/context steps such as "obtained by" or "using a substitution."
    """
    text = clean_text(text)
    if not text:
        return []

    units: List[str] = []

    # First split by real line breaks, but do not force every line to be a final step.
    blocks = [block.strip() for block in re.split(r"\n+", text) if block.strip()]

    for block in blocks:
        # Split only at strong sentence boundaries.
        pieces = re.split(
            r"(?<=[.!?。！？])\s+(?=(?:[A-Z0-9\\(]|But\b|However\b|Alternatively\b|Now\b|Next\b|Then\b|Therefore\b|Thus\b|Hence\b|So\b|Since\b|Because\b|First\b|Second\b|Finally\b))",
            block,
        )
        for piece in pieces:
            piece = clean_text(piece)
            if piece:
                units.append(piece)

    return units


def split_oversized_unit(unit: str, max_chars: int) -> List[str]:
    """
    Split an oversized complete unit using weaker boundaries.

    This is a fallback only. Most steps should already be complete sentence-like
    units and should not need this function.
    """
    unit = clean_text(unit)
    if not unit:
        return []

    if len(unit) <= max_chars:
        return [unit]

    # Prefer semicolon/colon boundaries, then comma boundaries.
    rough_pieces = re.split(r"(?<=[;；:：])\s+", unit)
    if len(rough_pieces) == 1:
        rough_pieces = re.split(r"(?<=[,，])\s+", unit)

    result: List[str] = []
    current = ""

    for piece in rough_pieces:
        piece = clean_text(piece)
        if not piece:
            continue

        if not current:
            current = piece
            continue

        if len(current) + 1 + len(piece) <= max_chars:
            current = f"{current} {piece}".strip()
        else:
            result.append(current.strip())
            current = piece

    if current:
        result.append(current.strip())

    final: List[str] = []
    for piece in result:
        if len(piece) <= max_chars:
            final.append(piece)
        else:
            # Last resort: fixed windows. These are allowed only for extremely long
            # units, and may still be filtered downstream if they look incomplete.
            final.extend(
                clean_text(piece[i : i + max_chars])
                for i in range(0, len(piece), max_chars)
            )

    return [piece for piece in final if piece]


def split_long_chunk(chunk: str, max_chars: int) -> List[str]:
    """
    Split one raw chunk into complete step candidates.

    Main rules:
    - Prefer complete sentences.
    - Do not split before reasoning words inside the same sentence.
    - Merge dangling fragments with nearby text.
    - Use max_chars only as a hard upper bound.
    """
    chunk = clean_text(chunk)
    if not chunk:
        return []

    units = split_sentences_conservatively(chunk)
    if not units:
        units = [chunk]

    steps: List[str] = []
    carry = ""

    for unit in units:
        unit = clean_text(unit)
        if not unit:
            continue

        if carry:
            merged = f"{carry} {unit}".strip()
            if len(merged) <= max_chars:
                unit = merged
                carry = ""
            else:
                steps.extend(split_oversized_unit(carry, max_chars=max_chars))
                carry = ""

        if len(unit) > max_chars:
            pieces = split_oversized_unit(unit, max_chars=max_chars)
        else:
            pieces = [unit]

        for piece in pieces:
            piece = clean_text(piece)
            if not piece:
                continue

            if ends_like_incomplete_fragment(piece):
                if steps and len(steps[-1]) + 1 + len(piece) <= max_chars:
                    steps[-1] = f"{steps[-1]} {piece}".strip()
                else:
                    carry = piece
            else:
                steps.append(piece)

    if carry:
        if steps and len(steps[-1]) + 1 + len(carry) <= max_chars:
            steps[-1] = f"{steps[-1]} {carry}".strip()
        else:
            steps.append(carry)

    return [step for step in steps if clean_text(step)]


def split_solution_basic(solution: str, split_cfg: Dict[str, Any]) -> List[str]:
    """
    Split a gold solution into complete reasoning steps.

    Compared with the previous version, this avoids aggressive splitting before
    words such as "using", "replacing", "But", and "Let", because that created
    broken context like "obtained by" or "using a substitution."
    """
    text = clean_text(solution)
    if not text:
        return []

    min_chars = int(split_cfg.get("min_step_chars", 40))
    max_chars = int(split_cfg.get("max_step_chars", 600))

    max_steps = split_cfg.get("max_steps_per_solution")
    if max_steps is not None:
        max_steps = int(max_steps)

    # First pass: split only by explicit numbering and paragraph breaks.
    numbered = re.sub(
        r"\n?\s*((?:step\s*)?\d+[\).:]|[一二三四五六七八九十]+[、.])\s+",
        r"\n\n\1 ",
        text,
        flags=re.IGNORECASE,
    )

    raw_chunks = [
        chunk.strip()
        for chunk in re.split(r"\n\s*\n+", numbered)
        if chunk.strip()
    ]

    steps: List[str] = []
    carry = ""

    for chunk in raw_chunks:
        pieces = split_long_chunk(chunk, max_chars=max_chars)

        for piece in pieces:
            piece = clean_text(piece)
            if not piece:
                continue

            if carry:
                merged = f"{carry} {piece}".strip()
                if len(merged) <= max_chars:
                    piece = merged
                    carry = ""
                else:
                    if len(carry) >= min_chars and not ends_like_incomplete_fragment(carry):
                        steps.append(carry)
                    carry = ""

            if len(piece) < min_chars or ends_like_incomplete_fragment(piece):
                if steps and len(steps[-1]) + 1 + len(piece) <= max_chars:
                    steps[-1] = f"{steps[-1]} {piece}".strip()
                else:
                    carry = piece
            else:
                steps.append(piece)

            if max_steps is not None and len(steps) >= max_steps:
                return steps[:max_steps]

    if carry:
        if steps and len(steps[-1]) + 1 + len(carry) <= max_chars:
            steps[-1] = f"{steps[-1]} {carry}".strip()
        elif len(carry) >= min_chars:
            steps.append(carry)

    # Final cleanup: remove empty steps and avoid returning fragments that are
    # clearly unusable as chosen/context.
    cleaned_steps: List[str] = []
    for step in steps:
        step = clean_text(step)
        if not step:
            continue
        if len(step) < min_chars and cleaned_steps and len(cleaned_steps[-1]) + 1 + len(step) <= max_chars:
            cleaned_steps[-1] = f"{cleaned_steps[-1]} {step}".strip()
        else:
            cleaned_steps.append(step)

    return cleaned_steps[:max_steps] if max_steps is not None else cleaned_steps

def build_hard_problem_file(
    config: Dict[str, Any],
    llm,
    shard_id: Optional[int] = None,
    num_shards: int = 1,
) -> Path:
    validate_shard_args(shard_id, num_shards)
    data_cfg = cfg_get(config, "data", {})
    filter_cfg = cfg_get(config, "hard_filter", {})
    output_cfg = cfg_get(config, "output", {})

    data_dir = Path(data_cfg["input_dir"])
    output_dir = Path(output_cfg["output_dir"])
    hard_path = output_path(
        output_dir,
        output_cfg.get("hard_file", "hard_problems.jsonl"),
        shard_id,
        num_shards,
    )
    summary_path = output_path(
        output_dir,
        output_cfg.get("filter_summary_file", "hard_filter_summary.json"),
        shard_id,
        num_shards,
    )
    ensure_dir(output_dir)

    gold_fields = data_cfg.get("gold_solution_fields", ["r1_solution_1", "r1_solution_2", "r1_solution_3"])
    gold_strategy = data_cfg.get("gold_solution_strategy", "first_nonempty")
    max_examples = data_cfg.get("max_examples")
    max_examples = None if max_examples is None else int(max_examples)
    max_hard = data_cfg.get("max_hard_examples")
    max_hard = None if max_hard is None else int(max_hard)

    prompt_name = filter_cfg.get("prompt", "qwen2-boxed")
    batch_size = int(filter_cfg.get("batch_size", 8))
    samples = int(filter_cfg.get("samples_per_problem", 8))
    store_generations = bool(filter_cfg.get("store_generations", False))
    sampling_section = {
        "temperature": filter_cfg.get("temperature", 0.7),
        "top_p": filter_cfg.get("top_p", 0.95),
        "max_tokens": filter_cfg.get("max_tokens", 2048),
        "n": samples,
        "stop": filter_cfg.get("stop", ["<|im_end|>"]),
        "seed": filter_cfg.get("seed"),
    }
    sampling_params = make_sampling_params(sampling_section)

    total = 0
    skipped = 0
    kept = 0
    started_at = time.time()
    batch_rows: List[Tuple[int, Dict[str, Any], str, str, str]] = []

    with open_jsonl(hard_path) as writer:
        for row_id, row in iter_deepmath_rows(
            data_dir=data_dir,
            batch_size=int(data_cfg.get("read_batch_size", 512)),
            max_examples=max_examples,
            shard_id=shard_id,
            num_shards=num_shards,
        ):
            question = clean_text(row.get("question"))
            final_answer = clean_text(row.get("final_answer"))
            gold_field, gold_solution = choose_gold_solution(row, gold_fields, gold_strategy)
            total += 1
            if not question or not final_answer or not gold_solution:
                skipped += 1
                continue
            batch_rows.append((row_id, row, question, final_answer, gold_field))
            if len(batch_rows) >= batch_size:
                kept += consume_hard_filter_batch(
                    llm=llm,
                    rows=batch_rows,
                    writer=writer,
                    prompt_name=prompt_name,
                    sampling_params=sampling_params,
                    gold_fields=gold_fields,
                    gold_strategy=gold_strategy,
                    store_generations=store_generations,
                    max_to_keep=None if max_hard is None else max_hard - kept,
                )
                batch_rows = []
                if max_hard is not None and kept >= max_hard:
                    break
        if batch_rows and (max_hard is None or kept < max_hard):
            kept += consume_hard_filter_batch(
                llm=llm,
                rows=batch_rows,
                writer=writer,
                prompt_name=prompt_name,
                sampling_params=sampling_params,
                gold_fields=gold_fields,
                gold_strategy=gold_strategy,
                store_generations=store_generations,
                max_to_keep=None if max_hard is None else max_hard - kept,
            )

    summary = {
        "stage": "hard_filter",
        "shard_id": shard_id,
        "num_shards": num_shards,
        "data_dir": str(data_dir),
        "hard_file": str(hard_path),
        "total_seen": total,
        "skipped_missing_fields": skipped,
        "hard_kept": kept,
        "samples_per_problem": samples,
        "elapsed_seconds": round(time.time() - started_at, 3),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return hard_path


def consume_hard_filter_batch(
    llm,
    rows: Sequence[Tuple[int, Dict[str, Any], str, str, str]],
    writer,
    prompt_name: str,
    sampling_params,
    gold_fields: Sequence[str],
    gold_strategy: str,
    store_generations: bool,
    max_to_keep: Optional[int],
) -> int:
    prompts = [render_screen_prompt(question, prompt_name) for _, _, question, _, _ in rows]
    generated = generate_texts(llm, prompts, sampling_params)
    kept = 0
    for (row_id, row, question, final_answer, _), outputs in zip(rows, generated):
        predictions = [extract_answer(text) for text in outputs]
        correct_flags = [answers_match(pred, final_answer) for pred in predictions]
        correct_count = sum(1 for flag in correct_flags if flag)
        if correct_count != 0:
            continue
        if max_to_keep is not None and kept >= max_to_keep:
            break

        gold_field, gold_solution = choose_gold_solution(row, gold_fields, gold_strategy)
        item: Dict[str, Any] = {
            "id": row_id,
            "question": question,
            "final_answer": final_answer,
            "difficulty": row.get("difficulty"),
            "topic": row.get("topic"),
            "gold_solution_field": gold_field,
            "gold_solution": gold_solution,
            "filter": {
                "predicted_answers": predictions,
                "correct_count": correct_count,
                "num_samples": len(outputs),
            },
        }
        if store_generations:
            item["filter"]["generations"] = outputs
        write_jsonl(writer, item)
        kept += 1
    return kept


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def looks_like_prompt_or_role_leakage(text: str) -> bool:
    """
    Detect prompt labels, role labels, and system-template leakage.
    """
    t = clean_text(text).lower()
    if not t:
        return True

    bad_patterns = [
        "you are a helpful assistant",
        "you are an ai assistant",
        "your goal is to complete the task",
        "user will give you a task",
        "user will you give you a task",
        "continue the solution by writing",
        "do not restate the problem",
        "do not repeat previous steps",
        "what is the next step",
        "<|im_start|>",
        "<|im_end|>",
    ]
    if any(pattern in t for pattern in bad_patterns):
        return True

    # Role or prompt-label leakage at the beginning.
    if re.match(r"^\s*(?:user|assistant|system)\b", t):
        return True
    if re.match(r"^\s*(?:problem|previous steps?)\s*[:：]", t):
        return True

    return False


def looks_like_question_restatement(text: str, question: str) -> bool:
    """
    Detect rejected outputs that restart by restating the problem.
    """
    t = re.sub(r"\s+", " ", clean_text(text)).lower()
    q = re.sub(r"\s+", " ", clean_text(question)).lower()
    if not t:
        return True
    if not q:
        return False

    # Exact or near-prefix echo.
    if t == q or t.startswith(q[: min(160, len(q))]):
        return True

    bad_prefixes = (
        "to solve the given",
        "to solve this problem",
        "to find the auxiliary equation for the given",
        "to find the auxiliary equation",
        "to determine the values",
        "to determine for which values",
        "the task is asking",
        "the problem asks",
        "based on the given",
        "given the equation",
        "the given differential equation is",
        "the given equation is",
        "we need to solve the given",
    )
    if t.startswith(bad_prefixes):
        return True

    # Strong overlap with the first part of the question is usually a restart.
    q_tokens = set(re.findall(r"[a-zA-Z0-9]+", q[:220]))
    t_tokens = set(re.findall(r"[a-zA-Z0-9]+", t[:220]))
    if len(q_tokens) >= 8:
        overlap = len(q_tokens & t_tokens) / max(1, len(q_tokens))
        if overlap >= 0.70 and any(t.startswith(prefix) for prefix in ("to ", "the ", "given ", "based ")):
            return True

    return False


def ends_like_bad_rejected_fragment(text: str) -> bool:
    """
    Detect outputs cut off by max_tokens or otherwise incomplete.
    """
    t = clean_text(text)
    if not t:
        return True

    lower = t.lower().strip()

    if lower.endswith((
        ":", ",", ";", "-", "–", "—", "+", "=", "\\", "/", "(",
        " by", " with", " to", " into", " from", " of", " for",
        " and", " or", " but", " because", " since", " so", " then",
        " where", " which", " that", " as", " if", " when",
        " is", " are", " was", " were", " be", " becomes", " become",
        " gives", " equals", " using", " replacing", " obtained by",
        "here's the", "the",
    )):
        return True

    if not has_balanced_latex(t):
        return True

    # If the output is prose and has no terminal punctuation or closing math
    # delimiter, it is often a max_tokens cutoff.
    if not re.search(r"([.!?。！？)]|\\\)|\])$", t):
        return True

    return False


def strip_leading_rejected_label(text: str) -> str:
    text = clean_text(text)
    text = re.sub(
        r"^\s*(?:step\s*\d+|next\s+step|[0-9]+)\s*[\).:：-]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return clean_text(text)


def truncate_rejected_step(
    raw_text: str,
    question: str,
    max_chars: int = 450,
    min_chars: int = 20,
) -> str:
    """
    Convert raw LLM output into one usable rejected step.

    The goal is not to repair bad generations aggressively. If the output is a
    problem restatement, prompt leakage, or an incomplete fragment, return "" so
    the pair is skipped.
    """
    text = clean_text(raw_text)
    if not text:
        return ""

    # Remove ChatML leakage.
    for marker in ["<|im_end|>", "<|im_start|>"]:
        if marker in text:
            text = text.split(marker, 1)[0].strip()

    # Keep only the first paragraph because a paragraph break often means the
    # model started another step.
    text = re.split(r"\n\s*\n", text, maxsplit=1)[0].strip()
    text = strip_leading_rejected_label(text)

    if looks_like_prompt_or_role_leakage(text):
        return ""

    if looks_like_question_restatement(text, question):
        return ""

    # Cut before an explicit second step.
    text = re.split(
        r"\s+(?=(?:step\s*\d+|next\s+step|[0-9]+[\).:：])\s*)",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()

    # Cut before final-answer drift.
    text = re.split(
        r"\s+(?=(?:final answer|the final answer|answer is|therefore,? the answer)\b)",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()

    # If it is too long, keep complete sentences only.
    if len(text) > max_chars:
        sentences = split_sentences_conservatively(text)
        kept = ""
        for sent in sentences:
            sent = clean_text(sent)
            if not sent:
                continue
            if not kept:
                if len(sent) <= max_chars:
                    kept = sent
                else:
                    break
            elif len(kept) + 1 + len(sent) <= max_chars:
                kept = f"{kept} {sent}".strip()
            else:
                break
        text = kept

    text = clean_text(text)

    if len(text) < min_chars:
        return ""

    if looks_like_prompt_or_role_leakage(text):
        return ""

    if looks_like_question_restatement(text, question):
        return ""

    if ends_like_bad_rejected_fragment(text):
        return ""

    return text

def build_step_dpo_triples(
    config: Dict[str, Any],
    llm,
    hard_path: Optional[Path] = None,
    shard_id: Optional[int] = None,
    num_shards: int = 1,
) -> Path:
    validate_shard_args(shard_id, num_shards)
    output_cfg = cfg_get(config, "output", {})
    split_cfg = cfg_get(config, "step_split", {})
    pref_cfg = cfg_get(config, "preference_generation", {})

    output_dir = Path(output_cfg["output_dir"])
    hard_path = hard_path or output_path(
        output_dir,
        output_cfg.get("hard_file", "hard_problems.jsonl"),
        shard_id,
        num_shards,
    )
    triples_path = output_path(
        output_dir,
        output_cfg.get("triples_file", "step_dpo_triples.jsonl"),
        shard_id,
        num_shards,
    )
    summary_path = output_path(
        output_dir,
        output_cfg.get("triples_summary_file", "triples_summary.json"),
        shard_id,
        num_shards,
    )
    ensure_dir(output_dir)

    batch_size = int(pref_cfg.get("batch_size", 16))
    max_pairs = pref_cfg.get("max_pairs")
    max_pairs = None if max_pairs is None else int(max_pairs)
    skip_empty_rejected = bool(pref_cfg.get("skip_empty_rejected", True))
    sampling_section = {
        "temperature": pref_cfg.get("temperature", 0.7),
        "top_p": pref_cfg.get("top_p", 0.95),
        "max_tokens": pref_cfg.get("max_tokens", 256),
        "n": 1,
        "stop": pref_cfg.get("stop", ["\n\n", "<|im_end|>"]),
        "seed": pref_cfg.get("seed"),
    }
    sampling_params = make_sampling_params(sampling_section)

    total_hard = 0
    total_steps = 0
    written = 0
    skipped_no_steps = 0
    started_at = time.time()
    pending: List[Dict[str, Any]] = []
    max_rejected_chars = int(pref_cfg.get("max_rejected_chars", 450))
    min_rejected_chars = int(pref_cfg.get("min_rejected_chars", 20))
    def flush() -> int:
        nonlocal written
        if not pending:
            return 0
        prompts = [item["_generation_prompt"] for item in pending]
        generated = generate_texts(llm, prompts, sampling_params)
        count = 0
        for item, outputs in zip(pending, generated):
            raw_rejected = outputs[0] if outputs else ""
            rejected = truncate_rejected_step(
                raw_text=raw_rejected,
                question=item["prompt"],
                max_chars=max_rejected_chars,
                min_chars=min_rejected_chars,
            )
            if skip_empty_rejected and not rejected:
                continue

            item["rejected"] = rejected
            item.pop("_generation_prompt", None)
            write_jsonl(writer, item)
            written += 1
            count += 1
            if max_pairs is not None and written >= max_pairs:
                break
        pending.clear()
        return count

    with open_jsonl(triples_path) as writer:
        for hard in iter_jsonl(hard_path):
            total_hard += 1
            question = clean_text(hard.get("question"))
            gold_solution = clean_text(hard.get("gold_solution"))
            steps = split_solution_basic(gold_solution, split_cfg)
            if not steps:
                skipped_no_steps += 1
                continue
            total_steps += len(steps)
            previous: List[str] = []
            for step_idx, chosen in enumerate(steps):
                generation_prompt, context = render_step_prompt(question, previous)
                pending.append(
                    {
                        "_generation_prompt": generation_prompt,
                        "prompt": question,
                        "context": context,
                        "chosen": chosen,
                        "rejected": "",
                        "meta": {
                            "source": "DeepMath-103K",
                            "problem_id": hard.get("id"),
                            "step_index": step_idx,
                            "num_steps": len(steps),
                            "final_answer": hard.get("final_answer"),
                            "difficulty": hard.get("difficulty"),
                            "topic": hard.get("topic"),
                            "gold_solution_field": hard.get("gold_solution_field"),
                            "hard_filter": hard.get("filter"),
                        },
                    }
                )
                previous.append(chosen)
                if len(pending) >= batch_size:
                    flush()
                    if max_pairs is not None and written >= max_pairs:
                        break
            if max_pairs is not None and written >= max_pairs:
                break
        flush()

    summary = {
        "stage": "step_dpo_triples",
        "shard_id": shard_id,
        "num_shards": num_shards,
        "hard_file": str(hard_path),
        "triples_file": str(triples_path),
        "hard_examples_seen": total_hard,
        "gold_steps_seen": total_steps,
        "triples_written": written,
        "skipped_no_steps": skipped_no_steps,
        "elapsed_seconds": round(time.time() - started_at, 3),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return triples_path


def shard_paths(output_dir: Path, filename: str, num_shards: int) -> List[Path]:
    return [output_path(output_dir, filename, shard_id, num_shards) for shard_id in range(num_shards)]


def merge_jsonl_files(paths: Sequence[Path], merged_path: Path) -> Dict[str, Any]:
    ensure_dir(merged_path.parent)
    lines = 0
    files = 0
    with merged_path.open("w", encoding="utf-8") as writer:
        for path in paths:
            if not path.exists():
                continue
            files += 1
            with path.open("r", encoding="utf-8") as reader:
                for line in reader:
                    if line.strip():
                        writer.write(line if line.endswith("\n") else line + "\n")
                        lines += 1
    return {"path": str(merged_path), "source_files": files, "lines": lines}


def merge_summary_files(paths: Sequence[Path], merged_path: Path, stage: str) -> Dict[str, Any]:
    summaries: List[Dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            continue
        try:
            summaries.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            summaries.append({"summary_file": str(path), "error": "invalid json"})

    def sum_key(key: str) -> int:
        return sum(int(item.get(key, 0) or 0) for item in summaries)

    merged: Dict[str, Any] = {
        "stage": stage,
        "data_parallel_merged": True,
        "num_shards": len(paths),
        "source_summary_files": [str(path) for path in paths if path.exists()],
        "shard_summaries": summaries,
    }
    if stage == "hard_filter":
        merged.update(
            {
                "total_seen": sum_key("total_seen"),
                "skipped_missing_fields": sum_key("skipped_missing_fields"),
                "hard_kept": sum_key("hard_kept"),
                "elapsed_seconds_max": max((float(item.get("elapsed_seconds", 0) or 0) for item in summaries), default=0),
            }
        )
    elif stage == "step_dpo_triples":
        merged.update(
            {
                "hard_examples_seen": sum_key("hard_examples_seen"),
                "gold_steps_seen": sum_key("gold_steps_seen"),
                "triples_written": sum_key("triples_written"),
                "skipped_no_steps": sum_key("skipped_no_steps"),
                "elapsed_seconds_max": max((float(item.get("elapsed_seconds", 0) or 0) for item in summaries), default=0),
            }
        )
    ensure_dir(merged_path.parent)
    merged_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    return merged


def merge_data_parallel_outputs(config: Dict[str, Any], stage: str, num_shards: int) -> None:
    output_cfg = cfg_get(config, "output", {})
    output_dir = Path(output_cfg["output_dir"])
    ensure_dir(output_dir)

    if stage in {"all", "filter"}:
        hard_file = output_cfg.get("hard_file", "hard_problems.jsonl")
        hard_merge = merge_jsonl_files(shard_paths(output_dir, hard_file, num_shards), output_dir / hard_file)
        filter_summary_file = output_cfg.get("filter_summary_file", "hard_filter_summary.json")
        filter_summary = merge_summary_files(
            shard_paths(output_dir, filter_summary_file, num_shards),
            output_dir / filter_summary_file,
            "hard_filter",
        )
        print(json.dumps({"merged_hard": hard_merge, "merged_filter_summary": filter_summary}, indent=2, ensure_ascii=False))

    if stage in {"all", "pairs"}:
        triples_file = output_cfg.get("triples_file", "step_dpo_triples.jsonl")
        triples_merge = merge_jsonl_files(shard_paths(output_dir, triples_file, num_shards), output_dir / triples_file)
        triples_summary_file = output_cfg.get("triples_summary_file", "triples_summary.json")
        triples_summary = merge_summary_files(
            shard_paths(output_dir, triples_summary_file, num_shards),
            output_dir / triples_summary_file,
            "step_dpo_triples",
        )
        print(json.dumps({"merged_triples": triples_merge, "merged_triples_summary": triples_summary}, indent=2, ensure_ascii=False))


def ceil_div(value: Optional[int], divisor: int) -> Optional[int]:
    if value is None:
        return None
    return (value + divisor - 1) // divisor


def launch_data_parallel(config: Dict[str, Any], args: argparse.Namespace) -> None:
    dp_cfg = cfg_get(config, "data_parallel", {})
    gpu_ids = split_gpu_ids(args.gpu_ids or dp_cfg.get("gpu_ids"))
    if args.num_workers is not None:
        num_workers = int(args.num_workers)
    else:
        num_workers = int(dp_cfg.get("num_workers", len(gpu_ids)))
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    if len(gpu_ids) < num_workers:
        raise ValueError(f"Need at least {num_workers} GPU ids, got {gpu_ids}")

    output_cfg = cfg_get(config, "output", {})
    output_dir = Path(output_cfg["output_dir"])
    logs_dir = Path(dp_cfg.get("logs_dir") or output_dir / "logs")
    ensure_dir(logs_dir)

    stage = args.stage
    per_shard_hard = ceil_div(cfg_get(config, "data.max_hard_examples"), num_workers)
    per_shard_pairs = ceil_div(cfg_get(config, "preference_generation.max_pairs"), num_workers)

    processes: List[Tuple[int, str, subprocess.Popen, Any, Path]] = []
    script_path = Path(__file__).resolve()
    for shard_id in range(num_workers):
        command = [
            sys.executable,
            str(script_path),
            "--config",
            args.config,
            "--stage",
            stage,
            "--num-shards",
            str(num_workers),
            "--shard-id",
            str(shard_id),
        ]
        if args.max_examples is not None:
            command.extend(["--max-examples", str(args.max_examples)])
        if per_shard_hard is not None:
            command.extend(["--max-hard-examples", str(per_shard_hard)])
        if per_shard_pairs is not None:
            command.extend(["--max-pairs", str(per_shard_pairs)])

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_ids[shard_id]
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTHONUNBUFFERED"] = "1"
        log_path = logs_dir / f"{stage}.worker{shard_id}.gpu{gpu_ids[shard_id]}.log"
        log_handle = log_path.open("w", encoding="utf-8")
        log_handle.write("$ " + " ".join(command) + "\n")
        log_handle.flush()
        proc = subprocess.Popen(command, env=env, stdout=log_handle, stderr=subprocess.STDOUT)
        processes.append((shard_id, gpu_ids[shard_id], proc, log_handle, log_path))
        print(f"started worker {shard_id} on GPU {gpu_ids[shard_id]}: {log_path}")

    failures: List[Tuple[int, str, int, Path]] = []
    for shard_id, gpu_id, proc, log_handle, log_path in processes:
        return_code = proc.wait()
        log_handle.close()
        if return_code != 0:
            failures.append((shard_id, gpu_id, return_code, log_path))
        print(f"finished worker {shard_id} on GPU {gpu_id}: return_code={return_code}")

    if failures:
        for shard_id, gpu_id, return_code, log_path in failures:
            print(f"worker {shard_id} on GPU {gpu_id} failed with code {return_code}; see {log_path}", file=sys.stderr)
        raise SystemExit(1)

    if bool(dp_cfg.get("merge_after", True)):
        merge_data_parallel_outputs(config, stage=stage, num_shards=num_workers)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument(
        "--stage",
        choices=["all", "filter", "pairs"],
        default="all",
        help="Run the full pipeline, only hard filtering, or only pair generation from an existing hard file.",
    )
    parser.add_argument("--max-examples", type=int, default=None, help="Override data.max_examples.")
    parser.add_argument("--max-hard-examples", type=int, default=None, help="Override data.max_hard_examples.")
    parser.add_argument("--max-pairs", type=int, default=None, help="Override preference_generation.max_pairs.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of data shards for worker mode.")
    parser.add_argument("--shard-id", type=int, default=None, help="Shard id for this worker, in [0, num_shards).")
    parser.add_argument(
        "--launch-data-parallel",
        action="store_true",
        help="Launch one worker per configured GPU and merge shard outputs after all workers finish.",
    )
    parser.add_argument("--num-workers", type=int, default=None, help="Override data_parallel.num_workers.")
    parser.add_argument("--gpu-ids", default=None, help="Comma-separated GPU ids for data-parallel launch.")
    return parser.parse_args()


def apply_overrides(config: Dict[str, Any], args: argparse.Namespace) -> None:
    if args.max_examples is not None:
        config.setdefault("data", {})["max_examples"] = args.max_examples
    if args.max_hard_examples is not None:
        config.setdefault("data", {})["max_hard_examples"] = args.max_hard_examples
    if args.max_pairs is not None:
        config.setdefault("preference_generation", {})["max_pairs"] = args.max_pairs


def main() -> None:
    args = parse_args()
    config = read_yaml(Path(args.config))
    apply_overrides(config, args)
    validate_shard_args(args.shard_id, args.num_shards)

    seed = cfg_get(config, "seed", 42)
    random.seed(int(seed) + (args.shard_id or 0))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if args.launch_data_parallel:
        launch_data_parallel(config, args)
        return

    stage = args.stage
    llm = create_llm(config)
    hard_path: Optional[Path] = None
    if stage in {"all", "filter"}:
        hard_path = build_hard_problem_file(
            config,
            llm,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
        )
    if stage in {"all", "pairs"}:
        build_step_dpo_triples(
            config,
            llm,
            hard_path=hard_path,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
        )


if __name__ == "__main__":
    main()
