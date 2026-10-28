import argparse
from datetime import datetime, timedelta
import json
import os
import pdb
import sys
import time
import traceback
import yaml
jsonlines = None
torch = None
extract_math_answer = None
eval_math = None
LLM = None
SamplingParams = None
AutoModelForCausalLM = None
AutoTokenizer = None
compute_hyperbolic_lm_logits = None
compute_hyperbolic_weight_lorentz = None
get_hyperboloid = None
load_hyperbolic_lm_scales_from_config = None

MAX_INT = sys.maxsize
INVALID_ANS = "[invalid]"

invalid_outputs = []
TRANSFORMERS_GENERATOR_CACHE = {}
CONFIG_EXTENSIONS = (".yaml", ".yml")
EVAL_CONFIG_DEFAULTS = {
    "model": "",
    "data_file": "",
    "data_files": [],
    "remainder": 0,
    "n_groups": 1,
    "batch_size": 400,
    "tensor_parallel_size": 1,
    "prompt": "alpaca",
    "temp": 0.0,
    "top_p": 1.0,
    "seed": None,
    "rep": 1,
    "backend": "vllm",
    "hyperbolic_hidden_layer": -1,
    "max_tokens": 2048,
}
EVAL_CONFIG_IGNORED_KEYS = {"hyperbolic_curvature"}

'''
YAML eval:
CUDA_VISIBLE_DEVICES=0,1,2,3 ACCELERATE_LOG_LEVEL=info .venv/bin/accelerate launch \
  --multi_gpu \
  --num_processes 4 \
  --num_machines 1 \
  eval_math.py configs/eval_math.yaml
'''
class TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def fileno(self):
        for stream in self.streams:
            try:
                return stream.fileno()
            except (AttributeError, OSError, ValueError):
                pass
        raise OSError("TeeStream has no valid file descriptor")

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


def import_runtime_dependencies(backend="vllm"):
    global jsonlines, torch, extract_math_answer, eval_math, LLM, SamplingParams
    global AutoModelForCausalLM, AutoTokenizer, compute_hyperbolic_lm_logits, compute_hyperbolic_weight_lorentz
    global get_hyperboloid
    global load_hyperbolic_lm_scales_from_config
    import jsonlines as _jsonlines
    import torch as _torch
    from evaluation.data_processing.answer_extraction import extract_math_answer as _extract_math_answer
    from evaluation.eval.eval_script import eval_math as _eval_math

    jsonlines = _jsonlines
    torch = _torch
    extract_math_answer = _extract_math_answer
    eval_math = _eval_math
    if backend == "vllm":
        from vllm import LLM as _LLM, SamplingParams as _SamplingParams

        LLM = _LLM
        SamplingParams = _SamplingParams
    elif backend == "transformers":
        from transformers import AutoModelForCausalLM as _AutoModelForCausalLM
        from transformers import AutoTokenizer as _AutoTokenizer
        from src.hyperbolic_lm_head import compute_hyperbolic_lm_logits as _compute_hyperbolic_lm_logits
        from src.hyperbolic_lm_head import compute_hyperbolic_weight_lorentz as _compute_hyperbolic_weight_lorentz
        from src.hyperbolic_lm_head import get_hyperboloid as _get_hyperboloid
        from src.hyperbolic_lm_head import (
            load_hyperbolic_lm_scales_from_config as _load_hyperbolic_lm_scales_from_config,
        )

        AutoModelForCausalLM = _AutoModelForCausalLM
        AutoTokenizer = _AutoTokenizer
        compute_hyperbolic_lm_logits = _compute_hyperbolic_lm_logits
        compute_hyperbolic_weight_lorentz = _compute_hyperbolic_weight_lorentz
        get_hyperboloid = _get_hyperboloid
        load_hyperbolic_lm_scales_from_config = _load_hyperbolic_lm_scales_from_config
    else:
        raise ValueError(f"Unknown backend: {backend}")


def _safe_name(value):
    value = str(value or "unknown").strip().replace(os.sep, "_")
    if os.altsep:
        value = value.replace(os.altsep, "_")
    keep = []
    for ch in value:
        if ch.isalnum() or ch in "-_.":
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("._") or "unknown"


def _format_float_for_name(value):
    text = str(value)
    if text.endswith(".0"):
        text = text[:-2]
    return text.replace(".", "p").replace("-", "m")


def resolve_hyperbolic_settings_from_model_config(model_path):
    """Read hyperbolic settings from local config.json; missing curvature defaults to 1.0."""
    candidate_paths = []
    if os.path.isdir(model_path):
        candidate_paths.append(os.path.join(model_path, "config.json"))
    elif os.path.isfile(model_path) and os.path.basename(model_path) == "config.json":
        candidate_paths.append(model_path)

    for config_path in candidate_paths:
        if not os.path.exists(config_path):
            continue
        with open(config_path, "r", encoding="utf-8") as f:
            model_config = json.load(f)
        return {
            "hyperbolic_logits": bool(model_config.get("hyperbolic_logits", False)),
            "hyperbolic_curvature": float(model_config.get("hyperbolic_curvature", 1.0)),
        }
    return {
        "hyperbolic_logits": False,
        "hyperbolic_curvature": 1.0,
    }


def _strip_dataset_file_suffix(stem):
    """Remove common split/file suffixes while keeping the dataset identity."""
    dataset_name = str(stem or "dataset")
    for suffix in [
        "_test_eval_math",
        "_eval_math",
        "_test_data",
        "_eval_data",
        "_validation_data",
        "_valid_data",
        "_dev_data",
        "_train_data",
        "_test",
        "_eval",
        "_validation",
        "_valid",
        "_dev",
        "_train",
        "_data",
    ]:
        if dataset_name.lower().endswith(suffix) and len(dataset_name) > len(suffix):
            return dataset_name[: -len(suffix)]
    return dataset_name


def infer_eval_dataset_name(data_file):
    """Infer eval_results/<dataset> from the data path.

    Rules:
    - If data_file is a dataset directory, use that directory name.
    - If data_file is a generic file inside a dataset directory, such as
      ./data/test/college_math/test_eval_math.jsonl, use the parent directory
      name: college_math.
    - If data_file itself carries the dataset name, such as
      /data/test/GSM8K_test_data.jsonl, strip common suffixes and use GSM8K.
    """
    normalized = os.path.normpath(str(data_file or "dataset")).rstrip(os.sep)
    if not normalized:
        return "dataset"

    basename = os.path.basename(normalized) or "dataset"
    stem, ext = os.path.splitext(basename)

    # Existing directories, or extensionless paths that are intended as directories.
    if os.path.isdir(normalized) or not ext:
        return _safe_name(basename)

    dataset_name_from_file = _strip_dataset_file_suffix(stem)
    generic_file_stems = {
        "test",
        "eval",
        "dev",
        "valid",
        "validation",
        "train",
        "data",
        "test_data",
        "eval_data",
        "dev_data",
        "valid_data",
        "validation_data",
        "train_data",
        "test_eval",
        "eval_test",
        "test_eval_math",
        "eval_math",
        "test_math",
        "math_test",
    }
    generic_prefixes = ("test_", "eval_", "dev_", "valid_", "validation_", "train_")

    stem_lower = stem.lower()
    inferred_lower = dataset_name_from_file.lower()
    parent_name = os.path.basename(os.path.dirname(normalized))

    if parent_name and (
        stem_lower in generic_file_stems
        or inferred_lower in generic_file_stems
        or stem_lower.startswith(generic_prefixes)
        or inferred_lower.startswith(generic_prefixes)
    ):
        return _safe_name(parent_name)

    return _safe_name(dataset_name_from_file)


def resolve_output_paths(args):
    timestamp = getattr(args, "timestamp", None) or os.environ.get("EVAL_TIMESTAMP")
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_name = infer_eval_dataset_name(args.data_file)
    model_name = os.path.basename(os.path.normpath(args.model)) if args.model else "model"
    run_name = _safe_name(model_name) + "-" + timestamp

    output_dir = os.path.normpath(os.path.join("eval_results", dataset_name))
    prediction_path = os.path.join(output_dir, run_name + ".json")

    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    args.timestamp = timestamp
    args.run_name = run_name
    args.output_dir = output_dir
    args.prediction_path = prediction_path
    args.metrics_path = os.path.splitext(prediction_path)[0] + "_metrics.json"
    args.log_path = os.path.join(log_dir, os.path.splitext(os.path.basename(prediction_path))[0] + ".log")
    args.existing_completion_path = None
    return args


def setup_distributed_context(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    args.world_size = world_size
    args.rank = rank
    args.local_rank = local_rank
    args.distributed = world_size > 1
    args.is_main_process = rank == 0

    timestamp = os.environ.get("EVAL_TIMESTAMP") or datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend=backend, timeout=timedelta(hours=1))
        if torch.cuda.is_available():
            cuda_index = local_rank if local_rank < torch.cuda.device_count() else 0
            torch.cuda.set_device(cuda_index)
        timestamp_payload = [timestamp if args.is_main_process else None]
        torch.distributed.broadcast_object_list(timestamp_payload, src=0)
        timestamp = timestamp_payload[0]

    args.timestamp = timestamp
    return args


def finalize_distributed(args):
    if getattr(args, "distributed", False) and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def distributed_barrier(args):
    if getattr(args, "distributed", False) and torch.distributed.is_initialized():
        torch.distributed.barrier()


def rank_suffixed_path(path, rank):
    root, ext = os.path.splitext(path)
    if not ext:
        ext = ".json"
    return f"{root}_rank{rank}{ext}"


def make_rank_log_path(path, rank):
    root, ext = os.path.splitext(path)
    return f"{root}_rank{rank}{ext}"


def setup_logging(log_path):
    log_file = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = TeeStream(sys.__stdout__, log_file)
    sys.stderr = TeeStream(sys.__stderr__, log_file)
    return log_file

def remove_text(answer):
    if not isinstance(answer, str):
        return answer
    answer = answer.strip()
    if answer.startswith("\\text{") and answer.endswith("}"):
        return answer[len("\\text{"):-1]
    return answer

def batch_data(data_list, batch_size=1):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    return [data_list[i : i + batch_size] for i in range(0, len(data_list), batch_size)]


def get_transformers_stop_token_ids(tokenizer):
    stop_token_ids = set()
    if tokenizer.eos_token_id is not None:
        stop_token_ids.add(int(tokenizer.eos_token_id))
    for token in ["<|im_end|>"]:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if isinstance(token_id, int) and token_id >= 0:
            stop_token_ids.add(token_id)
    return sorted(stop_token_ids)


def sample_next_tokens(logits, temperature=0.0, top_p=1.0):
    logits = logits.float()
    if temperature is None or temperature <= 0:
        return torch.argmax(logits, dim=-1)

    probs = torch.softmax(logits / temperature, dim=-1)
    if top_p is not None and top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_remove_mask = cumulative_probs > top_p
        sorted_remove_mask[..., 1:] = sorted_remove_mask[..., :-1].clone()
        sorted_remove_mask[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(sorted_remove_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_sorted = torch.multinomial(sorted_probs, num_samples=1).squeeze(-1)
        return sorted_indices.gather(-1, sampled_sorted.unsqueeze(-1)).squeeze(-1)

    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def fp32_autocast_disabled(device):
    return torch.amp.autocast(device_type=device.type, enabled=False)


def get_transformers_generator(model_path, args):
    global TRANSFORMERS_GENERATOR_CACHE
    if torch.cuda.is_available():
        local_rank = int(getattr(args, "local_rank", 0))
        cuda_index = local_rank if local_rank < torch.cuda.device_count() else 0
        torch.cuda.set_device(cuda_index)
        device = torch.device("cuda", cuda_index)
    else:
        device = torch.device("cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    cache_key = (
        model_path,
        str(device),
        str(dtype),
        bool(args.hyperbolic_logits),
        float(args.hyperbolic_curvature),
        int(args.hyperbolic_hidden_layer),
    )
    if cache_key in TRANSFORMERS_GENERATOR_CACHE:
        return TRANSFORMERS_GENERATOR_CACHE[cache_key]

    if args.tensor_parallel_size != 1 and getattr(args, "is_main_process", True):
        print("WARNING: transformers backend uses data parallel eval; tensor_parallel_size is ignored.")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    manifold = None
    weight_lorentz = None
    if args.hyperbolic_logits:
        manifold = get_hyperboloid(
            curvature=args.hyperbolic_curvature,
            device=device,
            dtype=torch.float32,
        )
        scale_values = load_hyperbolic_lm_scales_from_config(model, trainable=False)
        with torch.no_grad(), fp32_autocast_disabled(device):
            weight_lorentz = compute_hyperbolic_weight_lorentz(
                model,
                manifold=manifold,
                curvature=args.hyperbolic_curvature,
                weight_scale=scale_values["weight_scale"],
            ).float()
        print(
            "Loaded hyperbolic LM scales: "
            f"hidden_scale={float(scale_values['hidden_scale'].detach().cpu()):.8g}, "
            f"weight_scale={float(scale_values['weight_scale'].detach().cpu()):.8g}"
        )
    generator = {
        "tokenizer": tokenizer,
        "model": model,
        "device": device,
        "hyperbolic_manifold": manifold,
        "hyperbolic_weight_lorentz": weight_lorentz,
    }
    TRANSFORMERS_GENERATOR_CACHE[cache_key] = generator
    return generator


def generate_with_transformers(model_path, prompts, args):
    generator = get_transformers_generator(model_path, args)
    tokenizer = generator["tokenizer"]
    model = generator["model"]
    device = generator["device"]
    manifold = generator.get("hyperbolic_manifold")
    weight_lorentz = generator.get("hyperbolic_weight_lorentz")
    encoded = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    stop_token_ids = get_transformers_stop_token_ids(tokenizer)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=device)
    generated_token_ids = [[] for _ in prompts]
    model_input_ids = input_ids
    past_key_values = None

    with torch.no_grad():
        for _ in range(args.max_tokens):
            outputs = model(
                input_ids=model_input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=args.hyperbolic_logits,
            )
            past_key_values = outputs.past_key_values
            if args.hyperbolic_logits:
                with fp32_autocast_disabled(device):
                    manifold = get_hyperboloid(
                        manifold=manifold,
                        curvature=args.hyperbolic_curvature,
                        device=device,
                        dtype=torch.float32,
                    )
                    hidden = outputs.hidden_states[args.hyperbolic_hidden_layer][:, -1, :].float()
                    next_token_logits = compute_hyperbolic_lm_logits(
                        model,
                        hidden,
                        manifold=manifold,
                        curvature=args.hyperbolic_curvature,
                        weight_lorentz=weight_lorentz.float(),
                    ).float()
            else:
                next_token_logits = outputs.logits[:, -1, :]

            next_tokens = sample_next_tokens(next_token_logits, temperature=args.temp, top_p=args.top_p)
            active = ~finished
            for row_idx, token_id in enumerate(next_tokens.tolist()):
                if active[row_idx]:
                    generated_token_ids[row_idx].append(token_id)

            append_tokens = torch.where(active, next_tokens, torch.full_like(next_tokens, pad_token_id))
            attention_mask = torch.cat([attention_mask, active.long().unsqueeze(-1)], dim=-1)
            model_input_ids = append_tokens.unsqueeze(-1)
            stop_hits = torch.zeros_like(finished)
            for stop_token_id in stop_token_ids:
                stop_hits = stop_hits | (next_tokens == stop_token_id)
            finished = finished | (active & stop_hits)
            if finished.all():
                break

    return [tokenizer.decode(token_ids, skip_special_tokens=True) for token_ids in generated_token_ids]

def test_hendrycks_math(model, data_path, remainder=0, n_groups=MAX_INT, batch_size=1, tensor_parallel_size=1, args=None):
    global invalid_outputs
    invalid_outputs = []

    save_path = args.prediction_path
    existing_completion_path = args.existing_completion_path
    hendrycks_math_ins = []
    hendrycks_math_answers = []
    attributes = []
    if args.prompt == 'alpaca':
        problem_prompt = (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Response: Let's think step by step."
        )
    elif args.prompt == 'alpaca-cot-step':
        problem_prompt = (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Response:\nLet's think step by step.\nStep 1: "
        )
    elif args.prompt == 'alpaca-cot-prefix':
        problem_prompt = (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Response:\nLet's think step by step.\n{prefix}"
        )
    elif args.prompt == 'deepseek-math':
        problem_prompt = (
            "User: {instruction}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n\nAssistant:"
        )
    elif args.prompt == 'deepseek-math-step':
        problem_prompt = (
            "User: {instruction}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n\nAssistant: Let's think step by step.\nStep 1: "
        )
    elif args.prompt == 'qwen2-boxed':
        problem_prompt = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{instruction}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    elif args.prompt == 'qwen2-boxed-step':
        problem_prompt = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{instruction}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
            "<|im_start|>assistant\nLet's think step by step.\nStep 1: "
        )
    elif args.prompt == 'qwen2-boxed-prefix':
        problem_prompt = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{instruction}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
            "<|im_start|>assistant\nLet's think step by step.\n{prefix}"
        )

    print('prompt =====', problem_prompt)
    with open(data_path, "r+", encoding="utf8") as f:
        for idx, item in enumerate(jsonlines.Reader(f)):
            if "prefix" in item:
                temp_instr = problem_prompt.format(instruction=item["instruction"], prefix=item['prefix'])
            else:
                temp_instr = problem_prompt.format(instruction=item["instruction"])
            hendrycks_math_ins.append(temp_instr)
            temp_ans = item['answer']
            hendrycks_math_answers.append(temp_ans)
            attribute = {}
            if 'filepath' in item:
                attribute['filepath'] = item['filepath']
            if 'type' in item:
                attribute['type'] = item['type']
            if 'output' in item:
                attribute['gt_output'] = item['output']
            attributes.append(attribute)

    rank = int(getattr(args, "rank", 0))
    world_size = int(getattr(args, "world_size", 1))
    is_main_process = bool(getattr(args, "is_main_process", True))

    print("args.seed: ", args.seed)
    print("distributed ===", {"rank": rank, "world_size": world_size, "local_rank": getattr(args, "local_rank", 0)})
    print('length ===', len(hendrycks_math_ins))
    eval_orders = list(range(len(hendrycks_math_ins)))
    hendrycks_math_ins = hendrycks_math_ins[remainder::n_groups]
    hendrycks_math_answers = hendrycks_math_answers[remainder::n_groups]
    attributes = attributes[remainder::n_groups]
    eval_orders = eval_orders[remainder::n_groups]

    print("processed length before distributed shard ===", len(hendrycks_math_ins))
    hendrycks_math_ins = hendrycks_math_ins * args.rep
    hendrycks_math_answers = hendrycks_math_answers * args.rep
    attributes = attributes * args.rep
    eval_orders = list(range(len(eval_orders) * args.rep))

    if world_size > 1:
        hendrycks_math_ins = hendrycks_math_ins[rank::world_size]
        hendrycks_math_answers = hendrycks_math_answers[rank::world_size]
        attributes = attributes[rank::world_size]
        eval_orders = eval_orders[rank::world_size]
        print(f"rank {rank}/{world_size} shard length ===", len(hendrycks_math_ins))

    print('total length ===', len(hendrycks_math_ins))
    batch_hendrycks_math_ins = batch_data(hendrycks_math_ins, batch_size=batch_size)

    if existing_completion_path is None:
        res_completions = []
        if args.backend == "vllm":
            sampling_params = SamplingParams(temperature=args.temp, top_p=args.top_p, max_tokens=args.max_tokens)
            print('sampling =====', sampling_params)
            llm = LLM(model=model, tensor_parallel_size=tensor_parallel_size, dtype=torch.bfloat16, seed=args.seed)

            for idx, (prompt, prompt_answer) in enumerate(zip(batch_hendrycks_math_ins, hendrycks_math_answers)):
                if isinstance(prompt, list):
                    pass
                else:
                    prompt = [prompt]
                completions = llm.generate(prompt, sampling_params)
                for output in completions:
                    generated_text = output.outputs[0].text
                    res_completions.append(generated_text)
        elif args.backend == "transformers":
            print(
                "transformers generation =====",
                {
                    "hyperbolic_logits": args.hyperbolic_logits,
                    "max_tokens": args.max_tokens,
                    "temperature": args.temp,
                    "top_p": args.top_p,
                },
            )
            total_batches = len(batch_hendrycks_math_ins)
            total_examples = len(hendrycks_math_ins)
            completed_examples = 0
            generation_started_at = time.monotonic()
            for batch_idx, prompt in enumerate(batch_hendrycks_math_ins, start=1):
                if not isinstance(prompt, list):
                    prompt = [prompt]
                batch_started_at = time.monotonic()
                batch_completions = generate_with_transformers(model, prompt, args)
                res_completions.extend(batch_completions)
                completed_examples += len(batch_completions)
                print(
                    "transformers generation progress ===",
                    {
                        "rank": rank,
                        "batch": f"{batch_idx}/{total_batches}",
                        "examples": f"{completed_examples}/{total_examples}",
                        "batch_seconds": round(time.monotonic() - batch_started_at, 1),
                        "elapsed_seconds": round(time.monotonic() - generation_started_at, 1),
                    },
                )
        else:
            raise ValueError(f"Unknown backend: {args.backend}")
    else:
        res_completions = []
        print("loading existing completions from", existing_completion_path)
        with open(existing_completion_path) as f:
            items = json.load(f)
        all_completions = [item["completion"] for item in items]
        all_completions = all_completions[remainder::n_groups] * args.rep
        if world_size > 1:
            all_completions = all_completions[rank::world_size]
        res_completions = all_completions

    to_save_list = []
    results = []
    for idx, (prompt, completion, prompt_answer, attribute, eval_order) in enumerate(
        zip(hendrycks_math_ins, res_completions, hendrycks_math_answers, attributes, eval_orders)
    ):

        if isinstance(prompt_answer, str) and prompt_answer.startswith("\\text{"):
            prompt_answer = remove_text(prompt_answer)

        if "The answer is:" in completion and (isinstance(prompt_answer, list) and len(prompt_answer) == 1 and "\\begin{pmatrix}" in prompt_answer[0]):
            prompt_answer[0] = prompt_answer[0].replace("\\\\", "\\")
            completion = completion.replace("\\\\", "\\")

        item = {
            'question': prompt,
            'model_output': completion,
            'prediction': extract_math_answer(prompt, completion, task='cot'),
            'answer': prompt_answer if isinstance(prompt_answer, list) else [prompt_answer],
        }

        if len(item['prediction']) == 0:
            invalid_outputs.append({'question': prompt, 'output': completion, 'answer': item['prediction']})
            res = False
            extract_ans = None
        else:
            extract_ans = item['prediction']
            res = eval_math(item)

        results.append(res)

        to_save_dict = {
            '_eval_order': eval_order,
            'prompt': prompt,
            'completion': completion,
            'extract_answer': extract_ans,
            'prompt_answer': prompt_answer,
            'result': res,
        }
        to_save_dict.update(attribute)
        to_save_list.append(to_save_dict)

    local_prediction_path = rank_suffixed_path(save_path, rank) if world_size > 1 else save_path
    local_metrics_path = rank_suffixed_path(args.metrics_path, rank) if world_size > 1 else args.metrics_path
    local_acc = sum(results) / len(results) if results else 0.0
    print('len invalid outputs ====', len(invalid_outputs))
    print('n_groups===', n_groups, ', remainder====', remainder)
    print('rank====', rank, ', local length====', len(results), ', local acc====', local_acc)

    try:
        with open(local_prediction_path, "w+") as f:
            json.dump(to_save_list, f, indent=4)
        local_metrics = {
            "acc": local_acc,
            "length": len(results),
            "invalid_outputs": len(invalid_outputs),
            "dataset_name": infer_eval_dataset_name(data_path),
            "n_groups": n_groups,
            "remainder": remainder,
            "rank": rank,
            "world_size": world_size,
            "model": model,
            "data_file": data_path,
            "prompt": args.prompt,
            "temp": args.temp,
            "top_p": args.top_p,
            "seed": args.seed,
            "rep": args.rep,
            "batch_size": batch_size,
            "tensor_parallel_size": tensor_parallel_size,
            "backend": args.backend,
            "hyperbolic_logits": args.hyperbolic_logits,
            "hyperbolic_curvature": args.hyperbolic_curvature,
            "hyperbolic_hidden_layer": args.hyperbolic_hidden_layer,
            "max_tokens": args.max_tokens,
            "timestamp": args.timestamp,
            "config_path": getattr(args, "config_path", None),
            "prediction_path": local_prediction_path,
            "metrics_path": local_metrics_path,
            "log_path": args.log_path,
        }
        with open(local_metrics_path, "w+") as f:
            json.dump(local_metrics, f, indent=4)

        distributed_barrier(args)
        if world_size > 1 and not is_main_process:
            return local_metrics

        if world_size > 1:
            merged = []
            for shard_rank in range(world_size):
                shard_path = rank_suffixed_path(save_path, shard_rank)
                with open(shard_path, "r") as f:
                    merged.extend(json.load(f))
            merged.sort(key=lambda item: item["_eval_order"])
            for item in merged:
                item.pop("_eval_order", None)
            to_save_list = merged
            results = [bool(item["result"]) for item in to_save_list]
        else:
            for item in to_save_list:
                item.pop("_eval_order", None)

        acc = sum(results) / len(results) if results else 0.0
        invalid_count = sum(1 for item in to_save_list if item.get("extract_answer") is None)
        print('merged length====', len(results), ', merged acc====', acc)
        with open(save_path, "w+") as f:
            json.dump(to_save_list, f, indent=4)
        metrics = dict(local_metrics)
        metrics.update(
            {
                "acc": acc,
                "length": len(results),
                "invalid_outputs": invalid_count,
                "rank": 0,
                "world_size": world_size,
                "prediction_path": save_path,
                "metrics_path": args.metrics_path,
                "log_path": args.main_log_path,
            }
        )
        with open(args.metrics_path, "w+") as f:
            json.dump(metrics, f, indent=4)
    except Exception:
        traceback.print_exc()
        raise
    return metrics

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate math datasets from a single YAML config file.",
    )
    parser.add_argument("config", type=str, help="Path to eval YAML config, e.g. configs/eval_math.yaml")
    parsed = parser.parse_args()
    if not parsed.config.lower().endswith(CONFIG_EXTENSIONS):
        raise ValueError("eval_math.py now reads evaluation settings from a YAML file. Usage: python eval_math.py configs/eval_math.yaml")

    config_path = os.path.abspath(parsed.config)
    with open(config_path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}.")

    unknown_keys = sorted(set(loaded) - set(EVAL_CONFIG_DEFAULTS) - EVAL_CONFIG_IGNORED_KEYS)
    if unknown_keys:
        raise ValueError(f"Unknown eval config keys in {config_path}: {unknown_keys}")

    config = dict(EVAL_CONFIG_DEFAULTS)
    config.update({key: value for key, value in loaded.items() if key not in EVAL_CONFIG_IGNORED_KEYS})
    if not config["model"]:
        raise ValueError("Missing required eval config key: model")
    data_files = config.get("data_files") or []
    if isinstance(data_files, str):
        data_files = [data_files]
    if not data_files and config.get("data_file"):
        data_files = [config["data_file"]]
    data_files = [str(data_file) for data_file in data_files if str(data_file).strip()]
    if not data_files:
        raise ValueError("Missing required eval config key: data_files")
    config["data_files"] = data_files
    config["data_file"] = data_files[0]
    if config["backend"] not in ["vllm", "transformers"]:
        raise ValueError("backend must be either 'vllm' or 'transformers'")

    args = argparse.Namespace(**config)
    args.config_path = config_path
    hyperbolic_settings = resolve_hyperbolic_settings_from_model_config(args.model)
    args.hyperbolic_logits = hyperbolic_settings["hyperbolic_logits"]
    args.hyperbolic_curvature = hyperbolic_settings["hyperbolic_curvature"]
    if args.hyperbolic_logits and args.backend != "transformers":
        raise ValueError("Model config has hyperbolic_logits=true, so eval backend must be 'transformers'.")
    return args


def clone_args_for_dataset(args, data_file):
    dataset_args = argparse.Namespace(**vars(args))
    dataset_args.data_file = data_file
    dataset_args = resolve_output_paths(dataset_args)
    dataset_args.main_log_path = dataset_args.log_path
    if getattr(dataset_args, "distributed", False) and not dataset_args.is_main_process:
        dataset_args.log_path = make_rank_log_path(dataset_args.log_path, dataset_args.rank)
    return dataset_args


def run_single_dataset_eval(args, data_file, dataset_index, num_datasets):
    dataset_args = clone_args_for_dataset(args, data_file)
    log_file = setup_logging(dataset_args.log_path)
    try:
        print("DATASET_EVAL_START ===")
        print("dataset_index ===", dataset_index + 1, "/", num_datasets)
        print("dataset_name ===", infer_eval_dataset_name(dataset_args.data_file))
        print("data_file ===", dataset_args.data_file)
        print("run_name ===", dataset_args.run_name)
        print("config_path ===", dataset_args.config_path)
        print("prediction_path ===", dataset_args.prediction_path)
        print("metrics_path ===", dataset_args.metrics_path)
        print("log_path ===", dataset_args.log_path)
        print(
            "distributed ===",
            {
                "rank": dataset_args.rank,
                "world_size": dataset_args.world_size,
                "local_rank": dataset_args.local_rank,
            },
        )
        metrics = test_hendrycks_math(
            model=dataset_args.model,
            data_path=dataset_args.data_file,
            remainder=dataset_args.remainder,
            n_groups=dataset_args.n_groups,
            batch_size=dataset_args.batch_size,
            tensor_parallel_size=dataset_args.tensor_parallel_size,
            args=dataset_args,
        )
        if dataset_args.is_main_process:
            print("FINAL_EVAL_RESULT ===")
            print("dataset_name:", metrics["dataset_name"])
            print("acc:", metrics["acc"])
            print("length:", metrics["length"])
            print("prediction_path:", metrics["prediction_path"])
            print("metrics_path:", metrics["metrics_path"])
            print("log_path:", metrics["log_path"])
        else:
            print(f"RANK_{dataset_args.rank}_EVAL_DONE ===")
            print("dataset_name:", metrics["dataset_name"])
            print("shard_prediction_path:", metrics["prediction_path"])
            print("shard_metrics_path:", metrics["metrics_path"])
        distributed_barrier(dataset_args)
        return metrics
    except Exception:
        print("EVAL_FAILED ===", file=sys.stderr)
        print("dataset:", data_file, file=sys.stderr)
        traceback.print_exc()
        print("log_path:", dataset_args.log_path, file=sys.stderr)
        raise
    finally:
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        log_file.close()


def write_and_print_summary(args, all_metrics):
    summary = []
    for metrics in all_metrics:
        summary.append(
            {
                "dataset_name": metrics["dataset_name"],
                "data_file": metrics["data_file"],
                "acc": metrics["acc"],
                "length": metrics["length"],
                "invalid_outputs": metrics["invalid_outputs"],
                "prediction_path": metrics["prediction_path"],
                "metrics_path": metrics["metrics_path"],
                "log_path": metrics["log_path"],
            }
        )

    summary_dir = os.path.normpath(args.model)
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, f"summary_{args.timestamp}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("ALL_EVAL_RESULTS ===")
    for item in summary:
        print(
            f"{item['dataset_name']}: "
            f"acc={item['acc']}, length={item['length']}, invalid={item['invalid_outputs']}"
        )
        print("  prediction_path:", item["prediction_path"])
        print("  metrics_path:", item["metrics_path"])
    print("summary_path:", summary_path)
    return summary_path


def main():
    args = parse_args()
    import_runtime_dependencies(args.backend)
    args = setup_distributed_context(args)
    all_metrics = []
    try:
        for dataset_index, data_file in enumerate(args.data_files):
            metrics = run_single_dataset_eval(args, data_file, dataset_index, len(args.data_files))
            all_metrics.append(metrics)
        if args.is_main_process:
            write_and_print_summary(args, all_metrics)
    finally:
        finalize_distributed(args)


if __name__ == "__main__":
    main()
