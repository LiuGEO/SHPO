import atexit
import gc
import logging
import os
import random
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import transformers
from alignment import (
    DataArguments,
    DPOConfig,
    H4ArgumentParser,
    ModelArguments,
    get_checkpoint,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
    get_tokenizer,
)
from datasets import load_dataset
from src.hyperbolic_lm_head import save_hyperbolic_lm_scales_to_config
from stepdpo_trainer import (
    StepDPOTrainer,
    StepSFTDataCollator,
    StepSFTTrainer,
    get_dpo_hyperbolic_scale_learning_rate,
    get_sft_hyperbolic_scale_learning_rate,
    should_train_hyperbolic_lm_scales,
)
from transformers import AutoModelForCausalLM, set_seed
from transformers.trainer_utils import SchedulerType

logger = logging.getLogger(__name__)


def is_final_step_example(example):
    meta = example.get("meta")
    if not isinstance(meta, dict):
        meta = {}

    step_index = example.get("step_index")
    if step_index is None:
        step_index = meta.get("step_index")
    num_steps = example.get("num_steps")
    if num_steps is None:
        num_steps = meta.get("num_steps")

    try:
        step_index = int(step_index)
        num_steps = int(num_steps)
    except (TypeError, ValueError):
        return False
    return num_steps > 0 and step_index == num_steps - 1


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


def get_output_dir_second_segment(output_dir):
    output_path = Path(output_dir)
    if output_path.is_absolute():
        try:
            output_path = output_path.relative_to(Path.cwd())
        except ValueError:
            pass

    output_parts = output_path.parts
    if len(output_parts) < 2:
        raise ValueError(
            "output_dir must include at least two path segments so the second segment "
            f"can be used as the log name: {output_dir}"
        )
    return output_parts[1]


def setup_local_training_log(output_dir):
    os.makedirs("logs", exist_ok=True)
    log_name = get_output_dir_second_segment(output_dir)
    log_path = os.path.join("logs", f"{log_name}.log")
    log_file = open(log_path, "a", encoding="utf-8", buffering=1)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = TeeStream(original_stdout, log_file)
    sys.stderr = TeeStream(original_stderr, log_file)

    def restore_streams():
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()

    atexit.register(restore_streams)
    return log_path


def is_main_process():
    return os.environ.get("RANK", "0") == "0"


def copy_yaml_config_to_output_dir(config_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    destination_path = os.path.join(output_dir, os.path.basename(config_path))
    if os.path.abspath(config_path) != os.path.abspath(destination_path):
        shutil.copy2(config_path, destination_path)
    return destination_path

def apply_step_wise_chat_template(
    example,
    tokenizer,
    task,
    prompt,
    auto_insert_empty_system_msg: bool = True
):
    assert task in ["dpo"]
    if prompt == 'alpaca':
        prompt_input = (
            "Below is an instruction that describes a task, paired with an input that provides further context. "
            "Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:"
        )
        prompt_no_input = (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Response:"
        )
    elif prompt == 'deepseek-math':
        prompt_input = None
        prompt_no_input = "User: {instruction}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n\nAssistant:"
    elif prompt == 'qwen2-boxed':
        prompt_input = None
        prompt_no_input = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{instruction}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    text_chosen = example['chosen']
    text_rejected = example['rejected']
    raw_prompt = example['prompt']
    initial_reason_steps = example.get("initial_reason_steps", example.get("context", ""))
    if initial_reason_steps is None:
        initial_reason_steps = ""
    initial_reason_steps = initial_reason_steps.strip()
    sft_active = is_final_step_example(example)

    if prompt == 'alpaca':
        sft_template_prefix = prompt_no_input.split("{instruction}", 1)[0]
        sft_template_suffix = prompt_no_input.split("{instruction}", 1)[1]
        if len(initial_reason_steps) == 0:
            new_example = {
                'prompt': prompt_no_input.format(instruction=raw_prompt),
                'chosen': text_chosen,
                'rejected': text_rejected,
            }
        else:
            new_example = {
                'prompt': prompt_no_input.format(instruction=raw_prompt) + "\n" + initial_reason_steps,
                'chosen': text_chosen,
                'rejected': text_rejected,
            }
        sft_context = initial_reason_steps
        if sft_context:
            sft_template_suffix += "\n"
    elif prompt == 'deepseek-math':
        sft_template_prefix = prompt_no_input.split("{instruction}", 1)[0]
        sft_template_suffix = prompt_no_input.split("{instruction}", 1)[1]
        if len(initial_reason_steps) == 0:
            new_example = {
                'prompt': prompt_no_input.format(instruction=raw_prompt),
                'chosen': text_chosen,
                'rejected': text_rejected,
            }
        else:
            new_example = {
                'prompt': prompt_no_input.format(instruction=raw_prompt) + " " + initial_reason_steps,
                'chosen': text_chosen,
                'rejected': text_rejected,
            }
        sft_context = initial_reason_steps
        if sft_context:
            sft_template_suffix += " "
    elif prompt == 'qwen2-boxed':
        sft_template_prefix = prompt_no_input.split("{instruction}", 1)[0]
        sft_template_suffix = prompt_no_input.split("{instruction}", 1)[1]
        if len(initial_reason_steps) == 0:
            new_example = {
                'prompt': prompt_no_input.format(instruction=raw_prompt),
                'chosen': text_chosen,
                'rejected': text_rejected,
            }
        else:
            new_example = {
                'prompt': prompt_no_input.format(instruction=raw_prompt) + initial_reason_steps,
                'chosen': text_chosen,
                'rejected': text_rejected,
            }
        sft_context = initial_reason_steps
    new_example.update(
        {
            "sft_template_prefix": sft_template_prefix,
            "sft_prompt": raw_prompt,
            "sft_template_suffix": sft_template_suffix,
            "sft_context": sft_context,
            "sft_chosen": text_chosen,
            "sft_active": int(bool(sft_active)),
        }
    )
    return new_example

@dataclass
class StepDPOConfig(DPOConfig):
    data_path: str = field(default="xinlai/math-step-dpo-10K")
    prompt: str = field(default="alpaca")
    hyperbolic_loss_weight: float = field(default=1.0)
    hyperbolic_triplet_margin: float = field(default=0.0)
    hyperbolic_curvature: float = field(default=1.0)
    hyperbolic_hidden_layer: int = field(default=-1)
    hyperbolic_logits: bool = field(default=False)
    hyperbolic_scale_learning_rate: float = field(default=1.0e-5)
    dpo_hyperbolic_scale_learning_rate: Optional[float] = field(default=None)
    hyperbolic_hidden_scale_init: Optional[float] = field(default=None)
    hyperbolic_weight_scale_init: Optional[float] = field(default=None)
    hyperbolic_diagnostic_sample_tokens: int = field(default=16)
    hyperbolic_diagnostic_sample_vocab: int = field(default=2048)
    sft_loss_weight: float = field(default=0.0)
    sft_learning_rate: Optional[float] = field(default=None)
    sft_num_train_epochs: Optional[float] = field(default=None)
    sft_per_device_train_batch_size: Optional[int] = field(default=None)
    sft_gradient_accumulation_steps: Optional[int] = field(default=None)
    sft_lr_scheduler_type: Optional[str] = field(default=None)
    sft_warmup_ratio: Optional[float] = field(default=None)
    sft_warmup_steps: Optional[int] = field(default=None)
    dpo_learning_rate: Optional[float] = field(default=None)
    dpo_num_train_epochs: Optional[float] = field(default=None)
    dpo_per_device_train_batch_size: Optional[int] = field(default=None)
    dpo_ref_log_prob_batch_size: Optional[int] = field(default=None)
    dpo_gradient_accumulation_steps: Optional[int] = field(default=None)
    dpo_lr_scheduler_type: Optional[str] = field(default=None)
    dpo_warmup_ratio: Optional[float] = field(default=None)
    dpo_warmup_steps: Optional[int] = field(default=None)


CONFIG_EXTENSIONS = (".yaml", ".yml")
STAGES = ("sft", "dpo")
STAGE_TRAINING_ARGUMENTS = (
    "learning_rate",
    "num_train_epochs",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "lr_scheduler_type",
    "warmup_ratio",
    "warmup_steps",
)
SFT_COLUMNS = [
    "sft_template_prefix",
    "sft_prompt",
    "sft_template_suffix",
    "sft_context",
    "sft_chosen",
    "sft_active",
]


def parse_yaml_config(parser):
    if len(sys.argv) != 2 or not sys.argv[1].lower().endswith(CONFIG_EXTENSIONS):
        raise ValueError(
            "train.py now runs from a single YAML config file. "
            "Usage: python train.py configs/train.yaml"
        )

    config_path = os.path.abspath(sys.argv[1])
    return (*parser.parse_yaml_file(config_path), config_path)


def resolve_stage_training_args(training_args):
    """Resolve missing stage-specific values from the shared Trainer arguments once."""
    for stage in STAGES:
        for argument_name in STAGE_TRAINING_ARGUMENTS:
            stage_argument_name = f"{stage}_{argument_name}"
            if getattr(training_args, stage_argument_name) is None:
                setattr(training_args, stage_argument_name, getattr(training_args, argument_name))


def apply_stage_training_args(training_args, stage):
    if stage not in STAGES:
        raise ValueError(f"Unknown training stage: {stage}")

    applied = {}
    for argument_name in STAGE_TRAINING_ARGUMENTS:
        value = getattr(training_args, f"{stage}_{argument_name}")
        if argument_name == "lr_scheduler_type":
            value = SchedulerType(value)
        setattr(training_args, argument_name, value)
        applied[argument_name] = value.value if isinstance(value, SchedulerType) else value

    if not 0.0 <= float(training_args.warmup_ratio) <= 1.0:
        raise ValueError(f"{stage}_warmup_ratio must be between 0 and 1.")
    if int(training_args.warmup_steps) < 0:
        raise ValueError(f"{stage}_warmup_steps must be non-negative.")
    logger.info(f"{stage.upper()} core training arguments: {applied}")


def log_hyperbolic_scale_training_mode(training_args):
    sft_scale_lr = get_sft_hyperbolic_scale_learning_rate(training_args)
    dpo_scale_lr = get_dpo_hyperbolic_scale_learning_rate(training_args)
    logger.info(
        "Hyperbolic LM scale training: SFT=%s (lr=%s), DPO=%s (effective lr=%s)",
        should_train_hyperbolic_lm_scales(sft_scale_lr),
        sft_scale_lr,
        should_train_hyperbolic_lm_scales(dpo_scale_lr),
        dpo_scale_lr,
    )


def is_sft_training_example(example):
    return StepDPOTrainer._is_sft_active(example.get("sft_active", 0))


def has_sft_labels(example):
    return any(label != -100 for label in example["labels"][1:])


def tokenize_sft_row(
    features,
    tokenizer,
    max_prompt_length,
    max_completion_length,
    max_length,
    add_special_tokens,
):
    tokenized = StepDPOTrainer.tokenize_row(
        features,
        processing_class=tokenizer,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        add_special_tokens=add_special_tokens,
    )
    input_ids = tokenized["sft_input_ids"]
    labels = tokenized["sft_labels"]
    if max_length is not None and len(input_ids) > max_length:
        input_ids = input_ids[-max_length:]
        labels = labels[-max_length:]
    return {"input_ids": input_ids, "labels": labels}


def remove_sft_columns(dataset):
    columns_to_remove = [column for column in SFT_COLUMNS if column in dataset.column_names]
    if columns_to_remove:
        return dataset.remove_columns(columns_to_remove)
    return dataset


def save_model_with_hyperbolic_config(trainer, output_dir, hyperbolic_logits, hyperbolic_curvature):
    hyperbolic_curvature = float(hyperbolic_curvature)
    if trainer.accelerator.is_main_process:
        model_to_save = trainer.accelerator.unwrap_model(trainer.model)
        model_to_save.config.hyperbolic_logits = bool(hyperbolic_logits)
        model_to_save.config.hyperbolic_curvature = hyperbolic_curvature
        scale_values = {}
        if hyperbolic_logits:
            scale_values = save_hyperbolic_lm_scales_to_config(model_to_save)
        if scale_values:
            logger.info(f"Hyperbolic LM scales saved to config: {scale_values}")
        logger.info(f"Hyperbolic logits saved to config: {model_to_save.config.hyperbolic_logits}")
        logger.info(f"Hyperbolic curvature saved to config: {model_to_save.config.hyperbolic_curvature}")
    trainer.save_model(output_dir)
    trainer.accelerator.wait_for_everyone()
    if trainer.accelerator.is_main_process:
        model_to_save = trainer.accelerator.unwrap_model(trainer.model)
        model_to_save.config.use_cache = True
        model_to_save.config.hyperbolic_logits = bool(hyperbolic_logits)
        model_to_save.config.hyperbolic_curvature = hyperbolic_curvature
        if hyperbolic_logits:
            save_hyperbolic_lm_scales_to_config(model_to_save)
        model_to_save.config.save_pretrained(output_dir)


def build_sft_dataset(train_dataset, tokenizer, training_args, data_args):
    sft_dataset = train_dataset.filter(
        is_sft_training_example,
        num_proc=data_args.preprocessing_num_workers,
        desc="Selecting complete final-step SFT samples",
    )
    if len(sft_dataset) == 0:
        raise ValueError(
            "sft_loss_weight is non-zero, but no complete final-step SFT samples were found "
            "(expected step_index == num_steps - 1)."
        )

    max_completion_length = getattr(training_args, "max_completion_length", None)
    sft_dataset = sft_dataset.map(
        tokenize_sft_row,
        fn_kwargs={
            "tokenizer": tokenizer,
            "max_prompt_length": training_args.max_prompt_length,
            "max_completion_length": max_completion_length,
            "max_length": training_args.max_length,
            "add_special_tokens": False,
        },
        num_proc=data_args.preprocessing_num_workers,
        remove_columns=sft_dataset.column_names,
        desc="Tokenizing SFT samples",
    )
    sft_dataset = sft_dataset.filter(
        has_sft_labels,
        num_proc=data_args.preprocessing_num_workers,
        desc="Filtering empty SFT labels",
    )
    if len(sft_dataset) == 0:
        raise ValueError("All SFT samples became empty after tokenization/truncation.")
    return sft_dataset


def run_sft_stage(model_args, data_args, training_args, model_kwargs, tokenizer, train_dataset):
    apply_stage_training_args(training_args, "sft")
    sft_output_dir = os.path.join(training_args.output_dir, "sft_checkpoint")
    logger.info("*** Stage 1/2: SFT training ***")
    logger.info(f"SFT checkpoint will be saved to {sft_output_dir}")
    sft_dataset = build_sft_dataset(train_dataset, tokenizer, training_args, data_args)
    logger.info(f"SFT active training samples: {len(sft_dataset)}")

    original_output_dir = training_args.output_dir
    original_remove_unused_columns = training_args.remove_unused_columns
    original_logging_steps = training_args.logging_steps
    training_args.logging_steps = max(1, int(float(original_logging_steps) * 0.1))
    logger.info(
        f"SFT logging_steps set to {training_args.logging_steps} "
        f"(10% of configured logging_steps={original_logging_steps}, floored)."
    )
    training_args.output_dir = sft_output_dir
    training_args.remove_unused_columns = False
    sft_model = None
    sft_trainer = None
    try:
        sft_model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path, **model_kwargs)
        peft_config = get_peft_config(model_args)
        if peft_config is not None:
            from peft import get_peft_model

            sft_model = get_peft_model(sft_model, peft_config)

        sft_trainer = StepSFTTrainer(
            model=sft_model,
            args=training_args,
            train_dataset=sft_dataset,
            tokenizer=tokenizer,
            data_collator=StepSFTDataCollator(tokenizer.pad_token_id),
        )
        train_result = sft_trainer.train()
        metrics = train_result.metrics
        metrics["sft_train_samples"] = len(sft_dataset)
        sft_trainer.log_metrics("sft_train", metrics)
        sft_trainer.save_metrics("sft_train", metrics)
        sft_trainer.save_state()
        save_model_with_hyperbolic_config(
            sft_trainer,
            sft_output_dir,
            training_args.hyperbolic_logits,
            training_args.hyperbolic_curvature,
        )
    finally:
        training_args.output_dir = original_output_dir
        training_args.remove_unused_columns = original_remove_unused_columns
        training_args.logging_steps = original_logging_steps

    if sft_trainer is not None:
        del sft_trainer
    if sft_model is not None:
        del sft_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("*** Stage 1/2 complete ***")
    return sft_output_dir


def run_dpo_stage(
    model_args,
    training_args,
    model_kwargs,
    tokenizer,
    train_dataset,
    eval_dataset,
    model_path,
    last_checkpoint,
):
    apply_stage_training_args(training_args, "dpo")
    logger.info("*** Stage 2/2: DPO training ***")
    logger.info(f"DPO policy initial model: {model_path}")
    training_args.sft_loss_weight = 0.0
    dpo_train_dataset = remove_sft_columns(train_dataset)
    dpo_eval_dataset = None if eval_dataset is None else remove_sft_columns(eval_dataset)

    ref_model = model_path
    ref_model_kwargs = model_kwargs
    if training_args.precompute_ref_log_probs is True:
        ref_model = None
        ref_model_kwargs = None
    elif model_args.use_peft is True:
        ref_model = None
        ref_model_kwargs = None

    trainer = StepDPOTrainer(
        model_path,
        ref_model,
        model_init_kwargs=model_kwargs,
        ref_model_init_kwargs=ref_model_kwargs,
        args=training_args,
        beta=training_args.beta,
        train_dataset=dpo_train_dataset,
        eval_dataset=dpo_eval_dataset,
        tokenizer=tokenizer,
        max_length=training_args.max_length,
        max_prompt_length=training_args.max_prompt_length,
        peft_config=get_peft_config(model_args),
        loss_type=training_args.loss_type,
    )

    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(dpo_train_dataset)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()
    return trainer, dpo_eval_dataset


def main():
    parser = H4ArgumentParser((ModelArguments, DataArguments, StepDPOConfig))
    model_args, data_args, training_args, config_path = parse_yaml_config(parser)
    resolve_stage_training_args(training_args)
    log_path = setup_local_training_log(training_args.output_dir)

    #######
    # Setup
    #######
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()
    logger.info(f"Training log saved to {log_path}")
    log_hyperbolic_scale_training_mode(training_args)

    # Log on each process the small summary:
    logger.info(f"Model parameters {model_args}")
    logger.info(f"Data parameters {data_args}")
    logger.info(f"Training/evaluation parameters {training_args}")

    # Check for last checkpoint
    last_checkpoint = get_checkpoint(training_args)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")

    if is_main_process():
        copied_config_path = copy_yaml_config_to_output_dir(config_path, training_args.output_dir)
        logger.info(f"YAML config copied to {copied_config_path}")

    # Set seed for reproducibility
    set_seed(training_args.seed)

    ###############
    # Load datasets
    ###############
    if ".json" in training_args.data_path:
        raw_datasets = load_dataset(
            "json",
            data_files=training_args.data_path.split("||"),
        )
    else:
        raw_datasets = load_dataset(training_args.data_path)

    logger.info(
        f"Training on the following splits: {[split + ' : ' + str(dset.num_rows) for split, dset in raw_datasets.items()]}"
    )
    column_names = list(raw_datasets["train"].features)

    #####################################
    # Load tokenizer and process datasets
    #####################################
    data_args.truncation_side = "left"  # Truncate from left to ensure we don't lose labels in final turn
    tokenizer = get_tokenizer(model_args, data_args)

    #####################
    # Apply chat template
    #####################

    raw_datasets = raw_datasets.map(
        apply_step_wise_chat_template,
        fn_kwargs={
            "tokenizer": tokenizer,
            "task": "dpo",
            "prompt": training_args.prompt,
            "auto_insert_empty_system_msg": data_args.auto_insert_empty_system_msg,
        },
        num_proc=data_args.preprocessing_num_workers,
        remove_columns=column_names,
        desc="Formatting comparisons with prompt template",
    )

    # Log a few random samples from the training set:
    for index in random.sample(range(len(raw_datasets["train"])), 3):
        logger.info(f"Prompt sample {index} of the raw training set:\n\n{raw_datasets['train'][index]['prompt']}")
        logger.info(f"Chosen sample {index} of the raw training set:\n\n{raw_datasets['train'][index]['chosen']}")
        logger.info(f"Rejected sample {index} of the raw training set:\n\n{raw_datasets['train'][index]['rejected']}")

    torch_dtype = (
        model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
    )
    quantization_config = get_quantization_config(model_args)

    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        torch_dtype=torch_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
    )
    attn_implementation = getattr(model_args, "attn_implementation", None)
    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation
    elif getattr(model_args, "use_flash_attention_2", False):
        model_kwargs["attn_implementation"] = "flash_attention_2"

    model_path = model_args.model_name_or_path
    run_sft_first = float(training_args.sft_loss_weight) != 0.0
    if run_sft_first:
        model_path = run_sft_stage(
            model_args=model_args,
            data_args=data_args,
            training_args=training_args,
            model_kwargs=model_kwargs,
            tokenizer=tokenizer,
            train_dataset=raw_datasets["train"],
        )
        last_checkpoint = None
    else:
        logger.info("sft_loss_weight is 0; skipping the SFT stage.")

    trainer, dpo_eval_dataset = run_dpo_stage(
        model_args=model_args,
        training_args=training_args,
        model_kwargs=model_kwargs,
        tokenizer=tokenizer,
        train_dataset=raw_datasets["train"],
        eval_dataset=raw_datasets["test"] if "test" in raw_datasets.keys() else None,
        model_path=model_path,
        last_checkpoint=last_checkpoint,
    )

    logger.info("*** Training complete ***")

    ##############
    # Save model
    ##############
    logger.info("*** Save model ***")
    save_model_with_hyperbolic_config(
        trainer,
        training_args.output_dir,
        training_args.hyperbolic_logits,
        training_args.hyperbolic_curvature,
    )
    logger.info(f"Model saved to {training_args.output_dir}")

    ##########
    # Evaluate
    ##########
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        metrics = trainer.evaluate()
        metrics["eval_samples"] = len(dpo_eval_dataset)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    logger.info("*** Training complete! ***")


if __name__ == "__main__":
    main()
