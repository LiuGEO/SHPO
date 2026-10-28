# Modified from trl/trl/trainer/dpo_trainer.py
from typing import Dict, Literal, Optional, Union

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, Trainer
from transformers.trainer import is_sagemaker_mp_enabled
from trl import DPOTrainer
from trl.trainer.dpo_trainer import PreferenceCollator
from trl.trainer.utils import pad_to_length
from tqdm.auto import tqdm

from src.hyperbolic_lm_head import (
    compute_hyperbolic_lm_logits,
    ensure_trainable_hyperbolic_lm_scales,
    get_hyperbolic_lm_scales,
    get_hyperboloid,
    get_output_embeddings,
    unwrap_model,
)
from src.manifolds import Hyperboloid


def apply_hyperbolic_lm_scale_init(model, args, overwrite: bool = False):
    model = unwrap_model(model)
    config = getattr(model, "config", None)
    if config is None:
        return
    init_mapping = {
        "hyperbolic_hidden_scale_init": "hyperbolic_hidden_scale",
        "hyperbolic_weight_scale_init": "hyperbolic_weight_scale",
    }
    for arg_name, config_name in init_mapping.items():
        value = getattr(args, arg_name, None)
        if value is not None and (overwrite or not hasattr(config, config_name)):
            setattr(config, config_name, float(value))


def should_train_hyperbolic_lm_scales(scale_learning_rate) -> bool:
    return scale_learning_rate is None or float(scale_learning_rate) != 0.0


def get_sft_hyperbolic_scale_learning_rate(args):
    return getattr(args, "hyperbolic_scale_learning_rate", None)


def get_dpo_hyperbolic_scale_learning_rate(args):
    scale_learning_rate = getattr(args, "dpo_hyperbolic_scale_learning_rate", None)
    if scale_learning_rate is None:
        scale_learning_rate = getattr(args, "hyperbolic_scale_learning_rate", None)
    return scale_learning_rate


def set_hyperbolic_lm_scale_requires_grad(model, trainable: bool):
    scale_param_names = {"hidden_scale", "weight_scale"}
    for name, parameter in model.named_parameters():
        if name in scale_param_names or name.rsplit(".", 1)[-1] in scale_param_names:
            parameter.requires_grad_(trainable)


class StepDPOPreferenceCollator(PreferenceCollator):
    """TRL 0.12 PreferenceCollator plus cached reference log-probs."""

    def torch_call(self, examples):
        batch = super().torch_call(examples)
        for key in examples[0]:
            if key.endswith("_logps"):
                batch[key] = torch.tensor([example[key] for example in examples], dtype=torch.float32)
        return batch


class StepSFTDataCollator:
    """Right-pad tokenized SFT rows."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    @staticmethod
    def _right_pad_1d(tensors, padding_value):
        max_length = max(tensor.numel() for tensor in tensors)
        output = torch.full(
            (len(tensors), max_length),
            padding_value,
            dtype=tensors[0].dtype,
        )
        for index, tensor in enumerate(tensors):
            output[index, : tensor.numel()] = tensor
        return output

    def __call__(self, examples):
        input_ids = [torch.tensor(example["input_ids"], dtype=torch.long) for example in examples]
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        return {
            "input_ids": self._right_pad_1d(input_ids, self.pad_token_id),
            "attention_mask": self._right_pad_1d([torch.ones_like(row) for row in input_ids], 0),
            "labels": self._right_pad_1d(labels, -100),
        }


class HyperbolicLMDiagnosticsMixin:
    def _init_hyperbolic_lm_diagnostics(self):
        self.hyperbolic_diagnostic_sample_tokens = int(getattr(self.args, "hyperbolic_diagnostic_sample_tokens", 16))
        self.hyperbolic_diagnostic_sample_vocab = int(getattr(self.args, "hyperbolic_diagnostic_sample_vocab", 2048))
        if self.hyperbolic_diagnostic_sample_tokens < 0 or self.hyperbolic_diagnostic_sample_vocab < 0:
            raise ValueError("hyperbolic diagnostic sample sizes must be non-negative.")

    def _get_hyperboloid(self, device: torch.device, dtype: torch.dtype) -> Hyperboloid:
        return get_hyperboloid(
            manifold=self.hyperboloid,
            curvature=self.hyperbolic_curvature,
            device=device,
            dtype=dtype,
        )

    @staticmethod
    def _sample_evenly(tensor: torch.Tensor, max_rows: int) -> torch.Tensor:
        if max_rows <= 0:
            return tensor[:0]
        flat = tensor.reshape(-1, tensor.size(-1))
        if flat.size(0) <= max_rows:
            return flat
        indices = torch.linspace(0, flat.size(0) - 1, steps=max_rows, device=flat.device).long()
        return flat.index_select(0, indices)

    @staticmethod
    def _scalar_stats(prefix: str, values: torch.Tensor) -> Dict[str, torch.Tensor]:
        values = values.detach().float().reshape(-1)
        finite_values = values[torch.isfinite(values)]
        if finite_values.numel() == 0:
            zero = values.new_zeros(())
            return {
                f"{prefix}/mean": zero,
                f"{prefix}/std": zero,
                f"{prefix}/min": zero,
                f"{prefix}/p50": zero,
                f"{prefix}/p95": zero,
                f"{prefix}/max": zero,
            }
        std = finite_values.std(unbiased=False) if finite_values.numel() > 1 else finite_values.new_zeros(())
        return {
            f"{prefix}/mean": finite_values.mean(),
            f"{prefix}/std": std,
            f"{prefix}/min": finite_values.min(),
            f"{prefix}/p50": torch.quantile(finite_values, 0.50),
            f"{prefix}/p95": torch.quantile(finite_values, 0.95),
            f"{prefix}/max": finite_values.max(),
        }

    def _lorentz_diagnostics(self, prefix: str, manifold: Hyperboloid, points: torch.Tensor) -> Dict[str, torch.Tensor]:
        time = points[..., 0]
        spatial_norm = points[..., 1:].norm(dim=-1)
        constraint_error = (manifold.inner(points, points, keepdim=False) + manifold.k).abs()
        metrics = {}
        metrics.update(self._scalar_stats(f"{prefix}/time", time))
        metrics.update(self._scalar_stats(f"{prefix}/spatial_norm", spatial_norm))
        metrics.update(self._scalar_stats(f"{prefix}/constraint_error", constraint_error))
        return metrics

    def _hyperbolic_lm_diagnostics(
        self,
        model,
        hidden_states_for_logits: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        token_sample = self._sample_evenly(
            hidden_states_for_logits.detach().float(),
            self.hyperbolic_diagnostic_sample_tokens,
        )
        if token_sample.numel() == 0 or self.hyperbolic_diagnostic_sample_vocab <= 0:
            return {}

        lm_head = get_output_embeddings(model)
        weight_sample = self._sample_evenly(
            lm_head.weight.detach().float(),
            self.hyperbolic_diagnostic_sample_vocab,
        ).to(device=token_sample.device)
        if weight_sample.numel() == 0:
            return {}

        hidden_scale, weight_scale = get_hyperbolic_lm_scales(
            model,
            lm_head=lm_head,
            device=token_sample.device,
            dtype=token_sample.dtype,
        )
        manifold = self._get_hyperboloid(token_sample.device, token_sample.dtype)
        hidden_scaled = token_sample * hidden_scale
        weight_scaled = weight_sample * weight_scale
        hidden_lorentz = manifold.expmap0(hidden_scaled)
        weight_lorentz = manifold.expmap0(weight_scaled)
        sampled_logits = -manifold.mydist2_small(hidden_lorentz, weight_lorentz)

        hidden_time_stats = self._scalar_stats("hyperbolic_lm/hidden_lorentz/time", hidden_lorentz[..., 0])
        weight_time_stats = self._scalar_stats("hyperbolic_lm/weight_lorentz/time", weight_lorentz[..., 0])
        logits_stats = self._scalar_stats("hyperbolic_lm/logits_sample", sampled_logits)
        metrics = {
            "hidden_time_mean": hidden_time_stats["hyperbolic_lm/hidden_lorentz/time/mean"],
            "hidden_time_std": hidden_time_stats["hyperbolic_lm/hidden_lorentz/time/std"],
            "weight_time_mean": weight_time_stats["hyperbolic_lm/weight_lorentz/time/mean"],
            "weight_time_std": weight_time_stats["hyperbolic_lm/weight_lorentz/time/std"],
            "logits_sample_mean": logits_stats["hyperbolic_lm/logits_sample/mean"],
            "logits_sample_std": logits_stats["hyperbolic_lm/logits_sample/std"],
        }
        return metrics


class StepSFTTrainer(HyperbolicLMDiagnosticsMixin, Trainer):
    HYPERBOLIC_SCALE_PARAM_NAMES = {"hidden_scale", "weight_scale"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hyperbolic_curvature = float(getattr(self.args, "hyperbolic_curvature", 1.0))
        self.hyperbolic_hidden_layer = int(getattr(self.args, "hyperbolic_hidden_layer", -1))
        self.use_hyperbolic_logits = bool(getattr(self.args, "hyperbolic_logits", False))
        self.hyperbolic_scale_learning_rate = get_sft_hyperbolic_scale_learning_rate(self.args)
        self.train_hyperbolic_lm_scales = should_train_hyperbolic_lm_scales(self.hyperbolic_scale_learning_rate)
        self.hyperboloid = Hyperboloid(k=torch.tensor(self.hyperbolic_curvature, dtype=torch.float32))
        self._stored_metrics = {}
        self._init_hyperbolic_lm_diagnostics()
        if self.use_hyperbolic_logits:
            apply_hyperbolic_lm_scale_init(self.model, self.args, overwrite=True)
            ensure_trainable_hyperbolic_lm_scales(self.model, trainable=self.train_hyperbolic_lm_scales)

    @classmethod
    def _is_hyperbolic_scale_param(cls, name: str) -> bool:
        return name in cls.HYPERBOLIC_SCALE_PARAM_NAMES or name.rsplit(".", 1)[-1] in cls.HYPERBOLIC_SCALE_PARAM_NAMES

    def create_optimizer(self):
        scale_learning_rate = get_sft_hyperbolic_scale_learning_rate(self.args)
        if self.optimizer is not None or scale_learning_rate is None:
            return super().create_optimizer()
        if not should_train_hyperbolic_lm_scales(scale_learning_rate):
            set_hyperbolic_lm_scale_requires_grad(self.model, False)
            return super().create_optimizer()

        opt_model = self.model_wrapped if is_sagemaker_mp_enabled() else self.model
        named_parameters = list(opt_model.named_parameters())
        scale_param_ids = {
            id(parameter)
            for name, parameter in named_parameters
            if self._is_hyperbolic_scale_param(name) and parameter.requires_grad
        }
        if not scale_param_ids:
            return super().create_optimizer()

        decay_parameters = self.get_decay_parameter_names(opt_model)
        optimizer_grouped_parameters = [
            {
                "params": [
                    parameter
                    for name, parameter in named_parameters
                    if id(parameter) not in scale_param_ids and name in decay_parameters and parameter.requires_grad
                ],
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": [
                    parameter
                    for name, parameter in named_parameters
                    if id(parameter) not in scale_param_ids and name not in decay_parameters and parameter.requires_grad
                ],
                "weight_decay": 0.0,
            },
            {
                "params": [
                    parameter
                    for _, parameter in named_parameters
                    if id(parameter) in scale_param_ids and parameter.requires_grad
                ],
                "lr": float(scale_learning_rate),
                "weight_decay": 0.0,
            },
        ]
        optimizer_grouped_parameters = [group for group in optimizer_grouped_parameters if group["params"]]

        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)
        if any(key in optimizer_kwargs for key in ["params", "model", "optimizer_dict"]):
            return super().create_optimizer()

        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        return self.optimizer

    def _store_metrics(self, metrics: Dict[str, torch.Tensor]):
        for key, value in metrics.items():
            if value is None:
                continue
            if not isinstance(value, torch.Tensor):
                value = torch.tensor(value)
            value = value.detach().float()
            if value.numel() != 1:
                value = value.reshape(-1).mean()
            self._stored_metrics.setdefault(key, []).append(value.cpu())

    def log(self, logs: Dict[str, float], *args, **kwargs):
        if self._stored_metrics:
            logs = dict(logs)
            for key, values in self._stored_metrics.items():
                logs[key] = torch.stack([value.reshape(()) for value in values]).mean().item()
            self._stored_metrics.clear()
        return super().log(logs, *args, **kwargs)

    def _sft_hyperbolic_lm_diagnostics(self, model, hidden_states_for_logits: torch.Tensor):
        return self._hyperbolic_lm_diagnostics(model, hidden_states_for_logits)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        model_kwargs = {"output_hidden_states": self.use_hyperbolic_logits}
        outputs = model(**inputs, **model_kwargs)
        if self.use_hyperbolic_logits:
            hidden_states_for_logits = outputs.hidden_states[self.hyperbolic_hidden_layer][:, :-1, :]
            logits = compute_hyperbolic_lm_logits(
                model,
                hidden_states_for_logits,
                manifold=self.hyperboloid,
                curvature=self.hyperbolic_curvature,
            )
            self._store_metrics(self._sft_hyperbolic_lm_diagnostics(model, hidden_states_for_logits))
        else:
            logits = outputs.logits[:, :-1, :]

        shifted_labels = labels[:, 1:].clone()
        if logits.shape[:2] != shifted_labels.shape:
            seq_len = shifted_labels.shape[1]
            logits = logits[:, -seq_len:]

        token_mask = shifted_labels.ne(-100)
        safe_labels = shifted_labels.masked_fill(~token_mask, 0)
        per_token_losses = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            safe_labels.reshape(-1),
            reduction="none",
        ).reshape_as(safe_labels)
        per_token_losses = per_token_losses.masked_fill(~token_mask, 0)
        token_counts = token_mask.sum(dim=-1)
        active_examples = token_counts.gt(0)
        if active_examples.any():
            per_example_losses = per_token_losses.sum(dim=-1) / token_counts.clamp_min(1)
            loss = per_example_losses[active_examples].mean()
        else:
            loss = logits.sum() * 0

        return (loss, outputs) if return_outputs else loss


class StepDPOTrainer(DPOTrainer):
    HYPERBOLIC_SCALE_PARAM_NAMES = {"hidden_scale", "weight_scale"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(self.data_collator, PreferenceCollator) and not isinstance(
            self.data_collator, StepDPOPreferenceCollator
        ):
            self.data_collator = StepDPOPreferenceCollator(
                pad_token_id=self.padding_value,
                return_tensors=getattr(self.data_collator, "return_tensors", "pt"),
            )
        self.hyperbolic_loss_weight = float(getattr(self.args, "hyperbolic_loss_weight", 0.0))
        self.hyperbolic_triplet_margin = float(getattr(self.args, "hyperbolic_triplet_margin", 0.0))
        if self.hyperbolic_triplet_margin < 0:
            raise ValueError("hyperbolic_triplet_margin must be non-negative.")
        self.hyperbolic_curvature = float(getattr(self.args, "hyperbolic_curvature", 1.0))
        self.hyperbolic_hidden_layer = int(getattr(self.args, "hyperbolic_hidden_layer", -1))
        self.use_hyperbolic_logits = bool(getattr(self.args, "hyperbolic_logits", False))
        self.dpo_hyperbolic_scale_learning_rate = get_dpo_hyperbolic_scale_learning_rate(self.args)
        self.train_hyperbolic_lm_scales = should_train_hyperbolic_lm_scales(self.dpo_hyperbolic_scale_learning_rate)
        self.hyperbolic_diagnostic_sample_tokens = int(getattr(self.args, "hyperbolic_diagnostic_sample_tokens", 16))
        self.hyperbolic_diagnostic_sample_vocab = int(getattr(self.args, "hyperbolic_diagnostic_sample_vocab", 2048))
        if self.hyperbolic_diagnostic_sample_tokens < 0 or self.hyperbolic_diagnostic_sample_vocab < 0:
            raise ValueError("hyperbolic diagnostic sample sizes must be non-negative.")
        self.hyperboloid = Hyperboloid(k=torch.tensor(self.hyperbolic_curvature, dtype=torch.float32))
        if self.use_hyperbolic_logits:
            apply_hyperbolic_lm_scale_init(self.model, self.args, overwrite=False)
            ensure_trainable_hyperbolic_lm_scales(self.model, trainable=self.train_hyperbolic_lm_scales)

    def get_train_dataloader(self) -> DataLoader:
        if self.precompute_ref_log_probs and not self._precomputed_train_ref_log_probs:
            ref_batch_size = getattr(self.args, "dpo_ref_log_prob_batch_size", None)
            if ref_batch_size is None:
                ref_batch_size = self.args.per_device_train_batch_size
            ref_batch_size = int(ref_batch_size)
            if ref_batch_size < 1:
                raise ValueError("dpo_ref_log_prob_batch_size must be positive when set.")

            dataloader_params = {
                "batch_size": ref_batch_size,
                "collate_fn": self.data_collator,
                "num_workers": self.args.dataloader_num_workers,
                "pin_memory": self.args.dataloader_pin_memory,
                "shuffle": False,
            }
            data_loader = self.accelerator.prepare(DataLoader(self.train_dataset, **dataloader_params))

            ref_chosen_logps = []
            ref_rejected_logps = []
            desc = f"Train dataset reference log probs (bs={ref_batch_size})"
            for padded_batch in tqdm(iterable=data_loader, desc=desc):
                ref_chosen_logp, ref_rejected_logp = self.compute_ref_log_probs(padded_batch)
                ref_chosen_logp, ref_rejected_logp = self.accelerator.gather_for_metrics(
                    (ref_chosen_logp, ref_rejected_logp)
                )
                ref_chosen_logps.append(ref_chosen_logp.cpu())
                ref_rejected_logps.append(ref_rejected_logp.cpu())

                torch.cuda.empty_cache()
                self.accelerator.free_memory()

            all_ref_chosen_logps = torch.cat(ref_chosen_logps).float().numpy()
            all_ref_rejected_logps = torch.cat(ref_rejected_logps).float().numpy()

            self.train_dataset = self.train_dataset.add_column(
                name="ref_chosen_logps",
                column=all_ref_chosen_logps,
            )
            self.train_dataset = self.train_dataset.add_column(
                name="ref_rejected_logps",
                column=all_ref_rejected_logps,
            )
            self._precomputed_train_ref_log_probs = True

        return super().get_train_dataloader()

    @classmethod
    def _is_hyperbolic_scale_param(cls, name: str) -> bool:
        return name in cls.HYPERBOLIC_SCALE_PARAM_NAMES or name.rsplit(".", 1)[-1] in cls.HYPERBOLIC_SCALE_PARAM_NAMES

    def create_optimizer(self):
        """Use a separate optimizer group for the learnable hyperbolic LM scale parameters."""
        scale_learning_rate = get_dpo_hyperbolic_scale_learning_rate(self.args)
        if self.optimizer is not None or scale_learning_rate is None:
            return super().create_optimizer()
        if not should_train_hyperbolic_lm_scales(scale_learning_rate):
            set_hyperbolic_lm_scale_requires_grad(self.model, False)
            return super().create_optimizer()

        opt_model = self.model_wrapped if is_sagemaker_mp_enabled() else self.model
        named_parameters = list(opt_model.named_parameters())
        scale_param_ids = {
            id(parameter)
            for name, parameter in named_parameters
            if self._is_hyperbolic_scale_param(name) and parameter.requires_grad
        }
        if not scale_param_ids:
            return super().create_optimizer()

        decay_parameters = self.get_decay_parameter_names(opt_model)
        optimizer_grouped_parameters = [
            {
                "params": [
                    parameter
                    for name, parameter in named_parameters
                    if id(parameter) not in scale_param_ids and name in decay_parameters and parameter.requires_grad
                ],
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": [
                    parameter
                    for name, parameter in named_parameters
                    if id(parameter) not in scale_param_ids and name not in decay_parameters and parameter.requires_grad
                ],
                "weight_decay": 0.0,
            },
            {
                "params": [
                    parameter
                    for _, parameter in named_parameters
                    if id(parameter) in scale_param_ids and parameter.requires_grad
                ],
                "lr": float(scale_learning_rate),
                "weight_decay": 0.0,
            },
        ]
        optimizer_grouped_parameters = [group for group in optimizer_grouped_parameters if group["params"]]

        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)
        if any(key in optimizer_kwargs for key in ["params", "model", "optimizer_dict"]):
            return super().create_optimizer()

        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        return self.optimizer

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        for column in [
            "ref_chosen_logps",
            "ref_rejected_logps",
        ]:
            if column not in self._signature_columns:
                self._signature_columns.append(column)

    @staticmethod
    def _is_sft_active(value) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return int(value) == 1
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true"}
        return False

    @staticmethod
    def _tokenize_text(tokenizer, text: str):
        return tokenizer(text or "", add_special_tokens=False)["input_ids"]

    @staticmethod
    def tokenize_row(features, processing_class, max_prompt_length, max_completion_length, add_special_tokens) -> Dict:
        """Tokenize one DPO row using the TRL 0.12 PreferenceCollator format.

        Step-DPO treats chosen/rejected as the next step only, so for decoder-only
        models we keep completions exactly as provided instead of appending EOS.
        """
        tokenizer = processing_class
        for key in ["prompt", "chosen", "rejected"]:
            if not isinstance(features[key], str):
                raise ValueError(f"{key} should be a str but got {type(features[key])}")

        prompt_input_ids = tokenizer(features["prompt"], add_special_tokens=False)["input_ids"]
        chosen_input_ids = tokenizer(features["chosen"], add_special_tokens=False)["input_ids"]
        rejected_input_ids = tokenizer(features["rejected"], add_special_tokens=False)["input_ids"]
        include_sft_fields = any(
            key in features
            for key in [
                "sft_template_prefix",
                "sft_prompt",
                "sft_template_suffix",
                "sft_context",
                "sft_chosen",
                "sft_active",
            ]
        )
        if include_sft_fields:
            sft_prompt_pieces = [
                (features.get("sft_template_prefix", ""), False),
                (features.get("sft_prompt", ""), False),
                (features.get("sft_template_suffix", ""), False),
                (features.get("sft_context", ""), True),
            ]
            sft_prompt_input_ids = []
            sft_prompt_labels = []
            sft_active = StepDPOTrainer._is_sft_active(features.get("sft_active", 0))
            for text, supervise in sft_prompt_pieces:
                piece_input_ids = StepDPOTrainer._tokenize_text(tokenizer, text)
                sft_prompt_input_ids.extend(piece_input_ids)
                if sft_active and supervise:
                    sft_prompt_labels.extend(piece_input_ids)
                else:
                    sft_prompt_labels.extend([-100] * len(piece_input_ids))
            sft_chosen_input_ids = tokenizer(
                features.get("sft_chosen", features["chosen"]),
                add_special_tokens=False,
            )["input_ids"]
            sft_chosen_labels = list(sft_chosen_input_ids) if sft_active else [-100] * len(sft_chosen_input_ids)

        if add_special_tokens:
            if tokenizer.bos_token_id is not None:
                prompt_input_ids = [tokenizer.bos_token_id] + prompt_input_ids
                if include_sft_fields:
                    sft_prompt_input_ids = [tokenizer.bos_token_id] + sft_prompt_input_ids
                    sft_prompt_labels = [-100] + sft_prompt_labels
            if tokenizer.eos_token_id is not None:
                prompt_input_ids = prompt_input_ids + [tokenizer.eos_token_id]
                chosen_input_ids = chosen_input_ids + [tokenizer.eos_token_id]
                rejected_input_ids = rejected_input_ids + [tokenizer.eos_token_id]
                if include_sft_fields:
                    sft_prompt_input_ids = sft_prompt_input_ids + [tokenizer.eos_token_id]
                    sft_prompt_labels = sft_prompt_labels + [-100]
                    sft_chosen_input_ids = sft_chosen_input_ids + [tokenizer.eos_token_id]
                    sft_chosen_labels = sft_chosen_labels + ([tokenizer.eos_token_id] if sft_active else [-100])

        if max_prompt_length is not None:
            prompt_input_ids = prompt_input_ids[-max_prompt_length:]
            if include_sft_fields:
                sft_prompt_input_ids = sft_prompt_input_ids[-max_prompt_length:]
                sft_prompt_labels = sft_prompt_labels[-max_prompt_length:]
        if max_completion_length is not None:
            chosen_input_ids = chosen_input_ids[:max_completion_length]
            rejected_input_ids = rejected_input_ids[:max_completion_length]
            if include_sft_fields:
                sft_chosen_input_ids = sft_chosen_input_ids[:max_completion_length]
                sft_chosen_labels = sft_chosen_labels[:max_completion_length]

        tokenized = {
            "prompt_input_ids": prompt_input_ids,
            "chosen_input_ids": chosen_input_ids,
            "rejected_input_ids": rejected_input_ids,
        }
        if include_sft_fields:
            tokenized.update(
                {
                    "sft_input_ids": sft_prompt_input_ids + sft_chosen_input_ids,
                    "sft_labels": sft_prompt_labels + sft_chosen_labels,
                    "sft_active": int(sft_active),
                }
            )
        return tokenized

    def _get_hyperboloid(self, device: torch.device, dtype: torch.dtype) -> Hyperboloid:
        return get_hyperboloid(
            manifold=self.hyperboloid,
            curvature=self.hyperbolic_curvature,
            device=device,
            dtype=dtype,
        )

    @staticmethod
    def _gather_last_token_hidden(hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lengths = mask.long().sum(dim=-1).clamp_min(1) - 1
        row_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
        return hidden_states[row_idx, lengths]

    @staticmethod
    def _aligned_mydist2_small(manifold: Hyperboloid, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pairwise_dist2 = manifold.mydist2_small(x, y)
        if pairwise_dist2.dim() == 2:
            return pairwise_dist2.diagonal()
        return pairwise_dist2.squeeze(-1)

    @staticmethod
    def _sample_evenly(tensor: torch.Tensor, max_rows: int) -> torch.Tensor:
        if max_rows <= 0:
            return tensor[:0]
        flat = tensor.reshape(-1, tensor.size(-1))
        if flat.size(0) <= max_rows:
            return flat
        indices = torch.linspace(0, flat.size(0) - 1, steps=max_rows, device=flat.device).long()
        return flat.index_select(0, indices)

    @staticmethod
    def _scalar_stats(prefix: str, values: torch.Tensor) -> Dict[str, torch.Tensor]:
        values = values.detach().float().reshape(-1)
        finite_values = values[torch.isfinite(values)]
        if finite_values.numel() == 0:
            zero = values.new_zeros(())
            return {
                f"{prefix}/mean": zero,
                f"{prefix}/std": zero,
                f"{prefix}/min": zero,
                f"{prefix}/p50": zero,
                f"{prefix}/p95": zero,
                f"{prefix}/max": zero,
            }
        std = finite_values.std(unbiased=False) if finite_values.numel() > 1 else finite_values.new_zeros(())
        return {
            f"{prefix}/mean": finite_values.mean(),
            f"{prefix}/std": std,
            f"{prefix}/min": finite_values.min(),
            f"{prefix}/p50": torch.quantile(finite_values, 0.50),
            f"{prefix}/p95": torch.quantile(finite_values, 0.95),
            f"{prefix}/max": finite_values.max(),
        }

    def _lorentz_diagnostics(self, prefix: str, manifold: Hyperboloid, points: torch.Tensor) -> Dict[str, torch.Tensor]:
        time = points[..., 0]
        spatial_norm = points[..., 1:].norm(dim=-1)
        constraint_error = (manifold.inner(points, points, keepdim=False) + manifold.k).abs()
        metrics = {}
        metrics.update(self._scalar_stats(f"{prefix}/time", time))
        metrics.update(self._scalar_stats(f"{prefix}/spatial_norm", spatial_norm))
        metrics.update(self._scalar_stats(f"{prefix}/constraint_error", constraint_error))
        return metrics

    def _hyperbolic_lm_diagnostics(
        self,
        model,
        hidden_states_for_logits: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        token_sample = self._sample_evenly(
            hidden_states_for_logits.detach().float(),
            self.hyperbolic_diagnostic_sample_tokens,
        )
        if token_sample.numel() == 0 or self.hyperbolic_diagnostic_sample_vocab <= 0:
            return {}

        lm_head = get_output_embeddings(model)
        weight_sample = self._sample_evenly(
            lm_head.weight.detach().float(),
            self.hyperbolic_diagnostic_sample_vocab,
        ).to(device=token_sample.device)
        if weight_sample.numel() == 0:
            return {}

        hidden_scale, weight_scale = get_hyperbolic_lm_scales(
            model,
            lm_head=lm_head,
            device=token_sample.device,
            dtype=token_sample.dtype,
        )
        manifold = self._get_hyperboloid(token_sample.device, token_sample.dtype)
        hidden_scaled = token_sample * hidden_scale
        weight_scaled = weight_sample * weight_scale
        hidden_lorentz = manifold.expmap0(hidden_scaled)
        weight_lorentz = manifold.expmap0(weight_scaled)
        sampled_logits = -manifold.mydist2_small(hidden_lorentz, weight_lorentz)

        hidden_time_stats = self._scalar_stats("hyperbolic_lm/hidden_lorentz/time", hidden_lorentz[..., 0])
        weight_time_stats = self._scalar_stats("hyperbolic_lm/weight_lorentz/time", weight_lorentz[..., 0])
        logits_stats = self._scalar_stats("hyperbolic_lm/logits_sample", sampled_logits)
        metrics = {
            "hidden_time_mean": hidden_time_stats["hyperbolic_lm/hidden_lorentz/time/mean"],
            "hidden_time_std": hidden_time_stats["hyperbolic_lm/hidden_lorentz/time/std"],
            "weight_time_mean": weight_time_stats["hyperbolic_lm/weight_lorentz/time/mean"],
            "weight_time_std": weight_time_stats["hyperbolic_lm/weight_lorentz/time/std"],
            "logits_sample_mean": logits_stats["hyperbolic_lm/logits_sample/mean"],
            "logits_sample_std": logits_stats["hyperbolic_lm/logits_sample/std"],
        }
        return metrics

    def concatenated_forward(
        self,
        model,
        batch: Dict[str, Union[list, torch.LongTensor]],
        output_hidden_states: bool = False,
    ):
        """Run the model on concatenated chosen/rejected inputs and optionally return final-token hidden states."""
        num_examples = batch["prompt_input_ids"].shape[0]
        concatenated_batch = self.concatenated_inputs(batch, padding_value=self.padding_value)

        model_kwargs = {}
        if output_hidden_states or self.use_hyperbolic_logits:
            model_kwargs["output_hidden_states"] = True

        if "pixel_values" in concatenated_batch:
            model_kwargs["pixel_values"] = concatenated_batch["pixel_values"]
        if "pixel_attention_mask" in concatenated_batch:
            model_kwargs["pixel_attention_mask"] = concatenated_batch["pixel_attention_mask"]

        prompt_input_ids = concatenated_batch["prompt_input_ids"]
        prompt_attention_mask = concatenated_batch["prompt_attention_mask"]
        completion_input_ids = concatenated_batch["completion_input_ids"]
        completion_attention_mask = concatenated_batch["completion_attention_mask"]
        lm_diagnostics = {}
        if self.is_encoder_decoder:
            if self.use_hyperbolic_logits:
                raise NotImplementedError("Hyperbolic LM logits currently support decoder-only models.")
            labels = completion_input_ids
            labels[completion_attention_mask == 0] = self.label_pad_token_id
            outputs = model(
                input_ids=prompt_input_ids,
                attention_mask=prompt_attention_mask,
                labels=labels,
                **model_kwargs,
            )
            logits = outputs.logits
            loss_mask = completion_attention_mask.bool()
        else:
            input_ids = torch.cat((prompt_input_ids, completion_input_ids), dim=1)
            attention_mask = torch.cat((prompt_attention_mask, completion_attention_mask), dim=1)
            loss_mask = torch.cat(
                (torch.zeros_like(prompt_attention_mask), completion_attention_mask),
                dim=1,
            )

            for i in range(attention_mask.size(0)):
                first_one_idx = torch.nonzero(attention_mask[i])[0].item()
                input_ids[i] = torch.roll(input_ids[i], shifts=-first_one_idx)
                attention_mask[i] = torch.roll(attention_mask[i], shifts=-first_one_idx)
                loss_mask[i] = torch.roll(loss_mask[i], shifts=-first_one_idx)

            empty_cols = torch.sum(attention_mask, dim=0) == 0
            first_empty_col = torch.nonzero(empty_cols)[0].item() if empty_cols.any() else attention_mask.size(1) + 1
            input_ids = input_ids[:, : first_empty_col - 1]
            attention_mask = attention_mask[:, : first_empty_col - 1]
            loss_mask = loss_mask[:, : first_empty_col - 1]

            if self.args.max_length is not None:
                input_ids = input_ids[:, : self.args.max_length]
                attention_mask = attention_mask[:, : self.args.max_length]
                loss_mask = loss_mask[:, : self.args.max_length]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, **model_kwargs)

            if self.use_hyperbolic_logits: #计算双曲logits，用于计算下一步的DPO loss中所输入的token log-probs
                hidden_states_for_logits = outputs.hidden_states[self.hyperbolic_hidden_layer][:, :-1, :]
                logits = compute_hyperbolic_lm_logits(
                    model,
                    hidden_states_for_logits,
                    manifold=self.hyperboloid,
                    curvature=self.hyperbolic_curvature,
                )
                lm_diagnostics = self._hyperbolic_lm_diagnostics(model, hidden_states_for_logits)
            else:
                logits = outputs.logits[:, :-1, :]
            labels = input_ids[:, 1:].clone()
            shifted_loss_mask = loss_mask[:, 1:].bool()

        if logits.shape[:2] != labels.shape[:2]:
            seq_len = labels.shape[1]
            logits = logits[:, -seq_len:]

        labels[~shifted_loss_mask if not self.is_encoder_decoder else ~loss_mask] = 0
        active_loss_mask = shifted_loss_mask if not self.is_encoder_decoder else loss_mask
        per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)
        per_token_logps[~active_loss_mask] = 0
        all_logps = per_token_logps.sum(-1)

        output = {}

        if self.loss_type == "ipo":
            all_logps = all_logps / active_loss_mask.sum(-1)

        output["chosen_logps"] = all_logps[:num_examples]
        output["rejected_logps"] = all_logps[num_examples:]
        output["mean_chosen_logits"] = logits[:num_examples][active_loss_mask[:num_examples]].mean()
        output["mean_rejected_logits"] = logits[num_examples:][active_loss_mask[num_examples:]].mean()
        if lm_diagnostics:
            output["hyperbolic_lm_diagnostics"] = lm_diagnostics

        if output_hidden_states:
            if self.is_encoder_decoder:
                raise NotImplementedError("Hyperbolic hidden-state loss currently supports decoder-only models.")
            hidden_states = outputs.hidden_states[self.hyperbolic_hidden_layer].float()
            prompt_mask = attention_mask.bool() & ~loss_mask.bool()
            prompt_last_hidden = self._gather_last_token_hidden(hidden_states, prompt_mask)[:num_examples]
            full_last_hidden = self._gather_last_token_hidden(hidden_states, attention_mask.bool())
            output["prompt_last_hidden"] = prompt_last_hidden
            output["chosen_last_hidden"] = full_last_hidden[:num_examples]
            output["rejected_last_hidden"] = full_last_hidden[num_examples:]

        return output

    def hyperbolic_triplet_loss(self, model, model_output: Dict[str, torch.Tensor]):
        h_prompt = model_output["prompt_last_hidden"].float()
        h_chosen = model_output["chosen_last_hidden"].float()
        h_rejected = model_output["rejected_last_hidden"].float()

        manifold = self._get_hyperboloid(h_prompt.device, h_prompt.dtype)
        hidden_scale, _ = get_hyperbolic_lm_scales(
            model,
            device=h_prompt.device,
            dtype=h_prompt.dtype,
        )
        h_prompt_scaled = h_prompt * hidden_scale
        h_chosen_scaled = h_chosen * hidden_scale
        h_rejected_scaled = h_rejected * hidden_scale
        prompt_lorentz = manifold.expmap0(h_prompt_scaled)
        chosen_lorentz = manifold.expmap0(h_chosen_scaled)
        rejected_lorentz = manifold.expmap0(h_rejected_scaled)

        chosen_iso_dist = manifold.dist_iso(prompt_lorentz, chosen_lorentz)
        rejected_iso_dist = manifold.dist_iso(prompt_lorentz, rejected_lorentz)
        triplet_margin = chosen_iso_dist.new_tensor(self.hyperbolic_triplet_margin)
        triplet_losses = F.relu(chosen_iso_dist - rejected_iso_dist + triplet_margin)

        chosen_dist2 = self._aligned_mydist2_small(manifold, prompt_lorentz, chosen_lorentz)
        rejected_dist2 = self._aligned_mydist2_small(manifold, prompt_lorentz, rejected_lorentz)
        hyperbolic_logits = rejected_dist2 - chosen_dist2

        metrics = {
            "hyperbolic_loss": triplet_losses.mean(),
            "hyperbolic/iso_chosen": chosen_iso_dist.mean(),
            "hyperbolic/iso_rejected": rejected_iso_dist.mean(),
            "hyperbolic/margin": (rejected_iso_dist - chosen_iso_dist).mean(),
            "hyperbolic/target_margin": triplet_margin,
            "hyperbolic/logits": hyperbolic_logits.mean(),
            "hyperbolic/dist2_chosen": chosen_dist2.mean(),
            "hyperbolic/dist2_rejected": rejected_dist2.mean(),
            "hyperbolic_triplet/hidden_scale": hidden_scale.detach(),
            "hyperbolic_triplet/prompt_raw_norm": h_prompt.norm(dim=-1).mean(),
            "hyperbolic_triplet/chosen_raw_norm": h_chosen.norm(dim=-1).mean(),
            "hyperbolic_triplet/rejected_raw_norm": h_rejected.norm(dim=-1).mean(),
            "hyperbolic_triplet/prompt_scaled_norm": h_prompt_scaled.norm(dim=-1).mean(),
            "hyperbolic_triplet/chosen_scaled_norm": h_chosen_scaled.norm(dim=-1).mean(),
            "hyperbolic_triplet/rejected_scaled_norm": h_rejected_scaled.norm(dim=-1).mean(),
            "hyperbolic_triplet/prompt_lorentz_time": prompt_lorentz[..., 0].mean(),
            "hyperbolic_triplet/chosen_lorentz_time": chosen_lorentz[..., 0].mean(),
            "hyperbolic_triplet/rejected_lorentz_time": rejected_lorentz[..., 0].mean(),
        }
        return triplet_losses, metrics

    def get_batch_loss_metrics(
        self,
        model,
        batch: Dict[str, Union[list, torch.LongTensor]],
        train_eval: Literal["train", "eval"] = "train",
    ):
        metrics = {}
        use_hyperbolic_loss = self.hyperbolic_loss_weight != 0
        model_output = self.concatenated_forward(model, batch, output_hidden_states=use_hyperbolic_loss)

        if "ref_chosen_logps" in batch and "ref_rejected_logps" in batch:
            ref_chosen_logps = batch["ref_chosen_logps"]
            ref_rejected_logps = batch["ref_rejected_logps"]
        elif self.precompute_ref_log_probs:
            raise ValueError(
                "precompute_ref_log_probs=True but this batch has no precomputed reference log-probs. "
                "Call get_train_dataloader()/get_eval_dataloader() before training/evaluation so the dataset is annotated."
            )
        else:
            ref_chosen_logps, ref_rejected_logps = self.compute_ref_log_probs(batch)

        dpo_losses, chosen_rewards, rejected_rewards = self.dpo_loss(
            model_output["chosen_logps"], model_output["rejected_logps"], ref_chosen_logps, ref_rejected_logps
        )
        reward_accuracies = (chosen_rewards > rejected_rewards).float()
        losses = dpo_losses

        prefix = "eval_" if train_eval == "eval" else ""
        if use_hyperbolic_loss:
            hyperbolic_losses, hyperbolic_metrics = self.hyperbolic_triplet_loss(model, model_output)
            losses = losses + self.hyperbolic_loss_weight * hyperbolic_losses
            for key, value in hyperbolic_metrics.items():
                metrics[f"{prefix}{key}"] = value.detach().cpu()
            metrics[f"{prefix}hyperbolic/weight"] = torch.tensor(self.hyperbolic_loss_weight)

        for key, value in model_output.get("hyperbolic_lm_diagnostics", {}).items():
            metrics[f"{prefix}{key}"] = value.detach().cpu()

        metrics[f"{prefix}loss/dpo"] = dpo_losses.detach().mean().cpu()
        metrics[f"{prefix}rewards/chosen"] = chosen_rewards.mean().cpu()
        metrics[f"{prefix}rewards/rejected"] = rejected_rewards.mean().cpu()
        metrics[f"{prefix}rewards/accuracies"] = reward_accuracies.mean().cpu()
        metrics[f"{prefix}rewards/margins"] = (chosen_rewards - rejected_rewards).mean().cpu()
        metrics[f"{prefix}logps/chosen"] = model_output["chosen_logps"].detach().mean().cpu()
        metrics[f"{prefix}logps/rejected"] = model_output["rejected_logps"].detach().mean().cpu()
        metrics[f"{prefix}logits/chosen"] = model_output["mean_chosen_logits"].detach().cpu()
        metrics[f"{prefix}logits/rejected"] = model_output["mean_rejected_logits"].detach().cpu()
        return losses.mean(), metrics
