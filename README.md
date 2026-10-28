# SHPO

Step-wise preference optimization with a hyperbolic LM head, based on Step-DPO.

## Dependencies

Python 3.10. Core dependencies: `requirements.txt`; data preparation and vLLM dependencies: `requirements-data.txt`.

## Input data and models

- Training model: `models/Qwen2.5-0.5B`; data preparation/reference model: `models/Qwen2.5-7B`. Paths can be changed in the YAML configs.
- DeepMath Parquet files: `data/raw/DeepMath-103K/data`.
- Evaluation JSONL: each row requires `instruction` and `answer`. Set file paths in `configs/eval_math.yaml`.

Training data uses JSON or JSONL:

```json
{"prompt": "Question", "context": "Previous steps", "chosen": "Correct next step", "rejected": "Incorrect next step", "meta": {"step_index": 0, "num_steps": 1}}
```

Preserve `step_index` and `num_steps`: they identify final steps for SFT. Models and datasets are obtained separately.

## Data preparation

Set model and input paths in the two configs, then run from the project root:

```bash
python data_pipeline/generate_deepmath_step_dpo_basic.py --config configs/deepmath_step_dpo_basic.yaml
python data_pipeline/prune_isla.py --config configs/isla_prune.yaml --stage all
```

The pruned training data is written to `data/processed/deepmath_step_dpo_basic/isla_pruned/step_dpo_triples_6000_isla.jsonl`.

## Training

Edit `configs/train.yaml`: `model_name_or_path`, `data_path`, `output_dir`, and training hyperparameters. The current `dpo_num_train_epochs` is `2000`; set the intended duration before running.

```bash
accelerate launch --num_processes 1 --num_machines 1 --mixed_precision bf16 train.py configs/train.yaml
# Four GPUs:
accelerate launch --multi_gpu --num_processes 4 --num_machines 1 --mixed_precision bf16 train.py configs/train.yaml
```

Nonzero `sft_loss_weight` runs SFT before DPO. The final model is saved to `outputs/step-dpo`, with the SFT checkpoint under `sft_checkpoint/`.

## Evaluation

Edit `model` and `data_files` in `configs/eval_math.yaml`. Hyperbolic models require `backend: transformers`.

```bash
python eval_math.py configs/eval_math.yaml
# Four GPUs:
accelerate launch --multi_gpu --num_processes 4 --num_machines 1 eval_math.py configs/eval_math.yaml
```

Predictions and metrics: `eval_results/`. Runtime logs: `logs/`.

## Attribution and licenses

Based on [Step-DPO](https://github.com/JIA-Lab-research/Step-DPO). See [LICENSE](LICENSE), [data license](licenses/DATA_LICENSE), and [weight license](licenses/WEIGHT_LICENSE).
