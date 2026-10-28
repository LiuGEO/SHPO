#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


LOGGER = logging.getLogger("select_isla_from_scores")

PROJECT_ROOT = Path(__file__).absolute().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "deepmath_step_dpo_basic" / "isla_pruned"
DEFAULT_SCORES_PATH = DEFAULT_DATA_DIR / "step_dpo_triples_6000_isla_scores.jsonl"
DEFAULT_OUTPUT_PATH = DEFAULT_DATA_DIR / "step_dpo_triples_6000_isla_keep0.2.jsonl"
DEFAULT_METRICS_PATH = DEFAULT_DATA_DIR / "step_dpo_triples_6000_isla_keep0.2.metrics.json"

DEFAULT_SELECTION: Dict[str, Any] = {
    "use_reacc": True,
    "use_logp": True,
    "top_k": None,
    "keep_ratio": 0.2,
    "min_reacc": 0.0,
    "min_score": None,
    "logp_clip": {
        "enabled": True,
        "cdf_slope_multiplier": 5.0,
        "fallback_lower_quantile": 0.01,
    },
}


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml(path: Path) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required when --config is provided.")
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
        raise FileNotFoundError(f"Score rows file not found: {path}")
    return list(iter_jsonl(path))


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    ensure_parent(path)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def compute_logp_clip_tau(logps: Sequence[Optional[float]], selection: Dict[str, Any]) -> Optional[float]:
    values = sorted(v for v in logps if v is not None and math.isfinite(float(v)))
    if not values:
        return None
    if len(values) < 3:
        return min(values)

    clip_cfg = selection.get("logp_clip", {})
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


def add_scores(records: Sequence[Dict[str, Any]], selection: Dict[str, Any]) -> List[Dict[str, Any]]:
    use_logp = bool(selection.get("use_logp", True))
    use_reacc = bool(selection.get("use_reacc", True))
    min_reacc = selection.get("min_reacc", 0.0)
    min_score = selection.get("min_score", None)
    tau = compute_logp_clip_tau([row.get("avg_logp") for row in records], selection)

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


def selected_count(total: int, selection: Dict[str, Any]) -> int:
    top_k = selection.get("top_k", None)
    if top_k is not None:
        return max(0, min(total, int(top_k)))
    keep_ratio = selection.get("keep_ratio", None)
    if keep_ratio is not None:
        return max(0, min(total, math.ceil(total * float(keep_ratio))))
    return total


def format_training_row(row: Dict[str, Any], include_metadata: bool) -> Dict[str, Any]:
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


def write_outputs(
    selected_rows: Sequence[Dict[str, Any]],
    all_scored_count: int,
    scores_path: Path,
    output_path: Path,
    metrics_path: Path,
    selection: Dict[str, Any],
    include_metadata: bool,
) -> None:
    formatted = [format_training_row(row, include_metadata) for row in selected_rows]
    write_jsonl(output_path, formatted)

    summary = {
        "score_cache_path": str(scores_path),
        "selected_path": str(output_path),
        "all_scored_rows": all_scored_count,
        "selected_rows": len(selected_rows),
        "selection": selection,
        "score_stats_selected": summarize_scores(list(selected_rows)),
    }
    ensure_parent(metrics_path)
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Wrote %d selected rows to %s", len(selected_rows), output_path)
    LOGGER.info("Wrote metrics to %s", metrics_path)


def build_selection(args: argparse.Namespace) -> Tuple[Dict[str, Any], bool]:
    selection = dict(DEFAULT_SELECTION)
    include_metadata = True
    if args.config is not None:
        config = load_yaml(args.config)
        selection = deep_update(selection, get_nested(config, "selection", {}))
        include_metadata = bool(get_nested(config, "output.include_metadata", include_metadata))

    selection["keep_ratio"] = args.keep_ratio
    if args.top_k is not None:
        selection["top_k"] = args.top_k
    elif args.ignore_config_top_k:
        selection["top_k"] = None
    return selection, include_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select ISLA-pruned Step-DPO rows from an existing *_isla_scores.jsonl file "
            "without rerunning model scoring."
        )
    )
    parser.add_argument("--scores-path", type=Path, default=DEFAULT_SCORES_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--config", type=Path, default=None, help="Optional prune_isla.py config to reuse selection settings.")
    parser.add_argument("--keep-ratio", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=None, help="Optional fixed output row count; takes priority over keep ratio.")
    parser.add_argument(
        "--ignore-config-top-k",
        action="store_true",
        default=True,
        help="Ignore top_k loaded from --config so --keep-ratio is used by default.",
    )
    parser.add_argument(
        "--use-config-top-k",
        dest="ignore_config_top_k",
        action="store_false",
        help="Use top_k from --config when it is set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    LOGGER.info("Reading score rows from %s", args.scores_path)
    records = read_jsonl(args.scores_path)
    if not records:
        raise FileNotFoundError(f"No score rows found in {args.scores_path}")
    LOGGER.info("Loaded %d score rows", len(records))

    selection, include_metadata = build_selection(args)
    scored = add_scores(records, selection)
    keep = selected_count(len(scored), selection)
    selected = scored[:keep]
    LOGGER.info("Selected %d / %d usable scored rows", len(selected), len(scored))
    write_outputs(
        selected_rows=selected,
        all_scored_count=len(scored),
        scores_path=args.scores_path,
        output_path=args.output_path,
        metrics_path=args.metrics_path,
        selection=selection,
        include_metadata=include_metadata,
    )


if __name__ == "__main__":
    main()
