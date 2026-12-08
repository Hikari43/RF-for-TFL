import argparse
import json
import sys
from pathlib import Path

def get_args():
    MODEL_IDS = {
        "Qwen3-4B": "Qwen/Qwen3-4B",
        "Qwen3-8B": "Qwen/Qwen3-8B",
        "Qwen3-14B": "Qwen/Qwen3-14B",
    }   

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen3-4B", choices=["Qwen3-4B", "Qwen3-8B", "Qwen3-14B"])
    parser.add_argument("--benchmark", type=str, default="mmlu", choices=["mmlu", "commonsense_qa", "boolq"])
    parser.add_argument("--run_mode", type=str, default="conversion", choices=["conversion", "baseline"])
    parser.add_argument("--omega_seed", type=int, default=0)
    parser.add_argument("--m", type=int, default=128)
    parser.add_argument("--eval_seed", type=int, default=1234)
    parser.add_argument("--pair_skip_strategy", type=str, default="none", choices=["none", "random", "high_variance", "low_variance"])
    parser.add_argument("--pair_skip_fraction", type=float, default=0.0)
    parser.add_argument("--pair_skip_random_base_seed", type=int, default=10_000)
    args = parser.parse_args()

    args.model_id = MODEL_IDS[args.model_name]
    assert 0.0 <= args.pair_skip_fraction <= 1.0, "pair_skip_fraction must be in [0, 1]."
    if args.run_mode == "baseline":
        assert args.pair_skip_strategy == "none" and args.pair_skip_fraction == 0.0, (
            "pair-skip options are only valid in conversion mode."
        )
    if args.run_mode == "conversion":
        assert args.m > 0, "m must be a positive integer in conversion mode."
    show_args(args)

    return args


def show_args(args):
    print("Arguments:")
    for arg_name, arg_value in vars(args).items():
        print(f"  {arg_name}: {arg_value}")


def format_arg_dir(arg_name, arg_value):
    return f"{arg_name}-{arg_value}"


def build_output_base_dir(args):
    output_root = Path(__file__).resolve().parents[1] / "lm_eval_outputs"
    output_base_dir = (
        output_root / args.model_name / args.benchmark / args.run_mode
    )
    if args.run_mode == "conversion":
        output_base_dir = (
            output_base_dir / format_arg_dir("omega_seed", args.omega_seed) / args.pair_skip_strategy / format_arg_dir("pair_skip_fraction", args.pair_skip_fraction)
        )
    return output_base_dir


def save_argparse_config(args, tracker, output_base_dir):
    if not getattr(tracker, "date_id", None):
        raise RuntimeError("EvaluationTracker.date_id is unavailable. Call save_results_aggregated() first.")

    final_output_dir = output_base_dir / str(tracker.general_config_tracker.model_name_sanitized)
    final_output_dir.mkdir(parents=True, exist_ok=True)
    config_path = final_output_dir / f"argparse_config_{tracker.date_id}.json"
    config = {
        "argv": sys.argv[1:],
        "args": vars(args),
        "output_base_dir": str(output_base_dir),
        "final_output_dir": str(final_output_dir),
        "date_id": tracker.date_id,
    }
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Saved argparse config to {config_path}")