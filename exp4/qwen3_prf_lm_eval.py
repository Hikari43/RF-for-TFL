import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

import lm_eval
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import make_table
from lm_eval.loggers import EvaluationTracker

from .utils.parser import get_args, build_output_base_dir, save_argparse_config
from .utils.prf_forward import prf_qwen3_attention_forward, register_symmetric_omega





def main():
    args = get_args()
    assert torch.cuda.is_available(), "CUDA is required for this script."

    if args.run_mode == "conversion":
        print("Monkey-patching Qwen3Attention.forward to use prf_qwen3_attention_forward.")
        if not hasattr(Qwen3Attention, "_forward_before_prf"):
            Qwen3Attention._forward_before_prf = Qwen3Attention.forward
        print(f"Before monkey-patching, Qwen3Attention.forward: {Qwen3Attention.forward}")
        Qwen3Attention.forward = prf_qwen3_attention_forward
        print(f"After monkey-patching, Qwen3Attention.forward: {Qwen3Attention.forward}")
        print(f"Backup of original forward method stored in Qwen3Attention._forward_before_prf: {Qwen3Attention._forward_before_prf}")
    else:
        print("Running baseline mode with the original Qwen3Attention.forward.")

    print(f"Loading model and tokenizer for {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, attn_implementation="eager").to('cuda')
    model.eval()
    model.config.use_cache = False

    if args.run_mode == "conversion":
        register_symmetric_omega(
            model,
            m=args.m,
            seed=args.omega_seed,
            pair_skip_strategy=args.pair_skip_strategy,
            pair_skip_fraction=args.pair_skip_fraction,
            pair_skip_random_base_seed=args.pair_skip_random_base_seed,
        )

        first_attn = model.model.layers[0].self_attn
        first_num_heads = int(first_attn.q_proj.out_features // first_attn.head_dim)
        assert first_attn.omega.shape == (first_num_heads, 2 * args.m, first_attn.head_dim), f"Expected first layer omega shape {(first_num_heads, 2 * args.m, first_attn.head_dim)}, got {first_attn.omega.shape}."
        print(f"first layer omega: {tuple(first_attn.omega.shape)}, device: {first_attn.omega.device}")
        print(f"pair_skip_strategy: {args.pair_skip_strategy}, pair_skip_fraction: {args.pair_skip_fraction}")
    print(f"use_cache: {model.config.use_cache}")

    output_base_dir = build_output_base_dir(args)
    print(f"lm-eval output base directory: {output_base_dir}")
    tracker = EvaluationTracker(output_path=str(output_base_dir))

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1)

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=[args.benchmark],
        num_fewshot=0,
        log_samples=True,
        random_seed=args.eval_seed,
        numpy_random_seed=args.eval_seed,
        torch_random_seed=args.eval_seed,
        fewshot_random_seed=args.eval_seed,
        evaluation_tracker=tracker
    )

    print(make_table(results))

    samples = results.pop("samples", {})
    assert samples, "Expected non-empty results['samples'] because log_samples=True."

    bad_continuations = []
    checked_continuations = 0
    unique_continuations = {}

    for task_name, task_samples in samples.items():
        for sample_idx, sample in enumerate(task_samples):
            for request_idx, request_args in enumerate(sample.get("arguments", [])):
                assert len(request_args) == 2, f"Expected loglikelihood arguments to be (context, continuation), got {request_args!r}."
                continuation = request_args[1]
                token_ids = tokenizer(continuation, add_special_tokens=False).input_ids
                checked_continuations += 1
                unique_continuations.setdefault(continuation, token_ids)
                if len(token_ids) != 1:
                    bad_continuations.append(
                        {
                            "task_name": task_name,
                            "sample_idx": sample_idx,
                            "request_idx": request_idx,
                            "continuation": continuation,
                            "token_ids": token_ids,
                        }
                    )

    if bad_continuations:
        raise AssertionError(
            "Found multi-token continuations; this notebook expects one-token label continuations: "
            f"{bad_continuations[:10]}"
        )

    print(f"Checked continuations: {checked_continuations}")
    print("Unique continuation tokenization:")
    for continuation, token_ids in sorted(unique_continuations.items()):
        print(f"  {continuation!r}: {token_ids}")

    tracker.save_results_aggregated(results=results, samples=samples)
    save_argparse_config(args, tracker, output_base_dir)
    for task_name in results["configs"]:
        tracker.save_results_samples(task_name=task_name, samples=samples[task_name])


if __name__ == "__main__":
    main()
