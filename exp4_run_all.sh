#!/usr/bin/env bash

set -eu

model_name=Qwen3-8B
omega_seeds=(0 1 2 3 4)
fractions=(0.05 0.1 0.15 0.2 0.25)
strategies=(random high_variance low_variance)
benchmarks=(commonsense_qa boolq mmlu)

for benchmark in "${benchmarks[@]}"; do
    echo "python -m exp4.qwen3_prf_lm_eval --model_name $model_name --benchmark $benchmark --run_mode baseline"
        python -m exp4.qwen3_prf_lm_eval \
            --model_name "$model_name" \
            --benchmark "$benchmark" \
            --run_mode "baseline"
    for omega_seed in "${omega_seeds[@]}"; do
        echo "python -m exp4.qwen3_prf_lm_eval --model_name $model_name --benchmark $benchmark --run_mode conversion --omega_seed $omega_seed"

        python -m exp4.qwen3_prf_lm_eval \
            --model_name "$model_name" \
            --benchmark "$benchmark" \
            --run_mode "conversion" \
            --omega_seed "$omega_seed"

        for pair_skip_strategy in "${strategies[@]}"; do    
            for fraction in "${fractions[@]}"; do            
                echo "python -m exp4.qwen3_prf_lm_eval --model_name $model_name --benchmark $benchmark --run_mode conversion --omega_seed $omega_seed --pair_skip_strategy $pair_skip_strategy --pair_skip_fraction $fraction"

                python -m exp4.qwen3_prf_lm_eval \
                    --model_name "$model_name" \
                    --benchmark "$benchmark" \
                    --run_mode "conversion" \
                    --omega_seed "$omega_seed" \
                    --pair_skip_strategy "$pair_skip_strategy" \
                    --pair_skip_fraction "$fraction"

            done
        done
    done
done