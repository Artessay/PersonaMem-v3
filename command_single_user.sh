# Long Context
bash scripts/run_eval_wrapper.sh --user_id 115 --mode llm_longctx \
    --run_dir results/llm_longctx_qwen38_27b/115

python scripts/aggregate_eval.py --results_root results --modes llm_longctx_qwen38_27b

# Textual Memory
bash scripts/run_eval_wrapper.sh --user_id 115 --mode llm_memory \
    --run_dir results/llm_memory_qwen38_27b/115 \
  --memory_builder_max_output_tokens 0 \
  --memory_builder_timeout 600 

python scripts/aggregate_eval.py --results_root results --modes llm_memory_qwen38_27b

# Mem0
bash scripts/run_eval_wrapper.sh --user_id 115 --mode mem0 \
    --run_dir results/llm_mem0_qwen38_27b/115

python scripts/aggregate_eval.py --results_root results --modes llm_mem0_qwen38_27b
