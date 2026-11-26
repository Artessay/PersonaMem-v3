# Long Context
python evaluation/run_eval.py --user_id 115 --mode llm_longctx \
    --model Qwen3.8-27B-astra \
    --judge_model DeepSeek-V4.1-Flash-p5000 \
    --run_dir results/llm_longctx_qwen38_27b/115 \
    --resume --retry_failed --retry_empty --prune_invalid 

# Textual Memory
python evaluation/run_eval.py --user_id 115 --mode llm_memory \
    --model Qwen3.8-27B-astra \
    --judge_model DeepSeek-V4.1-Flash-p5000 \
    --run_dir results/llm_memory_qwen38_27b/115 \
    --resume --retry_failed --retry_empty --prune_invalid 

# Mem0
python evaluation/run_eval.py --user_id 115 --mode mem0 \
    --model Qwen3.8-27B-astra \
    --judge_model DeepSeek-V4.1-Flash-p5000 \
    --run_dir results/llm_mem0_qwen38_27b/115 \
    --resume --retry_failed --retry_empty --prune_invalid 