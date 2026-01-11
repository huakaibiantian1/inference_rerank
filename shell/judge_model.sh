echo "start judge"
JUDGE_MODEL_URL="http://10.119.17.139:8000/v1"

MODEL_OUTPUT_DIR="/mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation/output/CHINESE_SIMPLEQA/Base934_SFT_d251009_Search"
MAX_WORKERS=1

# python /mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation/code/judge_wikitest.py \
python /mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation/code/judge_chinesesimpleqa.py \
--input_jsonl $MODEL_OUTPUT_DIR/sensenova_turbo_search.jsonl \
--output_dir $MODEL_OUTPUT_DIR \
--judge_model_url $JUDGE_MODEL_URL \
--max_workers $MAX_WORKERS