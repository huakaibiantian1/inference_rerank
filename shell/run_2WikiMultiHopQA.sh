#!/bin/bash

# 只处理47个标准模式可以正常读取的CSV文件
# 设置基础路径
# 切换到脚本目录

SCRIPT_PATH="./code/eval_2wikiMultiHopQA.py"

# MODEL_TYPE="sensenova_turbo_search"
# MODEL_URL="http://10.119.31.92:7860/v1"
# MODEL_EXP_NAME="Qwen3-235B-A22B-Thinking-2507-Search"

# MODEL_TYPE="sensenova_turbo_search"
# MODEL_URL="http://0.0.0.0:7860/v1"
# JUDGE_MODEL_URL="http://10.119.16.229:8000/v1"
# MODEL_EXP_NAME="Base934_RL_251003_one_turn_tool_call_Search_p1" 
MODEL_TYPE="glm46_search"
MODEL_URL="http://10.119.21.190:8090/v1"
MODEL_EXP_NAME="glm46_search" 
# MODEL_TYPE="sensenova_turbo_search"
# MODEL_URL="http://0.0.0.0:7860/v1"
# JUDGE_MODEL_URL="http://10.119.18.157:8000/v1"
# MODEL_EXP_NAME="Base934_Search"

TEST_FILE="./data/2WikiMultiHopQA/2WikiMultiHopQA_subset.jsonl"
TEST_FILENAME=$(basename "$TEST_FILE")
TEST_FILENAME="${TEST_FILENAME%.jsonl}"

MODEL_OUTPUT_DIR="./output/$TEST_FILENAME/${MODEL_EXP_NAME}"

MAX_WORKERS=20
# 计数器
completed_files=0
failed_files=0


echo "开始处理所有CSV文件..."
echo "脚本路径: $SCRIPT_PATH"
echo "=========================================="


echo "开始时间: $(date)"
# 运行脚本
if python3 ./code/eval_2wikiMultiHopQA.py --max_workers $MAX_WORKERS --input_dir $TEST_FILE --model_type $MODEL_TYPE --model_url $MODEL_URL --output_dir $MODEL_OUTPUT_DIR ; then
    echo "✅ 成功完成: $config_name"
    ((completed_files++))
else
    echo "❌ 处理失败: $config_name"
    ((failed_files++))
fi

echo "完成时间: $(date)"
echo "进度: $completed_files/$total_files 成功, $failed_files 失败"