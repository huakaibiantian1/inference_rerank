#!/bin/bash

# 只处理47个标准模式可以正常读取的CSV文件
# 设置基础路径
# 切换到脚本目录

SCRIPT_PATH="./code/eval_simple_jsonl_dataset.py"

# MODEL_TYPE="sensenova_turbo_search"
# MODEL_URL="http://10.119.31.92:7860/v1"
# MODEL_EXP_NAME="Qwen3-235B-A22B-Thinking-2507-Search"

# MODEL_TYPE="sensenova_turbo_search"
# MODEL_URL="http://0.0.0.0:7860/v1"
# JUDGE_MODEL_URL="http://10.119.16.229:8000/v1"
# MODEL_EXP_NAME="Base934_RL_251003_one_turn_tool_call_Search_p1" 
# MODEL_TYPE="glm46_search"
# MODEL_URL="http://10.119.24.110:8080/v1"
# JUDGE_MODEL_URL="http://10.119.23.219:8000/v1"
# MODEL_EXP_NAME="glm46_search" 
# MODEL_TYPE="qwen_search"
MODEL_TYPE="glm46_search"
MODEL_URL="http://10.119.24.246:8080/v1"
JUDGE_MODEL_URL="http://10.116.105.150:8080/v1"
MODEL_EXP_NAME="GLM_Asearcher_data"

TEST_FILE="/mnt/afs/yiyujie/sft/make_data/Asearch_base_data/extracted_qa_data.jsonl"
# RUN_TAG=('Video games' 'Politics' 'Music')
RUN_TAG=()

TEST_FILENAME=$(basename "$TEST_FILE")
TEST_FILENAME="${TEST_FILENAME%.jsonl}"

if [ ${#RUN_TAG[@]} -gt 0 ]; then
  # 如果数组不为空，则构建参数
  run_tag_args=(--run_tag "${RUN_TAG[@]}")
fi

MODEL_OUTPUT_DIR="./output/$TEST_FILENAME/${MODEL_EXP_NAME}"

MAX_WORKERS=10
# 计数器
completed_files=0
failed_files=0


echo "开始处理所有CSV文件..."
echo "脚本路径: $SCRIPT_PATH"
echo "=========================================="


echo "开始时间: $(date)"
# 运行脚本
if python3 ./code/eval_simple_jsonl_dataset.py --max_workers $MAX_WORKERS --input_dir $TEST_FILE "${run_tag_args[@]}" --model_type $MODEL_TYPE --model_url $MODEL_URL --output_dir $MODEL_OUTPUT_DIR ; then
    echo "✅ 成功完成: $config_name"
    ((completed_files++))
else
    echo "❌ 处理失败: $config_name"
    ((failed_files++))
fi

echo "完成时间: $(date)"
echo "进度: $completed_files/$total_files 成功, $failed_files 失败"
echo "=========================================="

# 可选：添加延迟避免API限制
sleep 2

echo "所有处理完成！"
echo "总文件数: $total_files"
echo "成功完成: $completed_files"
echo "处理失败: $failed_files"
echo "成功率: $(( completed_files * 100 / total_files ))%"

echo "start judge"

python ./code/judge_simple_jsonl.py --test_jsonl $TEST_FILE --input_jsonl $MODEL_OUTPUT_DIR/$MODEL_TYPE.jsonl "${run_tag_args[@]}" --output_dir $MODEL_OUTPUT_DIR --judge_model_url $JUDGE_MODEL_URL --max_workers 10