#!/bin/bash

# 只处理47个标准模式可以正常读取的CSV文件
# 设置基础路径
# 切换到脚本目录

SCRIPT_PATH="./code/eval_chineseqa_multi.py"

# MODEL_TYPE="sensenova_turbo_search"
# MODEL_URL="http://10.119.31.92:7860/v1"
# MODEL_EXP_NAME="Qwen3-235B-A22B-Thinking-2507-Search"
# MODEL_TYPE="glm46_search"
# MODEL_URL="http://10.119.27.20:8090/v1"
# JUDGE_MODEL_URL="http://10.119.23.219:8000/v1"
# MODEL_EXP_NAME="GLM46_search"   

MODEL_TYPE="sensenova_turbo_search"
MODEL_URL="http://0.0.0.0:7860/v1"
JUDGE_MODEL_URL="http://10.119.23.219:8000/v1"
MODEL_EXP_NAME="wudi_stage4_v2_0_search_v7_test"   

MODEL_OUTPUT_DIR="./output/CHINESE_SIMPLEQA/${MODEL_EXP_NAME}"
MAX_WORKERS=10
# 计数器
completed_files=0
failed_files=0
total_files=1

echo "开始处理所有CSV文件..."
echo "脚本路径: $SCRIPT_PATH"
echo "=========================================="


echo "开始时间: $(date)"
# 运行脚本
if python3 ./code/eval_chineseqa_multi.py --max_workers $MAX_WORKERS --model_type $MODEL_TYPE --model_url $MODEL_URL --output_dir $MODEL_OUTPUT_DIR ; then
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


python ./code/judge_chinesesimpleqa.py --input_jsonl $MODEL_OUTPUT_DIR/$MODEL_TYPE.jsonl --output_dir $MODEL_OUTPUT_DIR --judge_model_url $JUDGE_MODEL_URL --max_workers $MAX_WORKERS
done