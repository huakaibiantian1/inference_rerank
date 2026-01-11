

#!/bin/bash

# 只处理47个标准模式可以正常读取的CSV文件
# 设置基础路径
# 切换到脚本目录

SCRIPT_PATH="./code/eval_simple_jsonl_dataset.py"

 
MODEL_TYPE="sensenova_turbo_search"
MODEL_URL="http://10.119.30.202:7860/v1"
JUDGE_MODEL_URL="http://10.116.105.150:8000/v1"

# TEST_FILE="/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/data/bamboogle.jsonl"

declare -a test_files=(

    "/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/data/BrowseComp_subset.jsonl"
    "/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/data/Xbench_deepsearch.jsonl"
)
declare -a run_tags=(
    "()"
    "()"
)
# declare -a model_exp_names=(
#     "9351_dd_ASearcher_60step"
#     "9351_dd_ASearcher_60step"
#     "9351_dd_ASearcher_60step"
#  "9351_Asearcher_LRM_150step"
# "9351_turn_reward_update_step100_remake"
# 9351_Asearcher_LRM_100step_remake
# )
declare -a model_exp_names=(
    "9351_Asearcher_LRM_100step_remake"
    "9351_Asearcher_LRM_100step_remake"
)
# RUN_TAG=('Video games' 'Politics' 'Music')
# RUN_TAG=()
MAX_WORKERS=10
# ============================================================
# 批量处理
# ============================================================
total_files=${#test_files[@]}
completed_files=0
failed_files=0

echo "=========================================="
echo "开始多数据集测评"
echo "总数据集数量: $total_files"
echo "模型类型: $MODEL_TYPE"
echo "模型URL: $MODEL_URL"
echo "=========================================="

for (( i=0; i<${#test_files[@]}; i++ )); do
    TEST_FILE=${test_files[$i]}
    eval "RUN_TAG=${run_tags[$i]}"
    MODEL_EXP_NAME=${model_exp_names[$i]}
    
    # 提取文件名
    TEST_FILENAME=$(basename "$TEST_FILE")
    TEST_FILENAME="${TEST_FILENAME%.jsonl}"
    
    # 构建输出目录
    MODEL_OUTPUT_DIR="./output/$TEST_FILENAME/${MODEL_EXP_NAME}"
    
    echo ""
    echo "▶️  [$((i+1))/$total_files] 处理数据集: $TEST_FILENAME"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "文件: $TEST_FILE"
    echo "实验名称: $MODEL_EXP_NAME"
    echo "标签: ${RUN_TAG[@]}"
    echo "输出: $MODEL_OUTPUT_DIR"
    echo "开始时间: $(date '+%H:%M:%S')"
    
    # 构建 run_tag 参数
    run_tag_args=()
    if [ ${#RUN_TAG[@]} -gt 0 ]; then
        run_tag_args=(--run_tag "${RUN_TAG[@]}")
    fi
    
    # 运行评估
    if python3 "$SCRIPT_PATH" \
        --max_workers $MAX_WORKERS \
        --input_dir "$TEST_FILE" \
        "${run_tag_args[@]}" \
        --model_type "$MODEL_TYPE" \
        --model_url "$MODEL_URL" \
        --output_dir "$MODEL_OUTPUT_DIR"; then
        
        echo "✅ 评估成功: $TEST_FILENAME"
        
        # 运行 judge 评判
        echo "🔍 开始 judge: $TEST_FILENAME"
        if python3 ./code/judge_simple_jsonl.py \
            --test_jsonl "$TEST_FILE" \
            --input_jsonl "$MODEL_OUTPUT_DIR/$MODEL_TYPE.jsonl" \
            "${run_tag_args[@]}" \
            --output_dir "$MODEL_OUTPUT_DIR" \
            --judge_model_url "$JUDGE_MODEL_URL" \
            --max_workers 10; then
            echo "✅ Judge成功: $TEST_FILENAME"
            ((completed_files++))
        else
            echo "❌ Judge失败: $TEST_FILENAME"
            ((failed_files++))
        fi
    else
        echo "❌ 评估失败: $TEST_FILENAME"
        ((failed_files++))
    fi
    
    echo "完成时间: $(date '+%H:%M:%S')"
    echo "当前进度: $completed_files 成功, $failed_files 失败"
    
    # 延迟（避免API限制）
    if [ $((i+1)) -lt $total_files ]; then
        echo "等待 2 秒..."
        sleep 2
    fi
done

# 最终统计
echo ""
echo "=========================================="
echo "所有数据集处理完成！"
echo "=========================================="
echo "总数据集: $total_files"
echo "成功: $completed_files"
echo "失败: $failed_files"

if [ $total_files -gt 0 ]; then
    success_rate=$(( completed_files * 100 / total_files ))
    echo "成功率: ${success_rate}%"
fi
echo "=========================================="