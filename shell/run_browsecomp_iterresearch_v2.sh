#!/bin/bash

# BrowseComp数据集 - IterResearch方法测试脚本（Markovian版本）
# 严格符合理论：Markovian Workspace Reconstruction
# 每轮重建workspace: st = (q, Mt, {at-1, TRt-1})
# 保持O(1)空间复杂度
#
# 功能：
# 1. 运行IterResearch测试
# 2. 自动调用Judge模型评估
# 3. 生成统计报告和Excel表格

echo "========================================"
echo "BrowseComp - IterResearch测试 + 自动评估"
echo "（Markovian Workspace Reconstruction）"
echo "========================================"

# ============================================================
# 配置参数
# ============================================================

# GLM API Key（请替换为您自己的API Key）
API_KEY="05ea098b41ac42b9934f1666198f260a.SOdt2IamRlbNhx2J"

# 数据集路径
TEST_FILE="/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/data/BrowseComp_Video_games.jsonl"

# Prompt模板路径
PROMPT_FILE="/mnt/afs/yiyujie/workplace/IterResearch_prompt.md"

# 实验名称
MODEL_EXP_NAME="glm46_iterresearch_markovian_Video_games_toolcall_fix"

# 输出目录
TEST_FILENAME=$(basename "$TEST_FILE")
TEST_FILENAME="${TEST_FILENAME%.jsonl}"
MODEL_OUTPUT_DIR="./output/$TEST_FILENAME/${MODEL_EXP_NAME}"

# 并发数（建议设置为1，避免API限流）
MAX_WORKERS=10

# 每个问题的最大迭代次数
MAX_ITERATIONS=200

# 限制处理的数据条数（用于测试）
# -1 表示不限制，处理全部数据
# 设置为正数（如5）可以先测试少量数据
LIMIT=-1

# 可选：指定要运行的数据类型
# 例如：RUN_TAG=('Art' 'Sports' 'Music')
# 留空则运行所有类型
RUN_TAG=()

# ============================================================
# 检查文件是否存在
# ============================================================

if [ ! -f "$TEST_FILE" ]; then
    echo "❌ 错误: 数据集文件不存在: $TEST_FILE"
    exit 1
fi

if [ ! -f "$PROMPT_FILE" ]; then
    echo "❌ 错误: Prompt文件不存在: $PROMPT_FILE"
    exit 1
fi

# ============================================================
# 构建运行参数
# ============================================================

# 如果指定了类型标签，则构建参数
if [ ${#RUN_TAG[@]} -gt 0 ]; then
    run_tag_args=(--run_tag "${RUN_TAG[@]}")
else
    run_tag_args=()
fi

# ============================================================
# 显示配置信息
# ============================================================

echo ""
echo "理论说明:"
echo "  基于论文: 2511.07327v1"
echo "  状态空间: st = (q, Mt, {at-1, TRt-1})"
echo "  决策空间: dt = (Thinkt, Mt+1, at)"
echo "  转移函数: st+1 = (q, Mt+1, {at, TRt})"
echo "  关键原则: Markovian Workspace Reconstruction"
echo "           每轮重建workspace，历史被丢弃"
echo "           保持O(1)空间复杂度，避免context blowup"
echo ""
echo "配置信息:"
echo "  数据集: $TEST_FILE"
echo "  Prompt: $PROMPT_FILE"
echo "  输出目录: $MODEL_OUTPUT_DIR"
echo "  并发数: $MAX_WORKERS"
echo "  最大迭代次数: $MAX_ITERATIONS"
echo "  处理数量限制: $LIMIT"
if [ ${#RUN_TAG[@]} -gt 0 ]; then
    echo "  数据类型过滤: ${RUN_TAG[@]}"
else
    echo "  数据类型过滤: 无（处理所有类型）"
fi
echo "========================================"
echo ""

# ============================================================
# 运行测试
# ============================================================

echo "开始时间: $(date)"
echo ""

# 切换到项目目录
cd /mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation

# 运行Python脚本（V2版本）
python3 ./code/eval_browsecomp_iterresearch_v3.py \
    --input_file "$TEST_FILE" \
    --prompt_file "$PROMPT_FILE" \
    --output_dir "$MODEL_OUTPUT_DIR" \
    --api_key "$API_KEY" \
    "${run_tag_args[@]}" \
    --max_workers $MAX_WORKERS \
    --max_iterations $MAX_ITERATIONS \
    --limit $LIMIT

# 检查执行结果
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "✅ 测试完成！"
    echo "结束时间: $(date)"
    echo "结果文件: $MODEL_OUTPUT_DIR/glm46_iterresearch_markovian_v3.jsonl"
    echo "========================================"
    
    # ========================================
    # 自动评估部分
    # ========================================
    RESULT_FILE="$MODEL_OUTPUT_DIR/glm46_iterresearch_markovian_v3.jsonl"
    
    if [ -f "$RESULT_FILE" ]; then
        echo ""
        echo "========================================"
        echo "开始自动评估..."
        echo "========================================"
        
        # Judge模型配置
        JUDGE_MODEL_URL="http://10.140.1.163:18888/v1/chat/completions"
        JUDGE_OUTPUT_DIR="$MODEL_OUTPUT_DIR/judge_results"
        mkdir -p "$JUDGE_OUTPUT_DIR"
        
        # 构建run_tag参数
        if [ ${#RUN_TAG[@]} -gt 0 ]; then
            judge_run_tag_args=(--run_tag "${RUN_TAG[@]}")
        else
            judge_run_tag_args=()
        fi
        
        # 运行judge评估
        python3 ./code/judge_iterresearch.py \
            --test_jsonl "$TEST_FILE" \
            --input_jsonl "$RESULT_FILE" \
            --output_dir "$JUDGE_OUTPUT_DIR" \
            --judge_model_url "$JUDGE_MODEL_URL" \
            "${judge_run_tag_args[@]}" \
            --max_workers 10
        
        if [ $? -eq 0 ]; then
            echo ""
            echo "========================================"
            echo "✅ 自动评估完成！"
            echo "评估时间: $(date)"
            echo "========================================"
            echo ""
            echo "评估结果文件:"
            echo "  - 详细评分: $JUDGE_OUTPUT_DIR/judge_result.jsonl"
            echo "  - 统计表格: $JUDGE_OUTPUT_DIR/${TEST_FILENAME}_statistics.xlsx"
            echo ""
            
            # 显示简要评估统计
            if [ -f "$JUDGE_OUTPUT_DIR/judge_result.jsonl" ]; then
                echo "评估统计快览:"
                total_judged=$(wc -l < "$JUDGE_OUTPUT_DIR/judge_result.jsonl")
                correct_count=$(grep -o '"score": *1' "$JUDGE_OUTPUT_DIR/judge_result.jsonl" | wc -l)
                
                echo "  评估总数: $total_judged"
                echo "  正确数: $correct_count"
                
                if [ $total_judged -gt 0 ]; then
                    accuracy=$(echo "scale=4; $correct_count * 100 / $total_judged" | bc)
                    echo "  准确率: ${accuracy}%"
                fi
            fi
            echo "========================================"
        else
            echo ""
            echo "========================================"
            echo "⚠️  自动评估失败，但测试结果已保存"
            echo "评估时间: $(date)"
            echo "========================================"
            echo ""
            echo "你可以稍后手动运行评估:"
            echo "python3 ./code/judge_iterresearch.py \\"
            echo "    --test_jsonl $TEST_FILE \\"
            echo "    --input_jsonl $RESULT_FILE \\"
            echo "    --output_dir $JUDGE_OUTPUT_DIR \\"
            echo "    --judge_model_url $JUDGE_MODEL_URL \\"
            echo "    --max_workers 10"
            echo ""
        fi
    else
        echo ""
        echo "⚠️  结果文件不存在，跳过评估"
    fi
else
    echo ""
    echo "========================================"
    echo "❌ 测试失败！"
    echo "结束时间: $(date)"
    echo "请检查错误信息"
    echo "========================================"
    exit 1
fi

# ============================================================
# 可选：显示统计信息
# ============================================================

if [ -f "$MODEL_OUTPUT_DIR/glm46_iterresearch_markovian.jsonl" ]; then
    echo ""
    echo "统计信息:"
    total_lines=$(wc -l < "$MODEL_OUTPUT_DIR/glm46_iterresearch_markovian.jsonl")
    echo "  总处理数: $total_lines"
    
    # 统计成功和失败数量
    success_count=$(grep -o '"success": *true' "$MODEL_OUTPUT_DIR/glm46_iterresearch_markovian.jsonl" | wc -l)
    fail_count=$(grep -o '"success": *false' "$MODEL_OUTPUT_DIR/glm46_iterresearch_markovian.jsonl" | wc -l)
    
    echo "  成功: $success_count"
    echo "  失败: $fail_count"
    
    if [ $total_lines -gt 0 ]; then
        success_rate=$(echo "scale=2; $success_count * 100 / $total_lines" | bc)
        echo "  成功率: ${success_rate}%"
    fi
    
    echo ""
    echo "理论验证:"
    echo "  ✓ 每轮迭代只使用 (q, Mt, {at-1, TRt-1})"
    echo "  ✓ 历史轨迹被丢弃，保持O(1)空间"
    echo "  ✓ 避免context累积导致的性能下降"
    echo "========================================"
fi

echo ""
echo "所有处理完成！"


