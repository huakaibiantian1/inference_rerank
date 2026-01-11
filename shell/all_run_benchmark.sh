#!/bin/bash

################################################################################
# 一键运行所有 JSONL 数据集评测脚本
# 包含：bamboogle、frames、GAIA、musique、PopQA、seal_0、simpleqa-verified、
#      browsecomp_zh、Xbench_deepsearch
################################################################################

# set -e  # 注释掉，允许重试机制继续执行

# ============================================================
# 全局配置
# ============================================================
# MODEL_TYPE="searchr1_search"
# conda activate /mnt/afs/yiyujie/.conda/envs/agent2

export RERANK_API_URL="http://10.119.30.129:8000/rerank"

MODEL_TYPE="qwen_search"
MODEL_URL="http://10.119.30.154:8080/v1"
JUDGE_MODEL_URL="http://10.116.105.150:8000/v1"
MODEL_EXP_NAME="Qwen3-vl-8B_turn_reward_300_limit"
# 9351_Asearcher_LRM_150step
# 9351_Asearcher_LRM_100step_remake
# 9351_turn_reward_update_step150_remake
# Qwen30B-A3B_base
# 通用参数
# 30b_sft_v9361
# 9351_jina_fetch
# Qwen30B-A3B_agent_loop_gspo_tis_step200
# Qwen30B-A3B-1b_vit-v9.3.6.1_step100
# Qwen30B-A3B-gpt4o_mini_step200
# Qwen3-vl-8B_fetchtool_newprompt_multiquery"
# Qwen3-vl-8B_v3.3_turn_reward_RL_step100
MAX_WORKERS=10
MAX_WORKERS_K=5
# ============================================================
# HaveContext 数据集配置（用于 eval_havecontext_jsonl.py）
# ============================================================
HAVECONTEXT_SCRIPT_PATH="./code/eval_havecontext_jsonl.py"
HAVECONTEXT_MAX_WORKERS=20

# Qwen3-VL 配置
QWEN_API_KEY="EMPTY"

QWEN_MODEL_NAME="Qwen3-VL-8B-A3B"

# Gemini 判题配置
GEMINI_API_KEY="sk-Yt0zqWXD81PX6RCIVR4UBcc8lo6hkeKSBACAj1dVBNZhienO"
GEMINI_API_URL="https://api.ppchat.vip/v1beta/models/gemini-2.5-flash:generateContent"
GEMINI_SITE_TOTAL_ID="5632bbe24bdc38a5c8f9ebbdfb561aa0"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# ============================================================
# 统计变量
# ============================================================
TOTAL_TASKS=0
COMPLETED_TASKS=0
FAILED_TASKS=0
START_TIME=$(date '+%Y-%m-%d %H:%M:%S')
MAX_RETRIES=5  # 最大重试次数

# ============================================================
# 工具函数
# ============================================================
log_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

log_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

log_error() {
    echo -e "${RED}❌ $1${NC}"
}

log_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_separator() {
    echo "=========================================="
}

print_header() {
    echo ""
    print_separator
    echo -e "${BLUE}$1${NC}"
    print_separator
}

# ============================================================
# HaveContext 数据集评测（有 context 的数据集）
# ============================================================
run_havecontext_datasets() {
    print_header "📚 HaveContext 数据集评测（2WikiMultiHopQA, Musique 等）"
    
    # 定义数据集数组
    declare -a test_files=(
        "/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation_jina_fetch_rerank/data/2WikiMultiHopQA.jsonl"
        "/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/musique_data/musique_full_v1.0_dev_2wikiformat_all.jsonl"
        "/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/frames/frames_test_2wikiformat.jsonl"
        "/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/hotpotqa/hotpotqa_fullwiki_validation_2wikiformat.jsonl"
    )
    
    local total_files=${#test_files[@]}
    local completed_files=0
    local failed_files=0
    
    log_info "总数据集数量: $total_files"
    log_info "脚本路径: $HAVECONTEXT_SCRIPT_PATH"
    log_info "模型名称: $QWEN_MODEL_NAME"
    log_info "实验名称: $MODEL_EXP_NAME"
    log_info "最大并发数: $HAVECONTEXT_MAX_WORKERS"
    log_info "Qwen Base URL: $MODEL_URL"
    
    # 循环处理每个数据集
    for (( i=0; i<${#test_files[@]}; i++ )); do
        local test_file=${test_files[$i]}
        
        # 检查文件是否存在
        if [ ! -f "$test_file" ]; then
            log_warning "文件不存在，跳过: $test_file"
            ((failed_files++))
            continue
        fi
        
        # 获取测试文件名（不含扩展名）
        local test_filename=$(basename "$test_file")
        test_filename="${test_filename%.jsonl}"
        
        # 构建输出目录和文件名
        local output_dir="./output/$test_filename/${MODEL_EXP_NAME}"
        local output_file="${output_dir}/judge_result.jsonl"
        
        echo ""
        log_info "▶️  [$((i+1))/$total_files] 处理数据集: $test_filename"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        log_info "文件: $test_file"
        log_info "输出: $output_file"
        log_info "开始时间: $(date '+%H:%M:%S')"
        
        # 运行脚本
        if python3 $HAVECONTEXT_SCRIPT_PATH \
            --input_file "$test_file" \
            --output_file "$output_file" \
            --max_workers $HAVECONTEXT_MAX_WORKERS \
            --qwen_api_key "$QWEN_API_KEY" \
            --model_url "$MODEL_URL" \
            --qwen_model_name "$QWEN_MODEL_NAME" \
            --gemini_api_key "$GEMINI_API_KEY" \
            --gemini_api_url "$GEMINI_API_URL" \
            --gemini_site_total_id "$GEMINI_SITE_TOTAL_ID"; then
            log_success "处理成功: $test_filename"
            ((completed_files++))
        else
            log_error "处理失败: $test_filename"
            ((failed_files++))
        fi
        
        log_info "完成时间: $(date '+%H:%M:%S')"
        
        # 延迟（避免API限制）
        if [ $((i+1)) -lt $total_files ]; then
            log_info "等待 2 秒..."
            sleep 2
        fi
    done
    
    # 统计结果
    echo ""
    log_info "HaveContext 数据集评测统计："
    log_info "总数据集: $total_files"
    log_info "成功: $completed_files"
    log_info "失败: $failed_files"
    
    if [ $failed_files -eq 0 ]; then
        ((COMPLETED_TASKS++))
    else
        ((FAILED_TASKS++))
    fi
}

# ============================================================
# 多个 JSONL 数据集评测
# ============================================================
run_all_jsonl_datasets() {
    print_header "📚 所有 JSONL 数据集评测"
    
    # 定义数据集数组
    declare -a test_files=(
        "/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation/data/bamboogle.jsonl"
        # "/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/PopQA/PopQA_test_cropped.jsonl"
        "/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/seal_0/seal_0_test_cropped.jsonl"
        "/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/simpleqa-verified/simpleqa-verified_t_cropped.jsonl"
        # "/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/Mirothink_data/browsecomp_zh/standardized_data.jsonl"
        "/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/data/Xbench_deepsearch.jsonl"
        # "/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation/data/BrowseComp_subset.jsonl"
        "/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/GAIA/GAIA_2023_all_validation_extracted.jsonl"
        # "/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/hotpotqa/hotpotqa_fullwiki_validation_extracted.jsonl"
        "/mnt/afs/yiyujie/workplace/xbench/xbench-evals/data/DeepSearch-2505_decrypted.jsonl"
    )
    
    declare -a run_tags=(
        "()"
        "()"
        # "('Video games' 'Politics' 'Music')"
        
        "()"
        "()"
        "()"
        "()"
        # "()"
        # "()"
        # "()"
        # "()"
        # "()"
    )
    
    local total_files=${#test_files[@]}
    local completed_files=0
    local failed_files=0
    
    log_info "总数据集数量: $total_files"
    
    # 处理每个数据集
    for (( i=0; i<${#test_files[@]}; i++ )); do
        local test_file=${test_files[$i]}
        eval "local run_tag=${run_tags[$i]}"
        
        # 检查文件是否存在
        if [ ! -f "$test_file" ]; then
            log_warning "文件不存在，跳过: $test_file"
            ((failed_files++))
            continue
        fi
        
        # 提取文件名
        local test_filename=$(basename "$test_file")
        test_filename="${test_filename%.jsonl}"
        
        # 构建输出目录
        local output_dir="./output/$test_filename/${MODEL_EXP_NAME}"
        
        echo ""
        log_info "▶️  [$((i+1))/$total_files] 处理数据集: $test_filename"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        log_info "文件: $test_file"
        log_info "实验名称: $MODEL_EXP_NAME"
        log_info "标签: ${run_tag[@]}"
        log_info "输出: $output_dir"
        log_info "开始时间: $(date '+%H:%M:%S')"
        
        # 构建 run_tag 参数
        local run_tag_args=()
        if [ ${#run_tag[@]} -gt 0 ]; then
            run_tag_args=(--run_tag "${run_tag[@]}")
        fi
        
        # 运行评估
        if python3 ./code/eval_simple_jsonl_dataset.py \
            --max_workers $MAX_WORKERS \
            --input_dir "$test_file" \
            "${run_tag_args[@]}" \
            --model_type "$MODEL_TYPE" \
            --model_url "$MODEL_URL" \
            --output_dir "$output_dir"; then
            
            log_success "评估成功: $test_filename"
            
            # 运行 judge 评判
            log_info "开始 judge: $test_filename"
            if python3 ./code/judge_simple_jsonl.py \
                --test_jsonl "$test_file" \
                --input_jsonl "$output_dir/$MODEL_TYPE.jsonl" \
                "${run_tag_args[@]}" \
                --output_dir "$output_dir" \
                --judge_model_url "$JUDGE_MODEL_URL" \
                --max_workers 20; then
                
                log_success "Judge成功: $test_filename"
                ((completed_files++))
            else
                log_error "Judge失败: $test_filename"
                ((failed_files++))
            fi
        else
            log_error "评估失败: $test_filename"
            ((failed_files++))
        fi
        
        log_info "完成时间: $(date '+%H:%M:%S')"
        
        # 延迟（避免API限制）
        if [ $((i+1)) -lt $total_files ]; then
            log_info "等待 2 秒..."
            sleep 2
        fi
    done
    
    # 统计结果
    echo ""
    log_info "多数据集评测统计："
    log_info "总数据集: $total_files"
    log_info "成功: $completed_files"
    log_info "失败: $failed_files"
    
    if [ $failed_files -eq 0 ]; then
        ((COMPLETED_TASKS++))
    else
        ((FAILED_TASKS++))
    fi
}

# ============================================================
# Pass@K 数据集评测（Pass@4 和 Avg@4）
# ============================================================
run_pass_at_k_datasets() {
    print_header "📚 Pass@4 和 Avg@4 数据集评测"
    
    # 定义数据集数组
    declare -a test_files=(
        "/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/GAIA/GAIA_2023_all_validation_extracted_with_files.jsonl"
    
    )
    
    declare -a run_tags=(
        "()"
     
    )
    
    local total_files=${#test_files[@]}
    local completed_files=0
    local failed_files=0
    
    log_info "总数据集数量: $total_files"
    log_info "将对每个问题运行 4 次，计算 Pass@4 和 Avg@4"
    
    # 处理每个数据集
    for (( i=0; i<${#test_files[@]}; i++ )); do
        local test_file=${test_files[$i]}
        eval "local run_tag=${run_tags[$i]}"
        
        # 检查文件是否存在
        if [ ! -f "$test_file" ]; then
            log_warning "文件不存在，跳过: $test_file"
            ((failed_files++))
            continue
        fi
        
        # 提取文件名
        local test_filename=$(basename "$test_file")
        test_filename="${test_filename%.jsonl}"
        
        # 构建输出目录
        local output_dir="./output/$test_filename/${MODEL_EXP_NAME}_pass_at_k"
        
        echo ""
        log_info "▶️  [$((i+1))/$total_files] 处理数据集: $test_filename (Pass@4)"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        log_info "文件: $test_file"
        log_info "实验名称: ${MODEL_EXP_NAME}_pass_at_k"
        log_info "标签: ${run_tag[@]}"
        log_info "输出: $output_dir"
        log_info "开始时间: $(date '+%H:%M:%S')"
        
        # 构建 run_tag 参数
        local run_tag_args=()
        if [ ${#run_tag[@]} -gt 0 ]; then
            run_tag_args=(--run_tag "${run_tag[@]}")
        fi
        
        # 运行 Pass@K 评估
        if python3 ./code/eval_pass_at_k_jsonl.py \
            --max_workers $MAX_WORKERS_K \
            --input_dir "$test_file" \
            "${run_tag_args[@]}" \
            --model_url "$MODEL_URL" \
            --judge_model_url "$JUDGE_MODEL_URL" \
            --output_dir "$output_dir"; then
            
            log_success "Pass@4 评估成功: $test_filename"
            ((completed_files++))
        else
            log_error "Pass@4 评估失败: $test_filename"
            ((failed_files++))
        fi
        
        log_info "完成时间: $(date '+%H:%M:%S')"
        
        # 延迟（避免API限制）
        if [ $((i+1)) -lt $total_files ]; then
            log_info "等待 2 秒..."
            sleep 2
        fi
    done
    
    # 统计结果
    echo ""
    log_info "Pass@K 数据集评测统计："
    log_info "总数据集: $total_files"
    log_info "成功: $completed_files"
    log_info "失败: $failed_files"
    
    if [ $failed_files -eq 0 ]; then
        ((COMPLETED_TASKS++))
    else
        ((FAILED_TASKS++))
    fi
}

# ============================================================
# 2WikiMultiHopQA 数据集评测
# ============================================================
run_2wikimultihopqa() {
    print_header "📚 2WikiMultiHopQA 数据集评测"

    local test_file="./data/2WikiMultiHopQA/2WikiMultiHopQA_subset.jsonl"

    if [ ! -f "$test_file" ]; then
        log_error "找不到数据集文件: $test_file"
        ((FAILED_TASKS++))
        return 1
    fi

    local test_filename
    test_filename=$(basename "$test_file")
    test_filename="${test_filename%.jsonl}"
    local output_dir="./output/$test_filename/${MODEL_EXP_NAME}"

    log_info "文件: $test_file"
    log_info "输出: $output_dir"
    log_info "开始时间: $(date '+%H:%M:%S')"

    if python3 ./code/eval_2wikiMultiHopQA.py \
        --max_workers $MAX_WORKERS \
        --input_dir "$test_file" \
        --model_type "$MODEL_TYPE" \
        --model_url "$MODEL_URL" \
        --output_dir "$output_dir"; then
        log_success "2WikiMultiHopQA 评估完成"
        ((COMPLETED_TASKS++))
    else
        log_error "2WikiMultiHopQA 评估失败"
        ((FAILED_TASKS++))
        return 1
    fi

    log_info "完成时间: $(date '+%H:%M:%S')"
    sleep 2
}

# ============================================================
# 主执行流程（单次执行）
# ============================================================
main() {
    local run_number=$1  # 第几次执行
    
    if [ -n "$run_number" ]; then
        print_separator
        echo -e "${BLUE}🔄 第 $run_number 次执行${NC}"
        print_separator
    else
        clear
        print_separator
        echo -e "${GREEN}🚀 开始执行所有 JSONL 数据集评测${NC}"
        print_separator
    fi
    
    echo "模型类型: $MODEL_TYPE"
    echo "模型URL: $MODEL_URL"
    echo "Judge模型URL: $JUDGE_MODEL_URL"
    echo "实验名称: $MODEL_EXP_NAME"
    echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
    print_separator
    
    # 重置本次执行的统计变量
    COMPLETED_TASKS=0
    FAILED_TASKS=0
    
    # 计算总任务数（三个任务：HaveContext、普通 JSONL 数据集、Pass@K）
    TOTAL_TASKS=3
    
    # 执行任务（先执行 HaveContext 数据集评测）
    run_all_jsonl_datasets || log_warning "普通 JSONL 数据集评测任务失败"
    run_havecontext_datasets || log_warning "HaveContext 数据集评测任务失败"
    
    run_pass_at_k_datasets || log_warning "Pass@K 数据集评测任务失败"
    # run_2wikimultihopqa || log_warning "2WikiMultiHopQA 任务失败"
    
    # 最终统计
    local end_time=$(date '+%Y-%m-%d %H:%M:%S')
    
    echo ""
    print_separator
    if [ -n "$run_number" ]; then
        echo -e "${BLUE}📊 第 $run_number 次执行统计：${NC}"
    else
        echo -e "${GREEN}🎉 所有评测任务执行完成！${NC}"
    fi
    print_separator
    echo "开始时间: $START_TIME"
    echo "结束时间: $end_time"
    echo ""
    echo "📊 执行统计："
    echo "  总任务数: $TOTAL_TASKS"
    echo "  成功任务: $COMPLETED_TASKS"
    echo "  失败任务: $FAILED_TASKS"
    
    if [ $TOTAL_TASKS -gt 0 ]; then
        local success_rate=$(( COMPLETED_TASKS * 100 / TOTAL_TASKS ))
        echo "  成功率: ${success_rate}%"
    fi
    
    print_separator
    
    # 返回状态码（不直接exit）
    if [ $FAILED_TASKS -gt 0 ]; then
        return 1
    else
        return 0
    fi
}

# ============================================================
# 带重试机制的执行流程
# ============================================================
run_with_retries() {
    local overall_start_time=$(date '+%Y-%m-%d %H:%M:%S')
    local successful_runs=0
    local failed_runs=0
    
    clear
    print_separator
    echo -e "${GREEN}🚀 开始执行所有 JSONL 数据集评测（最多重试 $MAX_RETRIES 次）${NC}"
    print_separator
    echo "模型类型: $MODEL_TYPE"
    echo "模型URL: $MODEL_URL"
    echo "Judge模型URL: $JUDGE_MODEL_URL"
    echo "实验名称: $MODEL_EXP_NAME"
    echo "Qwen3-VL Base URL: $MODEL_URL"
    echo "Qwen3-VL Model: $QWEN_MODEL_NAME"
    echo "开始时间: $overall_start_time"
    echo "最大重试次数: $MAX_RETRIES"
    print_separator
    
    # 循环执行最多 MAX_RETRIES 次
    for (( attempt=1; attempt<=MAX_RETRIES; attempt++ )); do
        echo ""
        print_separator
        echo -e "${YELLOW}═══════════════════════════════════════════════════${NC}"
        echo -e "${YELLOW}🔄 第 $attempt/$MAX_RETRIES 次执行${NC}"
        echo -e "${YELLOW}═══════════════════════════════════════════════════${NC}"
        print_separator
        
        # 重置全局统计变量
        COMPLETED_TASKS=0
        FAILED_TASKS=0
        
        # 执行主函数
        if main "$attempt"; then
            log_success "第 $attempt 次执行成功完成！"
            ((successful_runs++))
        else
            log_warning "第 $attempt 次执行有任务失败"
            ((failed_runs++))
        fi
        
        # 如果不是最后一次，等待一段时间再重试
        if [ $attempt -lt $MAX_RETRIES ]; then
            echo ""
            log_info "等待 5 秒后开始下一次执行..."
            sleep 5
        fi
    done
    
    # 最终统计
    local overall_end_time=$(date '+%Y-%m-%d %H:%M:%S')
    
    echo ""
    print_separator
    echo -e "${GREEN}🎉 所有执行轮次完成！${NC}"
    print_separator
    echo "总体开始时间: $overall_start_time"
    echo "总体结束时间: $overall_end_time"
    echo ""
    echo "📊 总体执行统计："
    echo "  总执行轮次: $MAX_RETRIES"
    echo "  成功轮次: $successful_runs"
    echo "  失败轮次: $failed_runs"
    
    if [ $MAX_RETRIES -gt 0 ]; then
        local overall_success_rate=$(( successful_runs * 100 / MAX_RETRIES ))
        echo "  总体成功率: ${overall_success_rate}%"
    fi
    
    print_separator
    
    # 返回最终状态
    if [ $failed_runs -eq 0 ]; then
        log_success "所有执行轮次均成功完成！"
        return 0
    elif [ $successful_runs -gt 0 ]; then
        log_warning "部分执行轮次失败，但有成功完成的轮次"
        return 0  # 至少有一次成功，返回0
    else
        log_error "所有执行轮次均失败"
        return 1
    fi
}

# 执行带重试机制的主函数
run_with_retries "$@"
