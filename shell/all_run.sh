#!/bin/bash

################################################################################
# 一键运行所有知识评测基准脚本
# 包含：WikiTest、ChineseSimpleQA、SC Knowledge、以及多个 JSONL 数据集
################################################################################

# set -e  # 注释掉，允许重试机制继续执行

# ============================================================
# 全局配置
# ============================================================
MODEL_TYPE="sensenova_turbo_search"
MODEL_URL="http://10.119.28.128:7860/v1"
JUDGE_MODEL_URL="http://10.116.105.150:8000/v1"
MODEL_EXP_NAME="Qwen30B-A3B-gpt4o_mini_step200"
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
MAX_WORKERS=20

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
MAX_RETRIES=3  # 最大重试次数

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
# 任务1: WikiTest 数据集评测
# ============================================================
run_wikitest() {
    print_header "📚 任务 2/4: WikiTest 数据集评测"
    
    local output_dir="./output/TestFromWiKi/${MODEL_EXP_NAME}"
    
    log_info "开始时间: $(date '+%H:%M:%S')"
    log_info "输出目录: $output_dir"
    
    # 运行评估
    if python3 ./code/eval_extractfromwiki.py \
        --max_workers $MAX_WORKERS \
        --model_type "$MODEL_TYPE" \
        --model_url "$MODEL_URL" \
        --output_dir "$output_dir"; then
        
        log_success "WikiTest 评估完成"
        
        # 运行 judge
        log_info "开始 Judge 评判..."
        if python3 ./code/judge_wikitest.py \
            --input_jsonl "$output_dir/$MODEL_TYPE.jsonl" \
            --output_dir "$output_dir" \
            --judge_model_url "$JUDGE_MODEL_URL" \
            --max_workers 10; then
            
            log_success "WikiTest Judge 完成"
            ((COMPLETED_TASKS++))
        else
            log_error "WikiTest Judge 失败"
            ((FAILED_TASKS++))
            return 1
        fi
    else
        log_error "WikiTest 评估失败"
        ((FAILED_TASKS++))
        return 1
    fi
    
    log_info "完成时间: $(date '+%H:%M:%S')"
    sleep 2
}

# ============================================================
# 任务2: ChineseSimpleQA 数据集评测
# ============================================================
run_chinese_simpleqa() {
    print_header "📚 任务 3/4: ChineseSimpleQA 数据集评测"
    
    local output_dir="./output/CHINESE_SIMPLEQA/${MODEL_EXP_NAME}"
    
    log_info "开始时间: $(date '+%H:%M:%S')"
    log_info "输出目录: $output_dir"
    
    # 运行评估
    if python3 ./code/eval_chineseqa_multi.py \
        --max_workers 10 \
        --model_type "$MODEL_TYPE" \
        --model_url "$MODEL_URL" \
        --output_dir "$output_dir"; then
        
        log_success "ChineseSimpleQA 评估完成"
        
        # 运行 judge
        log_info "开始 Judge 评判..."
        if python3 ./code/judge_chinesesimpleqa.py \
            --input_jsonl "$output_dir/$MODEL_TYPE.jsonl" \
            --output_dir "$output_dir" \
            --judge_model_url "$JUDGE_MODEL_URL" \
            --max_workers 10; then
            
            log_success "ChineseSimpleQA Judge 完成"
            ((COMPLETED_TASKS++))
        else
            log_error "ChineseSimpleQA Judge 失败"
            ((FAILED_TASKS++))
            return 1
        fi
    else
        log_error "ChineseSimpleQA 评估失败"
        ((FAILED_TASKS++))
        return 1
    fi
    
    log_info "完成时间: $(date '+%H:%M:%S')"
    sleep 2
}

# ============================================================
# 任务3: SC Knowledge CN v3.0 数据集评测
# ============================================================
run_sc_knowledge() {
    print_header "📚 任务 4/4: SC Knowledge CN v3.0 数据集评测"
    
    local output_dir="./output/SC_knowledge_cn_v3_0/${MODEL_EXP_NAME}"
    
    log_info "开始时间: $(date '+%H:%M:%S')"
    log_info "输出目录: $output_dir"
    
    # 运行评估
    if python3 ./code/eval_sc_knowledge_cn_v3_0.py \
        --max_workers 10 \
        --model_type "$MODEL_TYPE" \
        --model_url "$MODEL_URL" \
        --output_dir "$output_dir"; then
        
        log_success "SC Knowledge 评估完成"
        
        # 运行 judge
        log_info "开始 Judge 评判..."
        if python3 ./code/judge_sc_knowledge_cn3_0.py \
            --input_jsonl "$output_dir/$MODEL_TYPE.jsonl" \
            --output_dir "$output_dir" \
            --judge_model_url "$JUDGE_MODEL_URL" \
            --max_workers 10; then
            
            log_success "SC Knowledge Judge 完成"
            ((COMPLETED_TASKS++))
        else
            log_error "SC Knowledge Judge 失败"
            ((FAILED_TASKS++))
            return 1
        fi
    else
        log_error "SC Knowledge 评估失败"
        ((FAILED_TASKS++))
        return 1
    fi
    
    log_info "完成时间: $(date '+%H:%M:%S')"
    sleep 2
}

# ============================================================
# 任务4: 多个 JSONL 数据集评测（保留多文件功能）
# ============================================================
run_multi_jsonl_datasets() {
    print_header "📚 任务 1/4: 多个 JSONL 数据集评测"
    
    # 定义数据集数组
    declare -a test_files=(
        "/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/data/bamboogle.jsonl"
        "/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/data/simpleqa_verified.jsonl"
        #  "/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/data/BrowseComp_subset.jsonl"
        "/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/data/Xbench_deepsearch.jsonl"
        
    )
    
    declare -a run_tags=(
        "()"
        "('Video games' 'Politics' 'Music')"
        # "()"
        "()"
    )
    
    local total_files=${#test_files[@]}
    local completed_files=0
    local failed_files=0
    
    log_info "总数据集数量: $total_files"
    
    # 处理每个数据集
    for (( i=0; i<${#test_files[@]}; i++ )); do
        local test_file=${test_files[$i]}
        eval "local run_tag=${run_tags[$i]}"
        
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
                --max_workers 10; then
                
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
        echo -e "${GREEN}🚀 开始执行所有知识评测基准测试${NC}"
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
    
    # 计算总任务数
    TOTAL_TASKS=4
    
    # 执行各个任务
    run_multi_jsonl_datasets || log_warning "多数据集任务失败"
    run_wikitest || log_warning "WikiTest 任务失败，继续执行下一个任务"
    run_chinese_simpleqa || log_warning "ChineseSimpleQA 任务失败，继续执行下一个任务"
    run_sc_knowledge || log_warning "SC Knowledge 任务失败，继续执行下一个任务"
    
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
    echo -e "${GREEN}🚀 开始执行所有知识评测基准测试（最多重试 $MAX_RETRIES 次）${NC}"
    print_separator
    echo "模型类型: $MODEL_TYPE"
    echo "模型URL: $MODEL_URL"
    echo "Judge模型URL: $JUDGE_MODEL_URL"
    echo "实验名称: $MODEL_EXP_NAME"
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



cd  /mnt/afs/yiyujie/workplace/mcp_tools
uv sync 
mcp-tools-server --config /mnt/afs/yiyujie/workspace/mmrl/mcp_tools/config_custom.yaml








