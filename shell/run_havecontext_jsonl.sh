#!/bin/bash

# 运行 eval_havecontext_jsonl.py 的脚本
# 用于评估有 context 的数据集（如 2WikiMultiHopQA, Musique, HotpotQA 等）

# 设置基础路径
SCRIPT_PATH="./code/eval_havecontext_jsonl.py"

# 设置最大并发线程数
MAX_WORKERS=20

# Qwen3-VL 配置
QWEN_API_KEY="EMPTY"
QWEN_BASE_URL="http://10.119.23.76:8080/v1"
QWEN_MODEL_NAME="Qwen3-VL-8B-A3B"

# Gemini 判题配置
GEMINI_API_KEY="sk-Yt0zqWXD81PX6RCIVR4UBcc8lo6hkeKSBACAj1dVBNZhienO"
GEMINI_API_URL="https://api.ppchat.vip/v1beta/models/gemini-2.5-flash:generateContent"
GEMINI_SITE_TOTAL_ID="5632bbe24bdc38a5c8f9ebbdfb561aa0"

# 设置输出目录和文件名
MODEL_EXP_NAME="Qwen3-vl-8Bv1.2-sft"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 工具函数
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

# 定义数据集数组
declare -a test_files=(
    "/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/2WikimultihopQA/2WikiMultiHopQA.jsonl"
    "/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/musique_data/musique_full_v1.0_dev_2wikiformat.jsonl"
)

# 统计变量
TOTAL_FILES=${#test_files[@]}
COMPLETED_FILES=0
FAILED_FILES=0
START_TIME=$(date '+%Y-%m-%d %H:%M:%S')

# 主执行流程
print_header "🚀 开始处理多个数据集"
echo "脚本路径: $SCRIPT_PATH"
echo "模型名称: $QWEN_MODEL_NAME"
echo "实验名称: $MODEL_EXP_NAME"
echo "最大并发数: $MAX_WORKERS"
echo "Qwen Base URL: $QWEN_BASE_URL"
echo "开始时间: $START_TIME"
print_separator

log_info "总数据集数量: $TOTAL_FILES"

# 循环处理每个数据集
for (( i=0; i<${#test_files[@]}; i++ )); do
    test_file=${test_files[$i]}
    
    # 检查文件是否存在
    if [ ! -f "$test_file" ]; then
        log_warning "文件不存在，跳过: $test_file"
        ((FAILED_FILES++))
        continue
    fi
    
    # 获取测试文件名（不含扩展名）
    test_filename=$(basename "$test_file")
    test_filename="${test_filename%.jsonl}"
    
    # 构建输出目录和文件名
    output_dir="./output/$test_filename/${MODEL_EXP_NAME}"
    output_file="${output_dir}/judge_result.jsonl"
    
    echo ""
    log_info "▶️  [$((i+1))/$TOTAL_FILES] 处理数据集: $test_filename"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    log_info "文件: $test_file"
    log_info "输出: $output_file"
    log_info "开始时间: $(date '+%H:%M:%S')"
    
    # 运行脚本
    if python3 $SCRIPT_PATH \
        --input_file "$test_file" \
        --output_file "$output_file" \
        --max_workers $MAX_WORKERS \
        --qwen_api_key "$QWEN_API_KEY" \
        --qwen_base_url "$QWEN_BASE_URL" \
        --qwen_model_name "$QWEN_MODEL_NAME" \
        --gemini_api_key "$GEMINI_API_KEY" \
        --gemini_api_url "$GEMINI_API_URL" \
        --gemini_site_total_id "$GEMINI_SITE_TOTAL_ID"; then
        log_success "处理成功: $test_filename"
        ((COMPLETED_FILES++))
    else
        log_error "处理失败: $test_filename"
        ((FAILED_FILES++))
    fi
    
    log_info "完成时间: $(date '+%H:%M:%S')"
    
    # 延迟（避免API限制）
    if [ $((i+1)) -lt $TOTAL_FILES ]; then
        log_info "等待 2 秒..."
        sleep 2
    fi
done

# 最终统计
end_time=$(date '+%Y-%m-%d %H:%M:%S')

echo ""
print_separator
echo -e "${GREEN}🎉 所有数据集处理完成！${NC}"
print_separator
echo "开始时间: $START_TIME"
echo "结束时间: $end_time"
echo ""
echo "📊 执行统计："
echo "  总数据集: $TOTAL_FILES"
echo "  成功: $COMPLETED_FILES"
echo "  失败: $FAILED_FILES"

if [ $TOTAL_FILES -gt 0 ]; then
    success_rate=$(( COMPLETED_FILES * 100 / TOTAL_FILES ))
    echo "  成功率: ${success_rate}%"
fi

print_separator

# 返回状态码
if [ $FAILED_FILES -gt 0 ]; then
    exit 1
else
    exit 0
fi

