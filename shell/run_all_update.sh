#!/bin/bash

# 只处理47个标准模式可以正常读取的CSV文件
# 设置基础路径
# 切换到脚本目录
cd /mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation
ROOT_DIR="/mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation"

# MODEL_TYPE="sensenova_turbo_search"
# # MODEL_URL="http://10.119.31.92:8000/generate"
# MODEL_URL="http://10.119.31.92:7860/v1"
# MODEL_EXP_NAME="Qwen3-235B-A22B-Thinking-2507-Search"

# MODEL_TYPE="sensenova_turbo_search"
# MODEL_URL="http://10.119.30.228:7860/v1"
# MODEL_EXP_NAME="Base9331_self_reward_check-Search" #bash2

MODEL_TYPE="sensenova_turbo_search"
MODEL_URL="http://0.0.0.0:7860/v1"
JUDGE_MODEL_URL="http://10.119.16.229:8000/v1"
MODEL_EXP_NAME="Base934_SFT_d251009_Search"  
MAX_WORKERS=10


### SC_knowledge_cn_v3_0

SC_MODEL_OUTPUT_DIR="/mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation/output/SC_knowledge_cn_v3_0/$MODEL_EXP_NAME"
echo "SC_MODEL_OUTPUT_DIR: $SC_MODEL_OUTPUT_DIR"

completed_files=0
failed_files=0

SC_SCRIPT_PATH="/mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation/code/eval_sc_knowledge_cn_v3_0.py"
echo "开始处理所有CSV文件..."

echo "脚本路径: $SC_SCRIPT_PATH"
echo "=========================================="


echo "开始时间: $(date)"
# 运行脚本
if python3 ./code/eval_sc_knowledge_cn_v3_0.py --max_workers $MAX_WORKERS --model_type $MODEL_TYPE --model_url $MODEL_URL --output_dir $SC_MODEL_OUTPUT_DIR ; then
    echo "✅ 成功完成: $config_name"
    ((completed_files++))
else
    echo "❌ 处理失败: $config_name"
    ((failed_files++))
fi

echo "完成时间: $(date)"
echo "进度: $completed_files/$total_files 成功, $failed_files 失败"
echo "=========================================="
sleep 2

echo "所有处理完成！"
echo "总文件数: $total_files"
echo "成功完成: $completed_files"
echo "处理失败: $failed_files"
echo "成功率: $(( completed_files * 100 / total_files ))%"

echo "start judge"
echo $SC_MODEL_OUTPUT_DIR/$MODEL_TYPE.jsonl
echo $$SC_MODEL_OUTPUT_DIR
python ./code/judge_sc_knowledge_cn3_0.py --input_jsonl $SC_MODEL_OUTPUT_DIR/$MODEL_TYPE.jsonl --output_dir $SC_MODEL_OUTPUT_DIR --judge_model_url $JUDGE_MODEL_URL --max_workers $MAX_WORKERS


### MMLU_REDUX_20_SMALL

DATA_DIR="$ROOT_DIR/data/mmlu_redux_hf"
SCRIPT_PATH="$ROOT_DIR/code/zero_shot_mmlu_redux20_multithread.py"

ALL_CONFIGS=(
    "security_studies"
    "public_relations"
    "professional_law"
    "moral_scenarios"
    "global_facts"
    "human_aging"
)

MODEL_OUTPUT_DIR="$ROOT_DIR/output/MMLU_REDUX_20_SMALL/${MODEL_EXP_NAME}"
MAX_WORKERS=10
# 计数器
total_files=${#ALL_CONFIGS[@]}
completed_files=0
failed_files=0


echo "开始处理所有CSV文件..."
echo "数据目录: $DATA_DIR"
echo "脚本路径: $SCRIPT_PATH"
echo "总文件数: $total_files"
echo "=========================================="

# 遍历57个标准配置文件
for config_name in "${ALL_CONFIGS[@]}"; do
    
    
    echo "处理文件: mmlu_${config_name}.csv"
    echo "配置名称: $config_name"
    echo "开始时间: $(date)"
    # 运行脚本
    if python3 ./code/zero_shot_mmlu_redux20_multithread.py --max_workers $MAX_WORKERS --model_type $MODEL_TYPE --model_url $MODEL_URL --output_dir $MODEL_OUTPUT_DIR --config "$config_name"; then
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
done

echo "所有处理完成！"
echo "总文件数: $total_files"
echo "成功完成: $completed_files"
echo "处理失败: $failed_files"
echo "成功率: $(( completed_files * 100 / total_files ))%"

echo $MODEL_OUTPUT_DIR
echo $MODEL_EXP_NAME
echo $MODEL_TYPE
echo $MODEL_URL
echo $DATA_DIR
echo $SCRIPT_PATH
echo $MAX_WORKERS

echo "生成学科分析报告..."
python3 /mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation/code/utils/generate_subject_analysis_final.py --input_file $MODEL_OUTPUT_DIR/results_$MODEL_TYPE.xlsx --output_file $MODEL_OUTPUT_DIR/subject_analysis_results.xlsx
echo "done"




### Chinese_SimpleQA
CS_MODEL_OUTPUT_DIR="/mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation/output/CHINESE_SIMPLEQA/${MODEL_EXP_NAME}"
CS_SCRIPT_PATH="/mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation/code/eval_chineseqa_multi.py"
completed_files=0
failed_files=0


echo "开始处理所有CSV文件..."
echo "脚本路径: $CS_SCRIPT_PATH"
echo "=========================================="


echo "开始时间: $(date)"
# 运行脚本
if python3 ./code/eval_chineseqa_multi.py --max_workers $MAX_WORKERS --model_type $MODEL_TYPE --model_url $MODEL_URL --output_dir $CS_MODEL_OUTPUT_DIR ; then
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
echo $CS_MODEL_OUTPUT_DIR/$MODEL_TYPE.jsonl
echo $$CS_MODEL_OUTPUT_DIR
python ./code/judge_chinesesimpleqa.py --input_jsonl $CS_MODEL_OUTPUT_DIR/$MODEL_TYPE.jsonl --output_dir $CS_MODEL_OUTPUT_DIR --judge_model_url $JUDGE_MODEL_URL


### wiki_extract

WIKI_MODEL_OUTPUT_DIR="/mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation/output/TestFromWiKi/${MODEL_EXP_NAME}"
WIKI_SCRIPT_PATH="/mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation/code/eval_extractfromwiki.py"
completed_files=0
failed_files=0

echo "开始处理所有CSV文件..."
echo "脚本路径: $WIKI_SCRIPT_PATH"
echo "=========================================="


echo "开始时间: $(date)"
# 运行脚本
if python3 ./code/eval_extractfromwiki.py --max_workers $MAX_WORKERS --model_type $MODEL_TYPE --model_url $MODEL_URL --output_dir $WIKI_MODEL_OUTPUT_DIR ; then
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

python ./code/judge_wikitest.py --input_jsonl $WIKI_MODEL_OUTPUT_DIR/$MODEL_TYPE.jsonl --output_dir $WIKI_MODEL_OUTPUT_DIR --judge_model_url $JUDGE_MODEL_URL





