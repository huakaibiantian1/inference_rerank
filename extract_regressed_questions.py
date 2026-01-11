#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
提取在v1.1中正确但在v1.6中错误的题目
"""

import json
import os
from pathlib import Path

def load_jsonl(file_path):
    """加载JSONL文件"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def main():
    # 文件路径
    v1_1_file = "/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation_jina_fetch_rerank/output/musique_full_v1.0_dev_2wikiformat/Qwen3-vl-8B_v1.1/judge_result.jsonl"
    v1_6_file = "/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation_jina_fetch_rerank/output/musique_full_v1.0_dev_2wikiformat/Qwen3-vl-8B_v1.6/judge_result.jsonl"
    
    # 输出文件夹
    output_dir = Path("/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation_jina_fetch_rerank/output/musique_full_v1.0_dev_2wikiformat/regressed_questions")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建v1.1和v1.6的子文件夹
    v1_1_output_dir = output_dir / "v1_1_cases"
    v1_6_output_dir = output_dir / "v1_6_cases"
    v1_1_output_dir.mkdir(parents=True, exist_ok=True)
    v1_6_output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    print("正在加载v1.1文件...")
    v1_1_data = load_jsonl(v1_1_file)
    print(f"v1.1文件加载完成，共{len(v1_1_data)}条记录")
    
    print("正在加载v1.6文件...")
    v1_6_data = load_jsonl(v1_6_file)
    print(f"v1.6文件加载完成，共{len(v1_6_data)}条记录")
    
    # 创建question到数据的映射
    v1_1_dict = {item['question']: item for item in v1_1_data}
    v1_6_dict = {item['question']: item for item in v1_6_data}
    
    # 找出在v1.1中正确但在v1.6中错误的题目
    regressed_questions = []
    
    for question in v1_1_dict:
        if question in v1_6_dict:
            v1_1_item = v1_1_dict[question]
            v1_6_item = v1_6_dict[question]
            
            # v1.1中正确（score=1.0）且v1.6中错误（score=0.0）
            if v1_1_item.get('score') == 1.0 and v1_6_item.get('score') == 0.0:
                regressed_questions.append({
                    'question': question,
                    'v1_1': v1_1_item,
                    'v1_6': v1_6_item
                })
    
    print(f"\n找到{len(regressed_questions)}个在v1.1中正确但在v1.6中错误的题目")
    
    # 分别保存v1.1和v1.6的完整case
    v1_1_output = []
    v1_6_output = []
    
    for item in regressed_questions:
        v1_1_output.append(item['v1_1'])  # 完整的v1.1 case
        v1_6_output.append(item['v1_6'])  # 完整的v1.6 case
    
    # 保存v1.1的完整case到v1_1_cases文件夹
    v1_1_output_file = v1_1_output_dir / "regressed_cases.jsonl"
    with open(v1_1_output_file, 'w', encoding='utf-8') as f:
        for case in v1_1_output:
            f.write(json.dumps(case, ensure_ascii=False) + '\n')
    print(f"已保存{len(v1_1_output)}个v1.1的完整case到: {v1_1_output_file}")
    
    # 保存v1.6的完整case到v1_6_cases文件夹
    v1_6_output_file = v1_6_output_dir / "regressed_cases.jsonl"
    with open(v1_6_output_file, 'w', encoding='utf-8') as f:
        for case in v1_6_output:
            f.write(json.dumps(case, ensure_ascii=False) + '\n')
    print(f"已保存{len(v1_6_output)}个v1.6的完整case到: {v1_6_output_file}")
    
    # 保存统计信息
    stats = {
        'total_regressed': len(regressed_questions),
        'v1_1_total': len(v1_1_data),
        'v1_6_total': len(v1_6_data),
        'v1_1_correct_count': sum(1 for item in v1_1_data if item.get('score') == 1.0),
        'v1_6_correct_count': sum(1 for item in v1_6_data if item.get('score') == 1.0),
    }
    
    stats_file = output_dir / "statistics.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"已保存统计信息到: {stats_file}")
    
    print("\n完成！")

if __name__ == "__main__":
    main()

