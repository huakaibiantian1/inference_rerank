#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
提取 judge_result.jsonl 文件中的关键字段
只保留：问题、参考答案、模型回答、分数
"""
import json
import os
import sys
from pathlib import Path

def extract_fields(input_file, output_file):
    """从输入文件中提取指定字段并保存到输出文件"""
    extracted_data = []
    
    if not os.path.exists(input_file):
        print(f"错误: 文件不存在: {input_file}")
        return False
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    data = json.loads(line)
                    # 提取需要的字段
                    extracted = {
                        'question': data.get('question', ''),
                        'answer': data.get('answer', ''),
                        'model_answer': data.get('model_answer', ''),
                        'score': data.get('score', None)
                    }
                    extracted_data.append(extracted)
                except json.JSONDecodeError as e:
                    print(f"警告: 跳过无效的JSON行: {e}")
                    continue
    
    # 保存到输出文件
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in extracted_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"处理完成: {len(extracted_data)} 条记录")
    print(f"输出文件: {output_file}")
    return True

if __name__ == '__main__':
    if len(sys.argv) >= 3:
        # 从命令行参数获取输入和输出文件
        input_file = sys.argv[1]
        output_file = sys.argv[2]
        print(f"处理文件: {input_file}")
        extract_fields(input_file, output_file)
    else:
        # 默认处理两个文件
        # 文件1
        file1_input = '/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/output/Xbench_deepsearch/9351/judge_result.jsonl'
        file1_output = '/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/output/Xbench_deepsearch/9351/judge_result_extracted.jsonl'
        

        
        print("处理文件1...")
        extract_fields(file1_input, file1_output)
        

        
        print("\n使用方法:")
        print("  python3 extract_judge_fields.py <输入文件> <输出文件>")
        print("  例如: python3 extract_judge_fields.py judge_result.jsonl judge_result_extracted.jsonl")

