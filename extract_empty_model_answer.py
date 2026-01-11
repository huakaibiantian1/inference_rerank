#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
提取model_answer为空的记录
"""

import json
from pathlib import Path

def extract_empty_model_answer(input_file, output_file):
    """提取model_answer为空的记录"""
    
    empty_records = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                
                # 检查model_answer是否为空
                model_answer = record.get('model_answer')
                
                if model_answer is None:
                    empty_records.append({
                        'line': line_num,
                        'record': record
                    })
                elif isinstance(model_answer, str):
                    # 检查是否为空字符串或只有空白字符
                    cleaned = model_answer.strip()
                    if cleaned == '':
                        empty_records.append({
                            'line': line_num,
                            'record': record
                        })
                    # 检查是否在split后为空
                    elif '</think>' in model_answer:
                        after_split = model_answer.split('</think>')[-1].strip()
                        if after_split == '':
                            empty_records.append({
                                'line': line_num,
                                'record': record
                            })
                
            except json.JSONDecodeError as e:
                print(f"第{line_num}行JSON解析错误: {e}")
                continue
    
    print(f"找到 {len(empty_records)} 条model_answer为空的记录")
    
    # 保存到文件
    if empty_records:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in empty_records:
                f.write(json.dumps(item['record'], ensure_ascii=False) + '\n')
        
        print(f"已保存到: {output_path}")
        
        # 打印前几条记录的信息
        print("\n前5条记录的信息:")
        for i, item in enumerate(empty_records[:5], 1):
            record = item['record']
            print(f"\n{i}. 行{item['line']}:")
            print(f"   question: {record.get('question', 'N/A')[:80]}")
            print(f"   answer: {record.get('answer', 'N/A')}")
            print(f"   model_answer: {repr(record.get('model_answer', 'N/A'))[:100]}")
            print(f"   type: {record.get('type', 'N/A')}")
            print(f"   id: {record.get('id', 'N/A')}")
    else:
        print("没有找到model_answer为空的记录")
    
    return empty_records

if __name__ == "__main__":
    input_file = "/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation_jina_fetch_rerank/output/bamboogle/Qwen3-vl-8B_v1.6/qwen_search.jsonl"
    output_file = "/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation_jina_fetch_rerank/output/bamboogle/Qwen3-vl-8B_v1.6/empty_model_answer.jsonl"
    
    extract_empty_model_answer(input_file, output_file)













