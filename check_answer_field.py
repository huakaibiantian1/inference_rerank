#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查qwen_search.jsonl中answer字段的情况
"""

import json

def check_answer_field(file_path):
    """检查answer字段的情况"""
    empty_answers = []
    missing_answers = []
    all_records = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                all_records.append(record)
                
                # 检查是否有answer字段
                if 'answer' not in record:
                    missing_answers.append({
                        'line': line_num,
                        'question': record.get('question', 'N/A'),
                        'record': record
                    })
                # 检查answer是否为空
                elif record['answer'] is None:
                    empty_answers.append({
                        'line': line_num,
                        'question': record.get('question', 'N/A'),
                        'answer': None,
                        'record': record
                    })
                elif record['answer'] == '':
                    empty_answers.append({
                        'line': line_num,
                        'question': record.get('question', 'N/A'),
                        'answer': '',
                        'record': record
                    })
            except json.JSONDecodeError as e:
                print(f"第{line_num}行JSON解析错误: {e}")
                continue
    
    print(f"总共检查了 {len(all_records)} 条记录")
    print(f"缺少answer字段的记录: {len(missing_answers)} 条")
    print(f"answer为空的记录: {len(empty_answers)} 条")
    
    if missing_answers:
        print("\n缺少answer字段的记录:")
        for item in missing_answers[:10]:  # 只显示前10条
            print(f"  行{item['line']}: question={item['question']}")
            print(f"  记录字段: {list(item['record'].keys())}")
    
    if empty_answers:
        print("\nanswer为空的记录:")
        for item in empty_answers[:10]:  # 只显示前10条
            print(f"  行{item['line']}: question={item['question']}")
            print(f"  answer值: {repr(item['answer'])}")
    
    # 检查所有记录的字段
    if all_records:
        print("\n所有记录的字段统计:")
        all_keys = set()
        for record in all_records:
            all_keys.update(record.keys())
        print(f"  所有字段: {sorted(all_keys)}")
        
        # 检查每条记录的字段
        print("\n每条记录的字段:")
        for i, record in enumerate(all_records[:5], 1):  # 只显示前5条
            print(f"  记录{i}: {sorted(record.keys())}")
            if 'answer' in record:
                print(f"    answer值: {repr(record['answer'])[:100]}")  # 只显示前100个字符
            else:
                print(f"    answer字段: 不存在")
    
    return missing_answers, empty_answers

if __name__ == "__main__":
    file_path = "/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation_jina_fetch_rerank/output/bamboogle/Qwen3-vl-8B_v1.6/qwen_search.jsonl"
    check_answer_field(file_path)













