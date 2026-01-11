#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查qwen_search.jsonl中可能导致judge报错answer为空的问题
"""

import json

def check_answer_issue(file_path):
    """检查answer字段的问题"""
    issues = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                
                # 检查answer字段
                if 'answer' not in record:
                    issues.append({
                        'line': line_num,
                        'type': 'missing_answer',
                        'question': record.get('question', 'N/A'),
                        'record_keys': list(record.keys())
                    })
                elif record['answer'] is None:
                    issues.append({
                        'line': line_num,
                        'type': 'answer_is_none',
                        'question': record.get('question', 'N/A'),
                        'answer': None
                    })
                elif record['answer'] == '':
                    issues.append({
                        'line': line_num,
                        'type': 'answer_is_empty_string',
                        'question': record.get('question', 'N/A'),
                        'answer': ''
                    })
                # 检查answer是否是其他可能的问题值
                elif isinstance(record['answer'], (list, dict)) and len(record['answer']) == 0:
                    issues.append({
                        'line': line_num,
                        'type': 'answer_is_empty_collection',
                        'question': record.get('question', 'N/A'),
                        'answer': record['answer']
                    })
                
            except json.JSONDecodeError as e:
                issues.append({
                    'line': line_num,
                    'type': 'json_decode_error',
                    'error': str(e)
                })
    
    return issues

def main():
    file_path = "/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation_jina_fetch_rerank/output/bamboogle/Qwen3-vl-8B_v1.6/qwen_search.jsonl"
    
    print(f"检查文件: {file_path}")
    print("="*80)
    
    issues = check_answer_issue(file_path)
    
    if not issues:
        print("✓ 没有发现问题！所有记录的answer字段都存在且不为空。")
    else:
        print(f"✗ 发现 {len(issues)} 个问题：\n")
        
        # 按类型分组
        by_type = {}
        for issue in issues:
            issue_type = issue['type']
            if issue_type not in by_type:
                by_type[issue_type] = []
            by_type[issue_type].append(issue)
        
        for issue_type, type_issues in by_type.items():
            print(f"\n{issue_type}: {len(type_issues)} 条")
            print("-" * 80)
            for issue in type_issues[:5]:  # 只显示前5条
                print(f"  行{issue['line']}: {issue.get('question', 'N/A')[:60]}")
                if 'answer' in issue:
                    print(f"    answer值: {repr(issue['answer'])}")
                if 'record_keys' in issue:
                    print(f"    记录字段: {issue['record_keys']}")
            if len(type_issues) > 5:
                print(f"  ... 还有 {len(type_issues) - 5} 条类似问题")
    
    # 检查judge_result.jsonl中是否有相关错误信息
    judge_result_path = "/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation_jina_fetch_rerank/output/bamboogle/Qwen3-vl-8B_v1.6/judge_result.jsonl"
    print("\n" + "="*80)
    print(f"检查judge_result.jsonl中的错误信息:")
    print("-"*80)
    
    try:
        with open(judge_result_path, 'r', encoding='utf-8') as f:
            error_count = 0
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    reason = record.get('reason', '')
                    if 'answer' in reason.lower() or '为空' in reason:
                        error_count += 1
                        if error_count <= 5:
                            print(f"  行{line_num}: reason={reason[:100]}")
                            print(f"    question={record.get('question', 'N/A')[:60]}")
                            if 'answer' in record:
                                print(f"    answer={repr(record['answer'])[:100]}")
                except:
                    pass
            if error_count > 5:
                print(f"  ... 还有 {error_count - 5} 条类似错误")
            elif error_count == 0:
                print("  没有找到包含'answer'或'为空'的错误信息")
    except FileNotFoundError:
        print(f"  judge_result.jsonl文件不存在")

if __name__ == "__main__":
    main()













