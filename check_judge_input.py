#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查judge_simple_jsonl.py输入文件中可能导致answer为空错误的情况
"""

import json

def check_judge_input(input_file, test_file):
    """检查输入文件，模拟judge_simple_jsonl.py的处理逻辑"""
    
    # 读取test_jsonl获取需要judge的问题
    need_judge_questions = set()
    with open(test_file, 'r') as f:
        for line in f:
            line = json.loads(line)
            need_judge_questions.add(line['question'])
    
    print(f"需要judge的问题数: {len(need_judge_questions)}")
    
    # 读取input_jsonl
    issues = []
    processed_count = 0
    
    with open(input_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                
                # 模拟judge_simple_jsonl.py的处理逻辑
                if record['question'] not in need_judge_questions:
                    continue
                
                if record.get('model_answer') is None:
                    issues.append({
                        'line': line_num,
                        'type': 'model_answer_is_none',
                        'question': record.get('question', 'N/A')[:60]
                    })
                    continue
                
                # 检查answer字段（这是关键检查点）
                if 'answer' not in record:
                    issues.append({
                        'line': line_num,
                        'type': 'missing_answer_field',
                        'question': record.get('question', 'N/A')[:60],
                        'record_keys': list(record.keys())
                    })
                elif record['answer'] is None:
                    issues.append({
                        'line': line_num,
                        'type': 'answer_is_none',
                        'question': record.get('question', 'N/A')[:60]
                    })
                elif record['answer'] == '':
                    issues.append({
                        'line': line_num,
                        'type': 'answer_is_empty_string',
                        'question': record.get('question', 'N/A')[:60]
                    })
                
                # 检查model_answer处理
                model_answer = record['model_answer']
                if isinstance(model_answer, str):
                    if '</think>' in model_answer:
                        model_answer = model_answer.split('</think>')[-1].strip()
                    if model_answer == "":
                        issues.append({
                            'line': line_num,
                            'type': 'model_answer_empty_after_split',
                            'question': record.get('question', 'N/A')[:60]
                        })
                
                processed_count += 1
                
            except KeyError as e:
                issues.append({
                    'line': line_num,
                    'type': f'key_error_{str(e)}',
                    'question': record.get('question', 'N/A')[:60] if 'record' in locals() else 'N/A',
                    'error': str(e)
                })
            except Exception as e:
                issues.append({
                    'line': line_num,
                    'type': 'other_error',
                    'error': str(e)
                })
    
    print(f"\n处理了 {processed_count} 条记录")
    print(f"发现 {len(issues)} 个问题\n")
    
    if issues:
        # 按类型分组
        by_type = {}
        for issue in issues:
            issue_type = issue['type']
            if issue_type not in by_type:
                by_type[issue_type] = []
            by_type[issue_type].append(issue)
        
        for issue_type, type_issues in by_type.items():
            print(f"{issue_type}: {len(type_issues)} 条")
            for issue in type_issues[:5]:
                print(f"  行{issue['line']}: {issue.get('question', 'N/A')}")
                if 'record_keys' in issue:
                    print(f"    字段: {issue['record_keys']}")
                if 'error' in issue:
                    print(f"    错误: {issue['error']}")
            if len(type_issues) > 5:
                print(f"  ... 还有 {len(type_issues) - 5} 条")
            print()
    else:
        print("✓ 没有发现问题！")
    
    return issues

if __name__ == "__main__":
    input_file = "/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation_jina_fetch_rerank/output/bamboogle/Qwen3-vl-8B_v1.6/qwen_search.jsonl"
    # 需要找到对应的test_jsonl文件
    # 这里先检查一下可能的test文件
    import glob
    test_files = glob.glob("/mnt/afs/yiyujie/workspace/turn_reward_benchmark_evaluation_jina_fetch_rerank/**/bamboogle*.jsonl", recursive=True)
    test_files = [f for f in test_files if 'test' in f.lower() or 'dev' in f.lower() or 'eval' in f.lower()]
    
    if test_files:
        test_file = test_files[0]
        print(f"使用test文件: {test_file}\n")
        check_judge_input(input_file, test_file)
    else:
        print("未找到test文件，直接检查input文件中的answer字段...")
        # 直接检查input文件
        with open(input_file, 'r') as f:
            for i, line in enumerate(f, 1):
                try:
                    record = json.loads(line)
                    if 'answer' not in record:
                        print(f"行{i}: 缺少answer字段")
                    elif record['answer'] is None:
                        print(f"行{i}: answer为None")
                    elif record['answer'] == '':
                        print(f"行{i}: answer为空字符串")
                except:
                    pass
                if i > 10:
                    break













