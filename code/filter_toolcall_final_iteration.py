#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
过滤掉最后一轮 iteration 的 decision 中 action 是 "tool_call" 而不是 "answer" 的 case
然后计算过滤后的正确率
"""

import json
import argparse
import os
from pathlib import Path


def filter_toolcall_final_iteration(input_file, output_file):
    """
    过滤掉最后一轮 iteration 的 decision 中 action 是 "tool_call" 的 case
    
    Args:
        input_file: 输入的 judge_result.jsonl 文件路径
        output_file: 输出的过滤后文件路径
    """
    filtered_cases = []
    excluded_cases = []
    
    total_count = 0
    excluded_count = 0
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            
            total_count += 1
            data = json.loads(line)
            
            # 检查是否有 trajectory
            trajectory = data.get('trajectory', [])
            if not trajectory:
                # 如果没有 trajectory，保留（可能是其他格式的数据）
                filtered_cases.append(data)
                continue
            
            # 找到最后一轮 iteration
            last_iteration = None
            max_iteration_num = -1
            
            for item in trajectory:
                iteration_num = item.get('iteration', 0)
                if isinstance(iteration_num, int) and iteration_num > max_iteration_num:
                    max_iteration_num = iteration_num
                    last_iteration = item
            
            # 如果找不到最后一轮，保留
            if last_iteration is None:
                filtered_cases.append(data)
                continue
            
            # 检查最后一轮的 decision.action
            decision = last_iteration.get('decision', {})
            action = decision.get('action', '')
            
            # 如果最后一轮 action 是 tool_call，则排除
            if action == 'tool_call':
                excluded_count += 1
                excluded_cases.append({
                    'id': data.get('id', total_count - 1),
                    'question': data.get('question', '')[:100] + '...' if len(data.get('question', '')) > 100 else data.get('question', ''),
                    'last_iteration': max_iteration_num,
                    'action': action,
                    'score': data.get('score', None)
                })
                continue
            
            # 否则保留
            filtered_cases.append(data)
    
    # 保存过滤后的结果
    with open(output_file, 'w', encoding='utf-8') as f:
        for case in filtered_cases:
            f.write(json.dumps(case, ensure_ascii=False) + '\n')
    
    # 计算统计信息
    filtered_count = len(filtered_cases)
    
    # 计算正确率（基于 score）
    correct_count = 0
    total_scored = 0
    
    for case in filtered_cases:
        score = case.get('score')
        if score is not None:
            total_scored += 1
            if score == 1:
                correct_count += 1
    
    accuracy = (correct_count / total_scored * 100) if total_scored > 0 else 0
    
    # 打印统计信息
    print("="*80)
    print("过滤统计")
    print("="*80)
    print(f"总 case 数: {total_count}")
    print(f"过滤后保留: {filtered_count}")
    print(f"排除（最后一轮是 tool_call）: {excluded_count}")
    print(f"排除率: {excluded_count/total_count*100:.2f}%")
    print()
    print("="*80)
    print("正确率统计（基于过滤后的数据）")
    print("="*80)
    print(f"有 score 的 case 数: {total_scored}")
    print(f"正确数 (score=1): {correct_count}")
    print(f"错误数 (score=0): {total_scored - correct_count}")
    print(f"正确率: {accuracy:.2f}%")
    print("="*80)
    
    # 保存排除的 case 信息（可选）
    excluded_file = output_file.replace('.jsonl', '_excluded.jsonl')
    with open(excluded_file, 'w', encoding='utf-8') as f:
        for case in excluded_cases:
            f.write(json.dumps(case, ensure_ascii=False) + '\n')
    print(f"\n排除的 case 信息已保存到: {excluded_file}")
    
    return {
        'total': total_count,
        'filtered': filtered_count,
        'excluded': excluded_count,
        'total_scored': total_scored,
        'correct_count': correct_count,
        'accuracy': accuracy
    }


def main():
    parser = argparse.ArgumentParser(
        description="过滤掉最后一轮 iteration 的 decision 中 action 是 tool_call 的 case，并计算正确率"
    )
    
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="输入的 judge_result.jsonl 文件路径"
    )
    
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="输出的过滤后文件路径（默认：输入文件同目录下的 filtered_judge_result.jsonl）"
    )
    
    args = parser.parse_args()
    
    # 如果没有指定输出文件，使用默认路径
    if args.output_file is None:
        input_path = Path(args.input_file)
        output_file = input_path.parent / "filtered_judge_result.jsonl"
    else:
        output_file = Path(args.output_file)
    
    # 确保输出目录存在
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"输入文件: {args.input_file}")
    print(f"输出文件: {output_file}")
    print()
    
    # 执行过滤
    stats = filter_toolcall_final_iteration(args.input_file, str(output_file))
    
    print(f"\n过滤完成！结果已保存到: {output_file}")


if __name__ == "__main__":
    main()

