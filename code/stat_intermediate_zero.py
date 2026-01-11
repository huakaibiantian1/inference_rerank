#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统计 judge_result.jsonl 文件中 intermediate 长度为 0 的 case 数量
以及 reason 为 "模型答案为空" 的 case 数量
"""
import json
import os
from pathlib import Path
from collections import defaultdict

def count_cases(file_path):
    """统计单个文件中的各种 case 数量"""
    zero_count = 0
    empty_answer_count = 0
    total_count = 0
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if line.strip():
                    try:
                        data = json.loads(line)
                        total_count += 1
                        
                        # 检查 intermediate 字段
                        intermediate = data.get('intermediate', None)
                        
                        # 判断 intermediate 长度是否为 0
                        if intermediate is None:
                            zero_count += 1
                        elif isinstance(intermediate, list):
                            if len(intermediate) == 0:
                                zero_count += 1
                        elif isinstance(intermediate, dict):
                            if len(intermediate) == 0:
                                zero_count += 1
                        else:
                            # 其他类型，视为长度为 0
                            zero_count += 1
                        
                        # 检查 reason 字段是否为 "模型答案为空"
                        reason = data.get('reason', '')
                        if reason == '模型答案为空':
                            empty_answer_count += 1
                            
                    except json.JSONDecodeError as e:
                        print(f"  警告: 第 {line_num} 行 JSON 解析错误: {e}")
                        continue
                        
    except Exception as e:
        print(f"  错误: 读取文件失败: {e}")
        return None, None, None
    
    return total_count, zero_count, empty_answer_count

def find_judge_result_files(root_dir):
    """递归查找所有 judge_result.jsonl 文件"""
    judge_files = []
    root_path = Path(root_dir)
    
    if not root_path.exists():
        print(f"错误: 目录不存在: {root_dir}")
        return []
    
    # 递归查找所有 judge_result.jsonl 文件
    for file_path in root_path.rglob('judge_result.jsonl'):
        judge_files.append(file_path)
    
    return sorted(judge_files)

def main():
    # 目标目录
    root_dir = '/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/output/BrowseComp_subset'
    
    print("=" * 80)
    print("统计 intermediate 长度为 0 和 reason 为 '模型答案为空' 的 case 数量")
    print("=" * 80)
    print(f"搜索目录: {root_dir}\n")
    
    # 查找所有 judge_result.jsonl 文件
    judge_files = find_judge_result_files(root_dir)
    
    if not judge_files:
        print("未找到任何 judge_result.jsonl 文件")
        return
    
    print(f"找到 {len(judge_files)} 个 judge_result.jsonl 文件\n")
    
    # 统计结果
    results = []
    total_all_cases = 0
    total_zero_cases = 0
    total_empty_answer_cases = 0
    
    # 处理每个文件
    for file_path in judge_files:
        relative_path = os.path.relpath(file_path, root_dir)
        print(f"处理: {relative_path}")
        
        total_count, zero_count, empty_answer_count = count_cases(file_path)
        
        if total_count is not None:
            results.append({
                'file': relative_path,
                'total': total_count,
                'zero': zero_count,
                'non_zero': total_count - zero_count,
                'zero_rate': (zero_count / total_count * 100) if total_count > 0 else 0,
                'empty_answer': empty_answer_count,
                'empty_answer_rate': (empty_answer_count / total_count * 100) if total_count > 0 else 0
            })
            total_all_cases += total_count
            total_zero_cases += zero_count
            total_empty_answer_cases += empty_answer_count
            print(f"  总case数: {total_count}")
            print(f"  intermediate为0的case数: {zero_count}, "
                  f"非0的case数: {total_count - zero_count}, "
                  f"为0的比例: {zero_count / total_count * 100:.2f}%")
            print(f"  reason为'模型答案为空'的case数: {empty_answer_count}, "
                  f"比例: {empty_answer_count / total_count * 100:.2f}%")
        print()
    
    # 输出汇总结果
    print("=" * 80)
    print("统计汇总")
    print("=" * 80)
    print(f"文件总数: {len(judge_files)}")
    print(f"所有文件总case数: {total_all_cases}")
    print(f"intermediate为0的case总数: {total_zero_cases}")
    print(f"intermediate非0的case总数: {total_all_cases - total_zero_cases}")
    if total_all_cases > 0:
        print(f"intermediate为0的比例: {total_zero_cases / total_all_cases * 100:.2f}%")
    print(f"reason为'模型答案为空'的case总数: {total_empty_answer_cases}")
    if total_all_cases > 0:
        print(f"reason为'模型答案为空'的比例: {total_empty_answer_cases / total_all_cases * 100:.2f}%")
    print()
    
    # 按文件详细输出
    print("=" * 80)
    print("各文件详细统计 - intermediate")
    print("=" * 80)
    print(f"{'文件路径':<60} {'总case':<10} {'为0':<10} {'非0':<10} {'为0比例':<10}")
    print("-" * 100)
    for result in results:
        print(f"{result['file']:<60} {result['total']:<10} {result['zero']:<10} "
              f"{result['non_zero']:<10} {result['zero_rate']:<10.2f}%")
    
    print("\n" + "=" * 80)
    print("各文件详细统计 - reason为'模型答案为空'")
    print("=" * 80)
    print(f"{'文件路径':<60} {'总case':<10} {'为空':<10} {'非空':<10} {'为空比例':<10}")
    print("-" * 100)
    for result in results:
        non_empty = result['total'] - result['empty_answer']
        print(f"{result['file']:<60} {result['total']:<10} {result['empty_answer']:<10} "
              f"{non_empty:<10} {result['empty_answer_rate']:<10.2f}%")
    
    print("\n" + "=" * 80)
    print("结论")
    print("=" * 80)
    print(f"在 {len(judge_files)} 个 judge_result.jsonl 文件中:")
    print(f"  - 共有 {total_all_cases} 个 case")
    print(f"  - 其中 {total_zero_cases} 个 case 的 intermediate 长度为 0")
    print(f"  - 其中 {total_all_cases - total_zero_cases} 个 case 的 intermediate 长度不为 0")
    if total_all_cases > 0:
        print(f"  - intermediate 为 0 的比例为 {total_zero_cases / total_all_cases * 100:.2f}%")
    print(f"  - 其中 {total_empty_answer_cases} 个 case 的 reason 为 '模型答案为空'")
    if total_all_cases > 0:
        print(f"  - reason 为 '模型答案为空' 的比例为 {total_empty_answer_cases / total_all_cases * 100:.2f}%")

if __name__ == '__main__':
    main()

