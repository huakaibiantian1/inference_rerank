#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
IterResearch结果自动测评脚本

用于评估IterResearch方法生成的答案质量
"""

import argparse
import re
import os
import json
import threading
import concurrent.futures
from utils.model_utils_binary import predict_judge_result
from collections import defaultdict
import pandas as pd

INCORRECT_SCORE = 0.
CORRECT_SCORE = 1.

# 判断prompt模板
judge_prompt = """你是一位严格的评估专家。请根据参考答案判断模型答案是否正确。

**用户问题：**
{query}

**参考答案：**
{ref}

**模型答案：**
{prediction}

**评估要求：**
1. 如果模型答案的核心内容与参考答案一致，给1分
2. 如果模型答案完全错误或文不对题，给0分
3. 对于数值、名称等精确答案，必须完全匹配
4. 对于描述性答案，关键信息点匹配即可

请以JSON格式输出评估结果：
{{"score": 1或0, "reason": "评分理由"}}
"""


def calculate_statistics(results_data, total_type_count):
    """
    计算不同type的统计信息
    
    Returns:
        type_stats: 包含准确率、迭代次数、耗时等统计信息
    """
    type_stats = defaultdict(lambda: {
        'correct': 0, 
        'total': 0, 
        'scores': [], 
        'iterations': [],
        'durations': [],
        'success_count': 0
    })
    
    for result in results_data:
        if 'type' not in result or 'score' not in result:
            continue
            
        q_type = result['type']
        score = result['score']
        
        type_stats[q_type]['total'] += 1
        type_stats[q_type]['scores'].append(score)
        
        if score == 1:
            type_stats[q_type]['correct'] += 1
        
        # 统计迭代次数
        if 'num_iterations' in result:
            type_stats[q_type]['iterations'].append(result['num_iterations'])
        
        # 统计耗时
        if 'duration' in result:
            type_stats[q_type]['durations'].append(result['duration'])
        
        # 统计成功率
        if result.get('success', False):
            type_stats[q_type]['success_count'] += 1
    
    # 计算各项指标
    type_accuracy = {}
    for q_type, stats in type_stats.items():
        if stats['total'] > 0:
            type_accuracy[q_type] = {
                'accuracy': stats['correct'] / total_type_count[q_type],
                'correct': stats['correct'],
                'total': total_type_count[q_type],
                'average_score': sum(stats['scores']) / len(stats['scores']),
                'avg_iterations': sum(stats['iterations']) / len(stats['iterations']) if stats['iterations'] else 0,
                'avg_duration': sum(stats['durations']) / len(stats['durations']) if stats['durations'] else 0,
                'success_rate': stats['success_count'] / stats['total']
            }
    
    return type_accuracy


def print_statistics(type_accuracy):
    """
    打印统计结果
    """
    print("\n" + "="*120)
    print("IterResearch 评估结果统计")
    print("="*120)
    print(f"{'类型':<20} {'准确率':<10} {'正确数':<8} {'总数':<8} {'平均迭代':<10} {'平均耗时(s)':<12} {'成功率':<10}")
    print("-"*120)
    
    # 按准确率排序
    sorted_types = sorted(type_accuracy.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    for q_type, stats in sorted_types:
        print(f"{q_type:<20} {stats['accuracy']:<10.4f} {stats['correct']:<8} {stats['total']:<8} "
              f"{stats['avg_iterations']:<10.2f} {stats['avg_duration']:<12.2f} {stats['success_rate']:<10.4f}")
    
    print("-"*120)
    
    # 总体统计
    total_correct = sum(stats['correct'] for stats in type_accuracy.values())
    total_count = sum(stats['total'] for stats in type_accuracy.values())
    overall_accuracy = total_correct / total_count if total_count > 0 else 0
    
    all_iterations = []
    all_durations = []
    all_success = []
    for stats in type_accuracy.values():
        if 'avg_iterations' in stats:
            all_iterations.append(stats['avg_iterations'] * stats['total'])
        if 'avg_duration' in stats:
            all_durations.append(stats['avg_duration'] * stats['total'])
        if 'success_rate' in stats:
            all_success.append(stats['success_rate'] * stats['total'])
    
    overall_avg_iterations = sum(all_iterations) / total_count if total_count > 0 else 0
    overall_avg_duration = sum(all_durations) / total_count if total_count > 0 else 0
    overall_success_rate = sum(all_success) / total_count if total_count > 0 else 0
    
    print(f"{'总体':<20} {overall_accuracy:<10.4f} {total_correct:<8} {total_count:<8} "
          f"{overall_avg_iterations:<10.2f} {overall_avg_duration:<12.2f} {overall_success_rate:<10.4f}")
    print("="*120)


def save_statistics(type_accuracy, output_path):
    """
    保存统计结果到Excel文件
    """
    stats_file_excel = output_path + '_statistics.xlsx'
    
    # 准备DataFrame数据
    data = []
    for q_type, stats in type_accuracy.items():
        data.append({
            '类型': q_type,
            '准确率': round(stats['accuracy'], 4),
            '正确数': stats['correct'],
            '总数': stats['total'],
            '平均迭代次数': round(stats['avg_iterations'], 2),
            '平均耗时(秒)': round(stats['avg_duration'], 2),
            '成功率': round(stats['success_rate'], 4)
        })
    
    # 按类型排序
    data.sort(key=lambda x: x['类型'])
    
    # 添加总体统计行
    total_correct = sum(stats['correct'] for stats in type_accuracy.values())
    total_count = sum(stats['total'] for stats in type_accuracy.values())
    overall_accuracy = total_correct / total_count if total_count > 0 else 0
    
    all_iterations = []
    all_durations = []
    all_success = []
    for stats in type_accuracy.values():
        all_iterations.append(stats['avg_iterations'] * stats['total'])
        all_durations.append(stats['avg_duration'] * stats['total'])
        all_success.append(stats['success_rate'] * stats['total'])
    
    overall_avg_iterations = sum(all_iterations) / total_count if total_count > 0 else 0
    overall_avg_duration = sum(all_durations) / total_count if total_count > 0 else 0
    overall_success_rate = sum(all_success) / total_count if total_count > 0 else 0
    
    data.append({
        '类型': '总体',
        '准确率': round(overall_accuracy, 4),
        '正确数': total_correct,
        '总数': total_count,
        '平均迭代次数': round(overall_avg_iterations, 2),
        '平均耗时(秒)': round(overall_avg_duration, 2),
        '成功率': round(overall_success_rate, 4)
    })
    
    # 创建DataFrame并保存为Excel
    df = pd.DataFrame(data)
    
    with pd.ExcelWriter(stats_file_excel, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='评估统计', index=False)
    
    print(f"\n统计结果已保存到: {stats_file_excel}")


def process_line(line, judge_model_url, file_lock, wf_save_file):
    """
    处理单条数据：调用judge模型评分
    """
    if line.get('model_answer') is None or line.get('model_answer') == "":
        line['score'] = 0
        line['reason'] = '模型答案为空'
    else:
        model_answer = line['model_answer'].strip()
        
        # 移除thinking标签内容（如果有）
        model_answer = model_answer.split('</think>')[-1].strip()
        
        if model_answer == "":
            line['score'] = 0
            line['reason'] = '模型答案为空'
            with file_lock:
                wf_save_file.write(json.dumps(line, ensure_ascii=False) + '\n')
                wf_save_file.flush()
            return line
        
        # 转义反斜杠
        model_answer = model_answer.replace("\\", "\\\\")
        
        # 构造judge prompt
        judge_prompt_line = judge_prompt.format(
            query=line['question'], 
            ref=line['answer'], 
            prediction=model_answer
        )
        
        # 调用judge模型
        flag = False
        retry = 5
        response = ""
        
        while not flag and retry > 0:
            try:
                response = predict_judge_result(judge_prompt_line, judge_model_url)
                
                # 移除thinking内容
                temp_response = response.rsplit("</think>", 1)
                if len(temp_response) > 1:
                    response = temp_response[1].strip()
                else:
                    response = response.strip()
                
                # 提取JSON
                matchs = re.findall(r'\{.*?\}', response, re.S)
                for match in matchs:
                    # 处理reason中的引号转义
                    corrected_match = re.sub(
                        r'("reason"\s*:\s*)(".*")',
                        lambda m: (
                            m.group(1) + '"' + 
                            re.sub(r'(?<!\\)"', r'\\"', m.group(2)[1:-1]) + 
                            '"'
                        ),
                        match,
                        flags=re.S
                    )
                    scores = json.loads(corrected_match)
                    
                    line['reason'] = scores['reason']
                    line['score'] = scores['score']
                    print(f"✓ 评分成功: {line['score']} - {line['reason'][:50]}...")
                    flag = True
                    break
                    
            except Exception as e:
                print(f"⚠️  解析失败: {e}, response: {response[:200]}. Retrying...")
                if retry <= 1:
                    print(f"❌ 打分失败: {response[:200]}")
                    line['score'] = 0
                    line['reason'] = '答案解析失败: ' + str(response)[:100]
                retry -= 1
    
    # 线程安全写入文件
    with file_lock:
        wf_save_file.write(json.dumps(line, ensure_ascii=False) + '\n')
        wf_save_file.flush()
    
    return line


def main(args):
    print("="*80)
    print("IterResearch 结果自动测评")
    print("="*80)
    
    # 1. 读取原始数据集，统计每个type的总数
    dataset_path = args.test_jsonl
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"测试数据集不存在: {dataset_path}")
    
    need_judge_questions = set()
    total_type_count = {}
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = json.loads(line)
            if args.run_tag and line['type'] not in args.run_tag:
                continue
            need_judge_questions.add(line['question'])
            if line['type'] not in total_type_count:
                total_type_count[line['type']] = 0
            total_type_count[line['type']] += 1
    
    print(f"✓ 数据集统计: {total_type_count}")
    
    # 2. 准备输出路径
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    save_result_path = os.path.join(output_dir, 'judge_result.jsonl')
    
    # 3. 检查已评分的数据
    judged_lines = []
    all_results = []
    
    if os.path.exists(save_result_path):
        with open(save_result_path, 'r', encoding='utf-8') as f:
            for line in f:
                line_data = json.loads(line)
                if 'score' in line_data:
                    judged_lines.append(line_data['question'])
                all_results.append(line_data)
    
    print(f"✓ 已评分: {len(judged_lines)} 条")
    
    # 4. 读取IterResearch输出结果
    if not os.path.exists(args.input_jsonl):
        raise FileNotFoundError(f"IterResearch结果文件不存在: {args.input_jsonl}")
    
    lines_to_process = []
    with open(args.input_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            line_data = json.loads(line)
            
            # 跳过已评分或不需要评分的问题
            if line_data['question'] in judged_lines or line_data['question'] not in need_judge_questions:
                continue
            
            # 跳过没有答案的
            if line_data.get('model_answer') is None:
                print(f"⚠️  答案为空: {line_data['question'][:50]}...")
                continue
            
            lines_to_process.append(line_data)
    
    print(f"✓ 待评分: {len(lines_to_process)} 条")
    
    # 5. 执行评分
    if not lines_to_process:
        print("\n没有新数据需要评分")
    else:
        print(f"\n开始评分...")
        print(f"  Judge模型: {args.judge_model_url}")
        print(f"  并发数: {args.max_workers}")
        
        file_lock = threading.Lock()
        
        with open(save_result_path, 'a+', encoding='utf-8') as wf_save_file:
            # 使用线程池并发处理
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                future_to_line = {
                    executor.submit(process_line, line, args.judge_model_url, file_lock, wf_save_file): line 
                    for line in lines_to_process
                }
                
                for future in concurrent.futures.as_completed(future_to_line):
                    try:
                        processed_line = future.result()
                        if processed_line:
                            all_results.append(processed_line)
                    except Exception as exc:
                        print(f'❌ 处理异常: {exc}')
    
    # 6. 计算并打印统计信息
    print(f"\n总共处理了 {len(all_results)} 条结果")
    
    if all_results:
        type_accuracy = calculate_statistics(all_results, total_type_count)
        print_statistics(type_accuracy)
        
        # 保存统计结果
        dataset_name = os.path.basename(dataset_path).split('.')[0]
        save_statistics(type_accuracy, os.path.join(output_dir, dataset_name))
    else:
        print("没有找到有效的结果数据进行统计")
    
    print("\n" + "="*80)
    print("评估完成！")
    print(f"  评分结果: {save_result_path}")
    print("="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IterResearch结果自动测评")
    
    parser.add_argument(
        "--test_jsonl",
        type=str,
        required=True,
        help="原始测试数据集文件路径（用于统计总数）"
    )
    
    parser.add_argument(
        "--input_jsonl",
        type=str,
        required=True,
        help="IterResearch输出的结果文件路径"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="评分结果输出目录"
    )
    
    parser.add_argument(
        "--judge_model_url",
        type=str,
        required=True,
        help="Judge模型的API地址"
    )
    
    parser.add_argument(
        "--run_tag",
        type=str,
        nargs='+',
        required=False,
        default=[],
        help="指定要评估的数据类型标签"
    )
    
    parser.add_argument(
        "--max_workers",
        type=int,
        default=5,
        help="最大并发数"
    )
    
    args = parser.parse_args()
    main(args)

