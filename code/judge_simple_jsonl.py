import argparse
import re
import os
import json
import hashlib
import time
from itertools import cycle
from openai import OpenAI
import requests
import threading
import concurrent.futures
from utils.model_utils_binary import predict_judge_result
from collections import defaultdict
import pandas as pd

INCORRECT_SCORE = 0.
CORRECT_SCORE = 1.
judge_prompt = open('/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/code/judge_prompt.txt', 'r').read()


def calculate_subject_scores(results_data, total_subject_count):
    """
    计算不同type的得分统计
    """
    subject_stats = defaultdict(lambda: {'correct': 0, 'total': 0, 'scores': [], 'search_count': 0, 'cache_hit': 0})
    
    for result in results_data:
        if 'type' in result and 'score' in result:
            subject = result['type']
            score = result['score']
            print(score)
            subject_stats[subject]['total'] += 1
            subject_stats[subject]['scores'].append(score)
            
            if score == 1:
                subject_stats[subject]['correct'] += 1
            if result['intermediate'] is not None:
                for item in result['intermediate']:
                    if 'tool_calls' in item and ("web_search" in str(item['tool_calls']) or "search" in str(item['tool_calls'])):
                        subject_stats[subject]['search_count'] += 1
                        if "tool_results" not in item :
                            continue
                        if len(item['tool_results']) ==0:
                            continue
                        if 'cache_hit' in item['tool_results'][0] and item['tool_results'][0]['cache_hit']:
                            subject_stats[subject]['cache_hit'] += 1
    
    # 计算准确率
    subject_accuracy = {}
    for subject, stats in subject_stats.items():
        if stats['total'] > 0:
            accuracy = stats['correct'] / total_subject_count[subject]
            subject_accuracy[subject] = {
                'accuracy': accuracy,
                'correct': stats['correct'],
                'total': total_subject_count[subject],
                'average_score': sum(stats['scores']) / len(stats['scores']),
                'search_count': stats['search_count'],
                'cache_hit': stats.get('cache_hit', 0),
                'cache_hit_rate': stats.get('cache_hit', 0) / stats['search_count'] if stats['search_count'] > 0 else 0
            }
    
    return subject_accuracy

def print_subject_statistics(subject_accuracy):
    """
    打印type统计结果
    """
    print("\n" + "="*110)
    print("不同type的得分统计")
    print("="*110)
    print(f"{'type':<30} {'准确率':<10} {'正确数':<8} {'总数':<8} {'搜索次数':<8} {'缓存命中率':<8} ")
    print("-"*110)
    
    # 按准确率排序
    sorted_subjects = sorted(subject_accuracy.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    for subject, stats in sorted_subjects:
        print(f"{subject:<30} {stats['accuracy']:<10.4f} {stats['correct']:<8} {stats['total']:<8} {stats['search_count']:<8} {stats['cache_hit_rate']:<10.4f}")
    
    print("-"*110)
    
    # 总体统计
    total_correct = sum(stats['correct'] for stats in subject_accuracy.values())
    total_count = sum(stats['total'] for stats in subject_accuracy.values())
    overall_accuracy = total_correct / total_count if total_count > 0 else 0
    total_search_count = sum(stats['search_count'] for stats in subject_accuracy.values())
    total_cache_hits = sum(stats.get('cache_hit', 0) for stats in subject_accuracy.values())
    overall_cache_hit_rate = total_cache_hits / total_search_count if total_search_count > 0 else 0
    print(f"{'总体':<30} {overall_accuracy:<10.4f} {total_correct:<8} {total_count:<8} {'总搜索次数':<8} {total_search_count:<8} {'缓存命中率':<8} {overall_cache_hit_rate:<10.4f}")
    print("="*110)

def save_subject_statistics(subject_accuracy, output_path):
    """
    保存type统计结果到Excel文件
    """
    # 转换为可序列化的格式
    serializable_stats = {}
    for subject, stats in subject_accuracy.items():
        serializable_stats[subject] = {
            'accuracy': float(stats['accuracy']),
            'correct': int(stats['correct']),
            'total': int(stats['total']),
            'search_count': int(stats['search_count']),
            'cache_hit_rate': float(stats['cache_hit_rate'])
        }
    
    # 保存为Excel格式
    stats_file_excel = output_path + '_statistics.xlsx'
    
    # 准备DataFrame数据
    data = []
    for subject, stats in subject_accuracy.items():
        data.append({
            'type': subject,
            '准确率': round(stats['accuracy'], 4),
            '正确数': stats['correct'],
            '总数': stats['total'],
            '搜索次数': stats['search_count'],
            '缓存命中率': round(stats['cache_hit_rate'], 4)
        })
    
    # 按准确率排序
    data.sort(key=lambda x: x['type'], reverse=True)
    
    # 添加总体统计行
    total_correct = sum(stats['correct'] for stats in subject_accuracy.values())
    total_count = sum(stats['total'] for stats in subject_accuracy.values())
    overall_accuracy = total_correct / total_count if total_count > 0 else 0
    overall_search_count = sum(stats['search_count'] for stats in subject_accuracy.values())
    total_cache_hits = sum(stats.get('cache_hit', 0) for stats in subject_accuracy.values())
    overall_cache_hit_rate = total_cache_hits / overall_search_count if overall_search_count > 0 else 0
    data.append({
        'type': '总体',
        '准确率': round(overall_accuracy, 4),
        '正确数': total_correct,
        '总数': total_count,
        '搜索次数': overall_search_count,
        '缓存命中率': round(overall_cache_hit_rate, 4)
    })
    
    # 创建DataFrame并保存为Excel
    df = pd.DataFrame(data)
    
    with pd.ExcelWriter(stats_file_excel, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='type统计', index=False)
        
    
    print(f"\n type统计结果已保存到:")
    print(f"  Excel格式: {stats_file_excel}")

def process_line(line, judge_model_url, file_lock, wf_save_file, output_dir):
    if line['model_answer'] == None:
        line['score'] = 0
        line['reason'] = '模型答案为空'
    else:
        model_answer = line['model_answer'].split('</think>')[-1].strip()
        if model_answer == "":
            line['score'] = 0
            line['reason'] = '模型答案为空'
            with file_lock:
                wf_save_file.write(json.dumps(line, ensure_ascii=False) + '\n')
                wf_save_file.flush()
            return line
        model_answer = model_answer.replace("\\", "\\\\")
        judge_prompt_line = judge_prompt.format(query=line['question'], ref=line['answer'], prediction=model_answer)
        flag = False
        retry = 5
        response = ""
        scores = {}
        while not flag and retry > 0:
            try:   
                print(f"")  
                response = predict_judge_result(judge_prompt_line, judge_model_url)
                print(f"response: {response}")
                
                # 检查response是否为空
                if not response or response.strip() == "":
                    print(f"错误: response为空，直接判错")
                    line['score'] = 0
                    line['reason'] = 'response为空，无法解析'
                    flag = True
                    break
                
                acc_reward = None
                if 'Answer:' in response:
                    response = response.split('Answer:')[-1].strip()
                if '1' in response:
                    acc_reward = 1.0
                elif '0' in response:
                    acc_reward = 0.0
                else:
                    retry -= 1
                if acc_reward is not None:
                    scores = acc_reward   
                    # line['reason'] = scores['reason']
                    line['score'] = scores
                    print('解析成功.', line['score'])
                    flag = True
            except Exception as e:
                print(f"解析失败: {e}, response: {response}. Retrying...")
                if retry <= 1:
                    print('打分失败.', response)
                    line['score'] = 0
                    line['reason'] = '答案没有解析成功' +str(response)
                    # 保存judge_prompt_line到文件
                    question_hash = hashlib.md5(line['question'].encode('utf-8')).hexdigest()[:8]
                    timestamp = int(time.time())
                    prompt_filename = f"failed_judge_prompt_{question_hash}_{timestamp}.txt"
                    prompt_filepath = os.path.join(output_dir, prompt_filename)
                    with file_lock:
                        with open(prompt_filepath, 'w', encoding='utf-8') as f:
                            f.write(judge_prompt_line)
                        print(f"已保存失败的judge_prompt到: {prompt_filepath}")
                retry -= 1

    # Use lock for thread-safe writing to the file
    with file_lock:
        wf_save_file.write(json.dumps(line, ensure_ascii=False) + '\n')
        wf_save_file.flush()
        
    return line

def process_line_v2(line, judge_model_url, file_lock, wf_save_file, output_dir):
    if line['model_answer'] == None:
        line['score'] = 0
        line['reason'] = '模型答案为空'
    else:
        model_answer = line['model_answer'].split('</think>')[-1].strip()
        if model_answer == "":
            line['score'] = 0
            line['reason'] = '模型答案为空'
            with file_lock:
                wf_save_file.write(json.dumps(line, ensure_ascii=False) + '\n')
                wf_save_file.flush()
            return line
        model_answer = model_answer.replace("\\", "\\\\")
        judge_prompt_line = judge_prompt.format(query=line['question'], ref=line['answer'], prediction=model_answer)
        flag = False
        retry = 5
        response = ""
        scores = {}
        timeout_seconds = 20  # 设置超时时间为120秒
        while not flag and retry > 0:
            try:
                # 使用ThreadPoolExecutor实现超时控制
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                response = None
                timeout_occurred = False
                try:
                    future = executor.submit(predict_judge_result, judge_prompt_line, judge_model_url)
                    try:
                        response = future.result(timeout=timeout_seconds)
                    except concurrent.futures.TimeoutError:
                        timeout_occurred = True
                        print(f"请求超时 (>{timeout_seconds}秒)，直接判错")
                        # 尝试取消future（虽然正在运行的任务无法取消，但至少标记一下）
                        future.cancel()
                        line['score'] = 0
                        line['reason'] = f'请求超时，超过{timeout_seconds}秒未响应'
                        flag = True
                finally:
                    # 不等待任务完成就关闭executor，避免卡住
                    # 这样后台线程可以继续运行，但不会阻塞主程序
                    try:
                        executor.shutdown(wait=False)
                        print("Executor已关闭（不等待任务完成）")
                    except Exception as shutdown_error:
                        print(f"关闭executor时出错: {shutdown_error}")
                
                # 如果超时，直接跳出循环
                if timeout_occurred:
                    print("检测到超时，跳出重试循环")
                    break  # 跳出while循环
                
                # 只有在成功获取response的情况下才处理
                if response is not None:
                    acc_reward = None
                    if 'Answer:' in response:
                        response = response.split('Answer:')[-1].strip()
                    if '1' in response:
                        acc_reward = 1.0
                    elif '0' in response:
                        acc_reward = 0.0
                    else:
                        retry -= 1
                    if acc_reward is not None:
                        scores = acc_reward   
                        # line['reason'] = scores['reason']
                        line['score'] = scores
                        print('解析成功.', line['score'])
                        flag = True
            except Exception as e:
                error_msg = str(e)
                # 检查是否是超时相关的错误
                if "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                    print(f"请求超时: {error_msg}，直接判错")
                    line['score'] = 0
                    line['reason'] = f'请求超时: {error_msg}'
                    flag = True
                    break
                else:
                    print(f"解析失败: {e}, response: {response}. Retrying...")
                    if retry <= 1:
                        print('打分失败.', response)
                        line['score'] = 0
                        line['reason'] = '答案没有解析成功' +str(response)
                        # 保存judge_prompt_line到文件
                        question_hash = hashlib.md5(line['question'].encode('utf-8')).hexdigest()[:8]
                        timestamp = int(time.time())
                        prompt_filename = f"failed_judge_prompt_{question_hash}_{timestamp}.txt"
                        prompt_filepath = os.path.join(output_dir, prompt_filename)
                        with file_lock:
                            with open(prompt_filepath, 'w', encoding='utf-8') as f:
                                f.write(judge_prompt_line)
                            print(f"已保存失败的judge_prompt到: {prompt_filepath}")
                    retry -= 1

    # Use lock for thread-safe writing to the file
    with file_lock:
        wf_save_file.write(json.dumps(line, ensure_ascii=False) + '\n')
        wf_save_file.flush()
        
    return line


def main(args):
    dataset_path = args.test_jsonl
    dataset_name = os.path.basename(dataset_path).split('.')[0]
    need_judge_questions = set()
    with open(dataset_path, 'r') as f:
        lines = f.readlines()
        total_subject_count = {}
        for line in lines:
            line = json.loads(line)
            if args.run_tag and line['type'] not in args.run_tag :
                continue
            need_judge_questions.add(line['question'])
            if line['type'] not in total_subject_count:
                total_subject_count[line['type']] = 0
            total_subject_count[line['type']] += 1
        print(f"total_subject_count: {total_subject_count}")

    print(total_subject_count)
    save_result_path = os.path.join(args.output_dir,'judge_result.jsonl')
    judged_lines = []
    all_results = []
    if not os.path.exists(save_result_path):
        os.makedirs(os.path.dirname(save_result_path), exist_ok=True)
    else:
        with open(save_result_path, 'r') as f:
            lines = f.readlines()
            lines = [json.loads(line) for line in lines]
            judged_lines = [line['question'] for line in lines if 'score' in line]
            all_results = lines
    print(f"there are {len(judged_lines)} judged lines")
    wf_save_file = open(save_result_path, 'a+')

    output_dir = args.output_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    if not os.path.exists(args.input_jsonl):
        raise FileNotFoundError(f"judge的结果文件不存在: {args.input_jsonl}")
    
    lines = open(args.input_jsonl, 'r').readlines()
    judge_model_url = args.judge_model_url
    assert judge_model_url is not None, f"judge_model_url not set for llmjudge reward!"

    # 存储所有结果用于统计
    lines_to_process = []
    for line in lines:
        line = json.loads(line)
        if line['question'] in judged_lines or line['question'] not in need_judge_questions:
            continue
        if line['model_answer'] is None:
            print(f"model_answer is None:  {line['question']}")
            continue
        lines_to_process.append(line)

    if not lines_to_process:
        print("No new data to process.")
    else:
        file_lock = threading.Lock()
        with open(save_result_path, 'a+') as wf_save_file:
            # --- Use ThreadPoolExecutor for concurrent processing ---
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers)
            try:
                # Submit tasks to the thread pool
                future_to_line = {executor.submit(process_line, line, args.judge_model_url, file_lock, wf_save_file, output_dir): line for line in lines_to_process}
                
                for future in concurrent.futures.as_completed(future_to_line):
                    try:
                        processed_line = future.result()
                        if processed_line:
                            all_results.append(processed_line)
                    except Exception as exc:
                        print(f'A line generated an exception: {exc}')
            finally:
                # 不等待后台任务完成就关闭executor，避免程序卡住
                print("正在关闭主程序的ThreadPoolExecutor（不等待后台任务完成）...")
                executor.shutdown(wait=False)
                print("主程序的ThreadPoolExecutor已关闭")

    # 计算并打印subject_L2统计
    print(f"总共处理了 {len(all_results)} 条结果")
    if all_results:
        subject_accuracy = calculate_subject_scores(all_results, total_subject_count)
        print_subject_statistics(subject_accuracy)
        save_subject_statistics(subject_accuracy, os.path.join(args.output_dir, dataset_name))
    else:
        print("没有找到有效的结果数据进行统计")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate models on dataset")
    parser.add_argument(
        "--test_jsonl",
        type=str,
        required=True,
        help="Path to the test JSONL file",
    )
    parser.add_argument(
        "--input_jsonl",
        type=str,
        required=True,
        help="Output directory to save the results",
    )
    parser.add_argument(
        "--run_tag",
        type=str, 
        nargs='+',
        required=False,
        default=[],
        help="Model name or path",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory to save the results",
    )
    parser.add_argument(
        "--judge_model_url",
        type=str,
        required=True,
        help="api of the model",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        required=True,
        help="max_workers",
    )
    args = parser.parse_args()
    main(args)
