import argparse
import re
import os
import json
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
judge_prompt = open('./code/judge_chinesesimpleqa_prompt.txt', 'r').read()
dataset_path = './data/chinese_simpleqa.jsonl'
run_tags = ["中国戏曲","冶金学","化学","化学工程","土木工程","天文学","摄影","教育","舞蹈","计算机科学","道教"]
with open(dataset_path, 'r') as f:
    lines = f.readlines()
    total_subject_count = {}
    for line in lines:
        line = json.loads(line)
        if line['secondary_category'] not in run_tags:
            continue
        if line['secondary_category'] not in total_subject_count:
            total_subject_count[line['secondary_category']] = 0
        total_subject_count[line['secondary_category']] += 1
    print(f"total_subject_count: {total_subject_count}")

print(total_subject_count)

def calculate_subject_scores(results_data):
    """
    计算不同secondary_category的得分统计
    """
    subject_stats = defaultdict(lambda: {'correct': 0, 'total': 0, 'scores': [], 'search_count': 0, 'cache_hit': 0})
    
    for result in results_data:
        if 'secondary_category' in result and 'score' in result:
            subject = result['secondary_category']
            score = result['score']
            print(score)
            subject_stats[subject]['total'] += 1
            subject_stats[subject]['scores'].append(score)
            
            if score == 1:
                subject_stats[subject]['correct'] += 1
            if result['intermediate'] is not None:
                for item in result['intermediate']:
                    if 'tool_calls' in item and "web_search" in str(item['tool_calls']):
                        subject_stats[subject]['search_count'] += 1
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
    打印secondary_category统计结果
    """
    print("\n" + "="*110)
    print("不同secondary_category的得分统计")
    print("="*110)
    print(f"{'secondary_category':<30} {'准确率':<10} {'正确数':<8} {'总数':<8} {'搜索次数':<8} {'缓存命中率':<8} ")
    print("-"*110)
    
    # 按准确率排序
    sorted_subjects = sorted(subject_accuracy.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    for subject, stats in sorted_subjects:
        print(f"{subject:<30} {stats['accuracy']:<10.4f} {stats['correct']:<10} {stats['total']:<10} {stats['search_count']:<10} {stats['cache_hit_rate']:<10.4f}")
    
    print("-"*110)
    
    # 总体统计
    total_correct = sum(stats['correct'] for stats in subject_accuracy.values())
    total_count = sum(stats['total'] for stats in subject_accuracy.values())
    overall_accuracy = total_correct / total_count if total_count > 0 else 0
    total_search_count = sum(stats['search_count'] for stats in subject_accuracy.values())
    total_cache_hits = sum(stats.get('cache_hit', 0) for stats in subject_accuracy.values())
    overall_cache_hit_rate = total_cache_hits / total_search_count if total_search_count > 0 else 0
    
    print(f"{'总体':<30} {overall_accuracy:<10.4f} {total_correct:<8} {total_count:<8} {'总搜索次数':<8} {total_search_count:<10} {'缓存命中率':<8} {overall_cache_hit_rate:<10.4f}")
    print("="*110)

def save_subject_statistics(subject_accuracy, output_dir):
    """
    保存secondary_category统计结果到Excel文件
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
    stats_file_excel = os.path.join(output_dir, 'chinesesimpleqa_statistics.xlsx')
    
    # 准备DataFrame数据
    data = []
    for subject, stats in subject_accuracy.items():
        data.append({
            'secondary_category': subject,
            '准确率': round(stats['accuracy'], 4),
            '正确数': stats['correct'],
            '总数': stats['total'],
            '搜索次数': stats['search_count'],
            '缓存命中率': round(stats['cache_hit_rate'], 4)
        })
    
    # 按准确率排序
    data.sort(key=lambda x: x['secondary_category'], reverse=True)
    
    # 添加总体统计行
    total_correct = sum(stats['correct'] for stats in subject_accuracy.values())
    total_count = sum(stats['total'] for stats in subject_accuracy.values())
    overall_accuracy = total_correct / total_count if total_count > 0 else 0
    overall_search_count = sum(stats['search_count'] for stats in subject_accuracy.values())
    total_cache_hits = sum(stats.get('cache_hit', 0) for stats in subject_accuracy.values())
    overall_cache_hit_rate = total_cache_hits / overall_search_count if overall_search_count > 0 else 0
    
    data.append({
        'secondary_category': '总体',
        '准确率': round(overall_accuracy, 4),
        '正确数': total_correct,
        '总数': total_count,
        '搜索次数': overall_search_count,
        '缓存命中率': round(overall_cache_hit_rate, 4)
    })
    
    # 创建DataFrame并保存为Excel
    df = pd.DataFrame(data)
    
    with pd.ExcelWriter(stats_file_excel, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='secondary_category统计', index=False)
        
    
    print(f"\n secondary_category统计结果已保存到:")
    print(f"  Excel格式: {stats_file_excel}")

def process_line(line, judge_model_url, file_lock, wf_save_file):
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
                
                response = predict_judge_result(judge_prompt_line, judge_model_url)
                print(response)
                temp_response = response.rsplit("</think>", 1)
                if len(temp_response) > 1:
                    response = temp_response[1].strip()
                else:
                    response = response.strip()

                matchs = re.findall(r'\{.*?\}', response, re.S)
                if not matchs:
                    # 本次没有解析到合法的 JSON，视为失败尝试
                    retry -= 1
                    if retry <= 0:
                        line['score'] = 0
                        line['reason'] = '答案没有解析成功' + str(response)
                        print('打分失败，未解析到JSON结果。', response)
                        break
                    # 继续下一次重试
                    print('未解析到JSON结果，准备重试一次。')
                    continue

                for match in matchs:
                    corrected_match = re.sub(
                        r'("reason"\s*:\s*)(".*")',
                        lambda m: (
                            m.group(1) + '"' + 
                            # 核心修改：只替换前面没有反斜杠的双引号
                            re.sub(r'(?<!\\)"', r'\\"', m.group(2)[1:-1]) + 
                            '"'
                        ),
                        match,
                        flags=re.S
                    )
                    scores = json.loads(corrected_match)

                    line['reason'] = scores['reason']
                    line['score'] = scores['score']
                    print('解析成功.', line['score'], line['reason'])
                    flag = True
            except Exception as e:
                retry -= 1
                err_msg = str(e)
                print('打分异常.', response, f'错误: {err_msg}, 剩余重试次数: {retry}')
                if retry <= 0:
                    line['score'] = 0
                    # 简单通过错误信息判断是否为超时

    # Use lock for thread-safe writing to the file
    with file_lock:
        wf_save_file.write(json.dumps(line, ensure_ascii=False) + '\n')
        wf_save_file.flush()
        
    return line



def main(args):
    save_result_path = os.path.join(args.output_dir,'judge_result.jsonl')
    
    judged_lines = []
    all_results = []
    if not os.path.exists(save_result_path):
        os.makedirs(os.path.dirname(save_result_path), exist_ok=True)
    else:
        with open(save_result_path, 'r') as f:
            raw_lines = f.readlines()
            loaded_lines = []
            for idx, line in enumerate(raw_lines, start=1):
                if not line.strip():
                    # 跳过空行
                    continue
                try:
                    loaded_lines.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"warning: 跳过无法解析的历史结果行 {idx}: {e} | 内容: {line.strip()}")
                    continue
            judged_lines = [l['question'] for l in loaded_lines if 'score' in l]
            all_results = loaded_lines
    print(f"there are {len(judged_lines)} judged lines")
    wf_save_file = open(save_result_path, 'a+')

    output_dir = args.output_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    if not os.path.exists(args.input_jsonl):
        raise FileNotFoundError(f"judge的结果文件不存在: {args.input_jsonl}")
    
    # 读取待评测数据，跳过空行 / 非法 JSON
    raw_input_lines = open(args.input_jsonl, 'r').readlines()
    lines = []
    for idx, line in enumerate(raw_input_lines, start=1):
        if not line.strip():
            continue
        try:
            lines.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"warning: 跳过无法解析的输入行 {idx}: {e} | 内容: {line.strip()}")
            continue
    judge_model_url = args.judge_model_url
    assert judge_model_url is not None, f"judge_model_url not set for llmjudge reward!"

    # 存储所有结果用于统计

    lines_to_process = []
    for line in lines:
        if line['question'] in judged_lines:
            continue
        if line['model_answer'] is None:
            print(f"answer is None:  {line['question']}")
            continue
        lines_to_process.append(line)

    if not lines_to_process:
        print("No new data to process.")
    else:
        file_lock = threading.Lock()
        with open(save_result_path, 'a+') as wf_save_file:
            # --- Use ThreadPoolExecutor for concurrent processing ---
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                # Submit tasks to the thread pool
                future_to_line = {executor.submit(process_line, line, args.judge_model_url, file_lock, wf_save_file): line for line in lines_to_process}
                
                for future in concurrent.futures.as_completed(future_to_line):
                    try:
                        processed_line = future.result()
                        if processed_line:
                            all_results.append(processed_line)
                    except Exception as exc:
                        print(f'A line generated an exception: {exc}')

    # 计算并打印subject_L2统计
    print(f"总共处理了 {len(all_results)} 条结果")
    if all_results:
        subject_accuracy = calculate_subject_scores(all_results)
        print_subject_statistics(subject_accuracy)
        save_subject_statistics(subject_accuracy, output_dir)
    else:
        print("没有找到有效的结果数据进行统计")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate models on Chinese SimpleQA dataset")
    parser.add_argument(
        "--input_jsonl",
        type=str,
        required=True,
        help="Output directory to save the results",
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
