import json
import os
import requests
import re
import string
import threading
import concurrent.futures
from tqdm import tqdm
import argparse
from collections import defaultdict, Counter
import pandas as pd

# ================= 配置区域 =================
# Gemini (判题) 配置
GEMINI_API_KEY = "sk-Yt0zqWXD81PX6RCIVR4UBcc8lo6hkeKSBACAj1dVBNZhienO"
GEMINI_API_URL = "https://api.ppchat.vip/v1beta/models/gemini-2.5-flash:generateContent"
GEMINI_SITE_TOTAL_ID="5632bbe24bdc38a5c8f9ebbdfb561aa0"
GEMINI_HEADERS = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json"
    }
GEMINI_COOKIES = {
    "SITE_TOTAL_ID": GEMINI_SITE_TOTAL_ID
}

# 文件写入锁，防止多线程写入冲突
write_lock = threading.Lock()

# ================= F1 计算函数（从 eval_2wikiMultiHopQA.py 复制）=================

def normalize_answer(s):
    """标准化答案，用于 F1 计算"""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    """计算 F1 分数"""
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0, 0, 0)

    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def exact_match_score(prediction, ground_truth):
    """计算精确匹配分数"""
    return (normalize_answer(prediction) == normalize_answer(ground_truth))


# ================= Gemini 调用函数 =================

def get_gemini_filtered_answer(model_answer):
    """调用 Gemini 对 model_answer 进行过滤，得到准确、简短的答案"""
    # 检查 model_answer 是否为空
    if not model_answer or not str(model_answer).strip():
        print(f"警告: model_answer 为空或无效")
        return None
    
    prompt_text = f"""Extract the MINIMAL, EXACT answer from the model_answer text below.

CRITICAL RULES (follow strictly):

1. MINIMAL PRINCIPLE: Extract ONLY the core answer, nothing more.
   - For location questions (e.g., "Where was X born?"): Extract ONLY the city/location name (e.g., "Galați"), NOT the country unless the question explicitly asks for it.
   - For person/entity questions: Extract ONLY the name (e.g., "El Extraño Viaje"), no titles or descriptions.
   - For date questions: Extract ONLY the date (e.g., "12 June 1516"), no additional context.
   - For Yes/No questions: Extract ONLY "Yes" or "No".

2. REMOVE ALL EXTRA INFORMATION:
   - Remove country names, states, or regions unless explicitly required by the question.
   - Remove explanatory phrases like "was born in", "is located in", "the answer is", etc.
   - Remove all reasoning, analysis, or explanations.
   - Remove citations, footnotes, or references (e.g., [^1^], [1], etc.).
   - Remove markdown formatting (**, __, etc.).
   - Remove labels like "Answer:", "**Answer:**", etc.

3. EXTRACTION METHOD:
   - First, look for text after labels like "Answer:", "**Answer:**", or "答案：".
   - If found, extract ONLY the answer part, removing any explanatory text.
   - If no label exists, find the final concise statement that directly answers the question.
   - Extract the shortest possible answer that fully answers the question.

4. CLEANING:
   - Remove leading/trailing whitespace.
   - Remove trailing punctuation (periods, commas) unless part of a proper name.
   - Preserve diacritics, capitalization, and internal punctuation of names.
   - If the answer contains "was born in X" or "is located in X", extract ONLY "X".

5. OUTPUT FORMAT:
   - One single line of plain text.
   - No JSON, no lists, no markdown, no commentary.
   - If answer cannot be identified, output exactly: UNKNOWN

Examples:
- Input: "**Answer: The father of Ștefan I. Nenițescu, Ioan S. Nenițescu, was born in Galați, Romania.**"
  Output: Galați

- Input: "Answer: El Extraño Viaje (directed by Fernando Fernán Gómez) has the director who was born later."
  Output: El Extraño Viaje

- Input: "The answer is 12 June 1516."
  Output: 12 June 1516

Input:

model_answer: {model_answer}

Output (ONLY the minimal answer, nothing else):"""

    data = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {"responseMimeType": "text/plain"}
    }

    try:
        response = requests.post(
            GEMINI_API_URL, 
            headers=GEMINI_HEADERS, 
            cookies=GEMINI_COOKIES, 
            data=json.dumps(data), 
            timeout=60
        )
        if response.status_code == 200:
            result_json = response.json()
            content_text = result_json['candidates'][0]['content']['parts'][0]['text']
            # 清理可能的额外格式
            filtered_answer = content_text.strip()
            return filtered_answer
        else:
            error_text = response.text[:500] if hasattr(response, 'text') else "无错误详情"
            print(f"Gemini API 返回错误状态码: {response.status_code}, 错误信息: {error_text}")
            # 打印发送的数据（仅前500字符）用于调试
            print(f"发送的 prompt 前500字符: {prompt_text[:500]}")
            return None
    except Exception as e:
        print(f"Gemini API 调用失败: {e}")
        # 打印发送的数据（仅前500字符）用于调试
        print(f"发送的 prompt 前500字符: {prompt_text[:500]}")
        return None


# ================= 核心处理函数 =================

def process_single_line(data, output_file):
    """处理单行数据的逻辑，将在线程池中运行"""
    try:
        # 1. 基础校验
        if "model_answer" not in data or "answer" not in data:
            return None
        
        model_answer = data["model_answer"]
        ground_truth = data["answer"]
        
        # 2. 调用 Gemini 过滤答案
        filtered_answer = get_gemini_filtered_answer(model_answer)
        
        if not filtered_answer:
            # Gemini 调用失败，使用原始 model_answer
            filtered_answer = model_answer
            data["filter_failed"] = True
        else:
            data["filter_failed"] = False
        
        data["model_answer_filter"] = filtered_answer
        
        # 3. 计算 F1 分数
        f1, precision, recall = f1_score(filtered_answer, ground_truth)
        em = exact_match_score(filtered_answer, ground_truth)
        
        data["f1_score"] = f1
        data["precision"] = precision
        data["recall"] = recall
        data["exact_match"] = float(em)
        
        # 4. 写入文件 (加锁)
        with write_lock:
            with open(output_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
        
        return data

    except Exception as e:
        print(f"处理数据出错: {e}")
        return None


def calculate_statistics(results_data):
    """计算统计信息"""
    stats = {
        'total': 0,
        'f1_sum': 0.0,
        'precision_sum': 0.0,
        'recall_sum': 0.0,
        'exact_match_count': 0,
        'filter_failed_count': 0
    }
    
    # 按type分类统计
    type_stats = defaultdict(lambda: {
        'total': 0, 
        'f1_sum': 0.0, 
        'precision_sum': 0.0, 
        'recall_sum': 0.0, 
        'exact_match_count': 0,
        'filter_failed_count': 0
    })
    
    for result in results_data:
        if result is None:
            continue
        
        stats['total'] += 1
        
        # 获取type（如果存在）
        result_type = result.get('type', 'unknown')
        type_stats[result_type]['total'] += 1
        
        if 'f1_score' in result:
            stats['f1_sum'] += result['f1_score']
            stats['precision_sum'] += result['precision']
            stats['recall_sum'] += result['recall']
            type_stats[result_type]['f1_sum'] += result['f1_score']
            type_stats[result_type]['precision_sum'] += result['precision']
            type_stats[result_type]['recall_sum'] += result['recall']
        
        if result.get('exact_match', 0) == 1.0:
            stats['exact_match_count'] += 1
            type_stats[result_type]['exact_match_count'] += 1
        
        if result.get('filter_failed', False):
            stats['filter_failed_count'] += 1
            type_stats[result_type]['filter_failed_count'] += 1
    
    # 计算平均值
    if stats['total'] > 0:
        stats['avg_f1'] = stats['f1_sum'] / stats['total']
        stats['avg_precision'] = stats['precision_sum'] / stats['total']
        stats['avg_recall'] = stats['recall_sum'] / stats['total']
        stats['exact_match_rate'] = stats['exact_match_count'] / stats['total']
    else:
        stats['avg_f1'] = 0.0
        stats['avg_precision'] = 0.0
        stats['avg_recall'] = 0.0
        stats['exact_match_rate'] = 0.0
    
    # 计算每个type的平均值
    type_metrics = {}
    for t, t_stats in type_stats.items():
        if t_stats['total'] > 0:
            type_metrics[t] = {
                'total': t_stats['total'],
                'avg_f1': t_stats['f1_sum'] / t_stats['total'],
                'avg_precision': t_stats['precision_sum'] / t_stats['total'],
                'avg_recall': t_stats['recall_sum'] / t_stats['total'],
                'exact_match_rate': t_stats['exact_match_count'] / t_stats['total'],
                'filter_failed_count': t_stats['filter_failed_count']
            }
        else:
            type_metrics[t] = {
                'total': 0,
                'avg_f1': 0.0,
                'avg_precision': 0.0,
                'avg_recall': 0.0,
                'exact_match_rate': 0.0,
                'filter_failed_count': 0
            }
    
    stats['type_metrics'] = type_metrics
    
    return stats


def print_statistics(stats):
    """打印统计结果"""
    print("\n" + "=" * 80)
    print("总体评估统计结果")
    print("=" * 80)
    print(f"总数据量: {stats['total']}")
    print(f"全部case F1均分: {stats['avg_f1']:.4f}")
    print(f"平均 Precision: {stats['avg_precision']:.4f}")
    print(f"平均 Recall: {stats['avg_recall']:.4f}")
    print(f"精确匹配率: {stats['exact_match_rate']:.4f} ({stats['exact_match_rate']*100:.2f}%)")
    print(f"过滤失败数: {stats['filter_failed_count']}")
    print("=" * 80)
    
    # 如果有按type分类的统计，也打印出来
    if 'type_metrics' in stats and stats['type_metrics']:
        print("\n" + "=" * 80)
        print("按type分类的统计结果")
        print("=" * 80)
        print(f"{'type':<30} {'总数':<8} {'F1':<10} {'Precision':<12} {'Recall':<12} {'EM率':<10}")
        print("-" * 80)
        
        # 按 F1 排序
        sorted_types = sorted(stats['type_metrics'].items(), key=lambda x: x[1]['avg_f1'], reverse=True)
        
        for t, t_stats in sorted_types:
            print(f"{t:<30} {t_stats['total']:<8} {t_stats['avg_f1']:<10.4f} {t_stats['avg_precision']:<12.4f} "
                  f"{t_stats['avg_recall']:<12.4f} {t_stats['exact_match_rate']:<10.4f}")
        
        print("-" * 80)
        print("=" * 80)


def save_statistics(stats, output_path, results_data=None):
    """保存统计结果到Excel文件"""
    stats_file_excel = output_path + '_statistics.xlsx'
    
    # 总体统计
    overall_data = [{
        'metric': '总数据量',
        'value': stats['total']
    }, {
        'metric': '平均 F1',
        'value': round(stats['avg_f1'], 4)
    }, {
        'metric': '平均 Precision',
        'value': round(stats['avg_precision'], 4)
    }, {
        'metric': '平均 Recall',
        'value': round(stats['avg_recall'], 4)
    }, {
        'metric': '精确匹配率',
        'value': f"{stats['exact_match_rate']:.4f} ({stats['exact_match_rate']*100:.2f}%)"
    }, {
        'metric': '过滤失败数',
        'value': stats['filter_failed_count']
    }]
    
    df_overall = pd.DataFrame(overall_data)
    
    # 按type分类统计
    type_data = []
    if 'type_metrics' in stats and stats['type_metrics']:
        for t, t_stats in sorted(stats['type_metrics'].items(), key=lambda x: x[1]['avg_f1'], reverse=True):
            type_data.append({
                'type': t,
                '总数': t_stats['total'],
                '平均 F1': round(t_stats['avg_f1'], 4),
                '平均 Precision': round(t_stats['avg_precision'], 4),
                '平均 Recall': round(t_stats['avg_recall'], 4),
                '精确匹配率': round(t_stats['exact_match_rate'], 4),
                '过滤失败数': t_stats['filter_failed_count']
            })
    
    df_type = pd.DataFrame(type_data) if type_data else None
    
    # 全部case的F1分数表格（简洁版）
    df_all_cases = None
    if results_data:
        all_cases_data = []
        for result in results_data:
            if result is None:
                continue
            case_data = {
                'type': result.get('type', 'unknown'),
                'F1分数': round(result.get('f1_score', 0.0), 4)
            }
            all_cases_data.append(case_data)
        
        if all_cases_data:
            df_all_cases = pd.DataFrame(all_cases_data)
            # 按 F1 分数降序排序
            df_all_cases = df_all_cases.sort_values('F1分数', ascending=False)
    
    # 保存到Excel
    with pd.ExcelWriter(stats_file_excel, engine='openpyxl') as writer:
        df_overall.to_excel(writer, sheet_name='总体统计', index=False)
        if df_type is not None and not df_type.empty:
            df_type.to_excel(writer, sheet_name='按type统计', index=False)
        if df_all_cases is not None and not df_all_cases.empty:
            df_all_cases.to_excel(writer, sheet_name='全部case F1分数', index=False)
    
    print(f"\n统计结果已保存到: {stats_file_excel}")
    if df_all_cases is not None:
        print(f"  全部case F1均分: {stats['avg_f1']:.4f}")
        print(f"  全部case数量: {len(df_all_cases)}")


# ================= 主流程 =================

def main(args):
    # 初始化全局配置
    global GEMINI_API_KEY, GEMINI_API_URL, GEMINI_HEADERS, GEMINI_COOKIES
    
    # GEMINI_API_KEY = args.gemini_api_key
    # GEMINI_API_URL = args.gemini_api_url
    # GEMINI_HEADERS = {
    #     "x-goog-api-key": GEMINI_API_KEY,
    #     "Content-Type": "application/json"
    # }
    # GEMINI_COOKIES = {
    #     "SITE_TOTAL_ID": args.gemini_site_total_id
    # }
    
    input_file = args.input_file
    output_file = args.output_file
    output_dir = os.path.dirname(output_file) if os.path.dirname(output_file) else "."
    
    if not os.path.exists(input_file):
        print(f"错误: 找不到文件 {input_file}")
        return

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 1. 读取待处理任务
    print("正在读取输入文件...")
    tasks = []
    processed_ids = set()
    
    # 如果输出文件已存在，加载已处理的 ID
    if os.path.exists(output_file):
        print(f"正在加载历史进度: {output_file} ...")
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        line = line.strip()
                        if not line: continue
                        data = json.loads(line)
                        if "_id" in data:
                            processed_ids.add(data["_id"])
                    except:
                        continue
        except Exception as e:
            print(f"读取历史文件出错: {e}")
    
    print(f"已处理数据量: {len(processed_ids)}")
    
    # 读取输入文件
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                data = json.loads(line)
                if "model_answer" in data and "answer" in data:
                    # 检查是否已处理
                    if data.get("_id") not in processed_ids:
                        tasks.append(data)
            except:
                continue
    
    total_tasks = len(tasks)
    print(f"剩余待处理任务数: {total_tasks}")
    
    if total_tasks == 0:
        print("所有任务已完成！")
        # 读取所有结果进行统计
        all_results = []
        if os.path.exists(output_file):
            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        line = line.strip()
                        if not line: continue
                        data = json.loads(line)
                        all_results.append(data)
                    except:
                        continue
        if all_results:
            stats = calculate_statistics(all_results)
            print_statistics(stats)
            save_statistics(stats, os.path.splitext(output_file)[0], all_results)
        return

    # 2. 并发执行
    print(f"开始并行处理 (线程数: {args.max_workers})...")
    
    all_results = []
    
    # 使用 ThreadPoolExecutor
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        # 提交所有任务
        futures = [executor.submit(process_single_line, task, output_file) for task in tasks]
        
        # 使用 tqdm 显示进度
        for future in tqdm(concurrent.futures.as_completed(futures), total=total_tasks, unit="item"):
            result = future.result()
            if result:
                all_results.append(result)

    # 3. 读取所有结果进行统计
    print("正在计算统计信息...")
    all_results = []
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    line = line.strip()
                    if not line: continue
                    data = json.loads(line)
                    all_results.append(data)
                except:
                    continue
    
    if all_results:
        stats = calculate_statistics(all_results)
        print_statistics(stats)
        save_statistics(stats, os.path.splitext(output_file)[0], all_results)
    else:
        print("没有找到有效的结果数据进行统计")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用Gemini过滤答案并计算F1分数")
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="输入JSONL文件路径（包含model_answer和answer字段）",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="输出JSONL文件路径",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=10,
        help="最大并发线程数",
    )
    # Gemini 配置参数
    # parser.add_argument(
    #     "--gemini_api_key",
    #     type=str,
    #     required=True,
    #     help="Gemini API Key",
    # )
    # parser.add_argument(
    #     "--gemini_api_url",
    #     type=str,
    #     required=True,
    #     help="Gemini API URL",
    # )
    # parser.add_argument(
    #     "--gemini_site_total_id",
    #     type=str,
    #     required=True,
    #     help="Gemini SITE_TOTAL_ID (Cookie)",
    # )
    args = parser.parse_args()
    main(args)

