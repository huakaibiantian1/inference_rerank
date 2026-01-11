import json
import os
import requests
from openai import OpenAI
import re
import hashlib
import threading
import concurrent.futures
from tqdm import tqdm
import argparse
from collections import defaultdict
import pandas as pd

# ================= 配置区域 =================
# 这些变量将在 main 函数中通过命令行参数初始化

# 1. Qwen3-VL (本地/内网) 配置
QWEN_API_KEY = None
QWEN_BASE_URL = None
QWEN_MODEL_NAME = None

# 2. Gemini (判题) 配置
GEMINI_API_KEY = None
GEMINI_API_URL = None
GEMINI_HEADERS = None
GEMINI_COOKIES = None

# Qwen 客户端（将在 main 函数中初始化）
client = None

# 文件写入锁，防止多线程写入冲突
write_lock = threading.Lock()
log_lock = threading.Lock()

# ================= 核心逻辑函数 =================

def get_qwen_response(question, context):
    """调用 Qwen3-VL 生成回答"""
    system_instruction = (
        # "你是一个阅读理解专家。你的任务是根据用户提供的 Context (上下文) "
        # "来回答 Question (问题)。请注意：\n"
        # "1. 答案必须严格基于 Context 中的信息。\n"
        # "2. 如果 Context 中没有答案，请直接回答\"文中未提及\"。\n"
        # "3. 直接输出答案，不要输出多余的分析过程，除非问题要求。"
        # "You are a reading comprehension expert. Your task is to answer the Question based on the Context provided by the user."
        # "Please note:\n"
       
        # "1. The answer must be strictly based on the information in the Context.\n"
        # "2. If the answer is not mentioned in the Context, respond directly with \"Not mentioned in the text\".\n"
        # "3. Output only the answer. Do not include any additional analysis or reasoning unless the question explicitly asks for it.\n"
        "Reason step by step and place the thought process within the <think></think> tags, and provide the final conclusion at the end."
    )
    
    user_content = f"Question: {question}\nContext: {context}"

    try:
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content}
        ]
        response = client.chat.completions.create(
            max_tokens=8192,
            messages=messages,
            model="Qwen3-VL-8B-A3B",
            stream=False,
            tools=None,
            extra_body={"top_k": 20, "enable_thinking": True},
        )
        return response.choices[0].message.content
    except Exception as e:
        # print(f"  [Qwen API Error]: {e}")
        return None

def get_gemini_judgment(question, prediction, ground_truth):
    """调用 Gemini 判断"""
    prompt_text = f"""
    You are an objective answer evaluator.
    
    Task: Compare the "Candidate Answer" with the "Ground Truth" for the given "Question".
    Determine if the Candidate Answer is factually consistent with the Ground Truth.
    
    - Question: {question}
    - Ground Truth: {ground_truth}
    - Candidate Answer: {prediction}
    
    Criteria:
    1. If the Ground Truth is a list of names/entities, the Candidate Answer must contain the correct entity.
    2. Ignore minor formatting differences (e.g., casing, punctuation).
    3. If the meaning is the same, count it as Correct.
    
    Output ONLY a valid JSON object:
    {{"correct": true}} OR {{"correct": false}}
    """

    data = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {"responseMimeType": "application/json"}
    }

    try:
        response = requests.post(
            GEMINI_API_URL, 
            headers=GEMINI_HEADERS, 
            cookies=GEMINI_COOKIES, 
            data=json.dumps(data), 
            timeout=30
        )
        if response.status_code == 200:
            result_json = response.json()
            content_text = result_json['candidates'][0]['content']['parts'][0]['text']
            result = json.loads(content_text)
            return result.get("correct", False)
        else:
            return False
    except Exception:
        return False

def process_single_line(data, output_file, output_dir):
    """处理单行数据的逻辑，将在线程池中运行"""
    try:
        # 1. 基础校验
        if "question" not in data or "context" not in data:
            return None
        
        question = data["question"]
        context = data["context"]
        
        # 2. 获取 Ground Truth (可能在不同字段中)
        ground_truth = ""
        if "answer" in data:
            if isinstance(data["answer"], list):
                ground_truth = ", ".join(data["answer"])
            else:
                ground_truth = str(data["answer"])
        elif "ground_truth" in data:
            if isinstance(data["ground_truth"], list):
                ground_truth = ", ".join(data["ground_truth"])
            else:
                ground_truth = str(data["ground_truth"])
        else:
            # 如果没有 ground truth，跳过判断
            ground_truth = None

        # 3. Qwen 推理
        prediction = get_qwen_response(question, context)
        # print(prediction)
        if not prediction:
            # Qwen调用失败，不写入文件，返回None以便断点续传时重试
            return None

        data["model_answer"] = prediction

        # 4. Gemini 判题（如果有 ground truth）
        if ground_truth:
            is_correct = get_gemini_judgment(
                question=question, 
                prediction=prediction, 
                ground_truth=ground_truth
            )
            data["score"] = 1.0 if is_correct else 0.0
            data["reason"] = "判断成功" if is_correct else "判断为错误"
        else:
            data["score"] = None
            data["reason"] = "无ground truth，跳过判断"

        # 5. 写入文件 (加锁)
        with write_lock:
            with open(output_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
        
        return data

    except Exception as e:
        print(f"处理数据出错: {e}")
        return None

def calculate_statistics(results_data):
    """
    计算统计信息（包括按type分类统计）
    """
    stats = {
        'total': 0,
        'correct': 0,
        'incorrect': 0,
        'no_ground_truth': 0,
        'error': 0
    }
    
    # 按type分类统计
    type_stats = defaultdict(lambda: {'total': 0, 'correct': 0, 'incorrect': 0, 'no_ground_truth': 0, 'error': 0})
    
    for result in results_data:
        if result is None:
            stats['error'] += 1
            continue
        
        stats['total'] += 1
        
        # 获取type（如果存在）
        result_type = result.get('type', 'unknown')
        type_stats[result_type]['total'] += 1
        
        if 'score' in result:
            if result['score'] is None:
                stats['no_ground_truth'] += 1
                type_stats[result_type]['no_ground_truth'] += 1
            elif result['score'] == 1.0:
                stats['correct'] += 1
                type_stats[result_type]['correct'] += 1
            elif result['score'] == 0.0:
                stats['incorrect'] += 1
                type_stats[result_type]['incorrect'] += 1
        else:
            stats['error'] += 1
            type_stats[result_type]['error'] += 1
    
    # 计算总体准确率
    if stats['correct'] + stats['incorrect'] > 0:
        stats['accuracy'] = stats['correct'] / (stats['correct'] + stats['incorrect'])
    else:
        stats['accuracy'] = 0.0
    
    # 计算每个type的准确率
    type_accuracy = {}
    for t, t_stats in type_stats.items():
        if t_stats['correct'] + t_stats['incorrect'] > 0:
            type_accuracy[t] = {
                'accuracy': t_stats['correct'] / (t_stats['correct'] + t_stats['incorrect']),
                'correct': t_stats['correct'],
                'incorrect': t_stats['incorrect'],
                'total': t_stats['total'],
                'no_ground_truth': t_stats['no_ground_truth'],
                'error': t_stats['error']
            }
        else:
            type_accuracy[t] = {
                'accuracy': 0.0,
                'correct': t_stats['correct'],
                'incorrect': t_stats['incorrect'],
                'total': t_stats['total'],
                'no_ground_truth': t_stats['no_ground_truth'],
                'error': t_stats['error']
            }
    
    stats['type_accuracy'] = type_accuracy
    
    return stats

def print_statistics(stats):
    """
    打印统计结果
    """
    print("\n" + "=" * 80)
    print("总体评估统计结果")
    print("=" * 80)
    print(f"总数据量: {stats['total']}")
    print(f"正确: {stats['correct']}")
    print(f"错误: {stats['incorrect']}")
    print(f"无ground truth: {stats['no_ground_truth']}")
    print(f"错误/失败: {stats['error']}")
    if stats['correct'] + stats['incorrect'] > 0:
        print(f"准确率: {stats['accuracy']:.4f} ({stats['accuracy']*100:.2f}%)")
    print("=" * 80)
    
    # 如果有按type分类的统计，也打印出来
    if 'type_accuracy' in stats and stats['type_accuracy']:
        print("\n" + "=" * 80)
        print("按type分类的统计结果")
        print("=" * 80)
        print(f"{'type':<30} {'准确率':<15} {'正确数':<10} {'错误数':<10} {'总数':<10}")
        print("-" * 80)
        
        # 按准确率排序
        sorted_types = sorted(stats['type_accuracy'].items(), key=lambda x: x[1]['accuracy'], reverse=True)
        
        for t, t_stats in sorted_types:
            print(f"{t:<30} {t_stats['accuracy']:<15.4f} {t_stats['correct']:<10} {t_stats['incorrect']:<10} {t_stats['total']:<10}")
        
        print("-" * 80)
        print("=" * 80)

def save_statistics(stats, output_path):
    """
    保存统计结果到Excel文件
    """
    stats_file_excel = output_path + '_statistics.xlsx'
    
    # 总体统计
    overall_data = [{
        'metric': '总数据量',
        'value': stats['total']
    }, {
        'metric': '正确',
        'value': stats['correct']
    }, {
        'metric': '错误',
        'value': stats['incorrect']
    }, {
        'metric': '无ground truth',
        'value': stats['no_ground_truth']
    }, {
        'metric': '错误/失败',
        'value': stats['error']
    }]
    
    if stats['correct'] + stats['incorrect'] > 0:
        overall_data.append({
            'metric': '准确率',
            'value': f"{stats['accuracy']:.4f} ({stats['accuracy']*100:.2f}%)"
        })
    
    df_overall = pd.DataFrame(overall_data)
    
    # 按type分类统计
    type_data = []
    if 'type_accuracy' in stats and stats['type_accuracy']:
        for t, t_stats in sorted(stats['type_accuracy'].items(), key=lambda x: x[1]['accuracy'], reverse=True):
            type_data.append({
                'type': t,
                '准确率': round(t_stats['accuracy'], 4),
                '正确数': t_stats['correct'],
                '错误数': t_stats['incorrect'],
                '总数': t_stats['total'],
                '无ground truth': t_stats['no_ground_truth'],
                '错误/失败': t_stats['error']
            })
        
        # 添加总体行
        type_data.append({
            'type': '总体',
            '准确率': round(stats['accuracy'], 4),
            '正确数': stats['correct'],
            '错误数': stats['incorrect'],
            '总数': stats['total'],
            '无ground truth': stats['no_ground_truth'],
            '错误/失败': stats['error']
        })
    
    df_type = pd.DataFrame(type_data) if type_data else None
    
    # 保存到Excel
    with pd.ExcelWriter(stats_file_excel, engine='openpyxl') as writer:
        df_overall.to_excel(writer, sheet_name='总体统计', index=False)
        if df_type is not None and not df_type.empty:
            df_type.to_excel(writer, sheet_name='按type统计', index=False)
    
    print(f"\n统计结果已保存到: {stats_file_excel}")

# ================= 主流程 =================

def main(args):
    # 初始化全局配置
    global QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL_NAME
    global GEMINI_API_KEY, GEMINI_API_URL, GEMINI_HEADERS, GEMINI_COOKIES
    global client
    
    QWEN_API_KEY = args.qwen_api_key
    QWEN_BASE_URL = args.model_url
    QWEN_MODEL_NAME = args.qwen_model_name
    
    GEMINI_API_KEY = args.gemini_api_key
    GEMINI_API_URL = args.gemini_api_url
    GEMINI_HEADERS = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json"
    }
    GEMINI_COOKIES = {
        "SITE_TOTAL_ID": args.gemini_site_total_id
    }
    
    # 初始化 Qwen 客户端
    client = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL)
    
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
    processed_questions = set()
    
    # 如果输出文件已存在，加载已处理的问题
    if os.path.exists(output_file):
        print(f"正在加载历史进度: {output_file} ...")
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        line = line.strip()
                        if not line: continue
                        data = json.loads(line)
                        if "question" in data:
                            processed_questions.add(data["question"])
                    except:
                        continue
        except Exception as e:
            print(f"读取历史文件出错: {e}")
    
    print(f"已处理数据量: {len(processed_questions)}")
    
    # 读取输入文件
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                data = json.loads(line)
                if "question" in data and "context" in data:
                    # 检查是否已处理
                    if data["question"] not in processed_questions:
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
            save_statistics(stats, os.path.splitext(output_file)[0])
        return

    # 2. 并发执行
    print(f"开始并行处理 (线程数: {args.max_workers})...")
    
    all_results = []
    
    # 使用 ThreadPoolExecutor
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        # 提交所有任务
        futures = [executor.submit(process_single_line, task, output_file, output_dir) for task in tasks]
        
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
        save_statistics(stats, os.path.splitext(output_file)[0])
    else:
        print("没有找到有效的结果数据进行统计")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用Qwen3-VL评估有context的数据集")
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="输入JSONL文件路径",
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
        default=50,
        help="最大并发线程数",
    )
    # Qwen3-VL 配置参数
    parser.add_argument(
        "--qwen_api_key",
        type=str,
        default="EMPTY",
        help="Qwen API Key",
    )
    parser.add_argument(
        "--model_url",
        type=str,
        required=True,
        help="Qwen API Base URL",
    )
    parser.add_argument(
        "--qwen_model_name",
        type=str,
        required=True,
        help="Qwen 模型名称",
    )
    # Gemini 判题配置参数
    parser.add_argument(
        "--gemini_api_key",
        type=str,
        required=True,
        help="Gemini API Key",
    )
    parser.add_argument(
        "--gemini_api_url",
        type=str,
        required=True,
        help="Gemini API URL",
    )
    parser.add_argument(
        "--gemini_site_total_id",
        type=str,
        required=True,
        help="Gemini SITE_TOTAL_ID (Cookie)",
    )
    args = parser.parse_args()
    main(args)
