import json
import argparse
import os
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd
import time
import threading
from openai import OpenAI
from utils.model_utils_binary import predict_qwen_search, predict_judge_result
from collections import defaultdict
import hashlib

# 从 judge_simple_jsonl.py 导入 judge_prompt
judge_prompt = open('/mnt/afs/yiyujie/workplace/knowledge_benchmark_evaluation/code/judge_prompt.txt', 'r').read()

K = 4  # Pass@K 和 Avg@K 的 K 值


def read_json_files(json_file):
    """读取 JSONL 文件"""
    json_info = []
    with open(json_file) as f:
        for line in f.readlines():
            json_obj = json.loads(line)
            json_info.append(json_obj)
    return json_info


def judge_single_answer(question, answer, prediction, judge_model_url, max_retries=5):
    """
    评判单个答案（从 judge_simple_jsonl.py 简化而来）
    
    Returns:
        score: 0.0 或 1.0，如果无法判断则返回 None
    """
    if not prediction or prediction.strip() == "":
        return 0.0
    
    # 提取答案（去掉 reasoning 部分）
    model_answer = prediction.split('</think>')[-1].strip()
    if model_answer == "":
        return 0.0
    
    model_answer = model_answer.replace("\\", "\\\\")
    judge_prompt_line = judge_prompt.format(query=question, ref=answer, prediction=model_answer)
    
    retry = max_retries
    while retry > 0:
        try:
            response = predict_judge_result(judge_prompt_line, judge_model_url)
            
            if not response or response.strip() == "":
                retry -= 1
                continue
            
            if 'Answer:' in response:
                response = response.split('Answer:')[-1].strip()
            
            if '1' in response:
                return 1.0
            elif '0' in response:
                return 0.0
            else:
                retry -= 1
        except Exception as e:
            retry -= 1
            if retry <= 0:
                print(f"Judge失败: {e}")
    
    return 0.0  # 如果无法判断，默认判错


def process_single_question_k_times(args_tuple):
    """
    对单个问题运行 K 次，并评判每次的结果
    如果 prediction 为空，会继续重试直到 K 次都有非空结果
    
    Args:
        args_tuple: (i, data, model_client, judge_model_url, k)
    
    Returns:
        dict: 包含问题信息和 K 次运行的结果
    """
    (i, data, model_client, judge_model_url, k) = args_tuple
    question = data["question"]
    answer = data.get("answer", "")
    image_path = data.get("image", None)
    
    results = []
    predictions = []
    scores = []
    
    # 运行 K 次，如果 prediction 为空则继续重试
    # 设置最大重试次数，避免无限重试（最多尝试 k * 10 次）
    max_total_attempts = k * 10
    attempt = 0
    while len(predictions) < k and attempt < max_total_attempts:
        attempt += 1
        try:
            prediction, intermediate = predict_qwen_search(
                model_client, question, image_path=image_path, think_mode=True
            )
            
            if prediction and prediction.strip():
                # 有有效预测，评判答案
                score = judge_single_answer(question, answer, prediction, judge_model_url)
                scores.append(score)
                predictions.append(prediction)
                results.append({
                    "attempt": len(predictions),  # 实际成功的尝试编号
                    "prediction": prediction,
                    "score": score,
                    "intermediate": intermediate
                })
            else:
                # 预测为空，打印警告但继续重试
                print(f"问题 {i} 第 {attempt} 次尝试返回空结果，将继续重试... (已成功 {len(predictions)}/{k})")
        except Exception as e:
            print(f"问题 {i} 第 {attempt} 次尝试失败: {e}，将继续重试... (已成功 {len(predictions)}/{k})")
    
    # 如果达到最大重试次数仍未完成，用空字符串填充剩余位置
    if len(predictions) < k:
        print(f"警告: 问题 {i} 在 {max_total_attempts} 次尝试后仍未获得 {k} 个非空结果，已成功 {len(predictions)}/{k}")
        while len(predictions) < k:
            scores.append(0.0)
            predictions.append("")
            results.append({
                "attempt": len(predictions),
                "prediction": "",
                "score": 0.0,
                "intermediate": None
            })
    
    # 计算 Pass@K 和 Avg@K
    pass_at_k = 1.0 if any(score == 1.0 for score in scores) else 0.0
    avg_at_k = sum(scores) / len(scores) if scores else 0.0
    
    return {
        "id": i,
        "question": question,
        "answer": answer,
        "type": data.get("type", ""),
        "image": image_path,
        "pass_at_k": pass_at_k,
        "avg_at_k": avg_at_k,
        "scores": scores,
        "predictions": predictions,
        "results": results,
        "success": True
    }


def calculate_statistics(all_results):
    """计算统计信息"""
    stats = {
        "total": len(all_results),
        "pass_at_k": 0,
        "avg_at_k_sum": 0.0,
        "by_type": defaultdict(lambda: {"total": 0, "pass_at_k": 0, "avg_at_k_sum": 0.0})
    }
    
    for result in all_results:
        stats["pass_at_k"] += result["pass_at_k"]
        stats["avg_at_k_sum"] += result["avg_at_k"]
        
        if "type" in result:
            type_key = result["type"]
            stats["by_type"][type_key]["total"] += 1
            stats["by_type"][type_key]["pass_at_k"] += result["pass_at_k"]
            stats["by_type"][type_key]["avg_at_k_sum"] += result["avg_at_k"]
    
    # 计算平均值
    if stats["total"] > 0:
        stats["pass_at_k_rate"] = stats["pass_at_k"] / stats["total"]
        stats["avg_at_k"] = stats["avg_at_k_sum"] / stats["total"]
    else:
        stats["pass_at_k_rate"] = 0.0
        stats["avg_at_k"] = 0.0
    
    # 计算各类型的平均值
    for type_key in stats["by_type"]:
        type_stats = stats["by_type"][type_key]
        if type_stats["total"] > 0:
            type_stats["pass_at_k_rate"] = type_stats["pass_at_k"] / type_stats["total"]
            type_stats["avg_at_k"] = type_stats["avg_at_k_sum"] / type_stats["total"]
        else:
            type_stats["pass_at_k_rate"] = 0.0
            type_stats["avg_at_k"] = 0.0
    
    return stats


def print_statistics(stats):
    """打印统计信息"""
    print("\n" + "="*80)
    print(f"Pass@{K} 和 Avg@{K} 统计结果")
    print("="*80)
    print(f"\n总体统计:")
    print(f"  总问题数: {stats['total']}")
    print(f"  Pass@{K}: {stats['pass_at_k']} ({stats['pass_at_k_rate']:.4f})")
    print(f"  Avg@{K}: {stats['avg_at_k']:.4f}")
    
    if stats["by_type"]:
        print(f"\n按类型统计:")
        print(f"{'类型':<30} {'总数':<8} {'Pass@{K}':<12} {'Pass@{K}率':<12} {'Avg@{K}':<10}")
        print("-"*80)
        for type_key, type_stats in sorted(stats["by_type"].items()):
            print(f"{type_key:<30} {type_stats['total']:<8} {type_stats['pass_at_k']:<12} "
                  f"{type_stats['pass_at_k_rate']:<12.4f} {type_stats['avg_at_k']:<10.4f}")
    
    print("="*80)


def save_statistics(stats, output_path):
    """保存统计信息到Excel文件"""
    excel_file = f"{output_path}_pass_at_k_statistics.xlsx"
    
    # 准备数据
    data = []
    
    # 添加总体统计
    data.append({
        "类型": "总体",
        "总数": stats["total"],
        f"Pass@{K}": stats["pass_at_k"],
        f"Pass@{K}率": round(stats["pass_at_k_rate"], 4),
        f"Avg@{K}": round(stats["avg_at_k"], 4)
    })
    
    # 添加各类型统计
    for type_key, type_stats in sorted(stats["by_type"].items()):
        data.append({
            "类型": type_key,
            "总数": type_stats["total"],
            f"Pass@{K}": type_stats["pass_at_k"],
            f"Pass@{K}率": round(type_stats["pass_at_k_rate"], 4),
            f"Avg@{K}": round(type_stats["avg_at_k"], 4)
        })
    
    # 保存为Excel
    df = pd.DataFrame(data)
    with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name=f'Pass@{K}_统计', index=False)
    
    print(f"\n统计结果已保存到: {excel_file}")


def main(args):
    output_dir = args.output_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    dataset_path = args.input_dir
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集文件不存在: {dataset_path}")
    
    # 读取数据集
    json_files = read_json_files(dataset_path)
    
    # 过滤数据（根据 run_tag）
    handle_data = []
    for line in json_files:
        if len(args.run_tag) == 0 or line.get('type', '') in args.run_tag:
            handle_data.append(line)
    
    print(f"成功读取数据集，共 {len(handle_data)} 条记录")
    print(f"K={K}，将对每个问题运行 {K} 次")
    
    if len(handle_data) == 0:
        print("没有需要处理的数据")
        return
    
    # 初始化模型客户端（只支持 qwen_search）
    model_client = OpenAI(
        timeout=10000,
        api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        base_url=args.model_url
    )
    
    # 检查是否已有结果文件
    save_file = f"{output_dir}/pass_at_k_{K}.jsonl"
    processed_questions = set()  # 完全处理好的问题（k次都有非空结果）
    incomplete_questions = set()  # 未完全处理的问题（有空的prediction）
    
    if os.path.exists(save_file):
        with open(save_file, 'r') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    question = data.get('question', '')
                    predictions = data.get('predictions', [])
                    
                    # 检查是否所有 prediction 都非空
                    if len(predictions) == K and all(pred and pred.strip() for pred in predictions):
                        # 所有 prediction 都非空，标记为已完全处理
                        processed_questions.add(question)
                    else:
                        # 有空的 prediction 或数量不足，标记为未完全处理
                        incomplete_questions.add(question)
                except:
                    pass
        
        print(f"已完全处理 {len(processed_questions)} 个问题（k次都有非空结果）")
        if incomplete_questions:
            print(f"发现 {len(incomplete_questions)} 个未完全处理的问题（有空的prediction），将重新处理")
    
    # 过滤已完全处理的问题，但保留未完全处理的问题
    handle_data = [
        data for data in handle_data 
        if data.get('question', '') not in processed_questions
    ]
    print(f"待处理问题数: {len(handle_data)}")
    
    # 如果有未完全处理的问题，需要从结果文件中删除它们的旧记录
    if incomplete_questions and os.path.exists(save_file):
        print(f"正在清理 {len(incomplete_questions)} 个未完全处理问题的旧记录...")
        temp_file = f"{save_file}.tmp"
        with open(save_file, 'r') as f_in, open(temp_file, 'w') as f_out:
            for line in f_in:
                try:
                    data = json.loads(line)
                    question = data.get('question', '')
                    # 只保留已完全处理的问题
                    if question in processed_questions:
                        f_out.write(line)
                except:
                    pass
        # 替换原文件
        shutil.move(temp_file, save_file)
        print("清理完成")
    
    if len(handle_data) == 0:
        print("所有问题已处理完成")
        # 读取已有结果进行统计
        all_results = []
        if os.path.exists(save_file):
            with open(save_file, 'r') as f:
                for line in f:
                    try:
                        all_results.append(json.loads(line))
                    except:
                        pass
        if all_results:
            stats = calculate_statistics(all_results)
            print_statistics(stats)
            save_statistics(stats, os.path.join(output_dir, f"pass_at_k_{K}"))
        return
    
    # 准备多线程参数
    thread_args = []
    for i in range(len(handle_data)):
        data = handle_data[i]
        thread_args.append((
            i,
            data,
            model_client,
            args.judge_model_url,
            K
        ))
    
    # 保存结果的文件
    wf_save_file = open(save_file, 'a+')
    file_lock = threading.Lock()
    all_results = []
    
    # 多线程处理
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        future_to_index = {
            executor.submit(process_single_question_k_times, args_tuple): args_tuple[0]
            for args_tuple in thread_args
        }
        
        with tqdm(total=len(handle_data), desc=f"处理问题 (Pass@{K})") as pbar:
            for future in as_completed(future_to_index):
                try:
                    result = future.result()
                    if result and result.get("success"):
                        with file_lock:
                            wf_save_file.write(json.dumps(result, ensure_ascii=False) + '\n')
                            wf_save_file.flush()
                        all_results.append(result)
                except Exception as e:
                    print(f"任务处理异常: {e}，跳过不记录")
                finally:
                    pbar.update(1)
    
    wf_save_file.close()
    
    # 读取所有结果（包括已有的）进行统计
    all_results = []
    if os.path.exists(save_file):
        with open(save_file, 'r') as f:
            for line in f:
                try:
                    all_results.append(json.loads(line))
                except:
                    pass
    
    # 计算并打印统计信息
    if all_results:
        stats = calculate_statistics(all_results)
        print_statistics(stats)
        save_statistics(stats, os.path.join(output_dir, f"pass_at_k_{K}"))
    else:
        print("没有找到有效的结果数据进行统计")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Pass@K and Avg@K on JSONL dataset")
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Input JSONL file path",
    )
    parser.add_argument(
        "--run_tag",
        type=str,
        nargs='+',
        required=False,
        default=[],
        help="Filter by type tags",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory to save the results",
    )
    parser.add_argument(
        "--model_url",
        type=str,
        required=True,
        help="API URL of the model",
    )
    parser.add_argument(
        "--judge_model_url",
        type=str,
        required=True,
        help="API URL of the judge model",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        required=True,
        help="Maximum number of worker threads",
    )
    args = parser.parse_args()
    main(args)

