import argparse
import sys
import os
from tqdm import tqdm
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import pandas as pd
import csv
import ast
from datasets import Dataset
from openpyxl import load_workbook


sys.path.append(os.path.join(os.getcwd(), "src"))

from openai import OpenAI

from dotenv import load_dotenv

load_dotenv(dotenv_path=".env_example")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
HF_READ_TOKEN = os.getenv("HF_READ_TOKEN")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.model_utils_binary import (
    verbaliser,
)

from utils.model_utils_binary import (
    predict_sensenova,
    predict_sensenova_search,
    predict_glm46_search,
)


def extract_answer_from_response(response, choices):
    """
    从模型响应中提取答案选项 (A, B, C, D)
    支持多种格式：\boxed{D}, \(\boxed{D}\), 单独的 A B C D 等
    """
    # 清理响应文本
    if '</think>' in response:
        response = response.split('</think>')[1]
    
    # 处理特殊字符，特别是 \x08 (退格符)
    response = response.replace('\x08', '')
    # 1. 匹配 \(\boxed{X}\) 格式（LaTeX数学模式）
    latex_boxed_pattern = r'\\\(\s*\\boxed\{([ABCD])\}\s*\\\)'
    latex_matches = re.findall(latex_boxed_pattern, response)
    if latex_matches:
        return latex_matches[0]
    
    # 2. 匹配 \boxed{X} 格式
    boxed_pattern = r'\\boxed\{([ABCD])\}'
    boxed_matches = re.findall(boxed_pattern, response)
    if boxed_matches:
        return boxed_matches[0]
    
    response = response.strip().upper()

    # 3. 匹配单独的字母（只在最后几行中匹配，避免匹配到问题文本中的字母）
    lines = response.split('\n')
    last_few_lines = '\n'.join(lines[-3:])  # 只看最后3行
    pattern = r'\b([ABCD])\b'
    matches = re.findall(pattern, last_few_lines)
    if matches:
        return matches[-1]  # 返回最后一个匹配的字母
    
    # 4. 尝试匹配选项内容
    for i, choice in enumerate(choices):
        choice_letter = chr(65 + i)
        if choice.upper() in response.upper():
            return choice_letter
        
    return ''


def check_existing_results(csv_file, dataset):
    """
    检查是否已有部分结果，返回需要处理的问题索引
    通过比较问题内容来判断是否已存在
    """
    print(os.path.exists(csv_file))
    if not os.path.exists(csv_file):
        print("csv_file not exists", len(dataset))
        return list(range(len(dataset)))
    
    existing_df = pd.read_csv(csv_file, header=None, names=["question", "choices", "answer", "model_answer","intermediate"])
    existing_df = existing_df.fillna("")
    existing_questions = set()
    
    # 将已存在的问题添加到集合中
    for _, row in existing_df.iterrows():
        question_text = row["question"]
        model_answer = row["model_answer"]
        if model_answer == "":
            continue
        existing_questions.add(question_text)
    
    # 检查哪些问题还没有处理
    remaining_indices = []
    for i, data in enumerate(dataset):
        question_text = data["question"]
        if question_text not in existing_questions:
            remaining_indices.append(i)
    
    if not remaining_indices:
        print(f"结果文件已存在且完整，包含 {len(existing_df)} 个结果")
        return []
    
    print(f"发现部分结果文件，已有 {len(existing_df)} 个结果，需要处理剩余 {len(remaining_indices)} 个问题")
    return remaining_indices



def process_single_question(args_tuple):
    """
    处理单个问题的函数，用于多线程调用
    如果prediction为空，则重跑，最多重复三次. 存在intermediate不为空的情况，则直接返回
    """
    (i, question, choices, answer, model_type, model_client, sensenova_api) = args_tuple
    
    max_retries = 3
    retry_count = 0
    
    while retry_count < max_retries:
        try:
            # 使用 verbaliser 函数将问题格式化为模型输入
            verbalised_text = verbaliser(question, choices)
            print(verbalised_text)
            if model_type == "sensenova_turbo_search":
                prediction,intermediate = predict_sensenova_search(
                    model_client, verbalised_text, think_mode=True
                )
            elif model_type == "glm46_search":
                prediction,intermediate,_ = predict_glm46_search(
                    model_client, verbalised_text, think_mode=True
                )
            elif model_type == "sensenova_turbo":
                prediction,intermediate = predict_sensenova(sensenova_api, verbalised_text, think_mode=True)
            else:
                raise ValueError(f"Invalid model type: {model_type}")

            # 检查预测结果是否为空
            has_pred = bool(prediction and prediction.strip())
            has_inter = intermediate is not None and intermediate != ""
            if has_pred or has_inter:
                return {
                    "index": i,
                    "question": question,
                    "choices": choices,
                    "answer": answer,
                    "model_answer": prediction,
                    "intermediate":intermediate,
                    "success": True
                }
            # else:
            #     # 预测结果为空，需要重试
            #     raise ValueError("预测结果为空")
                    
        except Exception as e:
            retry_count += 1
            if retry_count < max_retries:
                error_msg = f"处理出错: {str(e)}"
                print(f"第 {i} 个问题{error_msg}，第 {retry_count} 次重试...")
            else:
                error_msg = f"处理出错: {str(e)}"
                print(f"第 {i} 个问题{error_msg}，已达到最大重试次数 {max_retries}")
                return {
                    "index": i,
                    "question": question,
                    "choices": choices,
                    "answer": answer,
                    "model_answer": "",
                    "intermediate":None,
                    "success": False
                }

def calculate_mmlu_accuracy(results, total_count):
    """
    计算 MMLU 选择题的准确率
    """
    correct_count = 0
    search_count = 0
    
    for i,result in enumerate(results):
        if not result["success"]:
            continue
        if result["model_answer"] == "":
            continue
        if result["intermediate"] is not None:
            search_temp = result["intermediate"].count("iteration")
            search_count += search_temp
        # 获取正确答案的字母 (A, B, C, D)
        correct_answer_idx = int(result['answer'])
        correct_answer_letter = chr(65 + correct_answer_idx)  # 0->A, 1->B, 2->C, 3->D
        conclusion = result['model_answer']
        try:
            if "</think>" in conclusion:
                conclusion = conclusion.split("</think>")[1]
            # 从模型响应中提取答案
            predicted_answer = extract_answer_from_response(conclusion, result['choices'])
            # 检查是否正确
            if predicted_answer == correct_answer_letter:
                correct_count += 1
        except Exception as e:
            continue
        # else:
        #     print(conclusion)
        #     print(correct_answer_letter)
        #     print(predicted_answer)

    
    return correct_count, correct_count/total_count, search_count


def main(args):
    output_dir = args.output_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    excel_file = f"{output_dir}/results_{args.model_type}.xlsx"
    if not os.path.exists(excel_file):
        os.makedirs(os.path.dirname(excel_file), exist_ok=True)

    csv_file = f"{output_dir}/{args.model_type}_{args.config}.csv"

    os.makedirs(os.path.dirname(excel_file), exist_ok=True)

    # 使用本地 MMLU-Redux 2.0 数据集
    dataset_path = f"./data/mmlu_redux_hf/{args.config}"
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集文件不存在: {dataset_path}")
    
    # 读取本地 CSV 文件
    hf_dataset = Dataset.load_from_disk(str(dataset_path))
    df = hf_dataset.to_pandas()
    df = df[df["error_type"] == "ok"]
    df = df[df["choices"].apply(lambda x: len(x) == 4)]
    # df = pd.read_csv(dataset_path)
    if df is None:
        raise ValueError(f"无法读取数据集文件: {dataset_path}")
    
    print(f"成功读取数据集，共 {len(df)} 条记录")
    
    # 将 DataFrame 转换为类似 Hugging Face dataset 的格式
    dataset = []
    for _, row in df.iterrows():
        # 处理 choices 字段，确保是列表格式
        choices = row.get("choices",[])
        assert len(choices) == 4
        dataset.append({
            "question": row.get("question", ""),
            "choices": choices,
            "answer": row.get("answer", ""),
            "corruptions": row.get("error_type", "")  # MMLU-Redux 使用 error_type 字段
        })
    print(f"len(dataset): {len(dataset)}")
    total_count = len(dataset)
    # 检查现有结果
    remaining_indices = check_existing_results(csv_file, dataset)
    
    if not remaining_indices:
        print("所有问题都已处理完成，直接计算准确率...")
        # 读取现有结果计算准确率
        existing_df = pd.read_csv(csv_file, header=None, names=["question", "choices", "answer", "model_answer","intermediate"])

        results = []
        for _, row in existing_df.iterrows():
            results.append({
                "index": len(results),
                "question": row["question"],
                "choices" : row["choices"],
                "answer": row["answer"],
                "model_answer": row["model_answer"],
                "intermediate" :row["intermediate"] if "intermediate" in row else "",
                "success": True
            })
    else:
        # 初始化模型客户端
        if args.model_type == "sensenova_turbo_search":
            model_client = OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY", "sk-test"),
                # base_url = "http://10.119.21.164:7860/v1"
                base_url = args.model_url
            )
            sensenova_api = None
        elif args.model_type == "glm46_search":
            model_client = OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
                # base_url = "http://10.119.21.164:7860/v1"
                base_url = args.model_url
            )
            sensenova_api = None
        elif args.model_type == "sensenova_turbo":
            # sensenova_api = "http://10.119.21.164:8000/generate"
            sensenova_api = args.model_url
            model_client = None
        else:
            print(args.model_type)
            raise ValueError(
                "Invalid model type. Choose from 'sensenova_turbo_search', 'sensenova_turbo'."
            )

        # 准备多线程参数（只处理剩余的问题）
        thread_args = []
        for i in remaining_indices:
            data = dataset[i]
            thread_args.append((
                i, 
                data["question"], 
                data["choices"], 
                data["answer"], 
                args.model_type,
                model_client,
                sensenova_api
            ))

        # 多线程处理
        results = []
        # max_workers = min(10, len(remaining_indices))  # 最多10个线程，避免过多请求
        max_workers = args.max_workers
        
        print(f"开始多线程处理剩余 {len(remaining_indices)} 个问题，使用 {max_workers} 个线程...")
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_index = {
                executor.submit(process_single_question, args_tuple): args_tuple[0] 
                for args_tuple in thread_args
            }
            
            # 使用 tqdm 显示进度
            with tqdm(total=len(remaining_indices), desc="处理问题") as pbar:
                for future in as_completed(future_to_index):
                    result = future.result()
                    results.append(result)
                    if result["success"] == False:
                        continue
                    # 立即写入结果到CSV
                    result_df = pd.DataFrame([{
                        "question": result["question"],
                        "choices": result["choices"],
                        "answer": result["answer"],
                        "model_answer": result["model_answer"],
                        "intermediate":result["intermediate"] if "intermediate" in result else None,
                    }])
                    
                    # 追加模式写入
                    result_df.to_csv(csv_file, mode='a', header=False, index=False)
                    
                    pbar.update(1)

        end_time = time.time()
        print(f"处理完成，耗时: {end_time - start_time:.2f} 秒")
        
        # 读取完整结果用于计算准确率
        results = []
        # existing_df = pd.read_csv(csv_file)
        existing_df = pd.read_csv(csv_file, header=None, names=["question", "choices", "answer", "model_answer","intermediate"])
        existing_df = existing_df.fillna("")
        for _, row in existing_df.iterrows():
            results.append({
                "index": len(results),
                "question": row["question"],
                "choices": row["choices"],
                "answer": row["answer"],
                "model_answer": row["model_answer"],
                "intermediate":row["intermediate"] if "intermediate" in row else None,
                "success": row["success"] if "success" in row else True
            })

    # 计算 MMLU 选择题准确率
    correct_count, mmlu_accuracy, search_count = calculate_mmlu_accuracy(results, total_count)
    
    # 打印结果
    print(f"{args.config}_{args.model_type}: {mmlu_accuracy:.4f} ({correct_count}/{total_count})")
    
    # 保存结果到Excel文件
    results_data = {
        "Model Type": [args.model_type],
        "Config": [args.config],
        "Accuracy": [f"{mmlu_accuracy:.4f}"],
        "Correct Count": [correct_count],
        "Total Count": [total_count],
        "Search Count": [search_count]
    }
    
    results_df = pd.DataFrame(results_data)
    
    # 如果Excel文件已存在，追加新结果；否则创建新文件
    if os.path.exists(excel_file):
        with pd.ExcelWriter(excel_file, mode='a', if_sheet_exists='overlay') as writer:
            results_df.to_excel(writer, sheet_name='Results', startrow=writer.sheets['Results'].max_row, header=False, index=False)
    else:
        results_df.to_excel(excel_file, sheet_name='Results', index=False)
    
    print(f"结果已保存到: {excel_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate models on MMLU-Redux 2.0 dataset")
    parser.add_argument(
        "--model_type",
        type=str,
        required=True,
        choices=["sensenova_turbo_search","sensenova_turbo","glm46_search"],
        help="Type of model to use for prediction",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Configuration of the MMLU-Redux dataset to use",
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
       