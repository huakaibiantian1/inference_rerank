
import json
import argparse
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd

from openai import OpenAI
from utils.model_utils_binary import predict_sensenova_search, predict_sensenova,predict_glm46_search

def read_json_files(json_file):
    json_info = []
    with open(json_file) as f:
        for line in f.readlines():
            json_obj = json.loads(line)
            json_info.append(json_obj)
    return json_info

def process_single_question(args_tuple):
    """
    处理单个问题的函数，用于多线程调用
    如果prediction为空，则重跑，最多重复三次
    """
    (i,question,capability_L1,subject_L1,subject_L2,difficulty,reference,key_points, model_type, model_client, sensenova_api) = args_tuple
    # question = '首先尝试回答该问题，如果你有较大的把握能够回答正确，就直接回答，尽可能少调用工具。\n' + question
    max_retries = 3
    retry_count = 0
    while retry_count < max_retries:
        try:
            if model_type == "sensenova_turbo_search":
                prediction,intermediate = predict_sensenova_search(
                    model_client, question, think_mode=True
                )
            elif model_type == "sensenova_turbo":
                prediction,intermediate = predict_sensenova(sensenova_api, question, think_mode=True)
            elif model_type == "glm46_search":
                prediction,intermediate,_ = predict_glm46_search(
                    model_client, question, think_mode=True
                )
            else:
                raise ValueError(f"Invalid model type: {model_type}")
        
            # 检查预测结果是否为空
            if prediction and prediction.strip() or intermediate!= None:
                return {
                    "id": i,
                    "question": question,
                    "capability_L1": capability_L1,
                    "subject_L1": subject_L1,
                    "subject_L2": subject_L2,
                    "difficulty": difficulty,
                    "reference": reference,
                    "model_answer": prediction,
                    "key_points": key_points,
                    "intermediate":intermediate,
                    "success": True
                }
            else:
                # 预测结果为空，需要重试
                raise ValueError("预测结果为空")
                    
        except Exception as e:
            retry_count += 1
            if retry_count < max_retries:
                error_msg = "预测结果为空" if "预测结果为空" in str(e) else f"处理出错: {str(e)}"
                print(f"第 {i} 个问题{error_msg}，第 {retry_count} 次重试...")
            else:
                error_msg = "预测结果为空" if "预测结果为空" in str(e) else f"处理出错: {str(e)}"
                print(f"第 {i} 个问题{error_msg}，已达到最大重试次数 {max_retries}")
                return {
                    "id": i,
                    "question": question,
                    "capability_L1": capability_L1,
                    "subject_L1": subject_L1,
                    "subject_L2": subject_L2,
                    "difficulty": difficulty,
                    "reference": reference,
                    "key_points": key_points,
                    "model_answer": "",
                    "intermediate":"",
                    "success": False
                }


def main(args):
    save_result_path = os.path.join(args.output_dir,args.model_type+'.jsonl')
    print("save_result_path",save_result_path)
    output_dir = args.output_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    excel_file = f"{output_dir}/results_{args.model_type}.xlsx"
    if not os.path.exists(excel_file):
        os.makedirs(os.path.dirname(excel_file), exist_ok=True)

    save_file = f"{output_dir}/{args.model_type}.jsonl"
    wf_save_file = open(save_file, 'a', encoding='utf-8')

    dataset_path = './data/summary_sc_knowledge_cn_v3_0_val.jsonl'
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集文件不存在: {dataset_path}")
    
    json_files =  read_json_files(dataset_path)

    if os.path.exists(save_result_path):
        exist_data = open(save_result_path, 'r').readlines()
        exist_result = []
        for d in exist_data:
            d = json.loads(d)
            exist_result.append(d['question'])
    else:
        exist_result = []

    handle_data = []
    for line in json_files:
        if line['question'] not in exist_result:
            handle_data.append(line)
    print("handle_data ", len(handle_data))
    handle_data = handle_data[:]
    print(f"成功读取数据集，共 {len(handle_data)} 条记录")

    if len(handle_data) > 0:
        # 初始化模型客户端
        if args.model_type == "sensenova_turbo_search":
            model_client = OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY", "sk-test"),
                # base_url = "http://10.119.21.164:7860/v1"
                base_url = args.model_url
            )
            sensenova_api = None
        elif args.model_type == "sensenova_turbo":
            # sensenova_api = "http://10.119.21.164:8000/generate"
            sensenova_api = args.model_url
            model_client = None
        elif args.model_type == "glm46_search":
            model_client = OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
                # base_url = "http://10.119.21.164:7860/v1"
                base_url = args.model_url
            )
            sensenova_api = None
        else:
            raise ValueError(
                "Invalid model type. Choose from 'sensenova_turbo_search', 'sensenova_turbo'."
            )

        # 准备多线程参数（只处理剩余的问题）
        thread_args = []
        for i in range(len(handle_data)):
            data = handle_data[i]
            thread_args.append((
                i, 
                data["question"], 
                data["capability_L1"], 
                data["subject_L1"], 
                data["subject_L2"], 
                data["difficulty"], 
                data["reference"],
                data["key_points"],
            args.model_type,
            model_client,
            sensenova_api
        ))   
    
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            # 提交所有任务
            future_to_index = {
                executor.submit(process_single_question, args_tuple): args_tuple[0] 
                for args_tuple in thread_args
            }

    # 使用 tqdm 显示进度 - 必须在 ThreadPoolExecutor 的 with 块内
            with tqdm(total=len(handle_data), desc="处理问题") as pbar:
                for future in as_completed(future_to_index):
                    result = future.result()
                    temp_result = {
                        "question": result["question"],
                        "reference": result["reference"],
                        "capability_L1": result["capability_L1"],
                        "subject_L1": result["subject_L1"],
                        "subject_L2": result["subject_L2"],
                        "difficulty": result["difficulty"],
                        "key_points": result["key_points"],
                        "model_answer": result["model_answer"],
                        "intermediate":result["intermediate"] if "intermediate" in result else "",
                        "success": result["success"] if "success" in result else False,
                    }
                    print(temp_result["model_answer"])
                    if temp_result["success"]:
                        wf_save_file.write(json.dumps(temp_result, ensure_ascii=False) + '\n')
                        wf_save_file.flush()
                        print("单个结果写入完毕")
                        pbar.update(1)
        wf_save_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate models on Chinese SimpleQA dataset")
    parser.add_argument(
        "--model_type",
        type=str,
        required=True,
        choices=["sensenova_turbo_search","sensenova_turbo","glm46_search"],
        help="Type of model to use for prediction",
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