
import json
import argparse
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd
import time
from openai import OpenAI
from utils.model_utils_binary import predict_sensenova_search, predict_sensenova,predict_glm46_search, predict_qwen_search,predict_kimi_search, predict_searchR1_search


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
    start_time = time.time()
    (i,data, model_type, model_client, sensenova_api,output_dir) = args_tuple
    question = data["question"]
    # 提取 image 字段（如果存在）
    image_path = data.get("image", None)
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
                # 生成 converted_messages 的保存路径（统一保存到一个文件）
                converted_messages_path = None
                if output_dir:
                    # 使用统一的文件名
                    converted_messages_path = os.path.join(output_dir, f"{model_type}_converted_messages.jsonl")
                # 不传递保存路径给 predict_glm46_search，避免重复保存
                prediction,intermediate,converted_messages = predict_glm46_search(
                    model_client, question, think_mode=True
                )
                # 如果 converted_messages 存在，追加保存到文件
                # if converted_messages and converted_messages_path:
                #     try:
                #         question_id = data.get("id", i)
                #         # 使用 JSONL 格式，每行一个 JSON 对象
                #         with open(converted_messages_path, 'a', encoding='utf-8') as f:
                #             json.dump({"id": question_id, "messages": converted_messages}, f, ensure_ascii=False)
                #             f.write('\n')
                #     except Exception as e:
                #         print(f"Warning: Failed to save converted messages: {e}")
            elif model_type == "qwen_search":
                prediction,intermediate = predict_qwen_search(
                    model_client, question, image_path=image_path, think_mode=True
                )
            elif model_type == "kimi_search":
                prediction,intermediate = predict_kimi_search(
                    question, think_mode=True
                )
            elif model_type == "searchr1_search":
                prediction,intermediate = predict_searchR1_search(
                    model_client, question, think_mode=True
                )
            else:
                raise ValueError(f"Invalid model type: {model_type}")
            end_time = time.time()
            duration = end_time - start_time
            print(f"任务 {i}: 处理完成。耗时: {duration:.2f} 秒。")
            # 检查预测结果是否为空
            if prediction and prediction.strip() or intermediate is not None: 
                data.update({"id":i,"model_answer": prediction, "intermediate":intermediate, "success": True})
                return data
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
                data.update({"id":i,"model_answer": "", "intermediate":"", "success": False})
                return data


def main(args):
    save_path = os.path.join(args.output_dir,args.model_type+'.jsonl')

    output_dir = args.output_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    excel_file = f"{output_dir}/results_{args.model_type}.xlsx"
    if not os.path.exists(excel_file):
        os.makedirs(os.path.dirname(excel_file), exist_ok=True)

    save_file = f"{output_dir}/{args.model_type}.jsonl"
    wf_save_file = open(save_file, 'a+')

    os.makedirs(os.path.dirname(excel_file), exist_ok=True)

    dataset_path = args.input_dir
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集文件不存在: {dataset_path}")
    
    json_files =  read_json_files(dataset_path)


    if os.path.exists(save_path):
        exist_data = open(save_path, 'r').readlines()
        exist_name = []
        for d in exist_data:
            d = json.loads(d)
            exist_name.append(d['question'])
    else:
        exist_name = []

    handle_data = []
    for line in json_files:
        if line['question'] not in exist_name and (len(args.run_tag)==0 or line['type'] in args.run_tag):
            handle_data.append(line)
    print("handle_data ", len(handle_data))
    handle_data = handle_data[:]
    print(f"成功读取数据集，共 {len(handle_data)} 条记录")

    if len(handle_data) ==0:
        # judge model
        pass

    else:
        # 初始化模型客户端
        if args.model_type == "sensenova_turbo_search":
            model_client = OpenAI(
                timeout=10000,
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
        elif args.model_type == "qwen_search":
            model_client = OpenAI(
                timeout=10000,
                api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
                # base_url = "http://10.119.21.164:7860/v1"
                base_url = args.model_url
            )
            sensenova_api = None
        elif args.model_type == "searchr1_search":
            model_client = OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
                # base_url = "http://10.119.21.164:7860/v1"
                base_url = args.model_url
            )
            sensenova_api = None
        elif args.model_type == "kimi_search":
            model_client = None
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
                data, 
            args.model_type,
            model_client,
            sensenova_api,
            args.output_dir
        ))   
    
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        # 提交所有任务
            future_to_index = {
                executor.submit(process_single_question, args_tuple): args_tuple[0] 
                for args_tuple in thread_args
        }
    
    # 使用 tqdm 显示进度
            # with tqdm(total=len(handle_data), desc="处理问题") as pbar:
            #     for future in as_completed(future_to_index):
            #         result = future.result()
            #         if result["success"]:       
            #             wf_save_file.write(json.dumps(result, ensure_ascii=False) + '\n')
            #             wf_save_file.flush()
            #         pbar.update(1)
            with tqdm(total=len(handle_data), desc="处理问题") as pbar:
                for future in as_completed(future_to_index):
                    try:
                        result = future.result()
                        if result and result.get("success"):       
                            wf_save_file.write(json.dumps(result, ensure_ascii=False) + '\n')
                            wf_save_file.flush()
                    except Exception as e:
                        # 如果 process_single_question 抛出未捕获的异常，跳过不记录
                        print(f"任务处理异常: {e}，跳过不记录")
                    finally:
                        pbar.update(1)  # 无论成功失败都更新进度条
    wf_save_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate models on Chinese SimpleQA dataset")
    parser.add_argument(
        "--model_type",
        type=str,
        required=True,
        help="Type of model to use for prediction",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="input directory to save the results",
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