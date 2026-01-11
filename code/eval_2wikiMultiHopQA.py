
import json
import argparse
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd
import ast
from openai import OpenAI
from utils.model_utils_binary import predict_sensenova_search, predict_sensenova,predict_glm46_search


def read_json_files(json_file):
    json_info = []
    with open(json_file) as f:
        for line in f.readlines():
            json_obj = json.loads(line)
            json_info.append(json_obj)
    return json_info


"""
    2Wiki-Multihop QA evaluation script
    Adapted from HotpotQA evaluation at https://github.com/hotpotqa/hotpot
"""
import sys
import ujson as json
import re
import string
from collections import Counter
import pickle
import openpyxl


def normalize_answer(s):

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
    return (normalize_answer(prediction) == normalize_answer(ground_truth))


def update_answer(metrics, prediction, gold):
    em = exact_match_score(prediction, gold)
    f1, prec, recall = f1_score(prediction, gold)
    metrics['em'] += float(em)
    metrics['f1'] += f1
    metrics['prec'] += prec
    metrics['recall'] += recall
    return em, prec, recall


def normalize_sp(sps):
    new_sps = []
    for sp in sps:
        sp = list(sp)
        sp[0] = sp[0].lower()
        new_sps.append(sp)
    return new_sps


def update_sp(metrics, prediction, gold):
    cur_sp_pred = normalize_sp(set(map(tuple, prediction)))
    gold_sp_pred = normalize_sp(set(map(tuple, gold)))
    tp, fp, fn = 0, 0, 0
    for e in cur_sp_pred:
        if e in gold_sp_pred:
            tp += 1
        else:
            fp += 1
    for e in gold_sp_pred:
        if e not in cur_sp_pred:
            fn += 1
    prec = 1.0 * tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = 1.0 * tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * recall / (prec + recall) if prec + recall > 0 else 0.0
    em = 1.0 if fp + fn == 0 else 0.0
    metrics['sp_em'] += em
    metrics['sp_f1'] += f1
    metrics['sp_prec'] += prec
    metrics['sp_recall'] += recall
    return em, prec, recall


def normalize_evi(evidences):

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()
    
    for idx_1 in range(len(evidences)):
        for idx_2 in range(len(evidences[idx_1])):
            evidences[idx_1][idx_2] = white_space_fix((remove_punc(lower(str(evidences[idx_1][idx_2])))))
    return evidences


def update_evi(metrics, prediction, gold):
    prediction_normalize = normalize_evi(prediction)
    gold_normalize = normalize_evi(gold)
    # 
    cur_evi_pred = set(map(tuple, prediction_normalize))
    gold_evi_pred = set(map(tuple, gold_normalize))
    #
    #
    tp, fp, fn = 0, 0, 0
    for e in cur_evi_pred:
        if e in gold_evi_pred:
            tp += 1
        else:
            fp += 1
    for e in gold_evi_pred:
        if e not in cur_evi_pred:
            fn += 1
    prec = 1.0 * tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = 1.0 * tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * recall / (prec + recall) if prec + recall > 0 else 0.0
    em = 1.0 if fp + fn == 0 else 0.0
    metrics['evi_em'] += em
    metrics['evi_f1'] += f1
    metrics['evi_prec'] += prec
    metrics['evi_recall'] += recall
    return em, prec, recall


def normalize_to_2d(data):
  """
  将不同嵌套层级的数据统一转换为二维数组。

  例如：
  - [[['Chester Withey', 0]]] -> [['Chester Withey', 0]]
  - ['Chester Withey', 0] -> [['Chester Withey', 0]]
  """
  # 当 data 是列表且它的第一个元素也是列表时，持续降维
  while isinstance(data, list) and len(data) > 0 and isinstance(data[0], list):
    data = data[0]

  # 如果处理后的 data 还不是二维的（例如，输入是 ['Chester Withey', 0]），
  # 那么就给它包装一层。
  # 判断标准是：它是一个列表，但它的第一个元素不是列表。
  if isinstance(data, list) and (len(data) == 0 or not isinstance(data[0], list)):
      return [data]

  # 如果已经是 [['Chester Withey', 0]] 这样的二维结构，直接返回
  return data

def eval(prediction_file, gold_file):
    prediction = {
        'answer': {},
        'sp': {},
        'evidence': {}
    }
    with open(gold_file) as f:
        gold = json.load(f)
    answer_num = 0
    error_num = 0
    with open(prediction_file) as f:
        for line in f.readlines():
            answer_num += 1
            continue_flag = False
            data = json.loads(line)
            if data['answer']=="" or data['supporting_facts']==[]or data['evidences']==[]:
                print('empty prediction for id {}'.format(data['_id']))
                error_num += 1
                continue
            for idx, sp in enumerate(data['supporting_facts']):
                try:
                    if isinstance(sp[0], int):
                        data['supporting_facts'][idx][0] = data['context'][sp[0]][0]
                except:
                    print(data)
                    print(len(data['context']))
                    continue_flag = True
                    error_num += 1
                    break
            if continue_flag:
                continue
            cur_id = data['_id']
            prediction['answer'][cur_id] = data['answer']
            prediction['sp'][cur_id] = normalize_to_2d(data['supporting_facts'])
            prediction['evidence'][cur_id] = normalize_to_2d(data['evidences'])
        

    metrics = {'em': 0, 'f1': 0, 'prec': 0, 'recall': 0,
        'sp_em': 0, 'sp_f1': 0, 'sp_prec': 0, 'sp_recall': 0,
        'evi_em': 0, 'evi_f1': 0, 'evi_prec': 0, 'evi_recall': 0, 
        'joint_em': 0, 'joint_f1': 0, 'joint_prec': 0, 'joint_recall': 0}

    for dp in gold:
        cur_id = dp['_id']
        can_eval_joint = True
        if cur_id not in prediction['answer']:
            print('missing answer {}'.format(cur_id))
            can_eval_joint = False
        else:
            em, prec, recall = update_answer(
                metrics, prediction['answer'][cur_id], dp['answer'])
        if cur_id not in prediction['sp']:
            print('missing sp fact {}'.format(cur_id))
            can_eval_joint = False
        else:
            sp_em, sp_prec, sp_recall = update_sp(
                metrics, prediction['sp'][cur_id], dp['supporting_facts'])
        # 
        if cur_id not in prediction['evidence']:
            print('missing evidence {}'.format(cur_id))
            can_eval_joint = False
        else:
            evi_em, evi_prec, evi_recall = update_evi(
                metrics, prediction['evidence'][cur_id], dp['evidences'])

        if can_eval_joint:
            joint_prec = prec * sp_prec * evi_prec
            joint_recall = recall * sp_recall * evi_recall
            # 
            if joint_prec + joint_recall > 0:
                joint_f1 = 2 * joint_prec * joint_recall / (joint_prec + joint_recall)
            else:
                joint_f1 = 0.
            joint_em = em * sp_em * evi_em

            metrics['joint_em'] += joint_em
            metrics['joint_f1'] += joint_f1
            metrics['joint_prec'] += joint_prec
            metrics['joint_recall'] += joint_recall

    N = len(gold)
    for k in metrics.keys():
        metrics[k] = round(metrics[k]/N*100, 2)

    print(json.dumps(metrics, indent=4))
    error_num += N - answer_num 
    metrics['error_num'] = error_num
    # 将metrics写入xlsx文件
    xlsx_path = os.path.splitext(prediction_file)[0] + "_metrics.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "metrics"
    ws.append(["metric", "value"])
    for k, v in metrics.items():
        ws.append([k, v])
    wb.save(xlsx_path)
    print(f"Metrics saved to {xlsx_path}")
    print(f"Total num: {N}, Error num: {error_num}")


def process_single_question(args_tuple):
    """
    处理单个问题的函数，用于多线程调用
    如果prediction为空，则重跑，最多重复三次
    """
    (i,data, model_type, model_client, sensenova_api) = args_tuple
    question = data["question"]
    context = data["context"]
    prompt = f"""
        You are a multi-hop reading comprehension system.
        Given a question and a structured context, please produce:
        Answer: a text span extracted exactly from the context; do not paraphrase.
        Supporting Facts: A list of [topic, sentence_index] pairs that directly support the answer. The 'topic' must be the exact string from the context that identifies the entry, and 'sentence_index' is the zero-based index of the supporting sentence within that entry's sentence list.
        Evidences: A list of triples format: [[subject, property, object], [subject, property, object], ...] extracted from the context that support the answer.

        question: {question}
        context: {context}

        Please think step by step and give the answer, supporting facts and evidences.
        output  json format:
        {{
            "answer": "...",
            "supporting_facts": [[...], [...], ...],
            "evidences": [[...], [...], ...]
        }}
    """
    max_retries = 5
    retry_count = 0
    while retry_count < max_retries:
        try:
            if model_type == "sensenova_turbo_search":
                prediction,intermediate = predict_sensenova_search(
                    model_client, prompt, think_mode=True
                )
            elif model_type == "sensenova_turbo":
                prediction,intermediate = predict_sensenova(sensenova_api, prompt, think_mode=True)
            elif model_type == "glm46_search":
                prediction,intermediate,_ = predict_glm46_search(
                    model_client, prompt, think_mode=True
                )
            else:
                raise ValueError(f"Invalid model type: {model_type}")

            # 检查预测结果是否为空
            if prediction and prediction.strip() or intermediate is not None: 
                print(prediction)
                # 尝试从prediction字符串中提取JSON对象
                last_left_brace = prediction.rfind("{")
                # 2. 找到最后一个"}"的结束下标（需+1才能包含"}"本身，若只需内部内容则不加）
                last_right_brace = prediction.rfind("}") + 1
                # 3. 截取最后一对{}包裹的字符串
                prediction = ast.literal_eval(prediction[last_left_brace:last_right_brace])
                print("Extracted JSON string:", prediction)
                answer = prediction.get("answer", "")
                supporting_facts = prediction.get("supporting_facts", [])
                if isinstance(supporting_facts, str):
                    supporting_facts = json.loads(supporting_facts)
                evidences = prediction.get("evidences", [])
                if isinstance(evidences, str):
                    evidences = json.loads(evidences)
                if answer == "" or supporting_facts == [] or evidences == []:
                    raise ValueError("未提取到答案")
                # print(answer, supporting_facts, evidences)
                data.update({"answer": answer, "supporting_facts":supporting_facts, "evidences": evidences, "model_answer":prediction,"intermediate": intermediate, "success": True})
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
                data.update({"answer": "", "supporting_facts":[], "evidences": [], "model_answer":prediction,"intermediate": intermediate,"success": False})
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
        if line['question'] not in exist_name:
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
                data, 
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
    
    # 使用 tqdm 显示进度
            with tqdm(total=len(handle_data), desc="处理问题") as pbar:
                for future in as_completed(future_to_index):
                    result = future.result()
                    if result["success"]:       
                        wf_save_file.write(json.dumps(result, ensure_ascii=False) + '\n')
                        wf_save_file.flush()
                    pbar.update(1)
    wf_save_file.close()
    # 评测
    print("开始评测...")
    print("评测文件：", save_file)  
    eval(save_file, "/mnt/afs/lianghongyu/work_dir/web_search/knowledge_benchmark_evaluation/data/2WikiMultiHopQA/dev_subset.json")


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
        "--input_dir",
        type=str,
        required=False,
        default="/mnt/afs/lianghongyu/work_dir/web_search/knowledge_benchmark_evaluation/data/2WikiMultiHopQA.jsonl",
        help="input directory to save the results",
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