from openai import OpenAI
import os
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import argparse
from typing import Set, Dict, Any, Optional

def generate_answer(question: str) -> Any:
    """生成答案的函数"""
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", "sk-test"),
        base_url="http://10.119.18.123:7860/v1"
    )

    resp = client.chat.completions.create(
        model="SenseNova-Turbo-add-search",
        messages=[
            {"role": "user", "content": [{"type": "text", "text": question}]}
        ],
    )

    # 打印响应信息（可选）
    try:
        print(f"API响应: {resp}")
    except Exception:
        print(f"API响应: {str(resp)}")
    return resp




def process_question(data: Dict[str, Any], align_prompt_format: str, 
                    exist_question: Set[str], wf_lock: threading.Lock, 
                    wf, thread_id: int) -> Optional[Dict[str, Any]]:
    """处理单个问题的函数"""
    question = data['question']
    align_prompt = align_prompt_format.format(
        question=question, 
        A=data['A'], 
        B=data['B'], 
        C=data['C'], 
        D=data['D']
    )
    
    print(f"[线程 {thread_id}] 处理问题: {question[:50]}...")
    
    # 检查问题是否已存在
    if align_prompt in exist_question:
        print(f"[线程 {thread_id}] 问题已存在，跳过: {question[:50]}...")
        return None
    
    print(f'[线程 {thread_id}] ---------开始生成答案-----------')
    try:
        answer = generate_answer(align_prompt)
        
        # 构建结果数据
        result_data = data.copy()
        result_data['align_prompt'] = align_prompt
        result_data['result'] = answer.choices[0].message.content
        result_data['reasoning'] = answer.choices[0].message.reasoning_content
        result_data['intermediate'] = answer.intermediate
        
        # 线程安全地写入文件
        with wf_lock:
            wf.write(json.dumps(result_data, ensure_ascii=False) + '\n')
            wf.flush()  # 立即刷新到磁盘
        
        print(f"[线程 {thread_id}] 问题处理完成: {question[:50]}...")
        return result_data
        
    except Exception as e:
        print(f"[线程 {thread_id}] 处理问题时出错: {question[:50]}... 错误: {str(e)}")
        return None


def load_existing_questions(save_jsonl: str) -> Set[str]:
    """加载已存在的问题"""
    exist_question = set()
    if os.path.exists(save_jsonl):
        with open(save_jsonl, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    if 'align_prompt' in data:
                        exist_question.add(data['align_prompt'])
                except json.JSONDecodeError as e:
                    print(f"警告: 第 {line_num} 行JSON解析错误: {e}")
                    continue
    return exist_question


def main():
    parser = argparse.ArgumentParser(description='多线程处理GPQA问题')
    parser.add_argument('--test_jsonl', 
                       default='/mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation/data/gpqa_diamond_test.jsonl',
                       help='测试数据文件路径')
    parser.add_argument('--save_jsonl', 
                       default='/mnt/afs/chenzixuan3/workspace/Project/250822_websearch/Search_evaluation/output/GPQA/gpqa_diamond_test_answer.jsonl',
                       help='保存结果文件路径')
    parser.add_argument('--max_workers', type=int, default=5, 
                       help='最大线程数 (默认: 4)')
    parser.add_argument('--progress_interval', type=int, default=5, 
                       help='进度报告间隔 (默认: 10)')
    
    args = parser.parse_args()
    
    # 加载已存在的问题
    exist_question = load_existing_questions(args.save_jsonl)
    print(f'已有 {len(exist_question)} 个问题已回答')
    
    # 创建文件写入锁
    wf_lock = threading.Lock()
    wf = open(args.save_jsonl, 'a', encoding='utf-8')

    align_prompt_format = """
        Answer the following multiple choice question. The last line of your response should be of the following format: 'ANSWER: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

        {question}

        A) {A}
        B) {B}
        C) {C}
        D) {D}
        """.strip()
    
    # 读取所有问题
    try:
        with open(args.test_jsonl, 'r', encoding='utf-8') as rf:
            all_questions = [json.loads(line) for line in rf.readlines()]
    except FileNotFoundError:
        print(f"错误: 找不到文件 {args.test_jsonl}")
        return
    except json.JSONDecodeError as e:
        print(f"错误: JSON解析失败 {e}")
        return
    
    print(f'总共有 {len(all_questions)} 个问题需要处理')
    
    start_time = time.time()
    completed_count = 0
    success_count = 0
    
    try:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            # 提交所有任务
            future_to_data = {}
            for i, data in enumerate(all_questions):
                thread_id = i % args.max_workers + 1
                future = executor.submit(
                    process_question, 
                    data, 
                    align_prompt_format, 
                    exist_question, 
                    wf_lock, 
                    wf, 
                    thread_id
                )
                future_to_data[future] = data
            
            # 处理完成的任务
            for future in as_completed(future_to_data):
                data = future_to_data[future]
                try:
                    result = future.result()
                    completed_count += 1
                    
                    if result:
                        exist_question.add(result['align_prompt'])
                        success_count += 1
                    
                    # 显示进度
                    if completed_count % args.progress_interval == 0:
                        elapsed_time = time.time() - start_time
                        print(f"进度: {completed_count}/{len(all_questions)} "
                              f"({completed_count/len(all_questions)*100:.1f}%) "
                              f"成功: {success_count} "
                              f"耗时: {elapsed_time:.2f}s "
                              f"速度: {rate:.2f} 问题/秒")
                        
                except Exception as e:
                    print(f"处理问题时发生异常: {str(e)}")
                    completed_count += 1
    
    finally:
        wf.close()
    
    end_time = time.time()
    total_time = end_time - start_time
    rate = completed_count / total_time if total_time > 0 else 0
    
    print(f"\n=== 处理完成 ===")
    print(f"总问题数: {len(all_questions)}")
    print(f"已处理: {completed_count}")
    print(f"成功处理: {success_count}")
    print(f"跳过: {len(exist_question) - success_count}")
    print(f"总耗时: {total_time:.2f} 秒")
    print(f"平均速度: {rate:.2f} 问题/秒")


if __name__ == "__main__":
    main()
