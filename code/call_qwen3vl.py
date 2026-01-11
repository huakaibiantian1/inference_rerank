import json
import os
import requests
from openai import OpenAI
import re
import hashlib
import threading
import concurrent.futures
from tqdm import tqdm  # 需要安装: pip install tqdm

# ================= 配置区域 =================

# 1. Qwen3-VL (本地/内网) 配置
QWEN_API_KEY = "EMPTY"
QWEN_BASE_URL = "http://10.119.17.6:8080/v1"
QWEN_MODEL_NAME = "Qwen3-VL-8B-A3B"

# 2. Gemini (判题) 配置
GEMINI_API_KEY = "sk-Yt0zqWXD81PX6RCIVR4UBcc8lo6hkeKSBACAj1dVBNZhienO" 
GEMINI_API_URL = "https://api.ppchat.vip/v1beta/models/gemini-2.5-flash:generateContent"
GEMINI_HEADERS = {
    "x-goog-api-key": GEMINI_API_KEY,
    "Content-Type": "application/json"
}
GEMINI_COOKIES = {
    "SITE_TOTAL_ID": "5632bbe24bdc38a5c8f9ebbdfb561aa0"
}

# 3. 文件路径 
INPUT_FILE = "/mnt/afs/fengxuyu/workspace/hqy_workspace/feng/蒸馏/2wikimultihop_sensetime_output_add_think_add_user_output.jsonl"
OUTPUT_CORRECT_FILE = INPUT_FILE.replace(".jsonl", "_correct.jsonl")
OUTPUT_INCORRECT_FILE = INPUT_FILE.replace(".jsonl", "_incorrect.jsonl")
INCORRECT_LOG_FILE = "/mnt/afs/fengxuyu/workspace/hqy_workspace/feng/蒸馏/gemini_incorrect.log"
log_lock = threading.Lock()

# 4. 并发设置
MAX_WORKERS = 50  # 根据你的 Qwen 服务承载能力和 Gemini 限流情况调整

# 初始化 Qwen 客户端 (注意：OpenAI Client 是线程安全的，可以在多线程中共享，但最好在线程内处理异常)
client = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL)

# 文件写入锁，防止多线程写入冲突
write_lock = threading.Lock()

# ================= 辅助函数 =================

def generate_data_hash(content):
    """生成内容的唯一指纹(MD5)，用于去重"""
    if not content:
        return None
    return hashlib.md5(content.encode('utf-8')).hexdigest()

def load_processed_hashes():
    """读取两个输出文件，加载已处理数据的Hash"""
    processed = set()
    for filepath in [OUTPUT_CORRECT_FILE, OUTPUT_INCORRECT_FILE]:
        if os.path.exists(filepath):
            print(f"正在加载历史进度: {filepath} ...")
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            line = line.strip()
                            if not line: continue
                            data = json.loads(line)
                            if "prompt" in data and len(data["prompt"]) > 0:
                                content = data["prompt"][0].get("content", "")
                                h = generate_data_hash(content)
                                if h:
                                    processed.add(h)
                        except:
                            continue
            except Exception as e:
                print(f"读取历史文件出错: {e}")
    return processed

# ================= 核心逻辑函数 =================

def get_qwen_response(user_content):
    """调用 Qwen3-VL 生成回答"""
    system_instruction = (
        "你是一个阅读理解专家。你的任务是根据用户提供的 Context (上下文) "
        "来回答 Question (问题)。请注意：\n"
        "1. 答案必须严格基于 Context 中的信息。\n"
        "2. 如果 Context 中没有答案，请直接回答“文中未提及”。\n"
        "3. 直接输出答案，不要输出多余的分析过程，除非问题要求。"
    )

    try:
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content}
        ]
        response = client.chat.completions.create(
            max_tokens=8192,
            messages=messages,
            model=QWEN_MODEL_NAME,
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
            if not result.get("correct", False):
                log_item = {
                    "ground_truth": ground_truth,
                    "candidate_answer": prediction
                }
                log_line = json.dumps(log_item, ensure_ascii=False)

                with log_lock:
                    with open(INCORRECT_LOG_FILE, "a", encoding="utf-8") as f:
                        f.write(log_line + "\n")

            # if not result.get("correct", False):
            #     print(f"Gemini 判题为 Incorrect- Ground Truth: {prediction}- Candidate Answer: {ground_truth}")
            return result.get("correct", False)
        else:
            return False
    except Exception:
        return False

def process_single_line(line):
    """处理单行数据的逻辑，将在线程池中运行"""
    try:
        if not line.strip():
            return None

        data = json.loads(line)
        
        # 1. 基础校验
        if "prompt" not in data or len(data["prompt"]) == 0:
            return "skipped_format"
        
        user_content = data["prompt"][0].get("content", "")
        if not user_content:
            return "skipped_empty"

        # 2. 获取 Ground Truth
        ground_truth_list = data.get("reward_model", {}).get("ground_truth", [])
        ground_truth_str = ", ".join(ground_truth_list) if isinstance(ground_truth_list, list) else str(ground_truth_list)

        # 3. 解析 Question (用于判题)
        match = re.search(r"Question:\s*(.*?)\s*Context:\s*(.*)", user_content, re.S)
        if match:
            parsed_question = match.group(1).strip()
        else:
            if "Context:" in user_content:
                parts = user_content.split("Context:", 1)
                parsed_question = parts[0].replace("Question:", "").strip()
            else:
                parsed_question = user_content[:800] + "..."

        # 4. Qwen 推理
        prediction = get_qwen_response(user_content)
        
        if not prediction:
            return "error_qwen"

        # 5. Gemini 判题
        is_correct = get_gemini_judgment(
            question=parsed_question, 
            prediction=prediction, 
            ground_truth=ground_truth_str
        )
        
        # 6. 清理数据 (移除之前的预测字段，保留原始数据)
        if "model_prediction" in data: 
            del data["model_prediction"]

        # 7. 写入文件 (加锁)
        # 将 JSON 转为字符串准备写入
        json_str = json.dumps(data, ensure_ascii=False) + "\n"
        
        with write_lock:
            if is_correct:
                with open(OUTPUT_CORRECT_FILE, 'a', encoding='utf-8') as f:
                    f.write(json_str)
                return "correct"
            else:
                with open(OUTPUT_INCORRECT_FILE, 'a', encoding='utf-8') as f:
                    f.write(json_str)
                return "incorrect"

    except json.JSONDecodeError:
        return "error_json"
    except Exception as e:
        # print(f"Unknown Error: {e}")
        return "error_unknown"

# ================= 主流程 =================

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"错误: 找不到文件 {INPUT_FILE}")
        return

    # 1. 加载历史进度
    processed_hashes = load_processed_hashes()
    print(f"已处理数据量: {len(processed_hashes)}")

    # 2. 读取待处理任务
    print("正在读取输入文件并过滤任务...")
    tasks = []
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                # 简单解析以计算 Hash
                data = json.loads(line)
                if "prompt" in data and len(data["prompt"]) > 0:
                    content = data["prompt"][0].get("content", "")
                    h = generate_data_hash(content)
                    if h not in processed_hashes:
                        tasks.append(line) # 只添加未处理的行
            except:
                continue
    
    total_tasks = len(tasks)
    print(f"剩余待处理任务数: {total_tasks}")
    
    if total_tasks == 0:
        print("所有任务已完成！")
        return

    # 3. 并发执行
    print(f"开始并行处理 (线程数: {MAX_WORKERS})...")
    
    stats = {
        "correct": 0, "incorrect": 0, "error_qwen": 0, 
        "error_json": 0, "error_unknown": 0, "skipped": 0
    }

    # 使用 ThreadPoolExecutor
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 提交所有任务
        futures = [executor.submit(process_single_line, line) for line in tasks]
        
        # 使用 tqdm 显示进度
        for future in tqdm(concurrent.futures.as_completed(futures), total=total_tasks, unit="item"):
            result = future.result()
            
            # 更新统计
            if result in stats:
                stats[result] += 1
            elif result and result.startswith("skipped"):
                 stats["skipped"] += 1

    # 4. 总结
    print("\n" + "=" * 30)
    print("处理完成！")
    print(f"正确 (Correct): {stats['correct']}")
    print(f"错误 (Incorrect): {stats['incorrect']}")
    print(f"Qwen调用失败: {stats['error_qwen']}")
    print(f"其他错误: {stats['error_unknown']}")

if __name__ == "__main__":
    main()