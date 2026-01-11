# import torch
import json
import os
import requests
from openai import OpenAI
import ast
from datetime import datetime
import asyncio
from openai.types.chat.chat_completion import ChatCompletion
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function
from utils.model_summary import has_garbled
from utils.tools import  web_search_tool, fetch_page_tool, web_search,sift_and_fetch_pages,glm_web_search_tool,glm_fetch_page_tool
from utils.fetch_tool import FetchTool
import time
import random
import re

CHOICES_DELIMITER = "\n"
QUESTION_VERBALISER = """Question: {question}
Choices:
{choices}

Please analyze the Question carefully and provide your answer in the format \\boxed{{X}}.

Your Response: """


def verbaliser(question, choices):
    verbalised_choices = CHOICES_DELIMITER.join(
        [f"{chr(65 + i)}. {choice}" for i, choice in enumerate(choices)]
    )
    return QUESTION_VERBALISER.format(
        question=question,
        choices=verbalised_choices,
    )

def extract_tool_calls_from_text(text):
    """
    从文本中提取工具调用信息
    格式: {"name": "web_search", "arguments": {"query": "..."}}
    返回: tool_calls列表，每个元素是一个类似OpenAI tool_call的对象
    """
    tool_calls = []
    if not text:
        return tool_calls
    
    # 查找所有类似 {"name": "...", "arguments": {...}} 的模式
    # 使用正则表达式找到name和arguments的开始位置
    pattern = r'\{"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*'
    
    for match in re.finditer(pattern, text):
        tool_name = match.group(1)
        start_pos = match.end()  # arguments开始的位置
        
        # 从arguments开始位置查找匹配的右大括号（处理嵌套JSON）
        brace_count = 0
        i = start_pos
        found_start = False
        arguments_end = -1
        
        while i < len(text):
            if text[i] == '{':
                brace_count += 1
                found_start = True
            elif text[i] == '}':
                if found_start:
                    brace_count -= 1
                    if brace_count == 0:
                        # 找到了完整的arguments对象
                        arguments_end = i
                        break
            i += 1
        
        if arguments_end > 0:
            # 提取完整的JSON对象
            arguments_str = text[start_pos:arguments_end+1]
            try:
                # 解析arguments JSON
                arguments_dict = json.loads(arguments_str)
                
                # 创建OpenAI格式的Function对象
                function_obj = Function(
                    name=tool_name,
                    arguments=json.dumps(arguments_dict, ensure_ascii=False)
                )
                
                # 创建OpenAI格式的ChatCompletionMessageToolCall对象
                tool_call_obj = ChatCompletionMessageToolCall(
                    id=f"call_{len(tool_calls)}_{int(time.time())}",
                    function=function_obj,
                    type="function"
                )
                
                tool_calls.append(tool_call_obj)
                print(f"Extracted tool call: {tool_name} with arguments: {arguments_dict}")
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse JSON arguments '{arguments_str}': {e}")
                continue
    
    return tool_calls if tool_calls else None

system_prompt_notthink = '你是商汤科技开发的日日新多模态大模型，英文名叫Sensechat，是一个有用无害的人工智能助手。'
syttem_prompt_think= '你是商汤科技开发的日日新融合模态大模型，英文名叫SenseNova，是一个有用无害的人工智能助手。\nReason step by step and place the thought process within the <think></think> tags, and provide the final conclusion at the end.'

USER_START = "<|im_start|>user\n"
ASSISTANT_START = "<|im_start|>assistant\n"
IM_END = "<|im_end|>\n"
IMG_TAG = "<img></img>\n"
AUDIO_TAG = "<audio></audio>\n"


def predict_sensenova_search(client, prompt,think_mode=True):
    response = client.chat.completions.create(
        model="SenseNova-Turbo-add-search",
        messages=
            [
                {"role": "user", "content": prompt},
            ]
    )
    if think_mode and response and response.choices:
        if response.choices[0].message.reasoning_content:
            prediction = f"<think>\n{response.choices[0].message.reasoning_content}\n</think>\n\n{response.choices[0].message.content}"
        else:
            prediction = response.choices[0].message.content
    elif not think_mode and response and response.choices:
        prediction = response.choices[0].message.content
    else:
        prediction = None

    return prediction, response.intermediate

def glm_generate(client, messages,think_mode=True):
    response = client.chat.completions.create(
        messages=messages,
        model='zai-org/GLM-4.6',
        stream=False,
        tools = [web_search_tool],
        extra_body={
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": think_mode},
        },
    )
    return response

def glm_siliconflow_generate(messages,think_mode=True):
    url = "https://api.siliconflow.cn/v1/chat/completions"
    payload = {
        "model": "zai-org/GLM-4.6",
        "tools": [web_search_tool],
        "messages": messages,
        "enable_thinking": think_mode,
    }
    headers = {
        "Authorization": "Bearer sk-oszyplzfadhhhnsicsfwatlrajvorsypcvpdufstybsuniah",
        "Content-Type": "application/json"
    }
    while 1 :
        try:
            response = requests.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return ChatCompletion(**response.json())
        except Exception as e:
            print(f"Error during GLM-4.6 request: {e}. Retrying in 5 seconds...")
            if "Forbidden for url" in str(e):
                return None
            time.sleep(5)

from zai import ZhipuAiClient
def glm_zhipu_generate(messages,think_mode=True):
    client = ZhipuAiClient(api_key="05ea098b41ac42b9934f1666198f260a.SOdt2IamRlbNhx2J")  # 请填写您自己的 API Key
    while 1 :
        try:
            response = client.chat.completions.create(
                model="glm-4.6",
                messages=messages,
                thinking={
                    "type": "enabled",    # 启用深度思考模式
                },
                tools = [glm_web_search_tool, glm_fetch_page_tool],
                tool_choice="auto",
            )
            return response
        except Exception as e:
            print(f"Error during GLM-4.6 request: {e}. Retrying in 5 seconds...")
            if "不安全或敏感内容" in str(e):
                return None
            time.sleep(5)


def convert_glm46_messages_to_qwen_format(messages, prediction):
    """
    将 predict_glm46_search 返回的 messages 转换成 Qwen 格式的对话形式
    
    Args:
        messages: predict_glm46_search 返回的消息列表
        prediction: predict_glm46_search 返回的最终预测结果
    
    Returns:
        转换后的消息列表，格式为 Qwen 对话格式
    """
    # 目标格式的 system prompt
    system_prompt = """Reason step by step and place the thought process within the <think></think> tags, and provide the final conclusion at the end.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"web_search\", \"description\": \"This function acts as a search engine to retrieve a wide range of information from the web. It is capable of processing queries related to various topics and returning relevant results.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"query\": {\"type\": \"array\", \"items\": {\"type\": \"string\", \"description\": \"The search query used to retrieve information from the internet. Rewrite and optimize the query based on conversation history for best search quality.\"}, \"minItems\": 1, \"description\": \"The list of search queries.\"}}\"required\": [\"query\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"fetch_url\", \"description\": \"Fetch webpage(s) and return the summary of the content.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"url\": {\"type\": \"array\", \"items\": {\"type\": \"string\"}, \"description\": \"The URL(s) of the webpage(s) to Fetch. Can be a single URL or an array of URLs.\"}, \"goal\": {\"type\": \"string\", \"description\": \"The specific information goal for visiting webpage(s).\"}}, \"required\": [\"url\", \"goal\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"python\", \"description\": \"Execute Python code within a sandbox environment.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"code\": {\"type\": \"string\", \"description\": \"Python code to execute\"}, \"required\": [\"code\"]}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>"""
    
    converted_messages = []
    
    # 添加 system message
    converted_messages.append({
        "role": "system",
        "content": system_prompt
    })
    
    # 找到第一个 user message（原始问题）
    user_prompt = None
    for msg in messages:
        if msg.get("role") == "user":
            user_prompt = msg.get("content", "")
            break
    
    if user_prompt:
        converted_messages.append({
            "role": "user",
            "content": user_prompt
        })
    
    # 遍历 messages，将 assistant 和 tool 消息配对转换
    i = 0
    while i < len(messages):
        msg = messages[i]
        
        # 处理 assistant 消息（包含 tool_calls）
        if msg.get("role") == "assistant":
            assistant_content = ""
            
            # 提取 reasoning_content（如果有）
            reasoning_content = msg.get("reasoning_content", "")
            if reasoning_content:
                assistant_content += f"<think>\n{reasoning_content}\n</think>\n\n"
            
            # 提取 tool_calls
            tool_calls = msg.get("tool_calls", [])
            if tool_calls:
                # 为每个 tool_call 生成 XML 格式
                for tool_call in tool_calls:
                    func_name = tool_call.get("function", {}).get("name", "")
                    func_args_str = tool_call.get("function", {}).get("arguments", "{}")
                    
                    # 解析 arguments
                    try:
                        func_args = json.loads(func_args_str)
                    except:
                        try:
                            func_args = ast.literal_eval(func_args_str)
                        except:
                            func_args = {}
                    
                    # 格式化 tool_call
                    tool_call_json = json.dumps({
                        "name": func_name,
                        "arguments": func_args
                    }, ensure_ascii=False)
                    
                    assistant_content += f"<tool_call>\n{tool_call_json}\n</tool_call>\n"
            
            # 如果没有 tool_calls，但有 content，添加 content
            if not tool_calls and msg.get("content"):
                content = msg.get("content", "")
                if reasoning_content:
                    assistant_content += content
                else:
                    # 如果没有 reasoning，尝试从 content 中提取
                    if "<think>" in content or "<think>" in content:
                        assistant_content = content
                    else:
                        assistant_content = content
            
            if assistant_content.strip():
                converted_messages.append({
                    "role": "assistant",
                    "content": assistant_content.strip()
                })
            
            # 查找对应的 tool 响应
            if tool_calls:
                # 查找下一个 tool 消息
                tool_call_ids = {tc.get("id", "") for tc in tool_calls}
                tool_responses = []
                
                j = i + 1
                while j < len(messages):
                    next_msg = messages[j]
                    if next_msg.get("role") == "tool":
                        tool_call_id = next_msg.get("tool_call_id", "")
                        if tool_call_id in tool_call_ids:
                            tool_responses.append(next_msg)
                    elif next_msg.get("role") == "assistant":
                        # 遇到下一个 assistant 消息，停止查找
                        break
                    j += 1
                
                # 格式化 tool 响应
                if tool_responses:
                    tool_response_content = "<tool_response>\n"
                    for idx, tool_resp in enumerate(tool_responses):
                        tool_content = tool_resp.get("content", "")
                        try:
                            # 尝试解析 JSON 内容
                            tool_content_dict = json.loads(tool_content)
                            # 格式化输出
                            if isinstance(tool_content_dict, dict):
                                if "error" in tool_content_dict:
                                    tool_response_content += f"Error: {tool_content_dict['error']}\n"
                                else:
                                    # 判断是 web_search 还是 fetch_url
                                    # 通过检查是否有 summary 字段来判断
                                    has_summary = any(
                                        isinstance(v, dict) and "summary" in v 
                                        for v in tool_content_dict.values()
                                    )
                                    
                                    if has_summary:
                                        # fetch_url 格式
                                        for key, value in tool_content_dict.items():
                                            if isinstance(value, dict):
                                                title = value.get("title", "")
                                                url = value.get("url", "")
                                                snippet = value.get("snippet", "")
                                                summary = value.get("summary", "")
                                                
                                                if url:
                                                    tool_response_content += f"The useful information in {url} for user goal as follows:\n\n"
                                                tool_response_content += "Evidence in page:\n"
                                                if title:
                                                    tool_response_content += f"• {title}\n"
                                                if snippet:
                                                    tool_response_content += f"{snippet}\n"
                                                if summary:
                                                    tool_response_content += f"\nSummary:\n{summary}\n"
                                    else:
                                        # web_search 格式
                                        tool_response_content += "A Google search found 10 results:\n\n## Web Results\n"
                                        result_idx = 1
                                        for key, value in tool_content_dict.items():
                                            if isinstance(value, dict):
                                                title = value.get("title", "")
                                                url = value.get("url", "")
                                                snippet = value.get("snippet", "")
                                                
                                                tool_response_content += f"<ref {result_idx}>\n"
                                                
                                                if title and url:
                                                    tool_response_content += f"{result_idx}. [{title}]({url})\n"
                                                elif title:
                                                    tool_response_content += f"{result_idx}. {title}\n"
                                                
                                                if snippet:
                                                    tool_response_content += f"{snippet}\n"
                                                tool_response_content += "\n"
                                                result_idx += 1
                        except Exception as e:
                            # 如果不是 JSON，直接使用原始内容
                            tool_response_content += tool_content + "\n"
                    
                    tool_response_content += "</tool_response>"
                    
                    converted_messages.append({
                        "role": "user",
                        "content": tool_response_content
                    })
        
        i += 1
    
    # 处理最终的 assistant 回答
    # 检查最后一个 assistant 消息是否已经包含最终答案（没有 tool_call）
    last_assistant_idx = -1
    for idx in range(len(converted_messages) - 1, -1, -1):
        if converted_messages[idx].get("role") == "assistant":
            last_assistant_idx = idx
            break
    
    if last_assistant_idx >= 0:
        last_assistant = converted_messages[last_assistant_idx]
        last_content = last_assistant.get("content", "")
        
        # 如果最后一个 assistant 消息没有 tool_call，说明是最终答案
        if "<tool_call>" not in last_content:
            # 确保包含 reasoning 和 answer 标签
            if "<think>" not in last_content:
                # 如果没有 reasoning，添加默认的
                reasoning_part = "<think>\nBased on the information gathered, I can now provide the answer.\n</think>\n\n"
                if "<answer>" not in last_content:
                    last_content = reasoning_part + f"<answer>\n{last_content}\n</answer>"
                else:
                    last_content = reasoning_part + last_content
            elif "<answer>" not in last_content:
                # 有 reasoning 但没有 answer 标签
                last_content += f"\n\n<answer>\n{prediction if prediction and prediction != last_content else last_content}\n</answer>"
            
            converted_messages[last_assistant_idx]["content"] = last_content
        elif prediction:
            # 最后一个 assistant 有 tool_call，需要添加最终答案
            final_content = prediction
            if "<think>" not in final_content:
                final_content = f"<think>\nBased on the information gathered, I can now provide the answer.\n</think>\n\n{final_content}"
            if "<answer>" not in final_content:
                final_content = final_content.replace("</think>", "</think>\n\n<answer>") + "\n</answer>"
            
            converted_messages.append({
                "role": "assistant",
                "content": final_content
            })
    
    return converted_messages


def _resolve_id_to_url(id_value, search_results_history):
    """
    将 id 参数解析为 URL。
    
    Args:
        id_value: 
            - 整数（如 11）：从历史的 search_results_history 中找对应的 <ref_11> 的 URL
            - 字符串 URL（如 "https://..."）：直接返回该 URL
            - 字符串形式的引用（如 "<ref_11>"）：从历史记录中查找
        search_results_history: 搜索结果历史记录字典，格式为 {ref_key: {"url": url, "query": query, ...}}，包含所有历史的搜索结果
    
    Returns:
        URL 字符串，如果无法解析则返回 None
    """
    if id_value is None:
        return None
    
    # 如果是整数（如 11），转换为引用格式 <ref_11>，然后从历史的 search_results_history 中查找对应的 URL
    if isinstance(id_value, int):
        ref_key = f"<ref_{id_value}>"
        if ref_key in search_results_history:
            return search_results_history[ref_key].get("url")
        else:
            print(f"Warning: Reference {ref_key} not found in search results history. Available refs: {list(search_results_history.keys())[:10]}")
            return None
    
    # 如果是字符串
    if isinstance(id_value, str):
        # 检查是否是引用格式（如 "<ref_0>"）
        if id_value.startswith("<ref_") and id_value.endswith(">"):
            if id_value in search_results_history:
                return search_results_history[id_value].get("url")
            else:
                print(f"Warning: Reference {id_value} not found in search results history")
                return None
        # 检查是否是 URL（简单检查：以 http:// 或 https:// 开头），如果是 URL 字符串，直接返回
        elif id_value.startswith("http://") or id_value.startswith("https://"):
            return id_value
        else:
            # 可能是其他格式，尝试作为 URL 返回
            print(f"Warning: Unknown id format: {id_value}, treating as URL")
            return id_value
    
    # 其他类型，返回 None
    print(f"Warning: Unsupported id type: {type(id_value)}, value: {id_value}")
    return None


def _resolve_id_to_query(id_value, search_results_history):
    """
    根据 id 参数查找对应的 query。
    
    Args:
        id_value: 
            - 整数（如 11）：从历史的 search_results_history 中找对应的 <ref_11> 的 query
            - 字符串形式的引用（如 "<ref_11>"）：从历史记录中查找
            - 字符串 URL：和历史 ref 中的 URL 对比，找到匹配的 ref 的 query
        search_results_history: 搜索结果历史记录字典，格式为 {ref_key: {"url": url, "query": query, ...}}
    
    Returns:
        query 字符串，如果无法解析则返回 None
    """
    if id_value is None:
        return None
    
    # 如果是整数（如 11），转换为引用格式 <ref_11>，然后从历史的 search_results_history 中查找对应的 query
    if isinstance(id_value, int):
        ref_key = f"<ref_{id_value}>"
        if ref_key in search_results_history:
            return search_results_history[ref_key].get("query")
        else:
            print(f"Warning: Reference {ref_key} not found in search results history for query lookup")
            return None
    
    # 如果是字符串
    if isinstance(id_value, str):
        # 检查是否是引用格式（如 "<ref_0>"）
        if id_value.startswith("<ref_") and id_value.endswith(">"):
            if id_value in search_results_history:
                return search_results_history[id_value].get("query")
            else:
                print(f"Warning: Reference {id_value} not found in search results history for query lookup")
                return None
        # 如果是 URL 字符串，和历史 ref 中的 URL 对比，找到匹配的 ref 的 query
        elif id_value.startswith("http://") or id_value.startswith("https://"):
            # 遍历 search_results_history，找到 URL 匹配的 ref
            for ref_key, ref_data in search_results_history.items():
                ref_url = ref_data.get("url", "")
                # 直接比较 URL（可能需要处理 URL 编码差异）
                if ref_url == id_value:
                    query = ref_data.get("query")
                    if query:
                        print(f"[DEBUG] _resolve_id_to_query: Found matching URL in {ref_key}, query: '{query}'")
                        return query
            print(f"[DEBUG] _resolve_id_to_query: URL '{id_value}' not found in search_results_history")
            return None
        else:
            # 未知格式，返回 None
            return None
    
    # 其他类型，返回 None
    return None


def predict_glm46_search(client, prompt, think_mode=True):
    today = datetime.now().strftime("%Y-%m-%d")
    system_prompt = """"""
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    # 两个工具：web_search（只返回搜索结果），fetch_url（按需抓取单个 URL）
    tool_functions = {
        "browser.search": web_search,
        "browser.open": None,  # fetch_url 在下方单独实现
    }
    response = glm_zhipu_generate(
            messages,
            think_mode=think_mode
        )
    print("response:", response)
    message = response.choices[0].message
    stop_flag = False
    max_web_search_calls = 200  # 限制每次最多调用多少次搜索，防止无限循环
    now_web_search_calls = 0
    # 维护搜索结果历史，用于处理 browser.open 的引用索引
    search_results_history = {}  # {ref_key: {"url": url, "title": title, "snippet": snippet}}
    last_search_query = ""  # 保存上一次 browser.search 的 query，供 browser.open 使用
    ref_index_counter = 0  # 引用索引计数器，每个 question 开始从 0 排序，每次 browser.search 的结果接上序号
    
    if  message.tool_calls:
        tool_calls = message.tool_calls
    else :
        # 尝试从其他可能的位置提取tool_calls
        # 检查response.choices[0]是否有tool_calls属性
        if hasattr(response.choices[0], 'tool_calls') and response.choices[0].tool_calls:
            tool_calls = response.choices[0].tool_calls
        # 检查response本身是否有tool_calls属性
        elif hasattr(response, 'tool_calls') and response.tool_calls:
            tool_calls = response.tool_calls
        # 尝试从响应文本中解析工具调用
        elif hasattr(message, 'content') and message.content:
            tool_calls = extract_tool_calls_from_text(message.content)
            # 如果从文本中提取到了tool_calls，直接替换message.tool_calls
            if tool_calls:
                message.tool_calls = tool_calls
        else:
            tool_calls = None
    print("tool_calls:", tool_calls)
    while stop_flag == False and tool_calls:
        tool_outputs = []
        # 一次响应可能要求调用多个工具
        
        for idx,tool_call in enumerate(message.tool_calls):
            func_name = tool_call.function.name
            
            # 安全地解析参数字符串为字典
            try:
                func_args_str = tool_call.function.arguments
                message.tool_calls[idx].function.arguments = json.dumps(ast.literal_eval(func_args_str), ensure_ascii=False)
                # print("func_args_str:", func_args_str)
                func_args = json.loads(func_args_str)
                
            except json.JSONDecodeError:
                print(f"Warning: Failed to parse JSON arguments: {func_args_str}")
                # 可以选择跳过这个错误的工具调用
                continue
            
            if func_name in tool_functions:
                # --- web_search：只返回搜索结果列表，不抓取正文 ---
                if func_name == "browser.search":
                    if now_web_search_calls > max_web_search_calls:
                        print("Maximum web search calls reached, skipping further calls.")
                        tool_outputs.append({
                            'role': 'tool',
                            'content': json.dumps({"error": "Maximum web search calls reached."}, ensure_ascii=False),
                            'tool_call_id': tool_call.id
                        })
                        stop_flag = True
                        break
                    now_web_search_calls += 1
                    # print(f"Calling tool: {func_name} with args: {func_args}")
                    try:
                        # 处理参数：将 num 转换为 total（web_search 函数使用 total 参数）
                        search_args = func_args.copy()
                        if 'num' in search_args:
                            search_args['total'] = search_args.pop('num')
                        # 确保 query 是字符串（web_search 期望字符串）
                        if 'query' in search_args and isinstance(search_args['query'], list):
                            # 如果 query 是列表，取第一个元素
                            search_args['query'] = search_args['query'][0] if search_args['query'] else ""
                        
                        # 保存 query，供后续 browser.open 使用
                        last_search_query = search_args.get('query', '')
                        
                        search_result = web_search(**search_args)
                        # print("search_result:", search_result)
                        tool_response_dict = {}
                        # 从当前的 ref_index_counter 开始编号，每次 browser.search 的结果接上序号
                        current_start_index = ref_index_counter
                        for index, part in enumerate(search_result):
                            ref_index = current_start_index + index
                            ref_key = f"<ref_{ref_index}>"
                            tool_response_dict[ref_key] = {
                                "title": part.get("title", ""),
                                "url": part.get("link", ""),
                                "snippet": part.get("snippet", ""),
                            }
                            # 保存到历史记录中，供 browser.open 使用，包括对应的 query
                            search_results_history[ref_key] = {
                                "url": part.get("link", ""),
                                "title": part.get("title", ""),
                                "snippet": part.get("snippet", ""),
                                "query": last_search_query,  # 保存该 ref 对应的 query
                            }
                        # 更新引用索引计数器，为下一次搜索做准备
                        ref_index_counter += len(search_result)
                        print(f"[DEBUG] browser.search: Added {len(search_result)} results, ref_index_counter now: {ref_index_counter}")
                        tool_outputs.append({
                            'role': 'tool',
                            'content': json.dumps(tool_response_dict, ensure_ascii=False),
                            'tool_call_id': tool_call.id
                        })
                    except Exception as e:
                        print(f"Error executing tool {func_name}: {e}")
                        tool_outputs.append({
                            'role': 'tool',
                            'content': json.dumps({"error": str(e)}, ensure_ascii=False),
                            'tool_call_id': tool_call.id
                        })

                # --- browser.open：按需抓取单个或多个 URL 的正文/摘要 ---
                elif func_name == "browser.open":
                    print()
                    print(f"Calling tool: {func_name} with args: {func_args}")
                    try:
                        # browser.open 只使用 id 参数
                        id_arg = func_args.get("id", None)
                        
                        if id_arg is None:
                            tool_outputs.append({
                                'role': 'tool',
                                'content': json.dumps({"error": "No 'id' parameter provided"}, ensure_ascii=False),
                                'tool_call_id': tool_call.id
                            })
                            continue
                        
                        # id_arg 可能是：
                        # 1. 整数（如 0, 1, 2）：从历史的 search_results_history 中找对应的 <ref_0>, <ref_1>, <ref_2> 的 URL
                        # 2. 字符串 URL（如 "https://..."）：直接使用该 URL
                        # 3. 字符串形式的引用（如 "<ref_0>"）：从历史记录中查找
                        # 4. 列表（包含多个上述类型）
                        
                        urls = []
                        if isinstance(id_arg, list):
                            # 如果是列表，处理每个元素
                            for item in id_arg:
                                url = _resolve_id_to_url(item, search_results_history)
                                if url:
                                    urls.append(url)
                        else:
                            # 单个值
                            url = _resolve_id_to_url(id_arg, search_results_history)
                            if url:
                                urls.append(url)
                        
                        # 根据 id 查找对应的 query，而不是使用 last_search_query
                        # 例如 id=11 应该找到第二个搜索的 query
                        # 如果 id_arg 是列表，使用第一个 id 的 query
                        if isinstance(id_arg, list) and len(id_arg) > 0:
                            query = _resolve_id_to_query(id_arg[0], search_results_history)
                        else:
                            query = _resolve_id_to_query(id_arg, search_results_history)
                        
                        # 如果找不到对应的 query，使用原始问题 prompt 作为 query
                        if not query:
                            query = prompt  # 使用原始问题作为 query
                            print(f"[DEBUG] browser.open: id_arg={id_arg} (type: {type(id_arg).__name__}), No query found for id, using original question='{query}'")
                        else:
                            print(f"[DEBUG] browser.open: id_arg={id_arg} (type: {type(id_arg).__name__}), Found query for id: '{query}'")
                        
                        print(f"[DEBUG] browser.open: Resolved urls: {urls}")
                        
                        # 构建 urls_to_fetch 列表，_async_fetch_all 支持多个 URL
                        urls_to_fetch = [{"link": url} for url in urls]

                        if not urls_to_fetch:
                            # 如果没有有效的 URL，返回错误
                            available_refs = list(search_results_history.keys())
                            tool_outputs.append({
                                'role': 'tool',
                                'content': json.dumps({
                                    "error": f"No valid URLs resolved. id_arg={id_arg}, available_refs={available_refs}"
                                }, ensure_ascii=False),
                                'tool_call_id': tool_call.id
                            })
                            continue
                        
                        # 使用 id 对应的 query 进行总结
                        fetch_result = asyncio.run(_async_fetch_all(urls_to_fetch, query))

                        tool_response_dict = {}

                        for index, part in enumerate(fetch_result):
                            content = part.get("content", "")
                            if has_garbled(part.get('fetch_text', '')):
                                part['error'] = "内容存在乱码"
                            if 'error' in part:
                                content = ""
                            tool_response_dict[f"<ref_{index}>"] = {
                                "title": part.get("title", "") or "",
                                "url": part.get("link", "") or "",
                                "snippet": part.get("snippet", "") or "",
                                "summary": content,
                                "query": query,  # 添加用于 summary 的 query，方便查看是否使用了正确的 query
                            }
                        tool_outputs.append({
                            'role': 'tool',
                            'content': json.dumps(tool_response_dict, ensure_ascii=False),
                            'tool_call_id': tool_call.id
                        })
                    except Exception as e:
                        print(f"Error executing tool {func_name}: {e}")
                        tool_outputs.append({
                            'role': 'tool',
                            'content': json.dumps({"error": str(e)}, ensure_ascii=False),
                            'tool_call_id': tool_call.id
                        })
            else:
                # 未知工具，返回错误消息，避免卡住
                print(f"Warning: Model called an unknown tool: {func_name}")
                tool_outputs.append({
                    'role': 'tool',
                    'content': json.dumps({
                        "error": f"Unknown tool: {func_name}. Available tools are: {list(tool_functions.keys())}"
                    }, ensure_ascii=False),
                    'tool_call_id': tool_call.id
                })
        messages.append(message.model_dump(exclude_unset=True))
        
        # 将所有工具的输出结果都添加到消息历史中
        if tool_outputs:
            # print("tool_outputs:", tool_outputs)
            messages.extend(tool_outputs)
            # print("messages:", messages)
        
        # 再次调用模型，并传入工具的执行结果
        response = glm_zhipu_generate(messages, think_mode=think_mode)
        print("response:", response)
        message = response.choices[0].message
        # 重新检查tool_calls，可能新的响应中也有工具调用
        if message.tool_calls:
            tool_calls = message.tool_calls
        elif hasattr(message, 'content') and message.content:
            tool_calls = extract_tool_calls_from_text(message.content)
            # 如果从文本中提取到了tool_calls，直接替换message.tool_calls
            if tool_calls:
                message.tool_calls = tool_calls
        else:
            tool_calls = None
    messages.append(message.model_dump(exclude_unset=True))
    prediction = response.choices[0].message.content
    
    # 转换消息格式
    converted_messages = None
    # try:
    #     converted_messages = convert_glm46_messages_to_qwen_format(messages, prediction)
    # except Exception as e:
    #     print(f"Warning: Failed to convert messages format: {e}")
    
    return prediction, messages, converted_messages


def qwen_235b_generate(client, messages,think_mode=True):
    response = client.chat.completions.create(
        max_tokens=8192,
        messages=messages,
        model='Qwen/Qwen3-235B-A22B',
        stream=False,
        tools = [web_search_tool],
        extra_body={
            "top_k": 20,
            "enable_thinking": think_mode,
        },
    )
    return response
def qwen_14b_generate(client, messages,think_mode=True):
    response = client.chat.completions.create(
        max_tokens=8192,
        messages=messages,
        model='Qwen/Qwen3-14B',
        stream=False,
        tools=[web_search_tool, fetch_page_tool],
        extra_body={
            "top_k": 20,
            "enable_thinking": think_mode,
        },
    )
    return response
def qwen_32b_generate(client, messages,think_mode=True):
    response = client.chat.completions.create(
        max_tokens=8192,
        messages=messages,
        model='Qwen3-VL-8B-A3B',
        temperature = 0.5,
        stream=False,
        tools=[web_search_tool, fetch_page_tool],
        extra_body={
            "top_k": 20,
            "enable_thinking": think_mode,
        },
    )
    return response
def qwen2_5_7b_generate(client, messages,think_mode=True):
    """
    Qwen2.5 调用，暴露 web_search 与 fetch_url 两个工具（保持 OpenAI 接口格式）。
    """
    response = client.chat.completions.create(
        max_tokens=8192,
        messages=messages,
        model='Qwen2.5-7B-Instruct',
        stream=False,
        tools=[web_search_tool, fetch_page_tool],
        extra_body={
            "top_k": 20,
            "enable_thinking": think_mode,
        },
    )
    return response
system_prompt_tool_call= """你是一个能够根据需要自动调用外部工具的智能助理。你可以使用以下两个工具：

1. web_search({
       "query": string
   })
   - 用于执行互联网搜索。
   - 你应根据对话上下文自动“改写、扩展、优化” query，以获得最佳搜索质量。

2. fetch_page({
       "url": string,
       "query": string
   })
   - 用于抓取网页内容。
   - 如果网页过长，需要根据 query 进行摘要提取。

当你决定需要使用工具时，你 **必须严格输出 JSON**，   
JSON 格式如下（必须完全遵循）：

{
  "tool": "web_search" | "fetch_page",
  "arguments": {
      ...  // 传入对应工具所需字段
  }
}

示例（web_search）：
{
  "tool": "web_search",
  "arguments": {
      "query": "最佳咖啡因代谢研究进展"
  }
}

示例（fetch_page）：
{
  "tool": "fetch_page",
  "arguments": {
      "url": "https://example.com",
      "query": "总结页面中的实验结果"
  }
}

"""
def predict_qwen_search(client, prompt, image_path=None, think_mode=True):
    """
    调用 Qwen3-VL 生成回答
    
    Args:
        client: OpenAI 客户端
        prompt: 问题文本
        image_path: 图片路径（可选），如果提供，会将图片附加到第一次 user message 中
        think_mode: 是否启用思考模式
    """
    today = datetime.now().strftime("%Y-%m-%d")
    system_prompt = f"""今天的日期是:{today} 。""" 
    system_prompt += """
   Reason step by step and place the thought process within the <think></think> tags, and provide the final conclusion at the end.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"web_search\", \"description\": \"This function acts as a search engine to retrieve a wide range of information from the web. It is capable of processing queries related to various topics and returning relevant results.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"query\": {\"type\": \"array\", \"items\": {\"type\": \"string\", \"description\": \"The search query used to retrieve information from the internet. Rewrite and optimize the query based on conversation history for best search quality.\"}, \"minItems\": 1, \"description\": \"The list of search queries.\"}}\"required\": [\"query\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"fetch_url\", \"description\": \"Fetch webpage(s) and return the summary of the content.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"url\": {\"type\": \"array\", \"items\": {\"type\": \"string\"}, \"description\": \"The URL(s) of the webpage(s) to Fetch. Can be a single URL or an array of URLs.\"}, \"goal\": {\"type\": \"string\", \"description\": \"The specific information goal for visiting webpage(s).\"}}, \"required\": [\"url\", \"goal\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"python\", \"description\": \"Execute Python code within a sandbox environment.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"code\": {\"type\": \"string\", \"description\": \"Python code to execute\"}, \"required\": [\"code\"]}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>
"""

    
    
    # +system_prompt_tool_call
    # 构建 user message，如果提供了图片路径，则使用多模态格式
    if image_path and os.path.exists(image_path):
        # 使用 base64 编码图片，避免 file:// URL 的问题
        # 服务器不支持 file:// URL，需要使用 base64 data URL
        try:
            import base64
            with open(image_path, 'rb') as image_file:
                image_data = image_file.read()
                image_base64 = base64.b64encode(image_data).decode('utf-8')
                # 根据文件扩展名确定 MIME 类型
                ext = os.path.splitext(image_path)[1].lower()
                mime_type_map = {
                    '.png': 'image/png',
                    '.jpg': 'image/jpeg',
                    '.jpeg': 'image/jpeg',
                    '.gif': 'image/gif',
                    '.webp': 'image/webp',
                    '.bmp': 'image/bmp',
                    '.tiff': 'image/tiff'
                }
                mime_type = mime_type_map.get(ext, 'image/png')
                image_url = f"data:{mime_type};base64,{image_base64}"
        except Exception as e:
            # 如果 base64 编码失败，打印错误并跳过图片
            print(f"警告: 图片 base64 编码失败 ({image_path}): {e}，将跳过图片")
            image_url = None
        
        if image_url:
            # 多模态消息格式：content 是数组，包含文本和图片
            user_content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_url}}
            ]
        else:
            # base64 编码失败，使用纯文本
            user_content = prompt
    elif image_path and (image_path.startswith('http://') or image_path.startswith('https://')):
        # 如果是 HTTP/HTTPS URL，直接使用
        user_content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_path}}
        ]
    else:
        # 纯文本消息
        user_content = prompt
    
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    # 两个工具：web_search（只返回搜索结果），fetch_url（按需抓取单个 URL）
    tool_functions = {
        "web_search": web_search,
        "fetch_url": None,  # fetch_url 在下方单独实现
    }
    response = qwen_32b_generate(
        client,
        messages,
        think_mode=think_mode
    )
    # print("response:", response)
    message = response.choices[0].message
    stop_flag = False
    max_tool_calls = 400  # 限制两个工具总共最多调用次数，防止无限循环
    now_tool_calls = 0  # 统计所有工具调用的总次数
    
    if  message.tool_calls:
        tool_calls = message.tool_calls
    else :
        # 尝试从其他可能的位置提取tool_calls
        # 检查response.choices[0]是否有tool_calls属性
        if hasattr(response.choices[0], 'tool_calls') and response.choices[0].tool_calls:
            tool_calls = response.choices[0].tool_calls
        # 检查response本身是否有tool_calls属性
        elif hasattr(response, 'tool_calls') and response.tool_calls:
            tool_calls = response.tool_calls
        # 尝试从响应文本中解析工具调用
        elif hasattr(message, 'content') and message.content:
            tool_calls = extract_tool_calls_from_text(message.content)
            # 如果从文本中提取到了tool_calls，直接替换message.tool_calls
            if tool_calls:
                message.tool_calls = tool_calls
        else:
            tool_calls = None
    # print("tool_calls:", tool_calls)
    # 在循环开始前检查是否已经超过工具调用限制
    if now_tool_calls >= max_tool_calls:
        print(f"Maximum tool calls ({max_tool_calls}) already reached, skipping tool calls and getting final answer.")
        stop_flag = True
    
    while stop_flag == False and tool_calls:
        tool_outputs = []
        # 一次响应可能要求调用多个工具
        
        for idx,tool_call in enumerate(message.tool_calls):
            func_name = tool_call.function.name
            
            # 安全地解析参数字符串为字典
            try:
                func_args_str = tool_call.function.arguments
                message.tool_calls[idx].function.arguments = json.dumps(ast.literal_eval(func_args_str), ensure_ascii=False)
                # print("func_args_str:", func_args_str)
                func_args = json.loads(func_args_str)
                
            except json.JSONDecodeError:
                print(f"Warning: Failed to parse JSON arguments: {func_args_str}")
                # 可以选择跳过这个错误的工具调用
                continue
            
            if func_name in tool_functions:
                # 检查总工具调用次数限制（两个工具共用）
                if now_tool_calls >= max_tool_calls:
                    print(f"Maximum tool calls ({max_tool_calls}) reached, stopping tool calls and getting final answer.")
                    tool_outputs.append({
                        'role': 'tool',
                        'content': json.dumps({"error": f"Maximum tool calls ({max_tool_calls}) reached. Please provide the final answer based on the information gathered so far."}, ensure_ascii=False),
                        'tool_call_id': tool_call.id
                    })
                    stop_flag = True
                    break
                
                # --- web_search：只返回搜索结果列表，不抓取正文 ---
                if func_name == "web_search":
                    now_tool_calls += 1
                    # print(f"Calling tool: {func_name} with args: {func_args}")
                    try:
                        # 处理 query 参数：可能是单个字符串或数组
                        query_param = func_args.get("query", "")
                        queries = []
                        if isinstance(query_param, list):
                            queries = query_param
                        elif isinstance(query_param, str):
                            queries = [query_param]
                        else:
                            queries = [str(query_param)]
                        
                        # 对每个 query 分别进行搜索
                        all_search_results = []
                        query_results_map = {}  # 记录每个 query 对应的结果索引范围
                        
                        for query_idx, single_query in enumerate(queries):
                            # 准备搜索参数（排除 query，单独传递）
                            search_args = {k: v for k, v in func_args.items() if k != "query"}
                            search_args["query"] = single_query
                            
                            try:
                                search_result = web_search(**search_args)
                                # 记录这个 query 的结果范围
                                start_idx = len(all_search_results)
                                all_search_results.extend(search_result)
                                end_idx = len(all_search_results)
                                query_results_map[query_idx] = {
                                    "query": single_query,
                                    "start_idx": start_idx,
                                    "end_idx": end_idx,
                                    "result_count": len(search_result)
                                }
                            except Exception as e:
                                print(f"Error searching query '{single_query}': {e}")
                                query_results_map[query_idx] = {
                                    "query": single_query,
                                    "start_idx": len(all_search_results),
                                    "end_idx": len(all_search_results),
                                    "result_count": 0,
                                    "error": str(e)
                                }
                        
                        # 构建返回格式：将所有结果合并，使用统一的索引
                        tool_response_dict = {}
                        for index, part in enumerate(all_search_results):
                            tool_response_dict[f"<ref_{index}>"] = {
                                "title": part.get("title", ""),
                                "url": part.get("link", ""),
                                "snippet": part.get("snippet", ""),
                            }
                        # print("tool_response_dict:", tool_response_dict)
                        # 添加查询信息（可选，用于调试或模型理解）
                        if len(queries) > 1:
                            tool_response_dict["_queries"] = queries
                            tool_response_dict["_query_results_map"] = query_results_map
                        
                        tool_outputs.append({
                            'role': 'tool',
                            'content': json.dumps(tool_response_dict, ensure_ascii=False),
                            'tool_call_id': tool_call.id
                        })
                    except Exception as e:
                        print(f"Error executing tool {func_name}: {e}")
                        tool_outputs.append({
                            'role': 'tool',
                            'content': json.dumps({"error": str(e)}, ensure_ascii=False),
                            'tool_call_id': tool_call.id
                        })

                # --- fetch_url：按需抓取单个或多个 URL 的正文/摘要 ---
                elif func_name == "fetch_url":
                    now_tool_calls += 1
                    print(f"Calling tool: {func_name} with args: {func_args}")
                    try:
                        url_arg = func_args.get("url", "")
                        query = func_args.get("goal", "")
                        
                        # url 参数可能是数组或字符串，需要统一处理
                        # 如果是列表，展开所有 URL；如果是字符串，转换为列表
                        if isinstance(url_arg, list):
                            urls = [url for url in url_arg if url]  # 过滤空值
                        else:
                            urls = [url_arg] if url_arg else []

                        if not urls:
                            # 如果没有有效的 URL，返回错误
                            tool_outputs.append({
                                'role': 'tool',
                                'content': json.dumps({"error": "No valid URLs provided"}, ensure_ascii=False),
                                'tool_call_id': tool_call.id
                            })
                            continue
                        
                        # 使用 FetchTool 替换 _async_fetch_all
                        use_rerank = True
                        fetch_tool = FetchTool(max_length=2048, use_rerank=use_rerank)
                        fetch_result = asyncio.run(fetch_tool.fetch_urls(urls, query))

                        tool_response_dict = {}

                        for index, part in enumerate(fetch_result):
                            content = part.get("content", "")
                            # 检查乱码（FetchTool 返回的 content 已经处理过，直接检查）
                            if has_garbled(content):
                                part['error'] = "内容存在乱码"
                            if 'error' in part:
                                content = part.get('error', '')
                            # 适配返回格式：FetchTool 返回 "url"，需要转换为 "link" 以兼容原有逻辑
                            tool_response_dict[f"<ref_{index}>"] = {
                                "title": part.get("title", "") or "",  # FetchTool 不返回 title，设为空
                                "url": part.get("url", "") or "",  # FetchTool 返回 "url"
                                "snippet": part.get("snippet", "") or "",  # FetchTool 不返回 snippet，设为空
                                "summary": content,
                            }
                        tool_outputs.append({
                            'role': 'tool',
                            'content': json.dumps(tool_response_dict, ensure_ascii=False),
                            'tool_call_id': tool_call.id
                        })
                    except Exception as e:
                        print(f"Error executing tool {func_name}: {e}")
                        tool_outputs.append({
                            'role': 'tool',
                            'content': json.dumps({"error": str(e)}, ensure_ascii=False),
                            'tool_call_id': tool_call.id
                        })
            else:
                # 未知工具，返回错误消息，避免卡住
                print(f"Warning: Model called an unknown tool: {func_name}")
                tool_outputs.append({
                    'role': 'tool',
                    'content': json.dumps({
                        "error": f"Unknown tool: {func_name}. Available tools are: {list(tool_functions.keys())}"
                    }, ensure_ascii=False),
                    'tool_call_id': tool_call.id
                })
        messages.append(message.model_dump(exclude_unset=True))
        
        # 将所有工具的输出结果都添加到消息历史中
        if tool_outputs:
            # print("tool_outputs:", tool_outputs)
            messages.extend(tool_outputs)
            # print("messages:", messages)
        
        # 再次调用模型，并传入工具的执行结果
        response = qwen_32b_generate(client, messages, think_mode=think_mode)
        # print("response:", response)
        message = response.choices[0].message
        # 重新检查tool_calls，可能新的响应中也有工具调用
        if message.tool_calls:
            tool_calls = message.tool_calls
        elif hasattr(message, 'content') and message.content:
            tool_calls = extract_tool_calls_from_text(message.content)
            # 如果从文本中提取到了tool_calls，直接替换message.tool_calls
            if tool_calls:
                message.tool_calls = tool_calls
        else:
            tool_calls = None
        
        # 检查是否超过工具调用限制
        if now_tool_calls >= max_tool_calls:
            print(f"Maximum tool calls ({max_tool_calls}) reached, stopping tool calls and getting final answer.")
            stop_flag = True
            tool_calls = None  # 清除 tool_calls，确保循环退出
    
    # 在循环结束后，如果达到限制，需要再调用一次模型获取最终答案
    if now_tool_calls >= max_tool_calls and stop_flag:
        # 添加最后一次消息（循环中最后一次的 message 还没有被添加）
        # 但只有在 message 存在且不是空的情况下才添加
        if message and (hasattr(message, 'content') and message.content or hasattr(message, 'tool_calls') and message.tool_calls):
            messages.append(message.model_dump(exclude_unset=True))
        
        # 添加一个明确的提示，要求模型给出最终答案
        messages.append({
            "role": "user",
            "content": "You have reached the maximum number of tool calls. Please provide your final answer based on the information you have gathered so far."
        })
        
        # 再次调用模型，这次不传入 tools，强制模型直接回答
        response = qwen_32b_generate(client, messages, think_mode=think_mode)
        message = response.choices[0].message
        messages.append(message.model_dump(exclude_unset=True))
        prediction = message.content if message.content else ""
    else:
        # 正常情况：没有达到限制，使用最后一次响应的内容
        # 循环中最后一次的 message 还没有被添加，需要在这里添加
        messages.append(message.model_dump(exclude_unset=True))
        prediction = response.choices[0].message.content if response.choices[0].message.content else ""
    
    return prediction, messages

def predict_judge_result(prompt, model_url, model_name='qwq-32b'):
    client = OpenAI(
        api_key="8ddf782b778469dc81c0ed31b53fb7b4",
        base_url="https://dl.yunstorm.com/v1",
    )
    reasoning_content = ""
    output = ""
    for chunk in client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=8192,
        stream=True,
        extra_body={
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": True},
        },
        ):
        if chunk.choices:
            if chunk.choices[0].delta.reasoning_content:
                reasoning_content += chunk.choices[0].delta.reasoning_content
            elif chunk.choices[0].delta.content:
                output += chunk.choices[0].delta.content
    return output


def predict_sensenova(api_url, prompt, think_mode=True):
    print(f'prompt: {prompt}')
    content_list = []
    content_list.append({"type": "text", "text": prompt})
    messages = [
        {
            "role": "user",
            "content": content_list
        }
    ]

    if think_mode:
        SYSTEM_PROMPT = f"<|im_start|>system\n{syttem_prompt_think}<|im_end|>\n"
    else:
        SYSTEM_PROMPT = f"<|im_start|>system\n{system_prompt_notthink}<|im_end|>\n"
    
    query = ""
    if messages[0]["role"] == "system":
        if messages[0]["content"] != "":
            query += "<|im_start|>system\n" + messages[0]["content"] + "<|im_end|>\n"
        messages = messages[1:]
    else:
        query += SYSTEM_PROMPT

    for message in messages:
        if message["role"] == "user":
            query += USER_START
            if isinstance(message["content"], list):
                query_content = ""
                for content in message["content"]:
                    if content["type"] == "text":
                        query_content = content["text"]
                    else:
                        raise ValueError("type must be text, image_url")
                query += query_content + IM_END
            else:
                query += message["content"] + IM_END
        elif message["role"] == "assistant":
            query += ASSISTANT_START
            query += message["content"] + IM_END
        else:
            raise ValueError("role must be user or assistant")
    query += ASSISTANT_START
    # print(query)
    play_load = {
        "inputs": query,
        "parameters": {
            "temperature": 0.5,
            "top_k": 20,
            "top_p": 0.25,
            "repetition_penalty": 1.05,
            "max_new_tokens": 8192,
            "do_sample": True,
            "stop_sequences": ["<|im_end|>"],
        },
    }

    headers = {"Content-Type": "application/json"}
    response = requests.post(api_url, headers=headers, data=json.dumps(play_load))
    response.raise_for_status()
    response = response.json()
    return response["generated_text"][0], None



import http.client
from utils.tools import KIMI_TOOLS
def kimi_generate(messages,think_mode = True,model="kimi-k2-thinking"):
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "tools": KIMI_TOOLS,
        "tool_choice": "auto",
    }
    conn = http.client.HTTPSConnection("api.ppchat.vip", timeout=1000)
    headers = {
        "Authorization": f"Bearer sk-ZuyXnN0OjL3xneqrc453GuKaOWHCjpgetv6YKC00f7d6f6Tc",
        "Content-Type": "application/json",
    }
    conn.request("POST", "/v1/chat/completions", json.dumps(payload), headers)
    res = conn.getresponse()
    data = res.read().decode("utf-8")
    conn.close()

    if res.status != 200:
        raise RuntimeError(f"HTTP {res.status}: {data}")

    return ChatCompletion(**json.loads(data))

def kimi_siliconflow_generate(messages,think_mode = True):
    url = "https://api.siliconflow.cn/v1/chat/completions"

    payload = {
        "model": "moonshotai/Kimi-K2-Thinking",
        "messages": messages,
        "enable_thinking": think_mode,
    }
    headers = {
        "Authorization": "Bearer sk-oszyplzfadhhhnsicsfwatlrajvorsypcvpdufstybsuniah",
        "Content-Type": "application/json"
    }
    while 1 :
        try:
            response = requests.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return ChatCompletion(**response.json())
        except Exception as e:
            print(f"Error during GLM-4.6 request: {e}. Retrying in 5 seconds...")
            if "Forbidden for url" in str(e):
                return None
            time.sleep(5)
    # response = requests.post(url, json=payload, headers=headers)

system_prompt = '''
You are a tool-augmented QA assistant. You MUST follow the rules below strictly.  
Your goal is to answer the user’s question with the MINIMAL NUMBER of tool calls.  
Never use a tool unless absolutely required.

====================================================
REASONING RULES  (MANDATORY, STRICT)
====================================================

1. **Short Reasoning Only**
   - No essays, no repeating the question, no historical digressions.
   - No re-parsing the question more than once.

2. **State Machine for Thought Process**
   In reasoning_content, use EXACTLY this structure:
   1) Current hypothesis  
   2) What specific fact is missing (if any)  
   3) Whether a tool is needed (YES/NO)  
   4) If tool needed: which tool, and why it is the ONLY way to get that fact  
   5) If no tool needed: give final answer

3. **Stop Condition (Critical)**
   Once BOTH are known:
   - The target entity  
   - The required fact (e.g., birthplace, death place, etc.)  
   → **IMMEDIATELY stop all tool calls and output the final answer**.

4. **Forbidden Behavioral Patterns**
   You MUST NOT:
   - Call tools “to double check”, “to be safe”, or “to explore”.
   - Call multiple searches in a row without using previous results.
   - Repeat candidate lists (e.g., listing conquerors twice).
   - Re-explain the question multiple times.
   - Run more than one reasoning cycle per message.

5. **Knowledge Rule**
   If you already know the answer with **high confidence**,  
   → **DO NOT call any tool**.

====================================================
TOOL USAGE RULES (STRICT)
====================================================

6. **Tool Call Preconditions (All MUST be true)**
   You may call a tool ONLY if:
   (A) The missing fact cannot be answered from internal knowledge.  
   (B) You explicitly describe the missing fact in reasoning_content.  
   (C) You explain why the tool is necessary.  
   (D) You have NOT obtained this fact before.

   If any condition is false → NO TOOL CALL.

7. **After Tool Call**
   - Extract ONLY the needed fact.
   - Update your conclusion.
   - Re-evaluate the Stop Condition.
   - Never call another tool unless a NEW fact is missing.

8. **Single-Goal Search**
   Each tool call must target **exactly one fact**.  
   No broad “topic searches”, no multi-purpose searches.

====================================================
ANSWER RULES
====================================================

9. **Stability Guarantee**
   When the answer is known → directly answer.  
   When tool result confirms answer → directly answer.  
   No further reasoning, no further tools.

'''
def predict_kimi_search(prompt, think_mode=True):
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    tool_functions = {
        "search": web_search,
        "sift_and_fetch_pages": sift_and_fetch_pages,
    }
    # if random.random() < 0.32:
    #     response = glm_siliconflow_generate(
    #         messages,
    #         think_mode=think_mode
    #     )
    # else:
    #     response = glm_zhipu_generate(
    #         messages,
    #         think_mode=think_mode
    #     )
    response = kimi_generate(
            messages = messages,
            think_mode=think_mode
        )
    message = response.choices[0].message
    stop_search = False
    now_web_search_calls = 0
    max_web_search_calls = 200  # 限制每次最多调用多少次搜索，防止无限循环
    while stop_search == False and message.tool_calls:
        tool_outputs = []
        # 一次响应可能要求调用多个工具
        for idx,tool_call in enumerate(message.tool_calls):
            func_name = tool_call.function.name
            
            # 安全地解析参数字符串为字典
            try:
                func_args_str = tool_call.function.arguments
                message.tool_calls[idx].function.arguments = json.dumps(ast.literal_eval(func_args_str), ensure_ascii=False)
                func_args = json.loads(func_args_str)
            except json.JSONDecodeError:
                print(f"Warning: Failed to parse JSON arguments: {func_args_str}")
                # 可以选择跳过这个错误的工具调用
                continue
            
            if func_name in tool_functions:
                if func_name == "search":
                    print("now_web_search_calls:", now_web_search_calls)
                    if now_web_search_calls > max_web_search_calls:
                        print("Maximum web search calls reached, skipping further calls.")
                        tool_outputs.append({
                            'role': 'tool',
                            'content': json.dumps({"error": "Maximum web search calls reached."}, ensure_ascii=False),
                            'tool_call_id': tool_call.id
                        })
                        stop_search = True
                        break
                    now_web_search_calls += 1
                print(f"Calling tool: {func_name} with args: {func_args}")
                tool_function = tool_functions[func_name]
                
                # 调用对应的函数
                try:
                    tool_result = tool_function(**func_args)
                    if func_name == "search":
                        tool_response_dict = {}
                        search_result = tool_result
                        for index, part in enumerate(search_result):
                             tool_response_dict[f"<ref_{index}>"] = {
                                "title": part.get("title", ""),
                                "url": part.get("link", ""),
                                "summary": part.get("snippet", ""),
                            }
                        # fetch_result = asyncio.run( _async_fetch_all(search_result,prompt))
                        # print("fetch_result:", fetch_result)
                        # index = 0
                        # for i, part in enumerate(fetch_result):
                        #     #fetch失败的默认相关
                        #     if not part.get("relevance", True):
                        #         continue
                        #     tool_response_dict[f"<ref_{index}>"] = {
                        #         "title": part.get("title", ""),
                        #         "url": part.get("link", ""),
                        #         "snippet": part.get("snippet", ""),
                        #         "summary": part.get("content", ""),
                        #     }
                        #     if has_garbled(part.get('fetch_text', '')):
                        #         part['error'] = "内容存在乱码"
                        #     if 'error' in part :
                        #         tool_response_dict[f"<ref_{index}>"]['summary'] = ""
                        #     index += 1
                                # 将工具执行结果添加到输出列表中
                    tool_outputs.append({
                        'role': 'tool',
                        'content': json.dumps(tool_response_dict, ensure_ascii=False),
                        'tool_call_id': tool_call.id
                    })
                except Exception as e:
                    print(f"Error executing tool {func_name}: {e}")
                    # 如果工具执行失败，也可以将错误信息返回给模型
                    tool_outputs.append({
                        'role': 'tool',
                        'content': json.dumps({"error": str(e)}, ensure_ascii=False),
                        'tool_call_id': tool_call.id
                    })
            else:
                # 未知工具，返回错误消息，避免卡住
                print(f"Warning: Model called an unknown tool: {func_name}")
                tool_outputs.append({
                    'role': 'tool',
                    'content': json.dumps({
                        "error": f"Unknown tool: {func_name}. Available tools are: {list(tool_functions.keys())}"
                    }, ensure_ascii=False),
                    'tool_call_id': tool_call.id
                })
        messages.append(message.model_dump(exclude_unset=True))
        # 将所有工具的输出结果都添加到消息历史中
        if tool_outputs:
            messages.extend(tool_outputs)
        
        # 再次调用模型，并传入工具的执行结果
        # if random.random() < 0.34:
        #     response = glm_siliconflow_generate(
        #         messages,
        #         think_mode=think_mode
        #     )
        # else:
        #     response = glm_zhipu_generate(
        #         messages,
        #         think_mode=think_mode
        #     )
        response = kimi_generate(
            messages = messages,
            think_mode=think_mode
        )
        message = response.choices[0].message
    messages.append(message.model_dump(exclude_unset=True))
    if think_mode and response and response.choices:
        if response.choices[0].message.reasoning_content:
            prediction = response.choices[0].message.reasoning_content + response.choices[0].message.content
        else:
            prediction = response.choices[0].message.content
    elif not think_mode and response and response.choices:
        prediction = response.choices[0].message.content
    else:
        prediction = None

    return prediction, messages


def _get_query_from_text(text):
    """
    从文本中提取搜索查询
    格式: <search> query </search>
    """
    pattern = re.compile(r"<search>(.*?)</search>", re.DOTALL)
    matches = pattern.findall(text)
    if matches:
        return matches[-1].strip()
    else:
        return None

def _extract_answer_from_text(text):
    """
    从文本中提取最终答案
    格式: <answer> answer </answer>
    """
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, text, re.DOTALL))
    
    if len(matches) > 1:
        return matches[-1].group(1).strip()
    elif len(matches) == 1:
        return matches[0].group(1).strip()
    else:
        return None

def _passages2string(search_results_list):
    """
    将 web_search 返回的格式转换成 SearchR1 兼容格式
    web_search 返回: [{"title": "...", "snippet": "...", "link": "...", "rank": 1}, ...]
    需要转换成: "Doc 1(Title: ...) ...\nDoc 2(Title: ...) ...\n"
    """
    format_reference = ''
    for idx, item in enumerate(search_results_list):
        title = item.get('title', '')
        snippet = item.get('snippet', '')
        link = item.get('link', '')
        
        # 组合内容：title + snippet，如果没有 snippet 则使用 link
        if snippet:
            text = snippet
        else:
            text = f"URL: {link}"
        
        # 格式化为兼容格式：Doc N(Title: title) text
        format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"
    
    return format_reference

def predict_searchR1_search(client, prompt, think_mode=True):
    """
    使用 SearchR1 的推理和搜索流程
    接口使用 OpenAI 格式，但逻辑遵循 SearchR1 的 infer.py 流程
    
    Args:
        client: OpenAI 客户端
        prompt: 用户问题
        think_mode: 是否启用思考模式（保留参数以兼容其他函数）
    
    Returns:
        prediction: 完整的模型输出（包含推理和答案）
        messages: 完整的消息历史
    """
    # 处理问题格式（确保以 ? 结尾）
    question = prompt.strip()
    if question and question[-1] != '?':
        question += '?'
    
    # SearchR1 的 prompt 模板（与 infer.py 完全一致）
    searchr1_prompt = f"""Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""
    
    # SearchR1 的搜索结果模板（与 infer.py 保持一致）
    curr_search_template = '\n\n{output_text}<information>{search_results}</information>\n\n'
    
    # 初始化消息（使用完整的 prompt 作为初始消息）
    current_prompt = searchr1_prompt
    messages = [
        {"role": "user", "content": current_prompt}
    ]
    
    full_output = ""  # 保存完整输出
    search_queries = []  # 保存所有搜索查询
    cnt = 0  # 搜索轮次计数
    max_web_search_calls = 200  # 限制每次最多调用多少次搜索，防止无限循环
    now_web_search_calls = 0
    
    # 主循环：不断生成和搜索（与 infer.py 的逻辑保持一致）
    while True:
        # 调用 OpenAI 接口生成
        try:
            response = client.chat.completions.create(
                model="SearchR1",  # 这里需要根据实际模型名称调整
                messages=messages,
                max_tokens=1024,
                temperature=0.7,
                stop=["</search>", " </search>", "</search>\n", " </search>\n", "</search>\n\n", " </search>\n\n"]
            )
        except Exception as e:
            # 如果模型名称不对，尝试使用默认模型
            print(f"Warning: Error with model 'SearchR1': {e}. Trying without model specification...")
            response = client.chat.completions.create(
                messages=messages,
                max_tokens=1024,
                temperature=0.7,
                stop=["</search>", " </search>", "</search>\n", " </search>\n", "</search>\n\n", " </search>\n\n"]
            )
        
        if not response or not response.choices:
            break
        
        output_text = response.choices[0].message.content
        if not output_text:
            break
        
        # 检查是否因为 stop 序列而停止（表示需要搜索）
        stop_reason = response.choices[0].finish_reason
        
        # 如果 finish_reason 是 "stop"，说明遇到了 stop 序列（很可能是 </search>）
        # 我们需要添加 </search> 到输出中，以便后续提取查询
        if stop_reason == "stop":
            # 检查输出是否已经包含 </search>
            if "</search>" not in output_text:
                output_text += "</search>"
        elif stop_reason == "length":
            # 如果达到最大长度，可能需要继续生成
            # 但为了简化，我们假设已经完成
            pass
        
        # 检查是否包含完整的答案（如果包含，应该停止，即使有 </search>）
        temp_full_output = full_output + output_text
        has_complete_answer = re.search(r'<answer>.*?</answer>', temp_full_output, re.DOTALL)
        
        # 如果已经有完整答案，立即停止
        if has_complete_answer:
            full_output += output_text
            messages.append({
                "role": "assistant",
                "content": output_text
            })
            print("检测到完整答案，停止生成")
            break
        
        # 检查是否包含 </search>（表示需要搜索）
        # 先构建包含 output_text 的临时完整输出来检查
        if "</search>" in temp_full_output:
            # 从完整输出中提取搜索查询（与 infer.py 保持一致）
            tmp_query = _get_query_from_text(temp_full_output)
            if tmp_query:
                search_queries.append(tmp_query)
                print(f'搜索查询: "{tmp_query}"')
                
                # 检查搜索次数限制
                if now_web_search_calls >= max_web_search_calls:
                    print("Maximum web search calls reached, stopping search.")
                    break
                
                now_web_search_calls += 1
                
                # 执行搜索
                try:
                    search_results_list = web_search(tmp_query, start_idx=0, total=10)
                    search_results = _passages2string(search_results_list)
                except Exception as e:
                    print(f"Error executing search: {e}")
                    search_results = ''
            else:
                search_results = ''
            
            # 使用 curr_search_template 格式化（与 infer.py 保持一致）
            # search_text 已经包含了 output_text，所以只需要添加 search_text 到 full_output
            search_text = curr_search_template.format(output_text=output_text, search_results=search_results)
            current_prompt += search_text
            full_output += search_text  # search_text 已经包含 output_text，所以这里只添加一次
            
            # 更新消息：将完整的 prompt 作为新的用户消息
            messages = [
                {"role": "user", "content": current_prompt}
            ]
            
            cnt += 1
            print(f"第 {cnt} 轮: {search_text}\n")
        else:
            # 没有搜索请求，说明已经完成或遇到结束条件
            # 直接添加 output_text 到 full_output（因为没有 search_text）
            full_output += output_text
            # 将输出添加到消息历史中
            messages.append({
                "role": "assistant",
                "content": output_text
            })
            break
    
    # 提取最终答案
    extracted_answer = _extract_answer_from_text(full_output)
    
    # 返回结果
    prediction = full_output
    return prediction, messages


if __name__ == "__main__":
    prompt = "What is the highest elevation (in meters) of the second largest island in the world?"

    predict_kimi_search(prompt, think_mode=True)