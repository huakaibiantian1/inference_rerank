import requests
import json
import asyncio
from concurrent.futures import ProcessPoolExecutor
import trafilatura
import cchardet
from urllib.parse import urlparse
import httpx
from loguru import logger
from openai import OpenAI
import random
import time
import os
import re
import tiktoken
from typing import Optional, List
from fetch_url_package import fetch, fetch_async,FetchConfig, ExtractionMethod, DomainCache

def build_headers(url: str) -> dict:
    parsed = urlparse(url)
    host = parsed.netloc
    headers = {
        "Host": host,
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
        "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8,zh;q=0.7",
        "Accept-Encoding": "gzip, deflate, br",
        "DNT": "1",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Cache-Control": "max-age=0",
        "Referer": "https://www.google.com/"
    }
    return headers

system_prompt_notthink = '你是商汤科技开发的日日新多模态大模型，英文名叫Sensechat，是一个有用无害的人工智能助手。'
syttem_prompt_think= '你是商汤科技开发的日日新融合模态大模型，英文名叫SenseNova，是一个有用无害的人工智能助手。\nReason step by step and place the thought process within the <think></think> tags, and provide the final conclusion at the end.'

USER_START = "<|im_start|>user\n"
ASSISTANT_START = "<|im_start|>assistant\n"
IM_END = "<|im_end|>\n"
IMG_TAG = "<img></img>\n"
AUDIO_TAG = "<audio></audio>\n"

basemodel_url = "http://10.119.31.145:8000"
def predict_sensenova(api_url, prompt, think_mode=True):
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
    return response["generated_text"][0]

def predict_qwq(api_url, prompt,model_name='QwQ-32B'):
    client = OpenAI(
        api_key='sk-test',
        base_url=api_url + '/v1',
    )
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=8192
    )
    return response.choices[0].message.content

def predict_openai(prompt, model_name,think_mode=True):
    client = OpenAI(
        api_key="8ddf782b778469dc81c0ed31b53fb7b4",
        base_url="https://dl.yunstorm.com/v1",
    )
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=8192,
        extra_body={
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": think_mode},
        },
    )
    return response.choices[0].message.content

def predict_openai_stream(prompt, model_name,think_mode=True):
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
            "chat_template_kwargs": {"enable_thinking": think_mode},
        },
        ):
        if chunk.choices:
            if chunk.choices[0].delta.reasoning_content:
                reasoning_content += chunk.choices[0].delta.reasoning_content
            elif chunk.choices[0].delta.content:
                output += chunk.choices[0].delta.content
    return output

def has_garbled(s: str, ratio: float = 0.25) -> bool:
    if not s:                       # 空串直接返回
        return False
    if '\uFFFD' in s:          # 一旦发现 � 直接判乱码
        return True
    # 1. 准备好“合法字符”表
    ok = (
        set(range(0x4E00, 0x9FFF + 1)) |          # 汉字
        set(range(0x20, 0x7E + 1)) |              # 可见 ASCII
        {0x3001, 0x3002, 0xFF01, 0xFF0C, 0xFF1B,  # 中文标点
         0xFF1A, 0x201C, 0x201D, 0x2018, 0x2019,
         0xFF08, 0xFF09, 0x3010, 0x3011, 0x300A,
         0x300B, 0x2026, 0x2014}
    )

    # 2. 一趟计数
    bad = 0
    for ch in s:
        if ord(ch) not in ok:
            bad += 1
            # 提前剪枝：只要提前超过阈值就立即返回
            if bad > ratio * len(s):
                return True

    return bad > ratio * len(s)

# 初始化 tiktoken encoder
try:
    _tokenizer = tiktoken.get_encoding("cl100k_base")
except Exception:
    _tokenizer = None

def _num_tokens_from_string(string: str) -> int:
    """计算文本的 token 数量"""
    if _tokenizer is None:
        return len(string) // 4  # 粗略估计
    try:
        return len(_tokenizer.encode(string))
    except Exception:
        return 0

def remove_text_links(text: str) -> str:
    """移除markdown格式的链接,保留链接文本"""
    return re.sub(r'\[(.*?)\]\((.*?)\)', r'\1', text)

def fetch_page_content(url: str, with_api_key=True) -> str:
    """使用jina-ai的fetch API获取网页内容"""
    jina_api_key = "jina_178c844826e446c8a4a182efbe2365c4aGLMbJTs5NaaDA7C1Pm1uen5NE7b"
    fetch_url = f"https://r.jina.ai/{url}"
    
    if with_api_key:
        fetch_headers = {
            "Authorization": f"Bearer {jina_api_key}"
        }
    else:
        fetch_headers = {}

    try:
        response = requests.get(fetch_url, headers=fetch_headers, timeout=30)
        if response.status_code == 200:
            return response.text
        else:
            return ""
    except Exception as e:
        logger.warning(f"Jina-ai fetch error for '{url}': {e}")
        return ""

def naive_merge(
    sections: str | list,
    chunk_token_num: int = 256,
    delimiter: str = "\n。；！？",
    overlapped_percent: int = 0
) -> list[str]:
    """
    将文本分块，参照 fetch_tool.py 中的实现
    """
    if not sections:
        return []
    if isinstance(sections, str):
        sections = [sections]
    if isinstance(sections[0], str):
        sections = [(s, "") for s in sections]
    
    cks = [""]
    tk_nums = [0]

    def add_chunk(t: str, pos: str = ""):
        nonlocal cks, tk_nums
        tnum = _num_tokens_from_string(t)
        if not pos:
            pos = ""
        if tnum < 8:
            pos = ""
        
        threshold = chunk_token_num * (100 - overlapped_percent) / 100.
        
        if cks[-1] == "" or tk_nums[-1] > threshold:
            cks.append(t)
            tk_nums.append(tnum)
        else:
            cks[-1] += t
            tk_nums[-1] += tnum

    # 检查自定义分隔符
    custom_delimiters = [m.group(1) for m in re.finditer(r"`([^`]+)`", delimiter)]
    has_custom = bool(custom_delimiters)
    
    if has_custom:
        custom_pattern = "|".join(
            re.escape(t) for t in sorted(set(custom_delimiters), key=len, reverse=True)
        )
        cks, tk_nums = [], []
        for sec, pos in sections:
            split_sec = re.split(r"(%s)" % custom_pattern, sec, flags=re.DOTALL)
            for sub_sec in split_sec:
                if re.fullmatch(custom_pattern, sub_sec or ""):
                    continue
                text = "\n" + sub_sec
                local_pos = pos
                if _num_tokens_from_string(text) < 8:
                    local_pos = ""
                if local_pos and text.find(local_pos) < 0:
                    text += local_pos
                cks.append(text)
                tk_nums.append(_num_tokens_from_string(text))
        return cks
    
    # 默认模式
    for sec, pos in sections:
        add_chunk("\n" + sec, pos)
    
    return cks[1:]

def rerank_content(query: str, texts: List[str], max_retries: int = 3, top_k: int = 2) -> Optional[str]:
    """
    调用 rerank API 对文本进行重排序，返回合并后的相关内容
    参照 fetch_tool.py 中的实现
    """
    rerank_api_url = os.getenv("RERANK_API_URL", "http://10.119.29.248:8000/rerank")
    
    for attempt in range(max_retries):
        try:
            payload = {
                "query": query,
                "texts": texts,
                "use_embedding": False,
                "top_k": top_k,
                "threshold": 0.0
            }
            response = requests.post(rerank_api_url, json=payload, timeout=60)
            
            if response.status_code != 200:
                logger.warning(f"Rerank API failed (attempt {attempt + 1}/{max_retries}): {response.status_code}, {response.text}")
                if attempt < max_retries - 1:
                    time.sleep((attempt + 1) * 2)
                    continue
                return None
            
            result = response.json()
            if result and "results" in result:
                results = result["results"]
                if results:
                    reranked_texts = [item["text"] for item in results]
                    merged_content = "##".join(reranked_texts)
                    logger.debug(f"Rerank successful, returned {len(reranked_texts)} relevant chunks")
                    return merged_content
                else:
                    return None
            else:
                logger.warning(f"Invalid rerank response format: {result}")
                if attempt < max_retries - 1:
                    time.sleep((attempt + 1) * 2)
                    continue
                return None
        except Exception as e:
            logger.error(f"Exception during rerank (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep((attempt + 1) * 2)
                continue
            return None
    
    return None

def summarize_with_llm(question,text_to_summarize: str) -> str:
    """
    使用语言模型对给定文本进行总结。
    """
    user_content = f"""
    仅基于 Content 判断它能否回答 Question。
    - 若不能回答：输出字符串 "SKIPING"（只输出这几个字母）。
    - 若能回答：输出不超过300字的原文/近原文片段作为答案，不得添加外部信息。

    输入：
    - Question: {question}
    - Content: {text_to_summarize}
    """ 
    # print("text_to_summarize:", text_to_summarize)
    # if len(text_to_summarize) > 1500:
    #     text_to_summarize = text_to_summarize[:1500] + "...(内容过长被截断)"
    # return {"relevance": True, "key_information": text_to_summarize}
    try_time = 3
    while try_time >0:
        try:

            # response = predict_sensenova(basemodel_url, user_content, think_mode=False)
            # response = predict_qwq(basemodel_url, user_content)
            response = predict_openai_stream(user_content,"qwq-32b")
            response = response.split('</think>')[-1]
            print(f"[DEBUG] summarize_with_llm: LLM response (first 500 chars): {response[:500]}")
            print(f"[DEBUG] summarize_with_llm: Question='{question}', Content length={len(text_to_summarize) if text_to_summarize else 0}")
            if "SKIPING" in response.upper():
                # print("text_to_summarize:", text_to_summarize)
                print("response", response)
                if len(text_to_summarize) > 0:
                    print("text_to_summarize yes")

                print(f"[WARNING] summarize_with_llm: LLM returned SKIP - Content cannot answer Question")
                print(f"[WARNING] summarize_with_llm: Question='{question}'")
                print(f"[WARNING] summarize_with_llm: Content preview (first 200 chars): {text_to_summarize[:200] if text_to_summarize else 'Empty'}")
                return {"relevance": False, "key_information": ""}
            else:
                return {"relevance": True, "key_information": response.strip()}
        except Exception as e:
            logger.error("使用模型进行总结时出错: {}", e)
            time.sleep(5)
            try_time -= 1
    return {"relevance": True, "key_information": ""}

def process_html_and_summarize(html, user_question):
    """
    在一个独立的进程中提取文本并进行总结。
    这是一个同步函数。
    """
    # 注意：这里我们不能直接使用异步的 extract_text，所以需要修改
    # trafilatura.extract 本身是同步的，所以可以直接调用
    text = trafilatura.extract(
        html, include_comments=False, include_images=False,
        include_tables=False, favor_precision=True
    )

    # if text and len(text) > 1500:
    if text:
        output = summarize_with_llm(user_question, text) 
        try:
            relevance = output.get("relevance", True)
            summarized_text = output.get("key_information", "")
            return relevance , text , summarized_text
        except Exception as e:
            logger.error("解析总结结果时出错: {}", e)
    # elif text:
    #     return text , text
    else:
        return None , None , None


def process_text_and_summarize(text_content, question):
    """
    处理纯文本内容并进行总结。
    这是一个同步函数，用于在进程池中执行。
    """
    output = summarize_with_llm(question, text_content)
    print("summarizeoutput:", output)
    relevance = output.get("relevance", True)
    summarized_text = output.get("key_information", "")
    return relevance, text_content, summarized_text


async def fetch_and_process_one(session, search_result, user_question, executor, use_rerank=True):
    """
    处理单个URL，获取内容并进行rerank（如果启用）
    
    Args:
        session: httpx session（保留以兼容现有代码）
        search_result: 包含 'link' 字段的字典
        user_question: 用户问题，用于rerank
        executor: ProcessPoolExecutor（保留以兼容现有代码）
        use_rerank: 是否使用rerank，如果为True且user_question存在，则进行rerank
    """
    url = search_result.get('link', '')
    # 确保 url 是字符串，如果是列表则取第一个元素
    if isinstance(url, list):
        url = url[0] if url else ""
    if not isinstance(url, str) or not url:
        search_result['error'] = f"Invalid URL: {url}"
        search_result['link'] = url  # 确保包含 link 字段
        return search_result
    try:
        # --- 使用 fetch_url_package 的 fetch 函数 ---
        # 创建缓存配置
        cache = DomainCache(
            cache_file="/tmp/fetch_cache.json",
            ttl=86400,  # 24 hours
            failure_threshold=3
        )
        
        # 配置 fetch 设置
        fetch_config = FetchConfig(
            # Retry settings
            max_retries=5,
            retry_delay=2.0,
            
            # Timeout settings
            timeout=60.0,
            connect_timeout=15.0,
            
            # Extraction settings
            extraction_method=ExtractionMethod.SIMPLE,
            
            # Cache settings
            use_cache=True,
            cache=cache,
            
            # Return HTML along with extracted content
            return_html=False,  # 不需要 HTML，直接使用提取的内容
            blocked_domains=['youtube.com', 'zhihu.com']
        )
        
        # 在异步函数中调用同步的 fetch 函数
        loop = asyncio.get_running_loop()
        fetch_result = await fetch_async(url, config=fetch_config)

        content = ""
        if fetch_result.success:
            content = getattr(fetch_result, 'content', '') or ''
        elif fetch_result.error_type == "404":
            logger.info(f"URL '{url}' returned 404, skipping.")
            search_result['error'] = "URL returned 404 Not Found."
            search_result['content'] = "URL returned 404 Not Found."
            search_result['link'] = url  # 确保包含 link 字段
            return search_result
        else:
            # 其它失败再走降级
            content = await loop.run_in_executor(executor, fetch_page_content, url, False)
            if content.strip():
                logger.info(f"Used free jina for '{url}'")
            else:
                logger.info(f"Used paid jina for '{url}'")
                content = await loop.run_in_executor(executor, fetch_page_content, url, True)

        if not content.strip():
            logger.warning(f"Failed to fetch/extract content for URL '{url}'")
            search_result['error'] = "Failed to fetch or extract content from the URL."
            search_result['content'] = "Failed to fetch or extract content from the URL."
            search_result['link'] = url  # 确保包含 link 字段
            return search_result
        
        # 移除markdown链接
        content = remove_text_links(content)
        
        # 根据配置决定是否使用 rerank 召回
        final_content = content
        
        if use_rerank and user_question:
            # 对网页内容进行分块和rerank召回
            chunks = naive_merge(content, chunk_token_num=256, delimiter="`\n`")
            chunks = naive_merge(chunks, chunk_token_num=256)
            logger.debug(f"Chunking for '{url}' created {len(chunks)} chunks")
            
            if not chunks:
                logger.warning(f"No chunks created for: {url}, using original content")
            else:
                # 调用rerank API
                reranked_content = rerank_content(user_question, chunks, top_k=2)
                
                if not reranked_content:
                    logger.info(f"No relevant content after rerank for: {url}")
                    final_content = "No relevant content found after rerank for this URL"
                else:
                    # 使用rerank后的内容
                    final_content = reranked_content
                    logger.debug(f"Using reranked content for: {url}")
        
        # 设置返回结果
        search_result['relevance'] = True
        search_result['fetch_text'] = content
        search_result['content'] = final_content
        search_result['link'] = url  # 确保包含 link 字段
        
        return search_result
    except Exception as e:
        logger.exception("Failed to fetch URL: {}", url)
        logger.error("Exception: {}", str(e))
        search_result['error'] = str(e)
        search_result['content'] = f"Error processing URL: {str(e)}"
        search_result['link'] = url  # 确保包含 link 字段
        return search_result


async def _async_fetch_all(search_results, user_question, use_rerank=True):
    """
    异步获取所有URL的内容
    
    Args:
        search_results: URL列表，每个元素是包含 'link' 字段的字典
        user_question: 用户问题，用于rerank
        use_rerank: 是否使用rerank，如果为True且user_question存在，则进行rerank
    """
    # ProcessPoolExecutor 的 max_workers 数量应该根据你的CPU核心数来定
    # 它现在是真正的并发限制器
    # 注意：现在使用 fetch_url_package 的 fetch 函数，不再需要 httpx session
    with ProcessPoolExecutor(max_workers=10) as executor:
        async with httpx.AsyncClient( 
                    follow_redirects=True,
                    max_redirects=5,  # Limit maximum redirects to 5
                    http2=True  # Enable HTTP/2 support
                ) as session:
            tasks = [fetch_and_process_one(session, result, user_question, executor, use_rerank) for result in search_results]
            return await asyncio.gather(*tasks)

async def _fetch_with_jina( url: str, with_api_key: bool=True) -> Optional[str]:
        """Fallback: fetch page content using jina-ai API (async).
        
        Args:
            url: URL to fetch
            
        Returns:
            Page content or None if failed
        """
        jina_api_key = "jina_178c844826e446c8a4a182efbe2365c4aGLMbJTs5NaaDA7C1Pm1uen5NE7b"
        if not jina_api_key:
            logger.debug("Jina API key not configured, skipping jina fallback")
            return None
            
        fetch_url = f"https://r.jina.ai/{url}"

        if with_api_key:
            headers = {
                "Authorization": f"Bearer {jina_api_key}"
            }
        else:
            headers = {}

        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(fetch_url, headers=headers, timeout=30.0)
                if response.status_code == 200:
                    logger.debug(f"Successfully fetched '{url}' via jina-ai fallback")
                    return response.text
                else:
                    logger.warning(f"Jina-ai fetch failed for '{url}': status {response.status_code}")
                    return None
        except Exception as e:
            logger.warning(f"Jina-ai fetch error for '{url}': {e}")
            return None