"""Fetch and extract content from URLs with optional reranking."""
import asyncio
import os
import re
import logging
import aiohttp
import tiktoken
import httpx
from typing import List, Dict, Any
from loguru import logger

from fetch_url_package import fetch_async, FetchConfig, ExtractionMethod

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FetchTool:
    """Tool for fetching and extracting content from web pages."""
    
    def __init__(self, max_length=2048, use_rerank=False, rerank_api_url=None):
        """Initialize Fetch tool with configuration.
        
        Args:
            max_length: Maximum token length for returned content
            use_rerank: Whether to use rerank API
            rerank_api_url: Rerank API URL, if None, will use environment variable or default
        """
        self.max_length = max_length
        
        # 初始化tokenizer
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # Rerank 配置
        self.use_rerank = use_rerank
        if rerank_api_url is not None:
            self.rerank_api_url = rerank_api_url
        else:
            self.rerank_api_url = os.getenv("RERANK_API_URL", "http://10.119.29.248:8000/rerank")
        
        # Jina API Key
        self.jina_api_key = "jina_178c844826e446c8a4a182efbe2365c4aGLMbJTs5NaaDA7C1Pm1uen5NE7b"
        
        self.fetch_config = FetchConfig(
            max_retries=3,
            retry_delay=2.0,
            timeout=60.0,
            connect_timeout=15.0,
            extraction_method=ExtractionMethod.SIMPLE,
            return_html=False,
            blocked_domains=['youtube.com', 'zhihu.com']
        )

        self.fetch_idx = 0
        
        logger.info(f"FetchTool initialized (use_rerank={self.use_rerank}, max_length={max_length})")

    def remove_text_links(self, text: str) -> str:
        """移除markdown格式的链接,保留链接文本"""
        return re.sub(r'\[(.*?)\]\((.*?)\)', r'\1', text)
    
    def count_tokens(self, text: str) -> int:
        """计算文本的token数量"""
        return len(self.tokenizer.encode(text))

    async def fetch_page_content(self, url: str, with_api_key=True) -> str:
        """使用jina-ai的fetch API获取网页内容"""
        fetch_url = f"https://r.jina.ai/{url}"
        
        if with_api_key:
            fetch_headers = {
                "Authorization": f"Bearer {self.jina_api_key}"
            }
        else:
            fetch_headers = {}

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(fetch_url, headers=fetch_headers, timeout=aiohttp.ClientTimeout(total=30)) as response:
                    if response.status == 200:
                        return await response.text()
                    else:
                        return ""
        except Exception as e:
            return ""
    
    def naive_merge(self, text_or_chunks, chunk_token_num=256, delimiter=None, overlapped_percent=0):
        """分块函数，完全按照 kimi-deepresearch 的实现"""
        if not text_or_chunks:
            return []
        
        # 统一转换为 sections 格式：[(text, pos), ...]
        if isinstance(text_or_chunks, str):
            sections = [(text_or_chunks, "")]
        else:
            if isinstance(text_or_chunks[0], str):
                sections = [(s, "") for s in text_or_chunks]
            else:
                sections = text_or_chunks
        
        cks = [""]
        tk_nums = [0]
        
        def add_chunk(t: str, pos: str = ""):
            """添加或合并 chunk"""
            nonlocal cks, tk_nums
            tnum = self.count_tokens(t)
            if not pos:
                pos = ""
            if tnum < 8:
                pos = ""
            
            threshold = chunk_token_num * (100 - overlapped_percent) / 100.
            
            # 如果当前 chunk 为空或超过阈值，创建新 chunk
            if cks[-1] == "" or tk_nums[-1] > threshold:
                # 添加 position 信息（如果存在且不在文本中）
                if pos and t.find(pos) < 0:
                    t += pos
                
                cks.append(t)
                tk_nums.append(tnum)
            else:
                # 合并到当前 chunk
                if pos and cks[-1].find(pos) < 0:
                    t += pos
                
                cks[-1] += t
                tk_nums[-1] += tnum
        
        # 检查自定义分隔符（用反引号包裹，如 "`\n`"）
        if delimiter:
            custom_delimiters = [m.group(1) for m in re.finditer(r"`([^`]+)`", delimiter)]
            has_custom = bool(custom_delimiters)
        else:
            has_custom = False
        
        if has_custom:
            # 自定义分隔符模式：按分隔符分割，不合并
            custom_pattern = "|".join(
                re.escape(t) for t in sorted(set(custom_delimiters), key=len, reverse=True)
            )
            
            cks, tk_nums = [], []
            
            for sec, pos in sections:
                # 按自定义分隔符分割
                split_sec = re.split(r"(%s)" % custom_pattern, sec, flags=re.DOTALL)
                
                for sub_sec in split_sec:
                    # 跳过分隔符本身
                    if re.fullmatch(custom_pattern, sub_sec or ""):
                        continue
                    
                    text = "\n" + sub_sec
                    local_pos = pos
                    if self.count_tokens(text) < 8:
                        local_pos = ""
                    if local_pos and text.find(local_pos) < 0:
                        text += local_pos
                    
                    # 如果分割后的 chunk 超过 chunk_token_num，需要进一步分割
                    chunk_tokens = self.count_tokens(text)
                    if chunk_tokens > chunk_token_num:
                        # 按字符数粗略分割（1 token ≈ 4 chars）
                        chunk_size = chunk_token_num * 4
                        for i in range(0, len(text), chunk_size):
                            sub_chunk = text[i:i+chunk_size]
                            sub_chunk_tokens = self.count_tokens(sub_chunk)
                            
                            # 如果仍然太大，按 token 截断
                            if sub_chunk_tokens > chunk_token_num:
                                tokens = self.tokenizer.encode(sub_chunk)
                                truncated_tokens = tokens[:chunk_token_num]
                                sub_chunk = self.tokenizer.decode(truncated_tokens)
                                sub_chunk_tokens = chunk_token_num
                            
                            cks.append(sub_chunk)
                            tk_nums.append(sub_chunk_tokens)
                    else:
                        cks.append(text)
                        tk_nums.append(chunk_tokens)
            
            return cks
        
        # 默认模式：智能合并 sections
        for sec, pos in sections:
            # 如果 section 本身超过 chunk_token_num，需要先分割
            sec_tokens = self.count_tokens(sec)
            if sec_tokens > chunk_token_num:
                # 按字符数粗略分割
                chunk_size = chunk_token_num * 4
                for i in range(0, len(sec), chunk_size):
                    sub_sec = sec[i:i+chunk_size]
                    sub_sec_tokens = self.count_tokens(sub_sec)
                    
                    # 如果仍然太大，按 token 截断
                    if sub_sec_tokens > chunk_token_num:
                        tokens = self.tokenizer.encode(sub_sec)
                        truncated_tokens = tokens[:chunk_token_num]
                        sub_sec = self.tokenizer.decode(truncated_tokens)
                        sub_sec_tokens = chunk_token_num
                    
                    add_chunk("\n" + sub_sec, pos)
            else:
                add_chunk("\n" + sec, pos)
        
        return cks[1:]  # 跳过第一个空 chunk
        
    async def rerank_content(self, query: str, texts: List[str], max_retries: int = 3) -> str:
        """调用rerank API对文本进行重排序,返回合并后的相关内容
        
        Args:
            query: 搜索查询
            texts: 分块后的文本列表
            max_retries: 最大重试次数
            
        Returns:
            重排序后合并的文本内容,如果失败返回None
        """
        import time
        
        total_start = time.time()
        for attempt in range(max_retries):
            try:
                payload = {
                    "query": query,
                    "texts": texts,
                    "use_embedding": False,
                    "top_k": 2,
                    "threshold": 0
                }
                start = time.time()
                async with aiohttp.ClientSession() as session:
                    async with session.post(self.rerank_api_url, json=payload, timeout=aiohttp.ClientTimeout(total=60)) as response:
                        end = time.time()
                        
                        if response.status != 200:
                            text = await response.text()
                            logger.error(f"Rerank API failed (attempt {attempt + 1}/{max_retries}) after {end - start:.2f}s: {response.status}, {text}")
                            if attempt < max_retries - 1:
                                wait_time = (attempt + 1) * 2
                                logger.debug(f"Waiting {wait_time} seconds before retry...")
                                await asyncio.sleep(wait_time)
                                continue
                            return None
                        
                        result = await response.json()
                
                        # 检查返回结果
                        if result and "results" in result:
                            results = result["results"]
                            if results:
                                # 提取text字段并合并(results已经按score排序)
                                reranked_texts = [item["text"] for item in results]
                                merged_content = "##".join(reranked_texts)
                                logger.debug(f"Rerank successful, returned {len(reranked_texts)} relevant chunks")
                                return merged_content
                            else:
                                return None
                        else:
                            logger.error(f"Invalid rerank response format: {result}")
                            if attempt < max_retries - 1:
                                wait_time = (attempt + 1) * 2
                                logger.debug(f"Waiting {wait_time} seconds before retry...")
                                await asyncio.sleep(wait_time)
                                continue
                            return None
                    
            except Exception as e:
                logger.error(f"Exception during rerank (attempt {attempt + 1}/{max_retries}): {e}")
                import traceback
                traceback.print_exc()
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 2
                    logger.debug(f"Waiting {wait_time} seconds before retry...")
                    await asyncio.sleep(wait_time)
                    continue
                return None
        
        return None

    async def _process_single_url(self, url: str, query: str = None) -> Dict[str, Any]:
        """处理单个URL,返回提取的内容
        
        Args:
            url: 要获取的URL
            query: 用于rerank的查询(可选)
            
        Returns:
            包含URL和处理后内容的字典,如果失败返回None
        """
        import time
        
        start = time.time()
        
        # 获取网页内容
        fetch_start = time.time()
        content = ""
        fetch_result = await fetch_async(url, config=self.fetch_config)

        if fetch_result.success:
            content = fetch_result.content
        elif fetch_result.error_type == "404":
            logger.info(f"URL '{url}' returned 404, skipping.")
            return {"url": url, "content": "URL returned 404 Not Found.", "error": "404"}
        else:
            # 降级到 jina-ai
            content = await self.fetch_page_content(url, with_api_key=False)
            if content.strip():
                logger.info(f"Used free jina for '{url}'")
            else:
                logger.info(f"Used paid jina for '{url}'")
                content = await self.fetch_page_content(url, with_api_key=True)

        if not content.strip():
            logger.warning(f"Failed to fetch/extract content for URL '{url}'")
            return {"url": url, "content": "Failed to fetch or extract content from the URL.", "error": "fetch_failed"}
        
        fetch_end = time.time()
        logger.debug(f"Fetch page took {fetch_end - fetch_start:.2f} seconds, length={self.count_tokens(content)} tokens")
        
        content = self.remove_text_links(content)
        
        # 根据配置决定是否使用 rerank 召回
        final_content = content
        
        if self.use_rerank and query:
            # 对网页内容进行分块和rerank召回
            chunk_start = time.time()
            chunks = self.naive_merge(content, chunk_token_num=256, delimiter="`\n`")
            chunks = self.naive_merge(chunks, chunk_token_num=256)
            chunk_end = time.time()
            logger.debug(f"Chunking for '{url}' took {chunk_end - chunk_start:.2f} seconds, created {len(chunks)} chunks")
            
            # # 计算并打印每个 chunk 的 token 大小
            # print(f"\n[Chunk Analysis] Total chunks: {len(chunks)}")
            # total_chunk_tokens = 0
            # for idx, chunk in enumerate(chunks):
            #     chunk_tokens = self.count_tokens(chunk)
            #     total_chunk_tokens += chunk_tokens
            #     print(f"  Chunk {idx + 1}: {chunk_tokens} tokens (length: {len(chunk)} chars)")
            # print(f"[Chunk Analysis] Total tokens in all chunks: {total_chunk_tokens}")
            # print(f"[Chunk Analysis] Original content tokens: {self.count_tokens(content)}\n")
            
            if not chunks:
                logger.warning(f"No chunks created for: {url}, using original content")
            else:
                # 调用rerank API
                rerank_start = time.time()
                reranked_content = await self.rerank_content(query, chunks)
                print(f"reranked_content length: {self.count_tokens(reranked_content)}")
                rerank_end = time.time()
                logger.debug(f"Rerank for '{url}' took {rerank_end - rerank_start:.2f} seconds")

                if not reranked_content:
                    logger.info(f"No relevant content after rerank for: {url}")
                    final_content = f"No relevant content found after rerank for this URL"
                else:
                    # 使用rerank后的内容
                    final_content = reranked_content
                    logger.debug(f"Using reranked content for: {url}")
        
        end = time.time()
        logger.debug(f"Processed URL in {end - start:.2f} seconds")
        
        return {
            "url": url,
            "content": final_content,
        }

    async def fetch_urls(self, urls: List[str], query: str = None) -> List[Dict[str, Any]]:
        """执行URL内容获取（批量）
        
        Args:
            urls: URL列表
            query: 用于rerank的查询(可选)
            
        Returns:
            包含每个URL结果的列表
        """
        import time
        
        total_start = time.time()
        
        # 使用协程并发处理所有URL
        process_start = time.time()
        tasks = [self._process_single_url(url, query) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理结果和异常
        processed_results = []
        for i, result in enumerate(results):
            url = urls[i]
            if isinstance(result, Exception):
                logger.error(f"Error processing URL {url}: {result}")
                import traceback
                traceback.print_exception(type(result), result, result.__traceback__)
                # 添加错误结果
                processed_results.append({
                    "url": url,
                    "content": f"Error: {str(result)[:200]}",
                    "error": str(result)
                })
            elif result is not None:
                processed_results.append(result)
        
        process_end = time.time()
        logger.info(f"URL processing took {process_end - process_start:.2f} seconds, {len(processed_results)}/{len(urls)} successful")
        
        total_end = time.time()
        logger.info(f"FetchTool.fetch_urls() completed in {total_end - total_start:.2f} seconds")
        
        return processed_results

