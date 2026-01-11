import json
import trafilatura
from urllib.parse import urlparse
import requests
import asyncio
import httpx
import cchardet
import os
import re
from threading import Lock

# 缓存统计（模块级别）
_search_cache_hits = 0
_search_num_requests = 0
_search_stats_lock = Lock()
def remove_text_links(text: str) -> str:
    """移除markdown格式的链接,保留链接文本"""
    return re.sub(r'\[(.*?)\]\((.*?)\)', r'\1', text)
def fetch_page_content(url: str, with_api_key=True) -> str:
    # 使用jina-ai的fetch API获取网页内容
    fetch_url = f"https://r.jina.ai/{url}"
    
    if with_api_key:
        fetch_headers = {
            "Authorization": f"Bearer {search_api_key}"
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
        return ""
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

KIMI_TOOLS = [
	{
		"type": "function", # 约定的字段 type，目前支持 function 作为值
		"function": { # 当 type 为 function 时，使用 function 字段定义具体的函数内容
			"name": "search", # 函数的名称，请使用英文大小写字母、数据加上减号和下划线作为函数名称
			"description": """ 
				通过搜索引擎搜索互联网上的内容。
				当你的知识无法回答用户提出的问题，或用户请求你进行联网搜索时，调用此工具。请从与用户的对话中提取用户想要搜索的内容作为 query 参数的值。
				搜索结果包含网站的标题、网站的地址（URL）以及网站简介。
			""", # 函数的介绍，在这里写上函数的具体作用以及使用场景，以便 Kimi 大模型能正确地选择使用哪些函数
			"parameters": { # 使用 parameters 字段来定义函数接收的参数
				"type": "object", # 固定使用 type: object 来使 Kimi 大模型生成一个 JSON Object 参数
				"required": ["query"], # 使用 required 字段告诉 Kimi 大模型哪些参数是必填项
				"properties": { # properties 中是具体的参数定义，你可以定义多个参数
					"query": { # 在这里，key 是参数名称，value 是参数的具体定义
						"type": "string", # 使用 type 定义参数类型
						"description": """
							用户搜索的内容，请从用户的提问或聊天上下文中提取。
						""" # 使用 description 描述参数以便 Kimi 大模型更好地生成参数
					}
				}
			}
		}
	}
	# {
	# 	"type": "function", # 约定的字段 type，目前支持 function 作为值
	# 	"function": { # 当 type 为 function 时，使用 function 字段定义具体的函数内容
	# 		"name": "crawl", # 函数的名称，请使用英文大小写字母、数据加上减号和下划线作为函数名称
	# 		"description": """
	# 			根据网站地址（URL）获取网页内容。
	# 		""", # 函数的介绍，在这里写上函数的具体作用以及使用场景，以便 Kimi 大模型能正确地选择使用哪些函数
	# 		"parameters": { # 使用 parameters 字段来定义函数接收的参数
	# 			"type": "object", # 固定使用 type: object 来使 Kimi 大模型生成一个 JSON Object 参数
	# 			"required": ["url"], # 使用 required 字段告诉 Kimi 大模型哪些参数是必填项
	# 			"properties": { # properties 中是具体的参数定义，你可以定义多个参数
	# 				"url": { # 在这里，key 是参数名称，value 是参数的具体定义
	# 					"type": "string", # 使用 type 定义参数类型
	# 					"description": """
	# 						需要获取内容的网站地址（URL），通常情况下从搜索结果中可以获取网站的地址。
	# 					""" # 使用 description 描述参数以便 Kimi 大模型更好地生成参数
	# 				}
	# 			}
	# 		}
	# 	}
	# }
]



web_search_tool = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "This function acts as a search engine to retrieve a wide range of information from the web. It is capable of processing queries related to various topics and returning relevant results.",
        "parameters": {
          "type": "object",
          "properties": {
            "query": {
              "type": "array",
              "items": {
                "type": "string",
                "description": "The search query used to retrieve information from the internet. Rewrite and optimize the query based on conversation history for best search quality."
              },
              "minItems": 1,
              "description": "The list of search queries."
            }
          },
        "required": [
            "query"
        ],
        }
    }
}
glm_web_search_tool= {
        "type": "function",
        "function":{
            "name": "browser.search",
            "description": "Search in browser",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"description": "Search query", "type": "string"},
                    "num": {"description": "Number of results to return", "type": "integer", "default": 10},
                },
                "required": ["query"],
            },
        }
    }   
glm_fetch_page_tool={
        "type": "function",
        "function":{
            "name": "browser.open",
            "description": "Open browser link",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"description": "ID or URL of the link to open", "type": ["integer", "string"]},
                },
                "required": ["id"],
            },
        }
    }
fetch_page_tool = {
    "type": "function",
    "function": {
      "name": "fetch_url",
            "description": "Fetch webpage(s) and return the summary of the content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "array",
                        "items": {
                            "type": "string"
                        },
                        "description": "The URL(s) of the webpage(s) to Fetch. Can be a single URL or an array of URLs."
                    },
                    "goal": {
                        "type": "string",
                        "description": "The specific information goal for visiting webpage(s)."
                    }
                },
                "required": ["url", "goal"]
            }
    }
}
def _contains_chinese(text: str) -> bool:
    """检测文本是否包含中文字符"""
    return any('\u4E00' <= char <= '\u9FFF' for char in text)
# def web_search(query, start_idx=0, total=10):
#     API_KEY = '3517a6b09855e34345be15928058dd57fadd8e3e'
#     url = "https://google.serper.dev/search"
#     # print('query:', query)
#     payload = json.dumps({
#         "q": query,
#         "num": total  # 最多返回多少条搜索结果
#     })
#     headers = {
#         'X-API-KEY': API_KEY,
#         'Content-Type': 'application/json'
#     }

#     response = requests.request("POST", url, headers=headers, data=payload)

#     # print(response.text)
#     res = json.loads(response.text)['organic']
#     # print('search organic num:', len(res))
#     ret = []
#     for index in range(min(len(res), total)):
#         try:
#             title = res[index]['title']
#             snippet = res[index]['snippet']
#             link = res[index]['link']
#             search_return_dict={"title": title,
#                               "snippet": snippet,
#                               "link": link,
#                               "rank": index + 1
#                               }
#             ret.append(search_return_dict)
#             # ret +=f"<|{index + 1}|>"  + str(search_return_dict)
#             # ret += f"[webpage {start_idx} begin]\n" + "[webpage title]" + title + "\n[webpage url]" + link + "\n[webpage snippet begin]\n" + snippet + "\n[webpage snippet end]\n" + f"[webpage {start_idx} end]\n"
#             start_idx += 1
#         except:
#             continue
#     # ret = '\n'.join(ret)
#     return ret




def sift_and_fetch_pages(results, top_k=5):
    """
    一个同步的包装函数，内部调用异步逻辑来并发抓取网页。
    """
    if type(results) == str:
        results = json.loads(results)
    print(f"Executing sift_and_fetch_pages for top {top_k} URLs.")
    
    # 提取需要抓取的URL
    urls_to_fetch = [result['url'] for result in results[:top_k]]
    if not urls_to_fetch:
        return []

    # 定义异步辅助函数
    async def extract_text(html: str):
        # trafilatura 是同步函数，丢到线程里避免阻塞事件循环
        def _run():
            return trafilatura.extract(
                html, include_comments=False, include_images=False,
                include_tables=False, favor_precision=True
            )
        return await asyncio.to_thread(_run)

    async def fetch_one(session, url):
        try:
            headers = build_headers(url)
            resp = await session.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            try:
                html = resp.text
            except UnicodeDecodeError:
                print("httpx auto-decoding failed. Falling back to cchardet.")
                encoding = cchardet.detect(resp.content)["encoding"] or "utf-8"
                # 使用猜测的编码来解码，并替换无法解码的字符
                html = resp.content.decode(encoding, errors='replace')
                if resp.status != 200:
                    return {"url": url, "error": f"HTTP status {resp.status}"}
                content = await resp.read()
                encoding = resp.charset or 'utf-8'
                html = content.decode(encoding, errors='replace')
            
            text = await extract_text(html)
            if text:
                return {"url": url, "content": text}
            else:
                return {"url": url, "error": "Empty content after extraction"}
        except Exception as e:
            return {"url": url, "error": f"{type(e).__name__}: {e}"}   

    # 定义主异步执行函数
    async def _async_fetch_all():
         async with httpx.AsyncClient( 
                    follow_redirects=True,
                    max_redirects=5,  # Limit maximum redirects to 5
                    http2=True  # Enable HTTP/2 support
                ) as session:
            tasks = [fetch_one(session, url) for url in urls_to_fetch]
            fetched_results = await asyncio.gather(*tasks)
            return fetched_results

    # 从同步函数中运行异步代码
    try:
        page_contents = asyncio.run(_async_fetch_all())
    except RuntimeError as e:
        # 如果已经在运行的事件循环中（例如在Jupyter notebook中），需要用不同的方式获取/创建循环
        if "cannot run loop while another loop is running" in str(e):
            loop = asyncio.get_event_loop()
            page_contents = loop.run_until_complete(_async_fetch_all())
        else:
            raise e
    ret = ""
    for index,item in enumerate(page_contents):
        ret +=f"<|{index + 1}|>" + str(item)
        
    return ret
def web_search(query, start_idx=0, total=10):
    """
    使用 Serper API 进行网络搜索，支持缓存和错误处理
    
    Args:
        query: 搜索查询字符串
        start_idx: 起始索引（保留以兼容旧代码）
        total: 最多返回多少条搜索结果
    
    Returns:
        搜索结果列表，每个结果包含 title, snippet, link, rank
    """
    global _search_cache_hits, _search_num_requests
    
    # 从环境变量获取配置
    url = os.getenv("SERPER_URL", "10.119.24.226")
    port = os.getenv("SERPER_PORT", "80")
    API_KEY = os.getenv("SERPER_API_KEY","b6656a493b6c25ab6d669f7984e4eca1b4249326")
    
    if not API_KEY:
        print("[ERROR] SERPER_API_KEY environment variable is not set.")
        return []
    
    # 构建本地缓存服务端点
    cache_service_url = f"http://{url}:{port}/search"
    
    # 根据查询是否包含中文设置不同的搜索参数
    if _contains_chinese(query):
        payload = {
            "q": query,
            "num": total,
            "location": "China",
            "gl": "cn",
            "hl": "zh-cn"
        }
    else:
        payload = {
            "q": query,
            "num": total,
            "location": "United States",
            "gl": "us",
            "hl": "en"
        }
    
    headers = {
        'X-API-KEY': API_KEY,
        'Content-Type': 'application/json'
    }

    try:
        response = requests.post(cache_service_url, headers=headers, data=json.dumps(payload), timeout=30.0)
        response.raise_for_status()  # 检查 HTTP 状态码
        
        # 检查缓存状态
        x_cached = response.headers.get("X-Cached", "unknown")
        x_success = response.headers.get("X-Success", "unknown")
        x_error = response.headers.get("X-Error", "")
        
        cache_hit = (x_cached == "true")
        
        # 更新缓存统计（线程安全）
        with _search_stats_lock:
            if cache_hit:
                _search_cache_hits += 1
            _search_num_requests += 1
            current_hits = _search_cache_hits
            current_requests = _search_num_requests
        
        # 定期记录缓存统计
        if current_requests % 100 == 0 or (cache_hit and current_hits == 1):
            print(f"[INFO] Serper cache hit count: {current_hits}/{current_requests} requests.")
        
        if x_error:
            print(f"[WARNING] Serper X-Error header: {x_error}")
        
        # 解析响应
        data = response.json()
        
        # 检查是否有错误
        if 'error' in data:
            error_msg = data.get('error', 'Unknown error')
            print(f"[ERROR] Serper API error: {error_msg}")
            return []
        
        # 检查是否有 'organic' 字段
        if 'organic' not in data:
            print(f"[WARNING] Serper API response missing 'organic' field. Full response: {response.text[:500]}")
            return []
        
        organic_results = data.get('organic', [])
        
        # 格式化结果
        ret = []
        for index in range(min(len(organic_results), total)):
            try:
                item = organic_results[index]
                if isinstance(item, dict):
                    title = item.get('title', '')
                    snippet = item.get('snippet', '')
                    link = item.get('link', '')
                    search_return_dict = {
                        "title": title,
                        "snippet": snippet,
                        "link": link,
                        "rank": start_idx + index + 1
                    }
                    ret.append(search_return_dict)
            except Exception as e:
                print(f"[WARNING] Error processing search result {index}: {e}")
                continue
        
        return ret
        
    except requests.Timeout as e:
        print(f"[ERROR] Serper search timeout for query '{query}': {e}")
        return []
    except requests.HTTPError as e:
        error_msg = f"HTTP error {e.response.status_code}"
        if hasattr(e.response, 'text'):
            error_msg += f": {e.response.text[:200]}"
        print(f"[ERROR] Serper search HTTP error for query '{query}': {error_msg}")
        return []
    except requests.RequestException as e:
        print(f"[ERROR] Serper search request error for query '{query}': {e}")
        return []
    except json.JSONDecodeError as e:
        print(f"[ERROR] Serper search JSON decode error for query '{query}': {e}")
        if hasattr(response, 'text'):
            print(f"[ERROR] Response text: {response.text[:500]}")
        return []
    except KeyError as e:
        error_msg = f"Missing key '{e}' in API response"
        if hasattr(response, 'text'):
            error_msg += f". Response: {response.text[:200]}"
        print(f"[ERROR] Serper search error for query '{query}': {error_msg}")
        return []
    except Exception as e:
        print(f"[ERROR] Serper search unexpected error for query '{query}': {e}")
        import traceback
        traceback.print_exc()
        return []




# def sift_and_fetch_pages(results, top_k=5):
#     """
#     一个同步的包装函数，内部调用异步逻辑来并发抓取网页。
#     """
#     if type(results) == str:
#         results = json.loads(results)
#     print(f"Executing sift_and_fetch_pages for top {top_k} URLs.")
    
#     # 提取需要抓取的URL
#     urls_to_fetch = [result['url'] for result in results[:top_k]]
#     if not urls_to_fetch:
#         return []

#     # 定义异步辅助函数
#     async def extract_text(html: str):
#         # trafilatura 是同步函数，丢到线程里避免阻塞事件循环
#         def _run():
#             return trafilatura.extract(
#                 html, include_comments=False, include_images=False,
#                 include_tables=False, favor_precision=True
#             )
#         return await asyncio.to_thread(_run)

#     async def fetch_one(session, url):
#         try:
#             headers = build_headers(url)
#             resp = await session.get(url, headers=headers, timeout=15)
#             resp.raise_for_status()
#             try:
#                 html = resp.text
#             except UnicodeDecodeError:
#                 print("httpx auto-decoding failed. Falling back to cchardet.")
#                 encoding = cchardet.detect(resp.content)["encoding"] or "utf-8"
#                 # 使用猜测的编码来解码，并替换无法解码的字符
#                 html = resp.content.decode(encoding, errors='replace')
#                 if resp.status != 200:
#                     return {"url": url, "error": f"HTTP status {resp.status}"}
#                 content = await resp.read()
#                 encoding = resp.charset or 'utf-8'
#                 html = content.decode(encoding, errors='replace')
            
#             text = await extract_text(html)
#             if text:
#                 return {"url": url, "content": text}
#             else:
#                 return {"url": url, "error": "Empty content after extraction"}
#         except Exception as e:
#             return {"url": url, "error": f"{type(e).__name__}: {e}"}   

#     # 定义主异步执行函数
#     async def _async_fetch_all():
#          async with httpx.AsyncClient( 
#                     follow_redirects=True,
#                     max_redirects=5,  # Limit maximum redirects to 5
#                     http2=True  # Enable HTTP/2 support
#                 ) as session:
#             tasks = [fetch_one(session, url) for url in urls_to_fetch]
#             fetched_results = await asyncio.gather(*tasks)
#             return fetched_results

#     # 从同步函数中运行异步代码
#     try:
#         page_contents = asyncio.run(_async_fetch_all())
#     except RuntimeError as e:
#         # 如果已经在运行的事件循环中（例如在Jupyter notebook中），需要用不同的方式获取/创建循环
#         if "cannot run loop while another loop is running" in str(e):
#             loop = asyncio.get_event_loop()
#             page_contents = loop.run_until_complete(_async_fetch_all())
#         else:
#             raise e
#     ret = ""
#     for index,item in enumerate(page_contents):
#         ret +=f"<|{index + 1}|>" + str(item)
        
#     return ret