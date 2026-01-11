"""脚本用于fetch PopQA_test.jsonl数据集中的s_uri和o_uri对应的Wikipedia页面，并使用rerank获取相关内容"""
import json
import asyncio
import sys
import os
import threading
from pathlib import Path
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
from urllib.parse import quote

# 添加utils目录到路径
sys.path.append(str(Path(__file__).parent / "utils"))
from fetch_tool import FetchTool


def wikidata_uri_to_wikipedia_url(wikidata_uri: str, wiki_title: str = None) -> str:
    """将Wikidata URI转换为Wikipedia URL"""
    if not wikidata_uri or not isinstance(wikidata_uri, str):
        return ""
    
    # 如果提供了wiki_title，直接使用
    if wiki_title:
        # URL编码标题，空格替换为下划线
        encoded_title = wiki_title.replace(' ', '_')
        encoded_title = quote(encoded_title, safe='_')
        return f"https://en.wikipedia.org/wiki/{encoded_title}"
    
    # 如果没有wiki_title，尝试从URI提取Q号，但这需要额外的API调用
    # 这里先返回空字符串，让调用者处理
    return ""


async def process_single_item(item: Dict[str, Any], fetch_tool: FetchTool) -> Dict[str, Any]:
    """处理单个数据项"""
    question = item.get("question", "")
    s_uri = item.get("s_uri", "")
    o_uri = item.get("o_uri", "")
    s_wiki_title = item.get("s_wiki_title", "")
    o_wiki_title = item.get("o_wiki_title", "")
    
    # 构建Wikipedia URL列表
    urls = []
    url_labels = []  # 用于标识URL的来源（s_uri或o_uri）
    
    # 处理s_uri
    if s_uri:
        s_url = wikidata_uri_to_wikipedia_url(s_uri, s_wiki_title)
        if s_url:
            urls.append(s_url)
            url_labels.append("s_uri")
    
    # 处理o_uri
    if o_uri:
        o_url = wikidata_uri_to_wikipedia_url(o_uri, o_wiki_title)
        if o_url:
            urls.append(o_url)
            url_labels.append("o_uri")
    
    if not urls:
        # 没有URL，直接返回
        return item
    
    item_id = item.get('id', 'unknown')
    
    # 使用FetchTool获取内容，使用question作为query
    try:
        results = await fetch_tool.fetch_urls(urls, query=question)
    except Exception as e:
        print(f"获取URL内容时出错 (数据项 {item_id}): {e}")
        # 如果获取失败，为所有链接设置空内容
        results = [{"url": url, "content": ""} for url in urls]
    
    # 创建URL到内容的映射
    url_to_content = {}
    for result in results:
        url = result.get("url", "")
        content = result.get("content", "")
        url_to_content[url] = content if content else ""
    
    # 匹配s_uri和o_uri对应的内容
    s_content = ""
    o_content = ""
    
    # 找到s_uri对应的URL和内容
    for i, label in enumerate(url_labels):
        if label == "s_uri" and i < len(urls):
            s_url = urls[i]
            s_content = url_to_content.get(s_url, "")
            break
    
    # 找到o_uri对应的URL和内容
    for i, label in enumerate(url_labels):
        if label == "o_uri" and i < len(urls):
            o_url = urls[i]
            o_content = url_to_content.get(o_url, "")
            break
    
    # 将内容添加到item中
    item["s_uri_content"] = s_content
    item["o_uri_content"] = o_content
    

    
    return item


async def process_single_item_with_semaphore(item: Dict[str, Any], fetch_tool: FetchTool, semaphore: asyncio.Semaphore, output_file: str, write_lock: threading.Lock) -> Dict[str, Any]:
    """带信号量控制的单个数据项处理，处理完后立即写入文件"""
    async with semaphore:
        try:
            result = await process_single_item(item, fetch_tool)
            
            # 立即写入文件（参考eval_havecontext_jsonl.py的写入逻辑）
            with write_lock:
                with open(output_file, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
                    f.flush()  # 立即刷新到磁盘
            
            return result
        except Exception as e:
            item_id = item.get('id', 'unknown')
            print(f"处理数据项 {item_id} 时出错: {e}")
            import traceback
            traceback.print_exc()
            # 即使出错也写入原始数据
            with write_lock:
                with open(output_file, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
                    f.flush()
            return item


async def process_dataset(input_file: str, output_file: str, use_rerank: bool = True, max_length: int = 2048, max_workers: int = 5, rerank_api_url: str = None, test_mode: bool = False, test_count: int = 1):
    """处理整个数据集"""
    # 初始化FetchTool
    fetch_tool = FetchTool(max_length=max_length, use_rerank=use_rerank, rerank_api_url=rerank_api_url)
    
    # 确保输出目录存在
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 读取已处理的数据ID（断点重续）
    processed_ids = set()
    if output_path.exists():
        print(f"正在加载历史进度: {output_file} ...")
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        line = line.strip()
                        if not line:
                            continue
                        data = json.loads(line)
                        if "id" in data:
                            processed_ids.add(data["id"])
                    except:
                        continue
        except Exception as e:
            print(f"读取历史文件出错: {e}")
    
    print(f"已处理数据量: {len(processed_ids)}")
    
    # 读取输入文件
    all_items = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                all_items.append(json.loads(line))
    
    # 过滤出未处理的数据
    items = []
    item_index_map = {}  # 原始索引到新索引的映射
    new_index = 0
    for original_index, item in enumerate(all_items):
        item_id = item.get('id', None)
        # 如果数据没有id字段，或者id不在已处理列表中，则需要处理
        if item_id is None or item_id not in processed_ids:
            items.append(item)
            item_index_map[new_index] = original_index
            new_index += 1
    
    # 测试模式：只处理前test_count条数据
    if test_mode:
        items = items[:test_count]
        print(f"测试模式: 只处理前 {test_count} 条数据")
    
    remaining_tasks = len(items)
    print(f"剩余待处理任务数: {remaining_tasks}")
    
    if remaining_tasks == 0:
        print("所有任务已完成！")
        return
    
    # 创建信号量控制并发数
    semaphore = asyncio.Semaphore(max_workers)
    
    # 创建线程锁用于保护文件写入（参考eval_havecontext_jsonl.py）
    write_lock = threading.Lock()
    
    # 如果文件不存在或没有已处理数据，创建空文件（使用'w'模式）
    if not output_path.exists() or len(processed_ids) == 0:
        with open(output_file, 'w', encoding='utf-8') as f:
            pass  # 创建空文件
    
    # 创建所有任务，每个任务处理完后立即写入文件（参考eval_havecontext_jsonl.py的写入逻辑）
    tasks = [
        process_single_item_with_semaphore(item, fetch_tool, semaphore, output_file, write_lock)
        for item in items
    ]
    
    # 并发处理所有任务，使用tqdm显示进度（参考eval_havecontext_jsonl.py）
    completed_count = 0
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="处理数据"):
        try:
            result = await coro
            completed_count += 1
            # 数据已经在process_single_item_with_semaphore中写入，这里不需要再写入
        except Exception as e:
            print(f"处理任务时出错: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"处理完成，结果已保存到 {output_file}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Fetch Wikipedia pages from PopQA dataset")
    parser.add_argument(
        "--input",
        type=str,
        default="/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/PopQA/PopQA_test.jsonl",
        help="输入文件路径"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/mnt/afs/yiyujie/workspace/Dataset_for_turnreward/PopQA/PopQA_test_with_content.jsonl",
        help="输出文件路径"
    )
    parser.add_argument(
        "--use-rerank",
        action="store_true",
        default=True,
        help="是否使用rerank"
    )
    parser.add_argument(
        "--no-rerank",
        action="store_false",
        dest="use_rerank",
        help="不使用rerank"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="最大token长度"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=5,
        help="最大并发数"
    )
    parser.add_argument(
        "--rerank-api-url",
        type=str,
        default="http://10.119.21.21:8000/rerank",
        help="Rerank API URL，如果不指定则使用环境变量 RERANK_API_URL 或默认值"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="测试模式：只处理第一条数据"
    )
    parser.add_argument(
        "--test-count",
        type=int,
        default=1,
        help="测试模式下处理的数据条数"
    )
    
    args = parser.parse_args()
    
    # 确保输出目录存在
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 运行异步处理
    asyncio.run(process_dataset(
        input_file=args.input,
        output_file=args.output,
        use_rerank=args.use_rerank,
        max_length=args.max_length,
        max_workers=args.max_workers,
        rerank_api_url=args.rerank_api_url,
        test_mode=args.test,
        test_count=args.test_count
    ))


if __name__ == "__main__":
    main()

