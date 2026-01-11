"""脚本用于fetch frames_test_original.jsonl数据集中的wikipedia链接，并使用rerank获取相关内容"""
import json
import asyncio
import ast
import sys
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple
from tqdm import tqdm

# 添加utils目录到路径
sys.path.append(str(Path(__file__).parent / "utils"))
from fetch_tool import FetchTool


def parse_wiki_links(wiki_links_str: str) -> List[str]:
    """解析wiki_links字符串为列表"""
    if not wiki_links_str:
        return []
    try:
        # wiki_links是字符串形式的列表，使用ast.literal_eval解析
        links = ast.literal_eval(wiki_links_str)
        if isinstance(links, list):
            return [link for link in links if link and isinstance(link, str)]
        return []
    except:
        return []


async def process_single_item(item: Dict[str, Any], fetch_tool: FetchTool) -> Dict[str, Any]:
    """处理单个数据项"""
    prompt = item.get("Prompt", "")
    wiki_links_str = item.get("wiki_links", "")
    
    # 解析wikipedia链接
    urls = parse_wiki_links(wiki_links_str)
    
    if not urls:
        # 没有wikipedia链接，直接返回
        return item
    
    item_id = item.get('Unnamed: 0', 'unknown')
    
    # 使用FetchTool获取内容
    try:
        results = await fetch_tool.fetch_urls(urls, query=prompt)
    except Exception as e:
        print(f"获取URL内容时出错 (数据项 {item_id}): {e}")
        # 如果获取失败，为所有链接设置空内容
        results = [{"url": url, "content": ""} for url in urls]
    
    # 创建URL到内容的映射
    url_to_content = {}
    for result in results:
        url = result.get("url", "")
        content = result.get("content", "")
        if content:
            url_to_content[url] = content
        else:
            url_to_content[url] = ""
    
    # 将内容添加到对应的wikipedia_link后面
    # 遍历所有的wikipedia_link_*字段，找到匹配的URL并添加content
    for i in range(1, 12):  # wikipedia_link_1 到 wikipedia_link_11+
        link_key = f"wikipedia_link_{i}" if i < 11 else "wikipedia_link_11+"
        content_key = f"wikipedia_link_{i}_content" if i < 11 else "wikipedia_link_11+_content"
        
        url = item.get(link_key)
        if url and isinstance(url, str) and url in url_to_content:
            item[content_key] = url_to_content[url]
        elif url and isinstance(url, str):
            # URL存在但获取失败或不在结果中
            item[content_key] = ""
    
    return item


async def process_single_item_with_semaphore(item: Dict[str, Any], fetch_tool: FetchTool, semaphore: asyncio.Semaphore, index: int) -> Tuple[int, Dict[str, Any]]:
    """带信号量控制的单个数据项处理，返回索引和结果"""
    async with semaphore:
        try:
            result = await process_single_item(item, fetch_tool)
            return (index, result)
        except Exception as e:
            item_id = item.get('Unnamed: 0', index)
            print(f"处理数据项 {item_id} 时出错: {e}")
            # 即使出错也返回原始数据
            return (index, item)


async def process_dataset(input_file: str, output_file: str, use_rerank: bool = True, max_length: int = 2048, max_workers: int = 5, rerank_api_url: str = None):
    """处理整个数据集"""
    # 初始化FetchTool
    fetch_tool = FetchTool(max_length=max_length, use_rerank=use_rerank, rerank_api_url=rerank_api_url)
    
    # 读取输入文件
    items = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    
    print(f"总共 {len(items)} 条数据需要处理，并发数: {max_workers}")
    
    # 创建信号量控制并发数
    semaphore = asyncio.Semaphore(max_workers)
    
    # 创建所有任务，每个任务返回索引和结果
    tasks = [
        process_single_item_with_semaphore(item, fetch_tool, semaphore, i)
        for i, item in enumerate(items)
    ]
    
    # 并发处理所有任务，使用tqdm显示进度
    results_dict = {}
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="处理数据"):
        try:
            index, processed_item = await coro
            results_dict[index] = processed_item
        except Exception as e:
            print(f"处理任务时出错: {e}")
    
    # 按原始顺序保存结果
    processed_items = []
    for i in range(len(items)):
        if i in results_dict:
            processed_items.append(results_dict[i])
        else:
            # 如果处理失败，保留原始数据
            processed_items.append(items[i])
    
    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in processed_items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"处理完成，结果已保存到 {output_file}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Fetch Wikipedia links from frames dataset")
    parser.add_argument(
        "--input",
        type=str,
        default="workspace/Dataset_for_turnreward/frames/frames_test_original.jsonl",
        help="输入文件路径"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="workspace/Dataset_for_turnreward/frames/frames_test_with_content.jsonl",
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
        rerank_api_url=args.rerank_api_url
    ))


if __name__ == "__main__":
    main()

