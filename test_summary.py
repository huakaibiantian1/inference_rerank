#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试 summarize_with_llm 函数
可以自定义输入 question 和 text_to_summarize 来测试函数行为

使用方法:
    python test_summary.py
"""

import sys
import os

# 添加代码路径到 sys.path
code_utils_path = os.path.join(os.path.dirname(__file__), 'code', 'utils')
if code_utils_path not in sys.path:
    sys.path.insert(0, code_utils_path)

try:
    from model_summary import summarize_with_llm
except ImportError as e:
    print(f"导入错误: {e}")
    print(f"请确保 code/utils/model_summary.py 文件存在")
    sys.exit(1)

try:
    from fetch_url_package import fetch, fetch_async, FetchConfig, ExtractionMethod, DomainCache
except ImportError as e:
    print(f"导入错误: {e}")
    print(f"请确保 fetch_url_package 已安装")
    sys.exit(1)


def fetch_url_content(url):
    """
    从 URL 获取内容
    
    Args:
        url: 要获取的 URL
    
    Returns:
        获取到的文本内容，如果失败返回 None
    """
    print(f"\n正在从 URL 获取内容: {url}")
    print("-" * 80)
    
    # 创建缓存配置
    cache = DomainCache(
        cache_file="/tmp/fetch_cache.json",
        ttl=86400,  # 24 hours
        failure_threshold=3
    )
    
    # 配置 fetch 设置
    config = FetchConfig(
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
        return_html=True,
    )
    
    try:
        result = fetch(url, config=config)
        if result.success:
            content = getattr(result, 'content', '') or ''
            print(f"✓ 成功获取内容，长度: {len(content)} 字符")
            return content
        else:
            error_type = getattr(result, 'error_type', None)
            error_msg = getattr(result, 'error_message', 'Unknown error')
            print(f"✗ 获取内容失败: {error_type} - {error_msg}")
            return None
    except Exception as e:
        print(f"✗ 获取内容时发生异常: {e}")
        return None


def test_summarize_with_llm(question, text_to_summarize):
    """
    测试 summarize_with_llm 函数
    
    Args:
        question: 问题字符串
        text_to_summarize: 要总结的文本内容
    """
    print("=" * 80)
    print("测试 summarize_with_llm 函数")
    print("=" * 80)
    print(f"\n问题 (Question): {question}")
    print(f"\n文本长度 (Text length): {len(text_to_summarize)} 字符")
    print(f"\n文本内容 (Text content):\n{text_to_summarize[:500]}..." if len(text_to_summarize) > 500 else f"\n文本内容 (Text content):\n{text_to_summarize}")
    print("\n" + "-" * 80)
    print("调用 summarize_with_llm...")
    print("-" * 80)
    
    result = summarize_with_llm(question, text_to_summarize)
    
    print("\n" + "=" * 80)
    print("结果 (Result):")
    print("=" * 80)
    print(f"相关性 (Relevance): {result.get('relevance')}")
    print(f"关键信息 (Key Information):\n{result.get('key_information', '')}")
    print("=" * 80)
    
    return result


def test_url_and_summary(url, question):
    """
    从 URL 获取内容并调用 summary
    
    Args:
        url: 要获取的 URL
        question: 问题字符串
    """
    print("\n" + "=" * 80)
    print("测试 URL 获取和 Summary")
    print("=" * 80)
    
    # 从 URL 获取内容
    content = fetch_url_content(url)
    
    if content:
        # 调用 summary
        print("\n" + "-" * 80)
        result = test_summarize_with_llm(question, content)
        return result
    else:
        print("\n✗ 无法获取 URL 内容，跳过 summary")
        return None


if __name__ == "__main__":
    # ==========================================
    # 在这里修改 URL 和 query 参数
    # ==========================================
    url = "https://www.reddit.com/r/PeterExplainsTheJoke/comments/1otz3ko/petah/"
    query = "if I could walk 500 miles lyric"
    # ==========================================
    
    # 从 URL 获取内容并总结
    test_url_and_summary(url, query)
    
    print("\n\n测试完成！")
    print("\n提示：修改 main 函数中的 url 和 query 变量来测试不同的输入")

