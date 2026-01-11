#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
IterResearch结果分析工具

用于分析和可视化迭代研究的效果，验证马尔可夫性质的实现
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict, Counter
import statistics


def load_results(result_file):
    """加载结果文件"""
    results = []
    with open(result_file, 'r', encoding='utf-8') as f:
        for line in f:
            results.append(json.loads(line))
    return results


def analyze_iterations(results):
    """分析迭代统计"""
    print("\n" + "="*70)
    print("迭代统计分析")
    print("="*70)
    
    iteration_counts = [r['num_iterations'] for r in results]
    
    print(f"\n总问题数: {len(results)}")
    print(f"成功: {sum(1 for r in results if r['success'])}")
    print(f"失败: {sum(1 for r in results if not r['success'])}")
    print(f"成功率: {sum(1 for r in results if r['success'])/len(results)*100:.2f}%")
    
    print(f"\n迭代次数统计:")
    print(f"  最小: {min(iteration_counts)}")
    print(f"  最大: {max(iteration_counts)}")
    print(f"  平均: {statistics.mean(iteration_counts):.2f}")
    print(f"  中位数: {statistics.median(iteration_counts):.2f}")
    
    # 迭代次数分布
    iteration_dist = Counter(iteration_counts)
    print(f"\n迭代次数分布:")
    for num_iter in sorted(iteration_dist.keys()):
        count = iteration_dist[num_iter]
        bar = '█' * (count * 50 // max(iteration_dist.values()))
        print(f"  {num_iter:2d}轮: {count:3d} {bar}")


def analyze_action_patterns(results):
    """分析动作模式"""
    print("\n" + "="*70)
    print("动作模式分析")
    print("="*70)
    
    action_types = Counter()
    tool_call_success_rate = defaultdict(list)
    
    for result in results:
        trajectory = result.get('trajectory', [])
        for step in trajectory:
            action = step['decision'].get('action', 'unknown')
            action_types[action] += 1
            
            # 分析工具调用成功率
            if action == 'tool_call':
                # 简单判断：如果下一轮的report有增长，说明工具调用可能成功了
                # 这是一个粗略的估计
                pass
    
    print(f"\n动作类型分布:")
    total_actions = sum(action_types.values())
    for action, count in action_types.most_common():
        percentage = count / total_actions * 100
        bar = '█' * int(percentage // 2)
        print(f"  {action:15s}: {count:4d} ({percentage:5.2f}%) {bar}")


def analyze_report_evolution(results, sample_size=5):
    """分析Report演进（验证马尔可夫性质）"""
    print("\n" + "="*70)
    print("Report演进分析（马尔可夫性质验证）")
    print("="*70)
    
    report_growth_rates = []
    
    for result in results[:sample_size]:
        print(f"\n问题 {result.get('id', '?')} (类型: {result.get('type', '?')})")
        print("-" * 60)
        
        trajectory = result.get('trajectory', [])
        if not trajectory:
            continue
        
        prev_len = 0
        for step in trajectory:
            iteration = step.get('iteration', 0)
            report = step['state'].get('report', '')
            report_len = len(report)
            
            growth = report_len - prev_len if prev_len > 0 else 0
            growth_rate = growth / prev_len * 100 if prev_len > 0 else 0
            
            action = step['decision'].get('action', 'unknown')
            
            print(f"  第{iteration}轮: {action:12s} | Report长度: {report_len:5d} | "
                  f"增长: {growth:+5d} ({growth_rate:+6.1f}%)")
            
            if prev_len > 0:
                report_growth_rates.append(growth_rate)
            
            prev_len = report_len
    
    if report_growth_rates:
        print(f"\nReport增长率统计:")
        print(f"  平均增长率: {statistics.mean(report_growth_rates):.2f}%")
        print(f"  负增长次数: {sum(1 for r in report_growth_rates if r < 0)}")
        print(f"  说明: 负增长表示信息压缩，符合马尔可夫重建原则")


def analyze_efficiency(results):
    """分析效率指标"""
    print("\n" + "="*70)
    print("效率分析")
    print("="*70)
    
    durations = [r.get('duration', 0) for r in results]
    
    print(f"\n时间效率:")
    print(f"  总耗时: {sum(durations):.2f} 秒")
    print(f"  平均每题: {statistics.mean(durations):.2f} 秒")
    print(f"  最快: {min(durations):.2f} 秒")
    print(f"  最慢: {max(durations):.2f} 秒")
    
    # 计算每轮迭代平均耗时
    total_iterations = sum(r['num_iterations'] for r in results)
    avg_time_per_iteration = sum(durations) / total_iterations if total_iterations > 0 else 0
    print(f"  平均每轮迭代: {avg_time_per_iteration:.2f} 秒")


def analyze_markovian_property(results, sample_id=None):
    """深度分析马尔可夫性质
    
    验证：
    1. 每轮输入大小是否保持O(1)
    2. Report是否起到了压缩记忆的作用
    3. 历史信息是否被正确丢弃
    """
    print("\n" + "="*70)
    print("马尔可夫性质深度验证")
    print("="*70)
    
    if sample_id is not None:
        results = [r for r in results if r.get('id') == sample_id]
    else:
        results = results[:3]  # 默认分析前3个
    
    for result in results:
        print(f"\n问题 {result.get('id', '?')}")
        print("-" * 60)
        
        trajectory = result.get('trajectory', [])
        
        # 计算每轮的状态大小
        state_sizes = []
        for step in trajectory:
            state = step.get('state', {})
            
            q_len = len(state.get('question', ''))
            report_len = len(state.get('report', ''))
            action_len = len(state.get('last_action', ''))
            response_len = len(state.get('last_tool_response', ''))
            
            total_state_size = q_len + report_len + action_len + response_len
            state_sizes.append(total_state_size)
            
            iteration = step.get('iteration', 0)
            print(f"  第{iteration}轮状态大小: {total_state_size:6d} = "
                  f"q({q_len:4d}) + Mt({report_len:5d}) + "
                  f"at-1({action_len:3d}) + TRt-1({response_len:5d})")
        
        # 验证O(1)性质
        print(f"\n  状态大小统计:")
        print(f"    平均: {statistics.mean(state_sizes):.0f}")
        print(f"    标准差: {statistics.stdev(state_sizes):.0f}" if len(state_sizes) > 1 else "    标准差: N/A")
        print(f"    变异系数: {statistics.stdev(state_sizes)/statistics.mean(state_sizes)*100:.2f}%" 
              if len(state_sizes) > 1 else "    变异系数: N/A")
        
        # 理想情况：变异系数应该较小，说明状态大小相对稳定
        if len(state_sizes) > 1:
            cv = statistics.stdev(state_sizes) / statistics.mean(state_sizes)
            if cv < 0.3:
                print(f"  ✓ 状态大小相对稳定，符合O(1)空间复杂度")
            else:
                print(f"  ⚠️  状态大小波动较大，可能偏离O(1)性质")


def compare_with_baseline(result_file, baseline_file=None):
    """与基线方法对比"""
    if not baseline_file or not Path(baseline_file).exists():
        print("\n(未提供基线文件，跳过对比分析)")
        return
    
    print("\n" + "="*70)
    print("与基线方法对比")
    print("="*70)
    
    results = load_results(result_file)
    baseline = load_results(baseline_file)
    
    # TODO: 实现对比逻辑
    print("\n(对比功能待实现)")


def main():
    parser = argparse.ArgumentParser(description="分析IterResearch结果")
    parser.add_argument('--result_file', type=str, required=True,
                       help='结果JSONL文件路径')
    parser.add_argument('--baseline_file', type=str,
                       help='基线方法结果文件（可选）')
    parser.add_argument('--sample_id', type=int,
                       help='指定分析某个问题ID')
    parser.add_argument('--detailed', action='store_true',
                       help='显示详细分析')
    
    args = parser.parse_args()
    
    # 加载结果
    results = load_results(args.result_file)
    
    print("="*70)
    print("IterResearch 结果分析报告")
    print("="*70)
    print(f"\n结果文件: {args.result_file}")
    print(f"数据量: {len(results)} 条")
    
    # 基本统计
    analyze_iterations(results)
    
    # 动作模式
    analyze_action_patterns(results)
    
    # 效率分析
    analyze_efficiency(results)
    
    # Report演进
    if args.detailed:
        analyze_report_evolution(results, sample_size=10)
    else:
        analyze_report_evolution(results, sample_size=3)
    
    # 马尔可夫性质验证
    analyze_markovian_property(results, sample_id=args.sample_id)
    
    # 与基线对比
    if args.baseline_file:
        compare_with_baseline(args.result_file, args.baseline_file)
    
    print("\n" + "="*70)
    print("分析完成")
    print("="*70)


if __name__ == "__main__":
    main()






