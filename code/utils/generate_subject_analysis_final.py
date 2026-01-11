"""
按学科分类生成MMLU-Redux评估报告
"""
import pandas as pd
import re
from datetime import datetime
from pathlib import Path
import argparse

def get_subject_classification():
    """
    定义学科分类
    """
    stem_configs = [
        # 数学相关
        "abstract_algebra", "college_mathematics", "elementary_mathematics", 
        "high_school_mathematics", "formal_logic", "econometrics",
        
        # 物理相关
        "conceptual_physics", "college_physics", "high_school_physics",
        
        # 化学相关
        "college_chemistry", "high_school_chemistry",
        
        # 生物相关
        "college_biology", "high_school_biology", "medical_genetics",
        "clinical_knowledge", "college_medicine", "anatomy",
        
        # 计算机科学
        "college_computer_science", "high_school_computer_science",
        "computer_security", "machine_learning",
        
        # 工程学
        "electrical_engineering",
        
        # 统计学
        "high_school_statistics"
    ]
    
    liberal_arts_configs = [
        # 历史相关
        "high_school_european_history", "high_school_us_history", 
        "high_school_world_history", "prehistory",
        
        # 地理和政治
        "high_school_geography", "high_school_government_and_politics",
        "us_foreign_policy", "international_law", "security_studies",
        
        # 经济学
        "high_school_macroeconomics", "high_school_microeconomics",
        
        # 心理学
        "high_school_psychology", "professional_psychology",
        
        # 哲学和宗教
        "philosophy", "world_religions", "moral_disputes", 
        "moral_scenarios", "logical_fallacies",
        
        # 社会学
        "sociology", "human_aging", "human_sexuality",
        
        # 法律
        "jurisprudence", "professional_law",
        
        # 商业和管理
        "business_ethics", "management", "marketing",
        "professional_accounting", "public_relations",
        
        # 其他文科
        "astronomy", "global_facts", "miscellaneous", "nutrition",
        "virology", "professional_medicine"
    ]
    
    return stem_configs, liberal_arts_configs

def classify_by_subject(df):
    """
    按学科分类数据
    """
    stem_configs, liberal_arts_configs = get_subject_classification()
    
    def get_subject_type(config_name):
        # 移除模型类型后缀
        clean_name = config_name.replace('_sensenova', '').replace('_sensenova_turbo', '').replace('_sensenova_turbo_search', '')
        
        if clean_name in stem_configs:
            return '理科'
        elif clean_name in liberal_arts_configs:
            return '文科'
        else:
            return '其他'
    
    df['学科分类'] = df['Config'].apply(get_subject_type)
    
    return df

def generate_subject_summary(df, subject_name):
    """
    生成学科汇总统计
    """
    subject_df = df[df['学科分类'] == subject_name]
    
    if len(subject_df) == 0:
        return {
            '学科类型': subject_name,
            '配置数量': 0,
            '平均准确率': 0,
            '最高准确率': 0,
            '最低准确率': 0,
        }
    
    accuracies = subject_df['Accuracy']
    
    return {
        '学科类型': subject_name,
        '配置数量': len(subject_df),
        '平均准确率': f"{accuracies.mean():.4f}",
        '最高准确率': f"{accuracies.max():.4f}",
        '最低准确率': f"{accuracies.min():.4f}",
    }

def save_subject_analysis(input_file, output_file):
    """
    保存按学科分类的分析结果
    """
    # 读取现有结果
    df = pd.read_excel(input_file, sheet_name='Results')
    df = df.drop_duplicates()
    
    # 按学科分类
    df_classified = classify_by_subject(df)
    
    # 创建汇总统计
    summary_data = [
        generate_subject_summary(df_classified, '理科'),
        generate_subject_summary(df_classified, '文科'),
    ]
    
    # 按准确率排序
    stem_df = df_classified[df_classified['学科分类'] == '理科'].sort_values('Config', ascending=False)
    liberal_arts_df = df_classified[df_classified['学科分类'] == '文科'].sort_values('Config', ascending=False)
    all_df = df_classified.sort_values('Config', ascending=False)
    
    # 保存到Excel
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # 汇总统计
        pd.DataFrame(summary_data).to_excel(writer, sheet_name='学科汇总', index=False)
        
        # 理科详细结果
        if not stem_df.empty:
            stem_df.to_excel(writer, sheet_name='理科详细', index=False)
        
        # 文科详细结果
        if not liberal_arts_df.empty:
            liberal_arts_df.to_excel(writer, sheet_name='文科详细', index=False)
        
        # 全部结果
        all_df.to_excel(writer, sheet_name='全部结果', index=False)
    
    print(f"学科分析报告已保存到: {output_file}")
    
    # 打印统计信息
    print("\n学科分类统计:")
    for summary in summary_data:
        if summary['配置数量'] > 0:
            print(f"{summary['学科类型']}: {summary['配置数量']}个配置, "
                  f"平均准确率: {summary['平均准确率']}")
    
    # 显示分类详情
    print("\n分类详情:")
    print("理科配置:")
    for _, row in stem_df.iterrows():
        print(f"  - {row['Config']}: {row['Accuracy']:.4f}")
    
    print("\n文科配置:")
    for _, row in liberal_arts_df.iterrows():
        print(f"  - {row['Config']}: {row['Accuracy']:.4f}")

def main(args):
    input_file = args.input_file
    output_file = args.output_file
    
    print("开始按学科分类分析...")
    save_subject_analysis(input_file, output_file)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate models on MMLU-Redux 2.0 dataset")
    parser.add_argument(
    "--input_file",
    type=str,
    required=True,
    help="input_file",
    )
    parser.add_argument(
    "--output_file",
    type=str,
    required=True,
    help="output_file",
    )
    args = parser.parse_args()
    main(args)