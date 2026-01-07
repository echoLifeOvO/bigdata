"""
主程序 - 股票趋势预测完整流程
"""
import sys
import os

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 导入自定义模块
from data_loader import DataLoader
from text_processor import TextProcessor
from feature_extractor import FeatureExtractor
from model_trainer import ModelTrainer

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")


def main():
    """主函数 - 完整的股票趋势预测流程"""

    print("\n" + "="*70)
    print("🚀 股票趋势预测系统 - 完整流程")
    print("="*70)

    # ========== 第一步：数据加载和清洗 ==========
    print("\n\n【第一步】📂 数据加载和清洗")
    print("-"*70)

    loader = DataLoader(data_dir='data')

    # 尝试加载真实数据，否则生成示例数据
    data = loader.load_data(csv_path='data/Combined_News_DJIA.csv')

    # 数据清洗
    data = loader.clean_data(data)

    # 分割训练集和测试集
    # 使用80/20分割而不是按日期分割（因为示例数据可能不跨越足够的时间范围）
    split_idx = int(len(data) * 0.8)
    train_data = data.iloc[:split_idx].copy()
    test_data = data.iloc[split_idx:].copy()

    print(f"✅ 训练集: {len(train_data)} 条 (标签分布: {train_data['Label'].value_counts().to_dict()})")
    print(f"✅ 测试集: {len(test_data)} 条 (标签分布: {test_data['Label'].value_counts().to_dict()})")

    # ========== 第二步：文本处理 ==========
    print("\n\n【第二步】📝 文本处理")
    print("-"*70)

    processor = TextProcessor()

    # 合并新闻标题
    train_data = processor.merge_headlines(train_data)
    test_data = processor.merge_headlines(test_data)

    # 预处理文本
    train_data = processor.preprocess_texts(train_data, text_column='merged_text')
    test_data = processor.preprocess_texts(test_data, text_column='merged_text')

    # 获取统计信息
    processor.get_statistics(train_data, text_column='cleaned_text')

    # ========== 第三步：特征提取 ==========
    print("\n\n【第三步】🎯 特征提取")
    print("-"*70)

    extractor = FeatureExtractor()

    # 提取不同类型的特征
    print("\n提取多种特征方案...")

    # 1. Bag-of-Words
    X_train_bow = extractor.extract_bow(train_data['cleaned_text'].tolist(), max_features=5000)
    X_test_bow = extractor.vectorizers['bow'].transform(test_data['cleaned_text'].tolist())

    # 2. TF-IDF (1-gram)
    X_train_tfidf = extractor.extract_tfidf(train_data['cleaned_text'].tolist(), max_features=5000, ngram_range=(1, 1))
    X_test_tfidf = extractor.vectorizers['tfidf_(1, 1)'].transform(test_data['cleaned_text'].tolist())

    # 3. TF-IDF (2-gram)
    X_train_ngram = extractor.extract_ngram(train_data['cleaned_text'].tolist(), max_features=5000, n=2)
    X_test_ngram = extractor.vectorizers['ngram_2'].transform(test_data['cleaned_text'].tolist())

    # 获取标签
    y_train = train_data['Label'].values
    y_test = test_data['Label'].values

    # ========== 第四步：模型训练 ==========
    print("\n\n【第四步】🤖 模型训练")
    print("-"*70)

    # 使用TF-IDF特征进行训练（效果通常最好）
    print("\n使用TF-IDF特征进行模型训练...")

    trainer = ModelTrainer(random_state=42)

    # 初始化模型
    trainer.initialize_models()

    # 准备数据
    X_train, X_test, y_train_split, y_test_split = trainer.prepare_data(X_train_tfidf, y_train, test_size=0.2)

    # 训练模型
    trainer.train_models(X_train, y_train_split, cv_folds=5)

    # ========== 第五步：模型评估 ==========
    print("\n\n【第五步】📈 模型评估")
    print("-"*70)

    # 在测试集上评估
    evaluation_results = trainer.evaluate_models(X_test, y_test_split)

    # 获取最佳模型
    best_name, best_model = trainer.get_best_model(evaluation_results, metric='accuracy')

    # 打印详细结果
    trainer.print_detailed_results(evaluation_results, y_test_split)

    # 与基线对比
    trainer.compare_with_baseline(evaluation_results)

    # ========== 第六步：结果可视化 ==========
    print("\n\n【第六步】📊 结果可视化")
    print("-"*70)

    create_visualizations(evaluation_results, train_data, test_data)

    # ========== 第七步：保存模型 ==========
    print("\n\n【第七步】💾 保存模型")
    print("-"*70)

    if best_model:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_filename = f"best_model_{best_name.replace(' ', '_').lower()}_{timestamp}.pkl"
        trainer.save_model(best_model, model_filename)

    # ========== 总结 ==========
    print("\n\n" + "="*70)
    print("✅ 完整流程执行完毕！")
    print("="*70)

    print("\n📊 最终结果总结:")
    print(f"  - 最佳模型: {best_name}")
    print(f"  - 准确率: {evaluation_results[best_name]['accuracy']:.4f}")
    print(f"  - F1分数: {evaluation_results[best_name]['f1']:.4f}")
    print(f"  - ROC AUC: {evaluation_results[best_name]['roc_auc']:.4f}" if evaluation_results[best_name]['roc_auc'] else "")

    print("\n📁 输出文件:")
    print(f"  - 模型: models/best_model_*.pkl")
    print(f"  - 图表: results/model_comparison.png")
    print(f"  - 图表: results/label_distribution.png")
    print(f"  - 图表: results/feature_comparison.png")

    return evaluation_results, best_model, train_data, test_data


def create_visualizations(evaluation_results, train_data, test_data):
    """创建可视化图表"""

    os.makedirs('results', exist_ok=True)

    # ===== 图表1：模型准确率对比 =====
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('股票趋势预测 - 模型评估结果', fontsize=16, fontweight='bold')

    # 1. 准确率对比
    ax1 = axes[0, 0]
    models = list(evaluation_results.keys())
    accuracies = [evaluation_results[model]['accuracy'] for model in models]

    bars = ax1.bar(range(len(models)), accuracies, color='skyblue', alpha=0.8, edgecolor='navy')
    ax1.set_xlabel('模型', fontsize=11)
    ax1.set_ylabel('准确率', fontsize=11)
    ax1.set_title('模型准确率对比', fontsize=12, fontweight='bold')
    ax1.set_xticks(range(len(models)))
    ax1.set_xticklabels(models, rotation=45, ha='right')
    ax1.axhline(y=0.56, color='red', linestyle='--', alpha=0.7, linewidth=2, label='基线 (56%)')
    ax1.set_ylim([0, 1])
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    # 在柱状图上显示数值
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

    # 2. F1分数对比
    ax2 = axes[0, 1]
    f1_scores = [evaluation_results[model]['f1'] for model in models]

    bars = ax2.bar(range(len(models)), f1_scores, color='lightgreen', alpha=0.8, edgecolor='darkgreen')
    ax2.set_xlabel('模型', fontsize=11)
    ax2.set_ylabel('F1分数', fontsize=11)
    ax2.set_title('模型F1分数对比', fontsize=12, fontweight='bold')
    ax2.set_xticks(range(len(models)))
    ax2.set_xticklabels(models, rotation=45, ha='right')
    ax2.set_ylim([0, 1])
    ax2.grid(axis='y', alpha=0.3)

    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

    # 3. 训练集标签分布
    ax3 = axes[1, 0]
    label_counts_train = train_data['Label'].value_counts().sort_index()
    colors = ['#ff6b6b', '#51cf66']
    ax3.bar(['下跌 (0)', '上涨 (1)'], label_counts_train.values, color=colors, alpha=0.8, edgecolor='black')
    ax3.set_ylabel('数量', fontsize=11)
    ax3.set_title('训练集标签分布', fontsize=12, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)

    for i, v in enumerate(label_counts_train.values):
        ax3.text(i, v + len(train_data)*0.01, str(v), ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 4. 测试集标签分布
    ax4 = axes[1, 1]
    label_counts_test = test_data['Label'].value_counts().sort_index()
    ax4.bar(['下跌 (0)', '上涨 (1)'], label_counts_test.values, color=colors, alpha=0.8, edgecolor='black')
    ax4.set_ylabel('数量', fontsize=11)
    ax4.set_title('测试集标签分布', fontsize=12, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)

    for i, v in enumerate(label_counts_test.values):
        ax4.text(i, v + len(test_data)*0.01, str(v), ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig('results/model_comparison.png', dpi=300, bbox_inches='tight')
    print("✅ 图表已保存: results/model_comparison.png")
    plt.close()

    # ===== 图表2：详细指标对比 =====
    fig, ax = plt.subplots(figsize=(12, 6))

    metrics = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(models))
    width = 0.2

    for i, metric in enumerate(metrics):
        values = [evaluation_results[model][metric] for model in models]
        ax.bar(x + i*width, values, width, label=metric.capitalize(), alpha=0.8)

    ax.set_xlabel('模型', fontsize=12, fontweight='bold')
    ax.set_ylabel('分数', fontsize=12, fontweight='bold')
    ax.set_title('模型详细指标对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/detailed_metrics.png', dpi=300, bbox_inches='tight')
    print("✅ 图表已保存: results/detailed_metrics.png")
    plt.close()


if __name__ == "__main__":
    try:
        # 创建必要的目录
        os.makedirs('data', exist_ok=True)
        os.makedirs('models', exist_ok=True)
        os.makedirs('results', exist_ok=True)

        # 运行主程序
        results, best_model, train_data, test_data = main()

        print("\n🎉 项目执行成功！")

    except Exception as e:
        print(f"\n❌ 程序运行出错: {e}")
        import traceback
        traceback.print_exc()
