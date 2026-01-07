# 股票趋势预测项目 - 实用规划（简化版）

## 📋 项目概述

基于 **DJIA 新闻数据集** 构建股票趋势预测系统。核心思路：用新闻标题预测股市涨跌。

### 数据源
- **Combined_News_DJIA.csv**：2008-2015年的新闻标题 + 股市标签
- 标签：1=涨/持平，0=下跌

### 核心目标
- ✅ 数据加载和预处理
- ✅ 文本特征提取（Bag-of-Words、TF-IDF、N-gram）
- ✅ 多模型对比（逻辑回归、随机森林、SVM等）
- ✅ 模型评估和可视化
- ✅ 完整的可运行项目

---

## 🚀 项目结构

```
bigdata/
├── data/
│   └── Combined_News_DJIA.csv          # 原始数据
├── notebooks/
│   └── analysis.ipynb                  # 数据分析笔记本
├── src/
│   ├── data_loader.py                  # 数据加载
│   ├── text_processor.py               # 文本处理
│   ├── feature_extractor.py            # 特征提取
│   └── model_trainer.py                # 模型训练
├── models/                             # 保存的模型
├── results/                            # 输出结果
├── main.py                             # 主程序
├── requirements.txt                    # 依赖
└── PRACTICAL_PLAN.md                   # 本文件
```

---

## 📊 实施步骤

### 第一步：数据加载和探索（1天）
- [ ] 加载 Combined_News_DJIA.csv
- [ ] 数据清洗（处理 b"前缀、缺失值）
- [ ] 数据分割（训练集：2008-2014，测试集：2015）
- [ ] 基本统计分析

**输出**：cleaned_data.csv

---

### 第二步：文本处理（1天）
- [ ] 文本清理（小写、去特殊字符、去URL）
- [ ] 合并25个新闻标题列为单一文本
- [ ] 分词和停用词处理

**输出**：processed_texts.pkl

---

### 第三步：特征提取（1天）
实现多种特征方案，对比效果：

1. **Bag-of-Words（基础）**
   - CountVectorizer，词频统计
   - 维度：~30K

2. **TF-IDF（改进）**
   - 权重调整，去除高频词
   - 维度：~10K

3. **N-gram（进阶）**
   - 2-gram 和 3-gram
   - 捕捉词序信息

**输出**：features_bow.pkl, features_tfidf.pkl, features_ngram.pkl

---

### 第四步：模型训练（1-2天）
实现多个模型，对比性能：

| 模型 | 复杂度 | 预期准确率 |
|------|--------|----------|
| 逻辑回归 | 低 | 55-60% |
| 随机森林 | 中 | 60-65% |
| SVM | 中 | 58-62% |
| XGBoost | 高 | 62-68% |
| 投票集成 | 高 | 65-70% |

**训练流程**：
- 5折交叉验证
- 超参数调优
- 测试集评估

**输出**：best_model.pkl, training_results.json

---

### 第五步：评估和可视化（1天）
- [ ] 准确率、精确率、召回率、F1分数
- [ ] 混淆矩阵
- [ ] ROC-AUC曲线
- [ ] 特征重要性分析
- [ ] 与基线对比

**输出**：evaluation_report.html, charts/

---

## 🛠️ 技术栈

### 核心库
```
pandas>=1.0.0          # 数据处理
numpy>=1.18.0          # 数值计算
scikit-learn>=0.22.0   # 机器学习
xgboost>=1.0.0         # 梯度提升
matplotlib>=3.0.0      # 可视化
seaborn>=0.10.0        # 统计图表
```

### 可选库
```
jupyter>=1.0.0         # 笔记本
joblib>=0.14.0         # 模型保存
```

---

## 📈 预期成果

### 性能目标
- **准确率**：从 56% → 65-70%
- **F1分数**：0.60+
- **ROC-AUC**：0.65+

### 交付物
1. ✅ 完整的数据处理管道
2. ✅ 多特征提取方案
3. ✅ 5个以上的模型实现
4. ✅ 详细的评估报告
5. ✅ 可视化图表
6. ✅ 可运行的主程序

---

## 🎯 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行主程序
python main.py

# 3. 查看结果
# - results/evaluation_report.html
# - results/charts/
# - models/best_model.pkl
```

---

## 📝 文件说明

### src/data_loader.py
```python
class DataLoader:
    def load_data(csv_path)          # 加载CSV
    def clean_data(df)               # 数据清洗
    def split_data(df, split_date)   # 训练/测试分割
```

### src/text_processor.py
```python
class TextProcessor:
    def merge_headlines(df)          # 合并25列标题
    def clean_text(text)             # 文本清理
    def tokenize(text)               # 分词
```

### src/feature_extractor.py
```python
class FeatureExtractor:
    def extract_bow(texts)           # Bag-of-Words
    def extract_tfidf(texts)         # TF-IDF
    def extract_ngram(texts)         # N-gram
```

### src/model_trainer.py
```python
class ModelTrainer:
    def train_models(X_train, y_train)      # 训练所有模型
    def evaluate_models(X_test, y_test)     # 评估
    def get_best_model()                    # 获取最佳模型
    def generate_report()                   # 生成报告
```

### main.py
```python
# 主程序流程：
# 1. 加载数据
# 2. 数据清洗
# 3. 文本处理
# 4. 特征提取
# 5. 模型训练
# 6. 模型评估
# 7. 生成报告
```

---

## ⏱️ 时间估计

| 步骤 | 时间 | 状态 |
|------|------|------|
| 第一步：数据加载 | 1天 | ⏳ |
| 第二步：文本处理 | 1天 | ⏳ |
| 第三步：特征提取 | 1天 | ⏳ |
| 第四步：模型训练 | 1-2天 | ⏳ |
| 第五步：评估可视化 | 1天 | ⏳ |
| **总计** | **5-6天** | ⏳ |

---

## 🔍 关键改进点

相比参考代码的改进：

1. **模块化设计**：代码分离，易于维护
2. **多模型对比**：不仅是逻辑回归
3. **特征多样化**：BOW、TF-IDF、N-gram
4. **完整评估**：多指标、交叉验证
5. **可视化报告**：图表和HTML报告
6. **可复用框架**：易于扩展

---

## 📚 参考资源

- 原始参考：https://www.kaggle.com/ndrewgele/omg-nlp-with-the-djia-and-reddit/
- 数据集：Combined_News_DJIA.csv
- scikit-learn 文档：https://scikit-learn.org/

---

**版本**：v2.0（实用简化版）
**创建时间**：2026-01-07
**目标**：让项目能完整运行，展示NLP+ML的完整流程
