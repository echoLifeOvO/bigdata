"""
数据加载和预处理模块
"""
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta


class DataLoader:
    """数据加载和清洗类"""

    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def load_data(self, csv_path=None):
        """
        加载数据
        如果提供了csv_path，则加载该文件
        否则生成示例数据
        """
        if csv_path and os.path.exists(csv_path):
            print(f"📂 从 {csv_path} 加载数据...")
            df = pd.read_csv(csv_path)
            print(f"✅ 数据加载成功，形状: {df.shape}")
            return df
        else:
            print("📊 生成示例数据...")
            return self._generate_sample_data()

    def _generate_sample_data(self):
        """
        生成示例数据（模拟Combined_News_DJIA.csv的格式）
        """
        np.random.seed(42)

        # 新闻标题样本
        positive_titles = [
            "Stock market soars on strong earnings",
            "Tech companies beat expectations",
            "Economic growth accelerates",
            "Unemployment falls to new low",
            "Corporate profits surge",
            "Consumer confidence rises",
            "Fed signals rate cuts",
            "Oil prices stabilize",
            "Housing market strengthens",
            "Retail sales exceed forecasts"
        ]

        negative_titles = [
            "Market plunges on recession fears",
            "Tech stocks crash after earnings miss",
            "Economic slowdown concerns mount",
            "Unemployment rises unexpectedly",
            "Corporate profits disappoint",
            "Consumer confidence drops",
            "Fed raises interest rates",
            "Oil prices spike",
            "Housing market weakens",
            "Retail sales fall short"
        ]

        neutral_titles = [
            "Market mixed as investors digest data",
            "Tech stocks trade sideways",
            "Economic data shows mixed signals",
            "Unemployment remains stable",
            "Corporate earnings in line with expectations",
            "Consumer confidence unchanged",
            "Fed holds rates steady",
            "Oil prices consolidate",
            "Housing market stable",
            "Retail sales meet forecasts"
        ]

        # 生成数据
        data = []
        start_date = datetime(2008, 8, 8)

        for i in range(1611):  # 与原数据集大小相同
            # 随机选择情感倾向
            sentiment = np.random.choice(['positive', 'negative', 'neutral'], p=[0.4, 0.35, 0.25])

            if sentiment == 'positive':
                titles = positive_titles
                label = 1  # 上涨
            elif sentiment == 'negative':
                titles = negative_titles
                label = 0  # 下跌
            else:
                titles = neutral_titles
                label = np.random.choice([0, 1])

            # 生成25个新闻标题（模拟原数据集）
            headline_list = []
            for j in range(25):
                title = np.random.choice(titles)
                # 添加一些变化
                if np.random.random() < 0.3:
                    title = title + " - " + np.random.choice(["breaking", "update", "latest"])
                headline_list.append(title)

            date = start_date + timedelta(days=i)

            row = {
                'Date': date.strftime('%Y-%m-%d'),
                'Label': label
            }

            # 添加25个Top列
            for j in range(1, 26):
                row[f'Top{j}'] = headline_list[j-1]

            data.append(row)

        df = pd.DataFrame(data)
        print(f"✅ 生成了 {len(df)} 条示例数据")
        print(f"📊 标签分布: {df['Label'].value_counts().to_dict()}")

        return df

    def clean_data(self, df):
        """
        数据清洗
        """
        print("\n🧹 开始数据清洗...")

        df = df.copy()

        # 1. 处理缺失值
        print("  - 处理缺失值...")
        df = df.dropna(subset=['Label'])

        # 2. 处理b"前缀（原数据集的问题）
        print("  - 处理文本格式...")
        for col in df.columns:
            if col.startswith('Top'):
                df[col] = df[col].apply(self._clean_text_prefix)

        # 3. 移除重复行
        print("  - 移除重复行...")
        df = df.drop_duplicates(subset=['Date'])

        # 4. 确保Label是整数
        df['Label'] = df['Label'].astype(int)

        print(f"✅ 数据清洗完成，最终形状: {df.shape}")
        print(f"📊 标签分布: {df['Label'].value_counts().to_dict()}")

        return df

    def _clean_text_prefix(self, text):
        """移除b"前缀"""
        if pd.isna(text):
            return ""

        text = str(text)

        # 移除b"前缀
        if text.startswith('b"') and text.endswith('"'):
            text = text[2:-1]
        elif text.startswith("b'") and text.endswith("'"):
            text = text[2:-1]

        return text

    def split_data(self, df, split_date='2015-01-01'):
        """
        分割训练集和测试集
        """
        print(f"\n📊 分割数据集 (split_date={split_date})...")

        df['Date'] = pd.to_datetime(df['Date'])

        train = df[df['Date'] < split_date].copy()
        test = df[df['Date'] >= split_date].copy()

        print(f"✅ 训练集: {len(train)} 条 (标签分布: {train['Label'].value_counts().to_dict()})")
        print(f"✅ 测试集: {len(test)} 条 (标签分布: {test['Label'].value_counts().to_dict()})")

        return train, test

    def save_data(self, df, filename):
        """保存数据"""
        filepath = os.path.join(self.data_dir, filename)
        df.to_csv(filepath, index=False)
        print(f"💾 数据已保存到 {filepath}")
        return filepath
