"""
数据获取和预处理模块
改进版本：支持多种数据源，更好的文本清理
"""
import pandas as pd
import numpy as np
import re
from datetime import datetime, timedelta
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    def __init__(self):
        """初始化数据处理器"""
        try:
            nltk.data.find('tokenizers/punkt')
            nltk.data.find('corpora/stopwords')
        except LookupError:
            print("下载必要的NLTK数据...")
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)

        self.stop_words = set(stopwords.words('english'))

    def load_sample_data(self, file_path=None):
        """
        加载示例数据 - 使用改进的处理方法
        如果没有新数据，先用现有数据展示改进效果
        """
        if file_path:
            # 尝试读取用户提供的数据
            try:
                data = pd.read_csv(file_path)
                print(f"成功加载数据: {data.shape}")
                return data
            except Exception as e:
                print(f"读取数据失败: {e}")

        # 生成模拟数据用于演示
        print("生成模拟Reddit财经新闻数据...")
        return self._generate_sample_data()

    def _generate_sample_data(self):
        """生成模拟数据用于演示改进效果"""
        np.random.seed(42)

        # 模拟新闻标题
        positive_keywords = ['soars', 'surges', 'bullish', 'gains', 'profits', 'growth', 'strong', 'beats expectations']
        negative_keywords = ['plunges', 'crashes', 'bearish', 'losses', 'decline', 'disappoints', 'weak', 'misses estimates']
        neutral_keywords = ['reports', 'announces', 'updates', 'discusses', 'reveals', 'shows', 'indicates', 'suggests']

        companies = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN', 'META', 'NVDA', 'AMD', 'INTC', 'ORCL']

        data = []
        for i in range(1000):
            # 随机选择情感倾向
            sentiment = np.random.choice(['positive', 'negative', 'neutral'], p=[0.4, 0.35, 0.25])

            if sentiment == 'positive':
                keywords = positive_keywords
                label = 1  # 上涨
            elif sentiment == 'negative':
                keywords = negative_keywords
                label = 0  # 下跌
            else:
                keywords = neutral_keywords
                label = np.random.choice([0, 1])  # 随机

            # 构造标题
            company = np.random.choice(companies)
            keyword = np.random.choice(keywords)

            titles = [
                f"{company} stock {keyword} after earnings report",
                f"Breaking: {company} {keyword} in after-hours trading",
                f"{company} {keyword} following analyst upgrade",
                f"Market update: {company} {keyword} amid sector rotation",
                f"{company} shares {keyword} on strong guidance"
            ]

            title = np.random.choice(titles)

            # 添加一些噪声和真实感
            if np.random.random() < 0.1:
                title += f" 🚀" if sentiment == 'positive' else f" 📉" if sentiment == 'negative' else ""

            date = datetime.now() - timedelta(days=i)

            data.append({
                'Date': date.strftime('%Y-%m-%d'),
                'Title': title,
                'Label': label,
                'Company': company
            })

        df = pd.DataFrame(data)
        df = df.sort_values('Date').reset_index(drop=True)

        print(f"生成了 {len(df)} 条模拟数据")
        print(f"标签分布: {df['Label'].value_counts().to_dict()}")

        return df

    def clean_text(self, text):
        """
        改进的文本清理函数
        """
        if pd.isna(text):
            return ""

        # 转换为字符串
        text = str(text)

        # 移除b"前缀（处理原数据格式问题）
        if text.startswith('b"') and text.endswith('"'):
            text = text[2:-1]

        # 移除HTML标签
        text = re.sub(r'<[^>]+>', '', text)

        # 移除URL
        text = re.sub(r'http\S+|www\S+', '', text)

        # 移除特殊字符，保留字母数字和基本标点
        text = re.sub(r'[^a-zA-Z0-9\s\.\!\?]', '', text)

        # 移除多余空白
        text = re.sub(r'\s+', ' ', text).strip()

        # 转换为小写
        text = text.lower()

        return text

    def extract_features(self, text):
        """提取文本特征"""
        if not text:
            return {
                'length': 0,
                'sentiment_score': 0,
                'sentiment_label': 'neutral',
                'word_count': 0,
                'exclamation_count': 0,
                'question_count': 0
            }

        # 基本统计特征
        length = len(text)
        word_count = len(text.split())
        exclamation_count = text.count('!')
        question_count = text.count('?')

        # 情感分析
        blob = TextBlob(text)
        sentiment_score = blob.sentiment.polarity

        if sentiment_score > 0.1:
            sentiment_label = 'positive'
        elif sentiment_score < -0.1:
            sentiment_label = 'negative'
        else:
            sentiment_label = 'neutral'

        return {
            'length': length,
            'sentiment_score': sentiment_score,
            'sentiment_label': sentiment_label,
            'word_count': word_count,
            'exclamation_count': exclamation_count,
            'question_count': question_count
        }

    def preprocess_data(self, df, text_column='Title', label_column='Label'):
        """
        数据预处理主函数
        """
        print("开始数据预处理...")

        # 复制数据
        processed_df = df.copy()

        # 清理文本
        print("清理文本数据...")
        processed_df['cleaned_text'] = processed_df[text_column].apply(self.clean_text)

        # 提取特征
        print("提取文本特征...")
        feature_list = []
        for text in processed_df['cleaned_text']:
            features = self.extract_features(text)
            feature_list.append(features)

        feature_df = pd.DataFrame(feature_list)

        # 合并特征
        processed_df = pd.concat([processed_df, feature_df], axis=1)

        # 移除空文本
        processed_df = processed_df[processed_df['cleaned_text'].str.len() > 0]

        print(f"预处理完成。数据量: {len(processed_df)}")
        print(f"新增特征: {list(feature_df.columns)}")

        return processed_df

    def get_mock_stock_data(self, symbol, days=30):
        """
        生成模拟股票数据（演示用）
        """
        print(f"生成{symbol}的模拟股票数据...")
        dates = [datetime.now() - timedelta(days=i) for i in range(days)]
        prices = []
        base_price = 100

        for i in range(days):
            # 添加随机波动
            change = np.random.normal(0, 2)
            base_price += change
            prices.append(max(base_price, 10))  # 价格不能为负

        data = pd.DataFrame({
            'Date': dates,
            'Close': prices
        })
        return data