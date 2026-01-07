"""
特征工程模块
改进版本：TF-IDF优化、N-gram、情感特征等
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from textblob import TextBlob
import re

class FeatureEngineer:
    def __init__(self):
        """初始化特征工程器"""
        # 金融领域停用词（扩展版）
        self.financial_stopwords = {
            'stock', 'stocks', 'share', 'shares', 'market', 'trading', 'trade',
            'price', 'prices', 'dollar', 'dollars', 'cent', 'cents', 'buy', 'sell',
            'investor', 'investors', 'analyst', 'analysts', 'company', 'companies'
        }

        # 金融关键词词典
        self.financial_keywords = {
            'positive': [
                'profit', 'profits', 'gain', 'gains', 'growth', 'surge', 'soar',
                'bullish', 'bull', 'rally', 'strong', 'beat', 'exceed', 'outperform',
                'upgrade', 'buy', 'positive', 'optimistic', 'confidence'
            ],
            'negative': [
                'loss', 'losses', 'decline', 'fall', 'drop', 'plunge', 'crash',
                'bearish', 'bear', 'weak', 'miss', 'disappoint', 'downgrade',
                'sell', 'negative', 'pessimistic', 'concern', 'worry', 'fear'
            ]
        }

        self.vectorizers = {}

    def create_tfidf_features(self, texts, max_features=5000, ngram_range=(1, 2)):
        """
        创建TF-IDF特征（相比原版CountVectorizer的改进）
        """
        print(f"创建TF-IDF特征，max_features={max_features}, ngram_range={ngram_range}")

        # 自定义停用词
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        custom_stopwords = set(ENGLISH_STOP_WORDS) | self.financial_stopwords

        # 创建TF-IDF向量器
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words=list(custom_stopwords),
            min_df=2,  # 至少出现在2个文档中
            max_df=0.8,  # 最多出现在80%的文档中
            lowercase=True,
            token_pattern=r'\b[a-zA-Z][a-zA-Z]+\b'  # 只保留字母单词
        )

        # 拟合和转换
        tfidf_matrix = vectorizer.fit_transform(texts)

        self.vectorizers['tfidf'] = vectorizer

        print(f"TF-IDF特征维度: {tfidf_matrix.shape}")

        return tfidf_matrix, vectorizer

    def create_sentiment_features(self, texts):
        """
        创建情感特征（新增功能）
        """
        print("创建情感特征...")

        sentiment_features = []

        for text in texts:
            features = {}

            # TextBlob情感分析
            blob = TextBlob(text)
            features['sentiment_polarity'] = blob.sentiment.polarity
            features['sentiment_subjectivity'] = blob.sentiment.subjectivity

            # 基于金融词典的情感分析
            positive_count = sum(1 for word in self.financial_keywords['positive'] if word in text.lower())
            negative_count = sum(1 for word in self.financial_keywords['negative'] if word in text.lower())

            total_words = len(text.split())
            features['positive_word_ratio'] = positive_count / max(total_words, 1)
            features['negative_word_ratio'] = negative_count / max(total_words, 1)
            features['sentiment_word_ratio'] = (positive_count + negative_count) / max(total_words, 1)

            # 情感净值
            features['sentiment_balance'] = positive_count - negative_count

            sentiment_features.append(features)

        sentiment_df = pd.DataFrame(sentiment_features)
        print(f"情感特征维度: {sentiment_df.shape}")

        return sentiment_df

    def create_linguistic_features(self, texts):
        """
        创建语言学特征（新增功能）
        """
        print("创建语言学特征...")

        linguistic_features = []

        for text in texts:
            features = {}

            # 基本统计特征
            words = text.split()
            features['text_length'] = len(text)
            features['word_count'] = len(words)
            features['avg_word_length'] = np.mean([len(word) for word in words]) if words else 0

            # 标点符号特征
            features['exclamation_count'] = text.count('!')
            features['question_count'] = text.count('?')
            features['caps_count'] = sum(1 for c in text if c.isupper())
            features['caps_ratio'] = features['caps_count'] / max(len(text), 1)

            # 数字特征
            numbers = re.findall(r'\d+', text)
            features['number_count'] = len(numbers)

            # 特殊字符
            features['emoji_count'] = len(re.findall(r'[😀-🙏🌀-🗿🚀-🛿]', text))

            linguistic_features.append(features)

        linguistic_df = pd.DataFrame(linguistic_features)
        print(f"语言学特征维度: {linguistic_df.shape}")

        return linguistic_df

    def create_topic_features(self, texts, n_topics=5):
        """
        创建主题特征（新增功能）
        """
        print(f"创建主题特征，主题数量: {n_topics}")

        try:
            # 使用CountVectorizer为LDA准备数据
            count_vectorizer = CountVectorizer(
                max_features=1000,
                stop_words='english',
                min_df=2,
                max_df=0.8
            )

            count_matrix = count_vectorizer.fit_transform(texts)

            # LDA主题建模
            lda = LatentDirichletAllocation(
                n_components=n_topics,
                random_state=42,
                max_iter=10
            )

            topic_matrix = lda.fit_transform(count_matrix)

            # 创建主题特征DataFrame
            topic_columns = [f'topic_{i}' for i in range(n_topics)]
            topic_df = pd.DataFrame(topic_matrix, columns=topic_columns)

            # 保存模型
            self.vectorizers['count'] = count_vectorizer
            self.vectorizers['lda'] = lda

            print(f"主题特征维度: {topic_df.shape}")

            return topic_df

        except Exception as e:
            print(f"主题建模失败: {e}")
            # 返回零矩阵
            topic_columns = [f'topic_{i}' for i in range(n_topics)]
            return pd.DataFrame(0, index=range(len(texts)), columns=topic_columns)

    def combine_features(self, texts, use_tfidf=True, use_sentiment=True,
                        use_linguistic=True, use_topics=True):
        """
        组合所有特征
        """
        print("组合所有特征...")

        all_features = []

        # TF-IDF特征
        if use_tfidf:
            tfidf_matrix, _ = self.create_tfidf_features(texts)
            all_features.append(tfidf_matrix)

        # 数值特征
        numerical_features = []

        if use_sentiment:
            sentiment_features = self.create_sentiment_features(texts)
            numerical_features.append(sentiment_features)

        if use_linguistic:
            linguistic_features = self.create_linguistic_features(texts)
            numerical_features.append(linguistic_features)

        if use_topics:
            topic_features = self.create_topic_features(texts)
            numerical_features.append(topic_features)

        # 合并数值特征
        if numerical_features:
            combined_numerical = pd.concat(numerical_features, axis=1)
            all_features.append(combined_numerical.values)

        print(f"特征组合完成，共 {len(all_features)} 种特征类型")

        return all_features, self.vectorizers

    def get_feature_importance(self, model, feature_names=None):
        """
        获取特征重要性（用于模型解释）
        """
        try:
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importances = abs(model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_)
            else:
                print("模型不支持特征重要性分析")
                return None

            if feature_names is None:
                feature_names = [f'feature_{i}' for i in range(len(importances))]

            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)

            return importance_df

        except Exception as e:
            print(f"获取特征重要性失败: {e}")
            return None