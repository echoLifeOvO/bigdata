"""
特征提取模块
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import scipy.sparse as sp


class FeatureExtractor:
    """特征提取类"""

    def __init__(self):
        """初始化特征提取器"""
        self.vectorizers = {}

    def extract_bow(self, texts, max_features=5000):
        """
        提取Bag-of-Words特征（词频）
        """
        print("\n🎯 提取Bag-of-Words特征...")

        vectorizer = CountVectorizer(
            max_features=max_features,
            stop_words='english',
            min_df=2,
            max_df=0.8,
            lowercase=True
        )

        X = vectorizer.fit_transform(texts)
        self.vectorizers['bow'] = vectorizer

        print(f"✅ BOW特征维度: {X.shape}")
        print(f"   - 样本数: {X.shape[0]}")
        print(f"   - 特征数: {X.shape[1]}")

        return X

    def extract_tfidf(self, texts, max_features=5000, ngram_range=(1, 1)):
        """
        提取TF-IDF特征
        """
        print(f"\n🎯 提取TF-IDF特征 (ngram_range={ngram_range})...")

        vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            min_df=2,
            max_df=0.8,
            lowercase=True,
            ngram_range=ngram_range
        )

        X = vectorizer.fit_transform(texts)
        key = f'tfidf_{ngram_range}'
        self.vectorizers[key] = vectorizer

        print(f"✅ TF-IDF特征维度: {X.shape}")
        print(f"   - 样本数: {X.shape[0]}")
        print(f"   - 特征数: {X.shape[1]}")

        return X

    def extract_ngram(self, texts, max_features=5000, n=2):
        """
        提取N-gram特征
        """
        print(f"\n🎯 提取{n}-gram特征...")

        vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            min_df=2,
            max_df=0.8,
            lowercase=True,
            ngram_range=(n, n)
        )

        X = vectorizer.fit_transform(texts)
        self.vectorizers[f'ngram_{n}'] = vectorizer

        print(f"✅ {n}-gram特征维度: {X.shape}")
        print(f"   - 样本数: {X.shape[0]}")
        print(f"   - 特征数: {X.shape[1]}")

        return X

    def combine_features(self, *feature_matrices):
        """
        组合多个特征矩阵
        """
        print("\n🔗 组合特征矩阵...")

        combined = sp.hstack(feature_matrices)

        print(f"✅ 组合后特征维度: {combined.shape}")

        return combined

    def get_feature_names(self, vectorizer_key):
        """
        获取特征名称
        """
        if vectorizer_key in self.vectorizers:
            return self.vectorizers[vectorizer_key].get_feature_names_out()
        return None

    def get_top_features(self, model, vectorizer_key, n=10):
        """
        获取最重要的特征
        """
        if vectorizer_key not in self.vectorizers:
            return None

        vectorizer = self.vectorizers[vectorizer_key]
        feature_names = vectorizer.get_feature_names_out()

        if hasattr(model, 'coef_'):
            coef = model.coef_[0]
        elif hasattr(model, 'feature_importances_'):
            coef = model.feature_importances_
        else:
            return None

        # 获取最大和最小的特征
        top_indices = np.argsort(coef)[-n:]
        bottom_indices = np.argsort(coef)[:n]

        top_features = [(feature_names[i], coef[i]) for i in top_indices[::-1]]
        bottom_features = [(feature_names[i], coef[i]) for i in bottom_indices]

        return top_features, bottom_features
