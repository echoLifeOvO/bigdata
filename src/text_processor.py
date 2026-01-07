"""
文本处理模块
"""
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# 下载必要的NLTK数据
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


class TextProcessor:
    """文本处理类"""

    def __init__(self):
        """初始化文本处理器"""
        self.stop_words = set(stopwords.words('english'))

    def merge_headlines(self, df, headline_cols=None):
        """
        合并多个新闻标题列为单一文本
        """
        print("\n📝 合并新闻标题...")

        if headline_cols is None:
            # 自动检测Top1-Top25列
            headline_cols = [col for col in df.columns if col.startswith('Top')]

        def merge_row(row):
            """合并一行的所有标题"""
            headlines = []
            for col in headline_cols:
                if pd.notna(row[col]):
                    headlines.append(str(row[col]))
            return ' '.join(headlines)

        df = df.copy()
        df['merged_text'] = df.apply(merge_row, axis=1)

        print(f"✅ 合并完成，共 {len(df)} 条文本")

        if len(df) > 0:
            print(f"📊 平均文本长度: {df['merged_text'].str.len().mean():.0f} 字符")

        return df

    def clean_text(self, text):
        """
        清理单个文本
        """
        if pd.isna(text):
            return ""

        text = str(text)

        # 1. 移除b"前缀
        if text.startswith('b"') and text.endswith('"'):
            text = text[2:-1]
        elif text.startswith("b'") and text.endswith("'"):
            text = text[2:-1]

        # 2. 转换为小写
        text = text.lower()

        # 3. 移除URL
        text = re.sub(r'http\S+|www\S+', '', text)

        # 4. 移除HTML标签
        text = re.sub(r'<[^>]+>', '', text)

        # 5. 移除特殊字符，保留字母数字和空格
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

        # 6. 移除多余空白
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def preprocess_texts(self, df, text_column='merged_text'):
        """
        预处理所有文本
        """
        print("\n🧹 预处理文本...")

        df = df.copy()

        # 1. 清理文本
        print("  - 清理文本...")
        df['cleaned_text'] = df[text_column].apply(self.clean_text)

        # 2. 移除空文本
        print("  - 移除空文本...")
        initial_count = len(df)
        df = df[df['cleaned_text'].str.len() > 0]
        removed_count = initial_count - len(df)
        if removed_count > 0:
            print(f"    移除了 {removed_count} 条空文本")

        print(f"✅ 预处理完成，最终 {len(df)} 条文本")
        print(f"📊 平均清理后文本长度: {df['cleaned_text'].str.len().mean():.0f} 字符")

        return df

    def tokenize(self, text):
        """
        分词
        """
        tokens = word_tokenize(text.lower())
        # 移除停用词
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]
        return tokens

    def get_statistics(self, df, text_column='cleaned_text'):
        """
        获取文本统计信息
        """
        print("\n📊 文本统计信息:")
        print(f"  - 总文本数: {len(df)}")
        print(f"  - 平均长度: {df[text_column].str.len().mean():.0f} 字符")
        print(f"  - 最长文本: {df[text_column].str.len().max()} 字符")
        print(f"  - 最短文本: {df[text_column].str.len().min()} 字符")

        # 词数统计
        word_counts = df[text_column].str.split().str.len()
        print(f"  - 平均词数: {word_counts.mean():.0f} 词")
        print(f"  - 最多词数: {word_counts.max()} 词")
        print(f"  - 最少词数: {word_counts.min()} 词")
