"""
模型训练和评估模块
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
import joblib
import os


class ModelTrainer:
    """模型训练和评估类"""

    def __init__(self, random_state=42):
        """初始化模型训练器"""
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None

    def initialize_models(self):
        """
        初始化所有模型
        """
        print("\n🤖 初始化模型...")

        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                solver='lbfgs'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                random_state=self.random_state
            ),
            'SVM': SVC(
                kernel='rbf',
                random_state=self.random_state,
                probability=True
            ),
            'Naive Bayes': MultinomialNB()
        }

        print(f"✅ 初始化了 {len(self.models)} 个模型:")
        for name in self.models.keys():
            print(f"   - {name}")

        return self.models

    def prepare_data(self, X, y, test_size=0.2):
        """
        准备训练和测试数据
        """
        print("\n📊 准备数据集...")

        # 转换稀疏矩阵为密集矩阵（如果需要）
        if hasattr(X, 'toarray'):
            X = X.toarray()

        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y
        )

        print(f"✅ 数据分割完成:")
        print(f"   - 训练集: {X_train.shape[0]} 样本, {X_train.shape[1]} 特征")
        print(f"   - 测试集: {X_test.shape[0]} 样本")
        print(f"   - 训练集标签分布: {pd.Series(y_train).value_counts().to_dict()}")
        print(f"   - 测试集标签分布: {pd.Series(y_test).value_counts().to_dict()}")

        return X_train, X_test, y_train, y_test

    def train_models(self, X_train, y_train, cv_folds=5):
        """
        训练所有模型并进行交叉验证
        """
        print(f"\n🚀 训练模型 (交叉验证={cv_folds}折)...")

        for name, model in self.models.items():
            print(f"\n  训练 {name}...")

            try:
                # 训练模型
                model.fit(X_train, y_train)

                # 交叉验证
                cv_scores = cross_val_score(
                    model, X_train, y_train,
                    cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state),
                    scoring='accuracy'
                )

                self.results[name] = {
                    'model': model,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'cv_scores': cv_scores
                }

                print(f"  ✅ CV准确率: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

            except Exception as e:
                print(f"  ❌ 训练失败: {e}")
                continue

        print(f"\n✅ 训练完成，共 {len(self.results)} 个模型成功训练")

        return self.results

    def evaluate_models(self, X_test, y_test):
        """
        在测试集上评估所有模型
        """
        print("\n📈 评估模型...")

        evaluation_results = {}

        for name, result in self.results.items():
            model = result['model']

            try:
                # 预测
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

                # 计算指标
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, zero_division=0)
                recall = recall_score(y_test, y_pred, zero_division=0)
                f1 = f1_score(y_test, y_pred, zero_division=0)
                roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None

                evaluation_results[name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'roc_auc': roc_auc,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba,
                    'confusion_matrix': confusion_matrix(y_test, y_pred),
                    'classification_report': classification_report(y_test, y_pred, output_dict=True)
                }

                print(f"\n  {name}:")
                print(f"    准确率: {accuracy:.4f}")
                print(f"    精确率: {precision:.4f}")
                print(f"    召回率: {recall:.4f}")
                print(f"    F1分数: {f1:.4f}")
                if roc_auc:
                    print(f"    ROC AUC: {roc_auc:.4f}")

            except Exception as e:
                print(f"  ❌ 评估失败: {e}")
                continue

        return evaluation_results

    def get_best_model(self, evaluation_results, metric='accuracy'):
        """
        获取最佳模型
        """
        if not evaluation_results:
            return None, None

        best_name = max(
            evaluation_results.keys(),
            key=lambda x: evaluation_results[x][metric]
        )

        best_model = self.results[best_name]['model']
        best_score = evaluation_results[best_name][metric]

        self.best_model = best_model
        self.best_model_name = best_name

        print(f"\n🏆 最佳模型: {best_name}")
        print(f"   {metric}: {best_score:.4f}")

        return best_name, best_model

    def print_detailed_results(self, evaluation_results, y_test):
        """
        打印详细结果
        """
        print("\n" + "="*60)
        print("详细评估结果")
        print("="*60)

        for name, results in evaluation_results.items():
            print(f"\n{name}:")
            print("-" * 40)

            print(f"准确率: {results['accuracy']:.4f}")
            print(f"精确率: {results['precision']:.4f}")
            print(f"召回率: {results['recall']:.4f}")
            print(f"F1分数: {results['f1']:.4f}")
            if results['roc_auc']:
                print(f"ROC AUC: {results['roc_auc']:.4f}")

            print("\n混淆矩阵:")
            print(results['confusion_matrix'])

    def save_model(self, model, filename, model_dir='models'):
        """
        保存模型
        """
        os.makedirs(model_dir, exist_ok=True)
        filepath = os.path.join(model_dir, filename)

        try:
            joblib.dump(model, filepath)
            print(f"\n💾 模型已保存到: {filepath}")
            return filepath
        except Exception as e:
            print(f"❌ 保存模型失败: {e}")
            return None

    def compare_with_baseline(self, evaluation_results):
        """
        与基线模型对比
        """
        print("\n" + "="*60)
        print("与基线模型对比")
        print("="*60)

        baseline_accuracy = 0.56  # 参考代码的准确率

        print(f"\n基线准确率 (参考代码): {baseline_accuracy:.4f}")
        print("\n改进版本结果:")

        improvements = []
        for name, results in evaluation_results.items():
            accuracy = results['accuracy']
            improvement = accuracy - baseline_accuracy
            improvement_percent = (improvement / baseline_accuracy) * 100

            improvements.append((name, accuracy, improvement, improvement_percent))

            status = "✅" if improvement > 0 else "❌"
            print(f"{status} {name}: {accuracy:.4f} (改进: {improvement:+.4f}, {improvement_percent:+.1f}%)")

        # 找出最大改进
        best_name, best_accuracy, max_improvement, max_improvement_percent = max(
            improvements, key=lambda x: x[2]
        )

        print(f"\n🏆 最大改进: {best_name}")
        print(f"   准确率: {best_accuracy:.4f}")
        print(f"   改进: {max_improvement:+.4f} ({max_improvement_percent:+.1f}%)")
