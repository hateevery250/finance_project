import sys
import os
sys.path.append(os.path.abspath("."))

import pandas as pd
import numpy as np
import jieba
from snownlp import SnowNLP
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report
import joblib
from collections import Counter
import matplotlib.pyplot as plt

from utils.text import jieba_tokenize   # 关键：与回测共用，保证 pickle 可反序列化

# ---------------------- 配置 ----------------------
THRESHOLD_A = (-0.3, 0.3)     # 版本A阈值，模拟LLM调用1
THRESHOLD_B = (-0.25, 0.25)   # 版本B阈值，模拟LLM调用2（稳定性测试）
OUT_MODEL_DIR = "data"
os.makedirs(OUT_MODEL_DIR, exist_ok=True)


def get_trend_signal(text, neg_thr, pos_thr):
    """
    弱标注：SnowNLP 中文情感得分 [0,1] → trend_signal ∈ {-1,0,1}
    中心化到 [-0.5,+0.5]：>pos_thr 看多(1)，<neg_thr 看空(-1)，中间中性(0)
    """
    try:
        score = SnowNLP(str(text)).sentiments
    except Exception:
        score = 0.5
    norm_score = score - 0.5
    if norm_score > pos_thr:
        return 1
    elif norm_score < neg_thr:
        return -1
    else:
        return 0


def stability_test(df_sample):
    """稳定性测试：两套阈值模拟两次LLM标注，统计一致率"""
    label_a = df_sample["新闻内容"].apply(lambda x: get_trend_signal(x, *THRESHOLD_A))
    label_b = df_sample["新闻内容"].apply(lambda x: get_trend_signal(x, *THRESHOLD_B))
    agree = int(np.sum(label_a.values == label_b.values))
    total = len(label_a)
    agree_rate = agree / total if total > 0 else 0.0
    print("\n===== 稳定性测试（模拟两次LLM标注，从测试集抽50条）=====")
    print(f"样本量 {total}, 标签一致数量 {agree}, 一致率: {agree_rate:.4f}")
    return agree_rate, label_a, label_b


if __name__ == "__main__":
    df = pd.read_csv("data/news_cleaned.csv", encoding="utf-8-sig")
    df["trade_dt"] = pd.to_datetime(df["trade_dt"])
    df = df.sort_values(["trade_dt", "发布时间"]).reset_index(drop=True)

    # ---------------------- 1. 弱标注 ----------------------
    df["trend_signal"] = df["新闻内容"].apply(
        lambda x: get_trend_signal(x, *THRESHOLD_A)
    )

    # ---------------------- 2. 按交易日时序切分 8:2（禁止 shuffle） ----------------------
    dates = df["trade_dt"].sort_values().unique()
    cut_date = dates[int(len(dates) * 0.8)]
    train_df = df[df["trade_dt"] < cut_date].copy()
    test_df = df[df["trade_dt"] >= cut_date].copy()
    print(f"切分日期：{cut_date}，训练 {len(train_df)} 条，测试 {len(test_df)} 条")

    # 稳定性测试：从测试集抽50条
    n_sample = min(50, len(test_df))
    sample_50 = test_df.sample(n_sample, random_state=42)
    stability_test(sample_50)

    # ---------------------- 3. 类别检查 ----------------------
    print("\n===== 训练集标签分布 =====")
    print(train_df["trend_signal"].value_counts().sort_index())
    print("\n===== 测试集标签分布 =====")
    print(test_df["trend_signal"].value_counts().sort_index())

    vc = train_df["trend_signal"].value_counts()
    for cls in [-1, 0, 1]:
        if vc.get(cls, 0) == 0:
            print(f"⚠️ 警告：训练集类别 {cls} 样本为 0，模型无法学习该类。"
                  f"建议放宽 THRESHOLD_A 或换弱标注方法。")

    # ---------------------- 4. TF-IDF（jieba 分词，只在训练集 fit） ----------------------
    tfidf = TfidfVectorizer(
        analyzer=jieba_tokenize,
        max_features=2000,
        min_df=1,
        ngram_range=(1, 2)
    )
    X_train = tfidf.fit_transform(train_df["新闻内容"])
    X_test = tfidf.transform(test_df["新闻内容"])

    y_train = train_df["trend_signal"].values
    y_test = test_df["trend_signal"].values

    # ---------------------- 5. 三分类逻辑回归 ----------------------
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print("\n===== 三分类模型评估（时序测试集）=====")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))

    # ---------------------- 新增：基线对比计算 ----------------------
    np.random.seed(42)
    y_pred_random = np.random.choice([-1, 0, 1], size=len(y_test))
    f1_random = f1_score(y_test, y_pred_random, average="macro")

    major_class = Counter(y_test).most_common(1)[0][0]
    y_pred_major = [major_class] * len(y_test)
    f1_major = f1_score(y_test, y_pred_major, average="macro")

    print("\n===== Macro-F1 对比汇总 =====")
    print(f"多数类基线: {f1_major:.4f}")
    print(f"随机猜测基线: {f1_random:.4f}")
    print(f"逻辑回归模型: {macro_f1:.4f}")

    # ---------------------- 新增：绘制对比柱状图 ----------------------
    labels = ["多数类基线", "随机猜测基线", "逻辑回归"]
    scores = [f1_major, f1_random, macro_f1]

    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(labels, scores, color=["#8899bb", "#77bb99", "#dd7766"])

    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                 f"{h:.4f}", ha="center")

    plt.ylabel("Macro-F1")
    plt.title("不同方法 Macro-F1 对比")
    plt.ylim(0, 0.65)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_MODEL_DIR, "macro_f1_compare.png"), dpi=300)
    plt.show()

    # ---------------------- 6. 保存模型与向量化器 ----------------------
    joblib.dump(clf, os.path.join(OUT_MODEL_DIR, "cls_model.pkl"))
    joblib.dump(tfidf, os.path.join(OUT_MODEL_DIR, "tfidf_vec.pkl"))
    print(f"\n模型已保存到 {OUT_MODEL_DIR}")

    # ---------------------- 7. 保存测试集预测结果 ----------------------
    test_df["pred_signal"] = y_pred
    test_df.to_csv("data/test_pred.csv", index=False, encoding="utf-8-sig")

    print("\n【报告说明】")
    print("1) 弱标注使用 SnowNLP 中文情感词典 + 阈值映射到 -1/0/1，替代 LLM 弱标注；")
    print("2) 稳定性测试以两套阈值模拟两次标注，统计一致率；")
    print("3) TF-IDF 使用 jieba 分词（utils.text.jieba_tokenize），仅在训练集 fit；")
    print("4) 按交易日时序 8:2 切分，禁止随机切分，避免同日新闻跨训练/测试集；")
    print("5) Macro-F1 衡量模型对规则标签的拟合能力，非对真实涨跌的预测能力；")
    print("6) 增加多数类基线、随机猜测基线作为对照，验证模型效果优于简单策略。")
