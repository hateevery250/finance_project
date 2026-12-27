# frontend/app.py
import streamlit as st
import pandas as pd
import sqlite3
import os
import requests
import plotly.express as px

st.set_page_config(page_title="新闻情感量化回测系统", layout="wide")

API_BASE = "http://127.0.0.1:8001"
DB_PATH = "data/stock_news.db"


def api_get(path):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.warning(f"API 请求失败（{e}），将尝试直连数据库。")
        return None


def load_table(table):
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    try:
        return pd.read_sql(f"SELECT * FROM {table}", conn)
    finally:
        conn.close()


# ================= 侧边栏导航 =================
st.sidebar.title("导航")
page = st.sidebar.radio(
    "选择页面",
    ["📊 数据概览", "🧠 情感分析结果", "📈 回测结果"]
)


# ================= 页面 1：数据概览 =================
if page == "📊 数据概览":
    st.title("📊 数据概览")

    overview = api_get("/api/data/overview")
    if overview is None:
        news = load_table("news_clean")
        price = load_table("stock_price")
        overview = {
            "news_count": len(news),
            "price_days": len(price),
            "news_time_range": [str(news["发布时间"].min()), str(news["发布时间"].max())] if len(news) else [None, None],
            "trade_date_range": [str(price["trade_dt"].min()), str(price["trade_dt"].max())] if len(price) else [None, None],
            "news_columns": list(news.columns),
            "price_columns": list(price.columns),
            "news_sample": news.head(5).to_dict("records"),
            "price_sample": price.head(5).to_dict("records"),
        }

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("清洗后新闻条数", overview["news_count"])
    c2.metric("行情交易日数", overview["price_days"])
    c3.metric("新闻时间起", str(overview["news_time_range"][0])[:10])
    c4.metric("新闻时间止", str(overview["news_time_range"][1])[:10])

    st.subheader("新闻数据字段")
    st.write(overview["news_columns"])
    st.subheader("行情数据字段")
    st.write(overview["price_columns"])

    st.subheader("新闻样本（前5条）")
    st.dataframe(pd.DataFrame(overview["news_sample"]), use_container_width=True)

    st.subheader("行情样本（前5条）")
    st.dataframe(pd.DataFrame(overview["price_sample"]), use_container_width=True)


# ================= 页面 2：情感分析结果 =================
elif page == "🧠 情感分析结果":
    st.title("🧠 情感分析结果")

    sent = api_get("/api/sentiment/result")
    pred_df = pd.DataFrame()
    if os.path.exists("data/test_pred.csv"):
        pred_df = pd.read_csv("data/test_pred.csv", encoding="utf-8-sig")

    if sent is None and len(pred_df) > 0:
        sent = {
            "news_count": len(load_table("news_clean")),
            "label_dist": pred_df["trend_signal"].value_counts().sort_index().to_dict() if "trend_signal" in pred_df else {},
            "pred_dist": pred_df["pred_signal"].value_counts().sort_index().to_dict() if "pred_signal" in pred_df else {},
            "test_count": len(pred_df),
            "pred_sample": pred_df.head(20).to_dict("records"),
        }

    if sent:
        c1, c2, c3 = st.columns(3)
        c1.metric("测试集样本数", sent.get("test_count", 0))
        c2.metric("Macro-F1", f"{sent.get('macro_f1', 0):.4f}" if "macro_f1" in sent else "N/A")
        c3.metric("新闻总数", sent.get("news_count", 0))

        if "label_dist" in sent and sent["label_dist"]:
            st.subheader("测试集真实标签分布（弱标注）")
            df_label = pd.DataFrame({
                "标签": list(sent["label_dist"].keys()),
                "数量": list(sent["label_dist"].values()),
            })
            fig = px.bar(df_label, x="标签", y="数量", text="数量",
                         title="trend_signal 分布（-1看空 / 0中性 / 1看多）")
            st.plotly_chart(fig, use_container_width=True)

        if "pred_dist" in sent and sent["pred_dist"]:
            st.subheader("模型预测标签分布")
            df_pred = pd.DataFrame({
                "标签": list(sent["pred_dist"].keys()),
                "数量": list(sent["pred_dist"].values()),
            })
            fig2 = px.bar(df_pred, x="标签", y="数量", text="数量",
                          title="pred_signal 分布")
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("测试集预测样本（前20条）")
        st.dataframe(pd.DataFrame(sent.get("pred_sample", [])), use_container_width=True)

        st.info("说明：弱标注使用 SnowNLP 中文情感词典 + 阈值映射到 -1/0/1，"
                "Macro-F1 衡量模型对规则标签的拟合能力，非对真实涨跌的预测能力。")


# ================= 页面 3：回测结果 =================
elif page == "📈 回测结果":
    st.title("📈 回测结果：策略 vs 买入持有基准")

    bt = api_get("/api/backtest/result")
    perf_df = pd.DataFrame()
    net_df = pd.DataFrame()
    if bt is None:
        perf_df = load_table("backtest_perf")
        net_df = load_table("backtest_net")
    else:
        perf_df = pd.DataFrame(bt.get("performance", []))
        net_df = pd.DataFrame(bt.get("net_curve", []))

    if len(perf_df) > 0:
        st.subheader("绩效对比表")
        st.dataframe(perf_df, use_container_width=True)

    if len(net_df) > 0:
        net_df["trade_dt"] = pd.to_datetime(net_df["trade_dt"])
        st.subheader("净值曲线")
        fig = px.line(net_df, x="trade_dt",
                      y=["strategy_net", "bh_net"],
                      labels={"value": "资产净值", "trade_dt": "交易日", "variable": "策略"},
                      title="新闻情感策略 vs Buy-Hold 基准")
        st.plotly_chart(fig, use_container_width=True)

    if bt and bt.get("trades"):
        st.subheader(f"交易记录（共 {bt.get('trade_count', 0)} 笔）")
        st.dataframe(pd.DataFrame(bt["trades"]), use_container_width=True)

    st.info("口径说明：t-1 日聚合信号用于 t 日开盘价成交；sig=1 买入、sig=-1 卖出、0 空仓；"
            "手续费按成交额万分之5双边收取；空仓期收益记 0 参与夏普计算。")
