# api/main.py
import os
import sqlite3
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

DB_PATH = "data/stock_news.db"

app = FastAPI(title="金融新闻情感量化回测 API", version="1.0")

# 允许 Streamlit 跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_conn():
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=500, detail=f"数据库不存在：{DB_PATH}")
    return sqlite3.connect(DB_PATH)


def df_to_records(df: pd.DataFrame):
    """DataFrame → JSON 可序列化 list（处理 Timestamp/NaN）"""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].astype(str)
    df = df.where(pd.notnull(df), None)
    return df.to_dict(orient="records")


@app.get("/")
def root():
    return {"msg": "API 运行中", "docs": "/docs"}


# ---------------- 接口 1：数据概览 ----------------
@app.get("/api/data/overview")
def data_overview():
    conn = get_conn()
    try:
        news = pd.read_sql("SELECT * FROM news_clean", conn)
        price = pd.read_sql("SELECT * FROM stock_price", conn)
    finally:
        conn.close()

    return {
        "news_count": int(len(news)),
        "price_days": int(len(price)),
        "news_time_range": [
            str(news["发布时间"].min()) if "发布时间" in news.columns else None,
            str(news["发布时间"].max()) if "发布时间" in news.columns else None,
        ],
        "trade_date_range": [
            str(price["trade_dt"].min()) if "trade_dt" in price.columns else None,
            str(price["trade_dt"].max()) if "trade_dt" in price.columns else None,
        ],
        "news_columns": list(news.columns),
        "price_columns": list(price.columns),
        "news_sample": df_to_records(news.head(5)),
        "price_sample": df_to_records(price.head(5)),
    }


# ---------------- 接口 2：情感分析结果 ----------------
@app.get("/api/sentiment/result")
def sentiment_result():
    conn = get_conn()
    try:
        news = pd.read_sql("SELECT * FROM news_clean", conn)
    finally:
        conn.close()

    # 若 test_pred.csv 存在，读取模型预测结果
    pred_path = "data/test_pred.csv"
    pred_info = {}
    if os.path.exists(pred_path):
        pred = pd.read_csv(pred_path, encoding="utf-8-sig")
        if "trend_signal" in pred.columns:
            pred_info["label_dist"] = (
                pred["trend_signal"].value_counts().sort_index().to_dict()
            )
        if "pred_signal" in pred.columns:
            pred_info["pred_dist"] = (
                pred["pred_signal"].value_counts().sort_index().to_dict()
            )
        pred_info["test_count"] = int(len(pred))
        if "trend_signal" in pred.columns and "pred_signal" in pred.columns:
            from sklearn.metrics import f1_score
            pred_info["macro_f1"] = float(
                f1_score(pred["trend_signal"], pred["pred_signal"], average="macro")
            )
        pred_info["pred_sample"] = df_to_records(
            pred[["新闻标题", "trend_signal", "pred_signal"]].head(20)
            if "新闻标题" in pred.columns
            else pred.head(20)
        )

    return {
        "news_count": int(len(news)),
        "news_columns": list(news.columns),
        **pred_info,
    }


# ---------------- 接口 3：回测结果 ----------------
@app.get("/api/backtest/result")
def backtest_result():
    conn = get_conn()
    try:
        perf = pd.read_sql("SELECT * FROM backtest_perf", conn)
        net = pd.read_sql("SELECT * FROM backtest_net", conn)
        trades = pd.read_sql("SELECT * FROM trade_records", conn)
    finally:
        conn.close()

    return {
        "performance": df_to_records(perf),
        "net_curve": df_to_records(net),
        "trade_count": int(len(trades)),
        "trades": df_to_records(trades),
    }


# ---------------- 接口 4：交易日/新闻明细查询 ----------------
@app.get("/api/news/list")
def news_list(limit: int = 50, offset: int = 0):
    conn = get_conn()
    try:
        df = pd.read_sql(
            f"SELECT * FROM news_clean LIMIT {int(limit)} OFFSET {int(offset)}", conn
        )
    finally:
        conn.close()
    return {"total": int(len(df)), "items": df_to_records(df)}