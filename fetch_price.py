# fetch_price.py
import akshare as ak
import pandas as pd
import os

os.makedirs("data", exist_ok=True)

# 和新闻时间对齐：2026‑10‑20 至 2026‑12‑24，注意格式YYYYMMDD
df_price = ak.stock_zh_a_hist_em(
    symbol="600519",
    period="daily",
    start_date="20261020",
    end_date="20261224",
    adjust="qfq"
)

df_price = df_price.rename(columns={
    "日期": "trade_dt",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume"
})
df_price["trade_dt"] = pd.to_datetime(df_price["trade_dt"])

df_price.to_csv("data/stock_price.csv", index=False, encoding="utf-8-sig")
print(f"行情获取完成，共 {len(df_price)} 条，保存 data/stock_price.csv")
print(df_price.head())
