# scripts/backtest_fixed.py
import sys
import os
sys.path.append(os.path.abspath("."))

import pandas as pd
import numpy as np
import joblib
import sqlite3
import matplotlib.pyplot as plt

from utils.text import jieba_tokenize   # 关键：保证 pickle 能反序列化 tfidf_vec

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------- 回测参数（报告需写明） ----------------------
FEE_RATE = 0.0005     # 手续费：成交额万分之5，双边
INIT_CAPITAL = 10000
RF_ANNUAL = 0.02      # 无风险利率（年化），用于夏普


def calc_performance(net_series):
    """计算回测指标：总收益、年化、夏普、最大回撤"""
    net_arr = pd.Series(net_series).dropna().astype(float).values
    if len(net_arr) < 2:
        return {"总收益率": 0, "年化收益率": 0, "夏普比率": 0, "最大回撤": 0}
    total_return = net_arr[-1] / net_arr[0] - 1
    days = len(net_arr)
    annual = (1 + total_return) ** (252 / days) - 1

    ret_series = pd.Series(net_arr).pct_change().dropna()
    rf = RF_ANNUAL / 252
    excess_ret = ret_series - rf
    std = excess_ret.std()
    sharpe = np.sqrt(252) * excess_ret.mean() / std if std != 0 else 0.0

    cum_max = pd.Series(net_arr).cummax().values
    drawdown = net_arr / cum_max - 1
    max_dd = drawdown.min()
    return {
        "总收益率": round(float(total_return), 4),
        "年化收益率": round(float(annual), 4),
        "夏普比率": round(float(sharpe), 4),
        "最大回撤": round(float(max_dd), 4),
    }


if __name__ == "__main__":
    # ========== 1. 读取清洗数据 + 模型预测 ==========
    df = pd.read_csv("data/news_cleaned.csv", encoding="utf-8-sig")
    df["trade_dt"] = pd.to_datetime(df["trade_dt"])
    df = df.sort_values(["trade_dt", "发布时间"]).reset_index(drop=True)

    clf = joblib.load("data/cls_model.pkl")
    tfidf_vec = joblib.load("data/tfidf_vec.pkl")

    X_all = tfidf_vec.transform(df["新闻内容"].astype(str))
    df["signal"] = clf.predict(X_all)   # 输出 -1 / 0 / 1

    # ========== 2. 先聚合到日频，再 shift(1) —— 消除未来函数 ==========
    daily_df = df.groupby("trade_dt").agg(
        signal=("signal", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 0),
        open=("open", "first"),
        close=("close", "first"),
    ).reset_index().sort_values("trade_dt").reset_index(drop=True)

    # t-1 日聚合信号用于 t 日交易
    daily_df["signal_lag1"] = daily_df["signal"].shift(1)
    daily_df = daily_df.dropna(subset=["open", "close", "signal_lag1"]).reset_index(drop=True)

    # ========== 3. 回测循环（开盘价成交，sig=1 买 / sig=-1 卖 / 0 空仓） ==========
    capital = INIT_CAPITAL
    shares = 0
    net_value_list = []
    trade_records = []

    for idx, row in daily_df.iterrows():
        sig = row["signal_lag1"]
        open_price = row["open"]
        close_price = row["close"]
        dt = row["trade_dt"]

        if sig == 1 and shares == 0:
            # 看多信号，买入
            buy_cash = capital * (1 - FEE_RATE)
            shares = buy_cash / open_price
            capital = 0.0
            trade_records.append({"date": dt, "action": "BUY", "price": open_price})
        elif sig == -1 and shares > 0:
            # 看空信号，卖出
            capital = shares * open_price * (1 - FEE_RATE)
            shares = 0.0
            trade_records.append({"date": dt, "action": "SELL", "price": open_price})

        net_val = capital + shares * close_price
        net_value_list.append({"trade_dt": dt, "strategy_net": net_val})

    net_df = pd.DataFrame(net_value_list).reset_index(drop=True)

    # ========== 4. Buy & Hold 基准（从回测首日开盘买入持有） ==========
    assert len(net_df) == len(daily_df), "net_df 与 daily_df 长度不一致"
    bh_start_price = daily_df.iloc[0]["open"]
    net_df["bh_net"] = INIT_CAPITAL / bh_start_price * daily_df["close"].values

    # ========== 5. 指标计算 ==========
    strat_perf = calc_performance(net_df["strategy_net"])
    bh_perf = calc_performance(net_df["bh_net"])
    trade_count = len(trade_records)

    print("=" * 60)
    print(f"策略回测结果（初始资金 {INIT_CAPITAL}，信号规则 sig=±1，手续费率{FEE_RATE}）")
    print(f"交易总次数：{trade_count}")
    print(f"策略指标   {strat_perf}")
    print(f"买入持有基准 {bh_perf}")
    print("=" * 60)
    print("【口径说明】")
    print("1) t-1 日聚合信号用于 t 日开盘价成交；")
    print("2) 三分类信号 -1/0/1：sig=1 买入、sig=-1 卖出、0 空仓；")
    print("3) 空仓期净值不变，日收益记 0 参与夏普计算；")
    print("4) 手续费按成交额万分之5双边收取；")
    print("5) Buy&Hold 基准从回测首日开盘买入持有至末日。")

    # ========== 6. 净值曲线图 ==========
    plt.figure(figsize=(10, 5))
    plt.plot(net_df["trade_dt"], net_df["strategy_net"], label="新闻情感策略")
    plt.plot(net_df["trade_dt"], net_df["bh_net"], label="Buy-Hold基准")
    plt.title("策略净值 vs 买入持有基准")
    plt.xlabel("交易日")
    plt.ylabel("资产净值")
    plt.legend()
    plt.tight_layout()
    plt.savefig("data/backtest_net_curve.png", dpi=150)
    plt.close()
    print("\n净值曲线图保存 data/backtest_net_curve.png")

    # ========== 7. 落盘 CSV + SQLite（供 Web 读取） ==========
    net_df.to_csv("data/backtest_result.csv", index=False, encoding="utf-8-sig")

    perf_df = pd.DataFrame([
        {"strategy": "news_sentiment", **strat_perf, "trade_count": trade_count},
        {"strategy": "buy_hold", **bh_perf, "trade_count": 0},
    ])
    perf_df.to_csv("data/backtest_perf.csv", index=False, encoding="utf-8-sig")

    conn = sqlite3.connect("data/stock_news.db")
    net_df.to_sql("backtest_net", conn, if_exists="replace", index=False)
    perf_df.to_sql("backtest_perf", conn, if_exists="replace", index=False)
    pd.DataFrame(trade_records).to_sql("trade_records", conn, if_exists="replace", index=False)
    conn.close()
    print("回测明细/绩效已写入 data/stock_news.db（backtest_net / backtest_perf / trade_records）")