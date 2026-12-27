# scripts/clean_news.py
import pandas as pd
import sqlite3
import os

os.makedirs("data", exist_ok=True)

MIN_CONTENT_LEN = 10  # 正文少于10字符丢弃

# ========== 1. 加载原始新闻 ==========
df_news = pd.read_csv("data/news_raw.csv", encoding="utf-8-sig")
df_news["发布时间"] = pd.to_datetime(df_news["发布时间"], errors="coerce")
df_news = df_news.dropna(subset=["发布时间", "新闻标题", "新闻内容"])

# 过滤超短文本
df_news = df_news[df_news["新闻内容"].astype(str).str.len() >= MIN_CONTENT_LEN]

# 标题+发布时间联合去重
df_news = df_news.drop_duplicates(subset=["新闻标题", "发布时间"], keep="first")

# ========== 2. 加载行情 ==========
df_price = pd.read_csv("data/stock_price.csv", encoding="utf-8-sig")
df_price["trade_dt"] = pd.to_datetime(df_price["trade_dt"])
# merge_asof 要求 right 表 key 严格升序且无重复
df_price = (df_price.drop_duplicates(subset=["trade_dt"])
                    .sort_values("trade_dt")
                    .reset_index(drop=True))

# ========== 3. 交易日对齐：merge_asof 后向匹配 ==========
# 口径：新闻时间 normalize 到当日00:00，forward 匹配 >= 该日期的最近交易日
# 即非交易日/盘后新闻分配到下一个交易日
df_news["news_dt"] = df_news["发布时间"].dt.normalize()
df_news = df_news.sort_values("news_dt").reset_index(drop=True)

df_news = pd.merge_asof(
    df_news,
    df_price,
    left_on="news_dt",
    right_on="trade_dt",
    direction="forward"
)

# 丢弃无法匹配交易日的记录
df_news = df_news.dropna(subset=["trade_dt"])
df_news["trade_dt"] = pd.to_datetime(df_news["trade_dt"])

# ========== 4. 落盘 CSV ==========
df_news.to_csv("data/news_cleaned.csv", index=False, encoding="utf-8-sig")

# ========== 5. 同步写 SQLite（Web 层直读） ==========
conn = sqlite3.connect("data/stock_news.db")
df_news.to_sql("news_clean", conn, if_exists="replace", index=False)
df_price.to_sql("stock_price", conn, if_exists="replace", index=False)
conn.close()

# ========== 6. 统计输出 ==========
raw_n = len(pd.read_csv("data/news_raw.csv", encoding="utf-8-sig"))
print(f"原始新闻行数：{raw_n}")
print(f"清洗后新闻行数：{len(df_news)}")
print(f"行情交易日数量：{len(df_price)}")
print("输出文件：data/news_cleaned.csv，数据库：data/stock_news.db")
print("【报告说明】对齐策略：新闻时间 normalize 后 merge_asof forward 匹配最近交易日；"
      "无匹配交易日新闻丢弃；过滤正文长度<10字符文本；去重规则为标题+发布时间。")