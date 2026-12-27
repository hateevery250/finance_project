# fetch_news_ak.py
import akshare as ak
import pandas as pd
import time
import os

os.makedirs("data", exist_ok=True)
out_csv = "data/news_raw.csv"

# ===== 与行情对齐的时间窗口（YYYY-MM-DD）=====
WIN_START = "2026-10-20"
WIN_END   = "2026-12-24"
TARGET_RAW = 3000          # 目标原始条数（去重前）
MIN_DEDUP  = 1000          # 去重后至少要达到的条数

# 股票池（可继续往后面追加更多代码）
stock_list = [
    "600519","000858","601318","000001","600036","002594","601899",
    "000002","600030","601398","601988","600016","601288","000651",
    "000333","600887","002304","000568","600585","600048","001979",
    "002475","002230","300750","300059","600900","601668","601166",
    "601009","002142","002807","600518","002001","600346","002736",
    "002555","002603","600276","001201","002352","600104","000895",
    "000963","000783","600196","600597","002223","600436","002311",
    "002030","002065","300015","300033","300024","002415","002241",
    "002709","603288","603899","002568","002078","000725","000100",
    "600690","600183","002460","002407","300124","300274","600406",
    "600989","000776","000768","600089","600522","002212","002385",
    "002081","002430","002153","002264","002371","300450","300760",
    "002920","603160","603501","002456","002273","002340","002185",
    "002547","002625","002751","002812","002916","002938","002945",
    "003003","003015","003022","003035","003040","003066","003083",
    "601939","601689","601872","002714","000876","600438","601766",
    "601111","600028","601857","000625","000559","000938","600588",
    "600570","300031","300017","002422","000999","600332","600050",
    "601012","601601","600104","002304","300122","300253","300347",
    "000538","600031","600745","002007","002252","300498","603259"
]

# 列名兼容映射：接口可能返回中文或英文
COL_MAP = {
    "关键词": "关键词", "代码": "关键词", "stock": "关键词",
    "新闻标题": "新闻标题", "标题": "新闻标题", "title": "新闻标题",
    "新闻内容": "新闻内容", "内容": "新闻内容", "content": "新闻内容",
    "发布时间": "发布时间", "时间": "发布时间", "public_time": "发布时间",
    "文章来源": "文章来源", "来源": "文章来源", "source": "文章来源",
    "新闻链接": "新闻链接", "链接": "新闻链接", "url": "新闻链接",
}
TARGET_COLS = ["关键词", "新闻标题", "新闻内容", "发布时间", "文章来源", "新闻链接"]


def normalize(df, code):
    """统一列名、补股票代码、过滤窗口外与空值"""
    df = df.rename(columns={c: COL_MAP.get(c, c) for c in df.columns})
    if "关键词" not in df.columns:
        df["关键词"] = code
    for col in TARGET_COLS:
        if col not in df.columns:
            df[col] = None
    df = df[TARGET_COLS]

    # 解析时间，丢弃无法解析的
    df["发布时间"] = pd.to_datetime(df["发布时间"], errors="coerce")
    df = df.dropna(subset=["发布时间", "新闻标题", "新闻内容"])

    # 只保留行情窗口内
    df = df[(df["发布时间"] >= WIN_START) & (df["发布时间"] <= WIN_END)]
    df["发布时间"] = df["发布时间"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df.reset_index(drop=True)


# ===== 读取已有数据（断点追加）=====
if os.path.exists(out_csv):
    base = pd.read_csv(out_csv, encoding="utf-8-sig")
    print(f"检测到已有新闻文件，原有条数：{len(base)}")
else:
    base = pd.DataFrame(columns=TARGET_COLS)

accum = base.copy()

for code in stock_list:
    # 实时统计
    raw_n = len(accum)
    dedup_n = len(accum.drop_duplicates(subset=["新闻标题", "发布时间"]))
    print(f"\n当前累计：原始 {raw_n} 条，去重后 {dedup_n} 条")
    if raw_n >= TARGET_RAW and dedup_n >= MIN_DEDUP:
        print(f"✅ 已达标：原始≥{TARGET_RAW}，去重后≥{MIN_DEDUP}，停止采集！")
        break

    print(f"正在采集股票 {code} ...")
    try:
        df_one = ak.stock_news_em(symbol=code)
        if df_one.empty:
            print(f"{code} 无新闻返回")
            time.sleep(2.2)
            continue

        df_one = normalize(df_one, code)
        if df_one.empty:
            print(f"{code} 无窗口内新闻")
            time.sleep(2.2)
            continue

        accum = pd.concat([accum, df_one], ignore_index=True)
        # 每批落盘，防中断丢失
        accum.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"本次新增 {len(df_one)} 条，累计原始 {len(accum)} 条")
        time.sleep(2.5)
    except Exception as e:
        print(f"采集 {code} 异常：{e}")
        time.sleep(3)

# ===== 收尾统计 =====
final = pd.read_csv(out_csv, encoding="utf-8-sig")
final["发布时间"] = pd.to_datetime(final["发布时间"], errors="coerce")
final_dedup = final.drop_duplicates(subset=["新闻标题", "发布时间"])
print("\n==== 采集结束 ====")
print(f"原始总条数：{len(final)}")
print(f"去重后条数：{len(final_dedup)}")
print(f"时间范围：{final['发布时间'].min()} ~ {final['发布时间'].max()}")
print(f"已保存：{out_csv}")
