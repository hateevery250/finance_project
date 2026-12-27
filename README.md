# finance_project
基于新闻情感信号的量化回测与系统实现
《金融大数据分析与应用》综合设计配套代码与数据说明

项目以贵州茅台（600519）为标的，采集个股新闻与日线行情，搭建**文本情感 → 日期信号 → 回测绩效 → Web 可视化展示**完整实验链路。

## 一、环境依赖
Python 3.9 及以上
依赖包：
`pandas`、`numpy`、`scikit-learn`、`snownlp`、`jieba`、`joblib`、`matplotlib`、`akshare`、`fastapi`、`uvicorn`、`streamlit`

一键安装命令：
```bash
pip install pandas numpy scikit-learn snownlp jieba joblib matplotlib akshare fastapi uvicorn streamlit
```

## 二、目录结构
```
finance_project
├── api
│   └── main.py                # FastAPI 后端，提供数据查询接口
├── data
│   ├── news_raw.csv           # 原始新闻
│   ├── stock_price.csv        # 股票日线行情
│   └── 各类生成模型、数据库、输出图表
├── finddata
│   ├── fetch_price.py         # 下载贵州茅台前复权日线行情
│   └── fetch_news_ak.py       # 批量采集个股新闻文本
├── frontend
│   └── app.py
├── scripts
│   ├── clean_news.py          # 新闻清洗：去重、过滤短文本、时间校验
│   ├── train_cls.py           # 情感分类训练：TF-IDF + 逻辑回归，输出 Macro-F1
│   ├── baseline_compare.py    # 基线对比：多数类、随机猜测基线对照实验
│   └── backtest_fixed.py      # 量化回测：信号滞后对齐、按开盘价成交、计算绩效指标
├── utils
│   ├── __init__.py
│   └── text.py                # 统一 jieba 分词函数，训练、回测共用，保证模型加载正常
├── streamlit_app.py           # Streamlit 前端，多页面可视化展示
└── README.md
```

## 三、运行顺序
按顺序执行，缺少前置步骤会出现数据缺失报错：
```bash
# 1. 采集行情
python finddata/fetch_price.py
# 2. 采集新闻
python finddata/fetch_news_ak.py
# 3. 清洗新闻
python scripts/clean_news.py
# 4. 训练情感分类模型 + 对比基线
python scripts/train_cls.py
python scripts/baseline_compare.py
# 5. 运行回测
python scripts/backtest_fixed.py
# 6. 启动后端（端口 8001，端口占用可以自行修改）
uvicorn api.main:app --reload --port 8001
# 7. 启动前端网页
streamlit run streamlit_app.py
```

> 说明：采集脚本只需要运行一次，结果保存为 CSV，避免重复请求被限流。
> 如果本机 8000 端口报错，改用 8001，同时修改 `streamlit_app.py` 里面后端请求地址。
> `train_cls.py` 保存的模型依赖 `utils/text.py` 的分词函数，删除该文件会导致模型无法加载。

## 四、实验说明 & 实验结果
- 标的：贵州茅台 600519
- 划分规则：按交易日顺序 8:2 划分训练集、测试集
- 分类任务：新闻三分类情感（看多 / 中性 / 看空）
- 回测规则：信号滞后一天、以开盘价成交，扣佣金、印花税，对比买入持有（Buy & Hold）基准

指标摘要：
- 测试集 Macro-F1：0.4374
- 多数类基线 F1：0.2055
- 随机猜测基线 F1：0.3355
- 情感策略：总收益 0.92%，年化 5.39%，夏普 0.8945，最大回撤 -0.56%
- 买入持有基准：总收益 18.09%，年化 159.15%，夏普 4.1224，最大回撤 -5.34%

## 五、项目亮点
1. 完整闭环：数据采集 → 文本清洗 → 情感模型训练 → 基线对照 → 量化回测 → Web 可视化
2. 前后端分离：FastAPI 提供接口，Streamlit 做展示，方便演示
3. 对照实验：增加随机、多数类基线，用来判断模型效果是否优于瞎猜
4. 金融规则对齐：信号延迟、交易成本、交易日对齐，符合量化回测基本规范

## 六、注意事项
1. akshare 接口可能随平台更新失效，采集失败需要更新采集代码。
2. 提交到 GitHub 前可以配置 `.gitignore`，不要上传大 CSV、模型 pkl、缓存文件。
3. SSL、Git lock 报错参考 Git 排错；端口冲突修改端口号即可。
4. 本项目为课程综合设计实验，仅用于学习，不构成投资建议。


