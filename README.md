# finance_project
基于新闻情感信号的量化回测与系统实现
《金融大数据分析与应用》综合设计配套代码与数据说明。项目以贵州茅台（600519）为标的， 用 2026-10-20 至 2026-12-24 区间的个股新闻与日线行情，完成“文本情感 → 日频信号 → 回测绩效 → Web 展示”的完整链路。
一、环境依赖
Python 3.9 及以上
依赖包：pandas、numpy、scikit-learn、snownlp、jieba、joblib、matplotlib、akshare、fastapi、uvicorn、streamlit
安装：
pip install pandas numpy scikit-learn snownlp jieba joblib matplotlib akshare fastapi uvicorn streamlit

二、目录结构
.
├── finddata/
│   ├── fetch_price.py        # 下载 600519 前复权日线
│   └── fetch_news_ak.py      # 按股票池批量采集东方财富个股新闻
├── scripts/
│   ├── clean_news.py         # 去重、剔短、交易日对齐、入库
│   ├── train_cls.py          # 弱标注、时序切分、TF-IDF + 逻辑回归
│   ├── baseline_compare.py   # 多数类 / 随机猜测两条基线对照
│   └── backtest_fixed.py     # 日频聚合、信号滞后、逐日成交、绩效
├── api/
│   └── main.py               # FastAPI 后端（4 个业务接口 + 1 个根路由）
├── utils/
│   └── text.py               # jieba 分词函数（训练与回测共用）
├── data/                     # CSV、SQLite、模型文件与数据说明
├── streamlit_app.py          # 前端三个页面
└── README.md

三、运行顺序
按以下顺序执行，缺任一步前端都会报数据缺失：
python finddata/fetch_price.py
python finddata/fetch_news_ak.py
python scripts/clean_news.py
python scripts/train_cls.py
python scripts/baseline_compare.py
python scripts/backtest_fixed.py
uvicorn api.main:app --reload --port 8001
streamlit run streamlit_app.py

说明：
采集脚本各运行一次即可，结果缓存为 CSV，避免重复请求被限流。
后端默认端口 8001。若本机 8000 端口返回 WinError 10013，改用 8001，并同步修改 streamlit_app.py 里的后端地址常量。
train_cls.py 会把模型与向量化器保存为 pkl，回测脚本加载时依赖 utils/text.py 中的 jieba_tokenize，两者不可分离。
四、主要结果
项目
数值
有效新闻 / 行情交易日
724 条 / 48 个交易日
训练集 / 测试集
291 条 / 433 条（按交易日八二切分）
测试集 Macro-F1
0.4374
多数类基线 / 随机基线
0.2055 / 0.3355
策略 总收益 / 年化 / 夏普 / 最大回撤
0.92% / 5.39% / 0.8945 / −0.56%
基准 总收益 / 年化 / 夏普 / 最大回撤
18.09% / 159.15% / 4.1224 / −5.34%
成交笔数
8（四轮往返）

策略在区间内跑输买入持有基准，原因见报告 4.3 节的四条分解：空仓踏空、信号方向与行情错配、短线往返的成本损耗、短样本导致的年化折算放大。
五、数据与标签说明
新闻来源：AkShare stock_news_em（东方财富个股新闻），字段与清洗规则见 data/README.md。
行情来源：AkShare stock_zh_a_hist（前复权日线）。
标签为 SnowNLP 弱标注，阈值 ±0.30 生成标签、±0.25 做稳定性测试，未使用人工标注。
数据与模型的使用范围、局限见报告“数据与模型来源声明”一节。
六、复现注意
数据源为公开接口，条数与区间会随采集时间变化。若重跑后条数不同，训练集/测试集条数与各项指标会随之改变， 属正常现象；复现时应以脚本打印的数值为准，并与报告中的数字逐项核对。
