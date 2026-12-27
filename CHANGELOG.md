# Changelog

All notable changes to **BizAnalyticsAI** are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [1.0.0] — 2024-03-24

### Added

#### Core
- `BizFrame` — pandas DataFrame subclass with `.profile()`, `.quality()`, `.segment()`, `.top()`, `.growth()`, `.anomalies()`, `.rolling_kpi()`, `.to_biz_dict()`, `.chunks()`, `.apply_pipeline()`
- `Pipeline` — fluent data transformation pipeline with per-step timing and error reporting

#### I/O (`bizanalyticsai.io`)
- `read_csv()` — auto-detect separator, chunked reading
- `read_json()` — line-delimited JSON, nested record normalization
- `read_excel()` — multi-sheet support
- `read_parquet()` — PyArrow engine, column pruning, predicate pushdown
- `read_sql()` — SQLAlchemy integration with parameterized queries
- `read_supabase()` — Supabase client with filter support
- `read_dict()` — in-memory dict/list to BizFrame

#### Cleaning (`bizanalyticsai.clean`)
- `clean()` — one-shot: snake_case columns, strip strings, drop duplicates, drop empty columns, infer dtypes
- `fill_missing()` — mean / median / mode / zero / ffill / bfill / drop strategies
- `remove_outliers()` — IQR / z-score / percentile, with drop / clip / flag actions
- `normalize()` — MinMax / Z-score / Robust scaling
- `encode()` — Label / OneHot / Ordinal encoding
- `deduplicate()`, `cast_dates()`

#### Statistics (`bizanalyticsai.stats`)
- `describe()` — rich per-column stats with automatic insights
- `correlation_matrix()` — Pearson / Spearman / Kendall with threshold filtering
- `distribution()` — histogram, normality test, best-fit distribution
- `percentiles()` — custom percentile table
- `group_stats()` — grouped aggregations
- `compare_groups()` — t-test / ANOVA / Kruskal-Wallis

#### Finance (`bizanalyticsai.finance`)
- `kpis()` — MRR, ARR, gross margin, net margin, LTV, CAC, LTV/CAC ratio, payback, ROI, burn rate, runway
- `churn()` — monthly/annual churn rate, LTV, retention, at-risk customers
- `calc_ltv()`, `calc_ltv_cac()`, `calc_payback()`, `calc_mrr()`, `break_even()`, `roi()`
- `montecarlo()` — 10,000-iteration Gaussian simulation with P10/P25/P50/P75/P90, bankruptcy probability
- `sensitivity_analysis()` — vary parameters and observe P50/P90 impact
- `simulate_paths()` — N individual cash-flow trajectories for spaghetti charts
- `histogram_bins()` — histogram buckets from Monte Carlo results
- `cohort_retention()` — cohort retention matrix
- `cohort_revenue()` — revenue cohort heatmap (total / avg / cumulative)
- `ltv_by_cohort()`, `cohort_summary()`

#### ML (`bizanalyticsai.ml`)
- `cluster()` / `cluster_full()` — K-Means, DBSCAN with silhouette + Davies-Bouldin metrics
- `find_optimal_k()` — elbow + silhouette method across k range
- `rfm_segments()` — Recency / Frequency / Monetary scoring with 7-label segmentation
- `detect_anomalies()` — IQR / Z-score / Isolation Forest / LOF
- `time_series_anomalies()` — rolling Z-score anomaly detection

#### Time Series (`bizanalyticsai.timeseries`)
- `forecast()` — Holt-Winters / ARIMA / SARIMA / Linear / Naive with confidence intervals
- `trend()` — linear / polynomial / moving average trend extraction
- `decompose()` — additive / multiplicative seasonal decomposition
- `seasonality()` — seasonal strength and indices
- `growth_rate()` — period-over-period growth with CAGR

#### Market (`bizanalyticsai.market`)
- `tam_sam_som()` — market sizing calculator
- `get_benchmark()` / `benchmarks_all()` — 9-sector industry benchmark database
- `benchmark_compare()` — your metrics vs sector average and top quartile
- `success_probability()` — 5-factor weighted score (financial 30 + market 25 + competition 20 + team 15 + traction 10 pts)

#### Visualization (`bizanalyticsai.viz`)
- `bar()`, `line()`, `scatter()`, `histogram()` — Plotly & Matplotlib backends
- `heatmap()` — correlation heatmap
- `cohort_heatmap()` — Plotly cohort retention heatmap
- `montecarlo_chart()` — histogram with P10/P50/P90 vertical lines

#### Reports (`bizanalyticsai.report`)
- `html()` — dark-themed HTML report with KPI grid and data tables
- `markdown()` — Markdown report
- `to_json()` — structured JSON export (handles DataFrames + numpy types)
- `summary_report()` — auto-generated HTML from any DataFrame

#### CLI (`bizai`)
- `bizai profile <file>` — data profile with quality flags
- `bizai report <file>` — generate HTML summary report
- `bizai montecarlo` — run Monte Carlo from CLI arguments
- `bizai version` — show installed version
