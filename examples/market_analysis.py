"""
BizAnalyticsAI — Market Analysis Example
=========================================

Demonstrates: TAM/SAM/SOM, benchmark comparison, trend detection,
clustering, anomaly detection, and time-series forecasting.
"""

import numpy as np
import pandas as pd

import bizanalyticsai as bai

np.random.seed(42)

print("=" * 60)
print("BizAnalyticsAI — Market Analysis Demo")
print("=" * 60)

# ── 1. Market sizing ──────────────────────────────────────────────────────────
print("\n🌍 Market Sizing (TAM/SAM/SOM):")
market = bai.market.tam_sam_som(tam=5e9, sam_pct=12, som_pct=8)
print(market.summary())

# ── 2. Industry benchmarks ────────────────────────────────────────────────────
print("\n📊 All Industry Benchmarks:")
all_bm = bai.market.benchmarks_all()
print(all_bm[["segment", "success_rate_5y", "avg_churn_monthly", "avg_ltv_cac"]].to_string(index=False))

# ── 3. Benchmark comparison ───────────────────────────────────────────────────
print("\n🔍 Your Metrics vs SaaS Benchmarks:")
comparison = bai.market.benchmark_compare(
    segment="Tecnologia / SaaS",
    your_metrics={
        "avg_churn_monthly": 2.5,
        "avg_ltv_cac":       4.2,
        "avg_payback_months": 10,
        "avg_gross_margin":   68,
        "avg_cac":            320,
        "avg_arpu":           280,
    },
)
print(comparison.to_string(index=False))

# ── 4. Synthetic revenue data ─────────────────────────────────────────────────
n = 300
revenue_data = pd.DataFrame({
    "customer_id": np.random.choice(range(80), n),
    "date":        pd.date_range("2021-01-01", periods=n, freq="2D"),
    "revenue":     np.random.lognormal(6, 0.8, n),
    "segment":     np.random.choice(["SMB", "Mid-Market", "Enterprise"], n, p=[0.6, 0.3, 0.1]),
    "cac":         np.random.uniform(100, 800, n),
    "nps":         np.random.randint(1, 11, n),
})

df = bai.clean(revenue_data)

# ── 5. Clustering — customer segments ────────────────────────────────────────
print("\n🎯 Customer Clustering (K-Means, k=3):")
cluster_result = bai.ml.cluster_full(
    df,
    cols=["revenue", "cac", "nps"],
    n_clusters=3,
    algorithm="kmeans",
)
print(cluster_result.summary())
print("\nCluster stats (mean):")
mean_cols = [c for c in cluster_result.cluster_stats.columns if c.endswith("_mean")]
print(cluster_result.cluster_stats[mean_cols].to_string())

# ── 6. Optimal K selection ────────────────────────────────────────────────────
print("\n🔢 Optimal Number of Clusters:")
optimal = bai.ml.find_optimal_k(df, cols=["revenue", "cac"], k_range=(2, 6))
print(optimal.to_string(index=False))

# ── 7. Anomaly detection ──────────────────────────────────────────────────────
print("\n🚨 Anomaly Detection (Isolation Forest):")
anomaly_result = bai.ml.detect_anomalies(
    df,
    cols=["revenue", "cac"],
    method="isolation_forest",
    contamination=0.05,
)
print(anomaly_result.summary())
print("\nTop 5 anomalous transactions:")
print(
    anomaly_result.anomalies()
    .nlargest(5, "anomaly_score")[["customer_id", "revenue", "cac", "anomaly_score"]]
    .to_string(index=False)
)

# ── 8. Time-series forecasting ────────────────────────────────────────────────
print("\n📈 Monthly Revenue Forecast (Holt-Winters, 6 months):")
monthly = (
    df.set_index("date")["revenue"]
    .resample("ME")
    .sum()
    .fillna(0)
)

forecast = bai.timeseries.forecast(monthly, horizon=6, method="holtwinters")
print(f"  Model: {forecast.model_name} | MAE: {forecast.mae:,.2f} | MAPE: {forecast.mape:.2f}%")
print(forecast.forecast.to_string(index=False))

# ── 9. Trend detection ────────────────────────────────────────────────────────
print("\n📉 Trend Analysis:")
trend = bai.timeseries.trend(monthly, method="linear")
print(f"  Direction: {'📈 Growing' if trend['trend'].iloc[-1] > trend['trend'].iloc[0] else '📉 Declining'}")
print(f"  First value: {trend['trend'].iloc[0]:,.2f}")
print(f"  Last value:  {trend['trend'].iloc[-1]:,.2f}")

# ── 10. Seasonality ───────────────────────────────────────────────────────────
print("\n🌀 Seasonality Detection:")
if len(monthly) >= 24:
    seas = bai.timeseries.seasonality(monthly, period=12)
    print(f"  Has seasonality: {seas['has_seasonality']}")
    print(f"  Seasonal strength: {seas['seasonal_strength']}")
else:
    print("  (Need at least 24 months for seasonality analysis)")

# ── 11. Success probability ───────────────────────────────────────────────────
print("\n🏆 Success Probability Score:")
for segment in ["Tecnologia / SaaS", "E-commerce", "Alimentação"]:
    sp = bai.market.success_probability(
        segment=segment,
        margin_pct=50,
        payback_months=12,
        cac_ratio=3.0,
        churn_rate=4,
        market_size=1e9,
        growth_trend=1,
        competition_level=3,
        team_score=3,
        has_revenue=True,
        has_customers=True,
    )
    print(f"  {segment:25s}: {sp['score']:3d}/100  {sp['emoji']} {sp['label']}")

print("\n" + "=" * 60)
print("Demo complete!")
