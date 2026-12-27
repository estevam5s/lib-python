"""
BizAnalyticsAI — Financial Analysis Example
============================================

Demonstrates: Monte Carlo, LTV/CAC, Churn Metrics, Cohort Analysis,
Break-Even, and automated HTML report generation.
"""

import numpy as np
import pandas as pd

import bizanalyticsai as bai

# ── 1. Generate sample transaction data ───────────────────────────────────────
np.random.seed(42)
n = 2000

transactions = pd.DataFrame({
    "customer_id": np.random.choice(range(200), n),
    "date":        pd.date_range("2022-01-01", periods=n, freq="1D").to_series().sample(n, replace=True).values,
    "revenue":     np.random.lognormal(5, 1, n).round(2),
    "cost":        np.random.lognormal(4, 0.8, n).round(2),
    "product":     np.random.choice(["Basic", "Pro", "Enterprise"], n, p=[0.5, 0.35, 0.15]),
    "country":     np.random.choice(["BR", "AR", "MX", "CL"], n, p=[0.6, 0.2, 0.15, 0.05]),
})

print("=" * 60)
print("BizAnalyticsAI — Financial Analysis Demo")
print("=" * 60)

# ── 2. Load and clean ─────────────────────────────────────────────────────────
df = bai.read_dict(transactions.to_dict(orient="records"))
df = bai.clean(df, infer_dtypes=True)

# ── 3. Basic statistics ───────────────────────────────────────────────────────
print("\n📊 Data Profile:")
profile = df.profile()
print(f"  Rows: {profile['shape']['rows']:,} | Cols: {profile['shape']['cols']} | Memory: {profile['memory_mb']} MB")

desc = bai.describe(df)
print(f"\n  Numeric columns: {desc.numeric_cols}")
print(f"  Insights: {len(desc.insights)} observations")
for insight in desc.insights:
    print(f"    {insight}")

# ── 4. Financial KPIs ─────────────────────────────────────────────────────────
print("\n💰 Financial KPIs:")
kpis = bai.finance.kpis(
    df,
    revenue_col="revenue",
    cost_col="cost",
    customer_col="customer_id",
    date_col="date",
    cac=350,
    monthly_churn_pct=4.5,
    cash_balance=500_000,
)
print(kpis.summary())
print(f"\n  Investable? {'✅ YES' if kpis.is_investable() else '❌ NO'}")

# ── 5. Break-even analysis ────────────────────────────────────────────────────
be = bai.finance.break_even(fixed_costs=25_000, unit_price=150, unit_cost=45)
print(f"\n⚖️ Break-Even:")
print(f"  Units needed: {be['units']:,}")
print(f"  Revenue at break-even: R$ {be['revenue']:,.2f}")
print(f"  Contribution margin: {be['margin_pct']:.1f}%")

# ── 6. MRR growth ─────────────────────────────────────────────────────────────
mrr = bai.finance.calc_mrr(df, revenue_col="revenue", date_col="date")
print(f"\n📈 MRR — last 3 months:")
print(mrr.tail(3).to_string(index=False))

# ── 7. Monte Carlo simulation ─────────────────────────────────────────────────
print("\n🎲 Monte Carlo Simulation (10,000 iterations, 24 months):")
mc = bai.finance.montecarlo(
    initial_revenue=mrr["mrr"].mean(),
    growth_pct=8.0,
    fixed_costs=25_000,
    variable_cost_pct=30,
    initial_investment=300_000,
    months=24,
    iterations=10_000,
    seed=42,
)
print(mc.summary())

# ── 8. Sensitivity analysis ───────────────────────────────────────────────────
print("\n🔍 Sensitivity Analysis — Growth Rate:")
sensitivity = bai.finance.sensitivity_analysis(
    base_params=dict(
        initial_revenue=mrr["mrr"].mean(),
        growth_pct=8,
        fixed_costs=25_000,
        variable_cost_pct=30,
        initial_investment=300_000,
        months=24,
    ),
    param_ranges={"growth_pct": (0, 20, 6)},
)
print(sensitivity.to_string(index=False))

# ── 9. Churn & LTV ────────────────────────────────────────────────────────────
print("\n📉 Churn Analysis:")
churn_metrics = bai.finance.churn(
    df,
    customer_col="customer_id",
    date_col="date",
    revenue_col="revenue",
    period="M",
)
print(churn_metrics.summary())

# ── 10. Cohort retention ──────────────────────────────────────────────────────
print("\n🗂  Cohort Retention (first 6 periods):")
retention = bai.finance.cohort_retention(df, "customer_id", "date", "M")
print(retention.iloc[:, :6].to_string())

cohort_summary = bai.finance.cohort_summary(df, "customer_id", "date", "revenue")
print(f"\n  Avg retention 1m: {cohort_summary['avg_retention_1m']}%")
print(f"  Avg retention 3m: {cohort_summary['avg_retention_3m']}%")

# ── 11. Customer segmentation (RFM) ──────────────────────────────────────────
print("\n👥 RFM Segmentation:")
rfm = bai.ml.rfm_segments(df, "customer_id", "date", "revenue")
print(rfm["segment"].value_counts().to_string())

# ── 12. Success probability ───────────────────────────────────────────────────
print("\n🏆 Business Success Probability:")
sp = bai.market.success_probability(
    segment="Tecnologia / SaaS",
    margin_pct=kpis.gross_margin,
    payback_months=kpis.payback_months,
    cac_ratio=kpis.ltv_cac_ratio,
    churn_rate=4.5,
    market_size=2e9,
    growth_trend=2,     # Hot market
    competition_level=3,
    team_score=4,
    has_revenue=True,
    has_customers=True,
)
print(f"  Score: {sp['score']}/100 — {sp['emoji']} {sp['label']}")
print(f"  Breakdown: {sp['breakdown']}")

# ── 13. HTML Report ───────────────────────────────────────────────────────────
print("\n📄 Generating HTML report …")
bai.report.summary_report(df, title="Financial Analysis Report", output="financial_report.html")
print("  ✓ Saved to financial_report.html")

print("\n" + "=" * 60)
print("Demo complete!")
