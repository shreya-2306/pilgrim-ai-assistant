"""Module 4 - AI Business Insights: pandas analysis + Plotly dashboards + LLM report."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.llm import LLMUnavailable, ask_llm, is_live

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sales.csv"
SYSTEM = "You are a business analyst writing for the leadership team of a D2C beauty brand. Use only the numbers provided."


def _facts(df: pd.DataFrame) -> dict:
    monthly = df.groupby("month").revenue.sum()
    last, prev = monthly.iloc[-1], monthly.iloc[-2] if len(monthly) > 1 else monthly.iloc[-1]
    return {
        "total_revenue": int(df.revenue.sum()),
        "total_units": int(df.units.sum()),
        "avg_order_value": round(df.revenue.sum() / len(df), 1),
        "latest_month": str(monthly.index[-1]),
        "latest_month_revenue": int(last),
        "mom_growth_pct": round((last - prev) / prev * 100, 1) if prev else 0.0,
        "top_products": df.groupby("product").revenue.sum().nlargest(3).astype(int).to_dict(),
        "bottom_products": df.groupby("product").revenue.sum().nsmallest(3).astype(int).to_dict(),
        "revenue_by_channel": df.groupby("channel").revenue.sum().astype(int).to_dict(),
        "revenue_by_city": df.groupby("city").revenue.sum().nlargest(5).astype(int).to_dict(),
    }


def _fallback_report(f: dict) -> str:
    tops = ", ".join(f"{k} (Rs {v:,})" for k, v in f["top_products"].items())
    bots = ", ".join(f"{k} (Rs {v:,})" for k, v in f["bottom_products"].items())
    best_channel = max(f["revenue_by_channel"], key=f["revenue_by_channel"].get)
    return (f"*(Demo mode report - add a Gemini key for an AI-written analysis.)*\n\n"
            f"### Summary\nTotal revenue Rs {f['total_revenue']:,} from {f['total_units']:,} units. "
            f"{f['latest_month']} revenue was Rs {f['latest_month_revenue']:,} ({f['mom_growth_pct']:+}% vs previous month).\n\n"
            f"### Highlights\n- Top products: {tops}\n- Weakest products: {bots}\n- Best channel: {best_channel}")


def render():
    st.header("AI Business Insights")
    st.caption("Pandas analysis + interactive Plotly charts + LLM-written executive report")

    source = st.radio("Data source", ["Use sample sales data", "Upload CSV"], horizontal=True)
    if source == "Upload CSV":
        file = st.file_uploader("Needs columns: date, product, category, city, channel, units, revenue", type=["csv"])
        if not file:
            st.info("Upload a file or switch to the sample data.")
            return
        try:
            df = pd.read_csv(file)
        except Exception:
            st.error("Could not read this file. Please upload a valid UTF-8 CSV.")
            return
        df.columns = [c.strip().lower() for c in df.columns]
    else:
        df = pd.read_csv(SAMPLE)

    required = {"date", "product", "category", "city", "channel", "units", "revenue"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"Missing columns: {', '.join(sorted(missing))}")
        return

    # --- cleaning (pandas) ---
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ("revenue", "units"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "revenue", "units"]).drop_duplicates()
    if df.empty:
        st.error("No valid rows found. Check the date, units and revenue columns.")
        return
    for col in ("product", "category", "city", "channel"):
        df[col] = df[col].fillna("Unknown").astype(str)
    df["month"] = df["date"].dt.to_period("M").astype(str)

    # --- filters ---
    f1, f2, f3 = st.columns(3)
    cats = f1.multiselect("Category", sorted(df.category.unique()), default=sorted(df.category.unique()))
    chans = f2.multiselect("Channel", sorted(df.channel.unique()), default=sorted(df.channel.unique()))
    dmin, dmax = df.date.min().date(), df.date.max().date()
    rng = f3.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    if isinstance(rng, tuple) and len(rng) == 2:
        df = df[(df.date.dt.date >= rng[0]) & (df.date.dt.date <= rng[1])]
    df = df[df.category.isin(cats) & df.channel.isin(chans)]
    if len(df) < 2 or df.month.nunique() < 1:
        st.warning("No data for these filters.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Revenue", f"Rs {df.revenue.sum():,.0f}")
    k2.metric("Units sold", f"{df.units.sum():,.0f}")
    k3.metric("Orders", f"{len(df):,}")
    k4.metric("Avg order value", f"Rs {df.revenue.sum() / len(df):,.0f}")

    monthly = df.groupby("month", as_index=False).revenue.sum()
    st.plotly_chart(px.line(monthly, x="month", y="revenue", markers=True, title="Monthly revenue"),
                    width="stretch")

    a, b = st.columns(2)
    top = df.groupby("product", as_index=False).revenue.sum().nlargest(8, "revenue")
    a.plotly_chart(px.bar(top, x="revenue", y="product", orientation="h", title="Top products by revenue")
                   .update_layout(yaxis={"categoryorder": "total ascending"}), width="stretch")
    b.plotly_chart(px.pie(df.groupby("channel", as_index=False).revenue.sum(), names="channel", values="revenue",
                          hole=0.45, title="Revenue by channel"), width="stretch")

    c, d = st.columns(2)
    c.plotly_chart(px.bar(df.groupby("city", as_index=False).revenue.sum().sort_values("revenue", ascending=False),
                          x="city", y="revenue", title="Revenue by city"), width="stretch")
    heat = df.pivot_table(index="category", columns="month", values="revenue", aggfunc="sum").fillna(0)
    d.plotly_chart(px.imshow(heat, aspect="auto", title="Category x month heatmap",
                             color_continuous_scale="Pinkyl"), width="stretch")

    st.subheader("AI executive report")
    if st.button("Generate business report", type="primary"):
        facts = _facts(df)
        prompt = f"""Here are the computed sales facts (all numbers are verified, do not invent others):
{facts}

Write an executive report in Markdown:
### Summary (2-3 sentences)
### Key insights (4 bullets, cite the numbers)
### Risks / watch-outs (2 bullets)
### Recommended actions (3 bullets for marketing, inventory and channel strategy)"""
        try:
            with st.spinner("Writing report..."):
                report, _ = ask_llm(prompt, system=SYSTEM, temperature=0.3)
        except LLMUnavailable as exc:
            report = _fallback_report(facts)
            if is_live():
                st.warning(str(exc))
        st.markdown(report)
        st.download_button("Download report (.md)", report, file_name="business_report.md")
