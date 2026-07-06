"""
Trader Performance vs. Bitcoin Market Sentiment
Reproducible analysis script — PrimeTrade.ai data science assignment

Inputs:
    fear_greed_index.csv   (Date, Classification, ...)
    historical_data.csv    (Hyperliquid trade-level data)

Outputs:
    summary_by_sentiment.csv
    allstats_by_sentiment.csv
    bias_by_sentiment.csv
    daily.csv
    charts/*.png
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]


def load_data(fg_path="fear_greed_index.csv", hd_path="historical_data.csv"):
    fg = pd.read_csv(fg_path)
    fg["date"] = pd.to_datetime(fg["date"]).dt.date

    hd = pd.read_csv(hd_path)
    hd["datetime"] = pd.to_datetime(hd["Timestamp IST"], format="%d-%m-%Y %H:%M")
    hd["date"] = hd["datetime"].dt.date
    return fg, hd


def merge_datasets(fg, hd):
    merged = hd.merge(fg[["date", "value", "classification"]], on="date", how="inner")
    return merged


def sentiment_summary(merged):
    """Win rate / avg PnL per realized (closed) trade, by sentiment."""
    closed = merged[merged["Closed PnL"] != 0].copy()
    closed["win"] = closed["Closed PnL"] > 0
    summary = closed.groupby("classification").agg(
        trades=("Closed PnL", "count"),
        win_rate=("win", "mean"),
        avg_pnl=("Closed PnL", "mean"),
        median_pnl=("Closed PnL", "median"),
        total_pnl=("Closed PnL", "sum"),
        avg_size_usd=("Size USD", "mean"),
    ).reindex(SENTIMENT_ORDER)
    return summary, closed


def directional_bias(merged):
    opens = merged[merged["Direction"].isin(["Open Long", "Open Short"])]
    bias = opens.groupby(["classification", "Direction"]).size().unstack().reindex(SENTIMENT_ORDER)
    bias["long_pct"] = bias["Open Long"] / (bias["Open Long"] + bias["Open Short"])
    return bias


def activity_stats(merged):
    return merged.groupby("classification").agg(
        total_trades=("Closed PnL", "count"),
        avg_size_usd=("Size USD", "mean"),
        total_volume_usd=("Size USD", "sum"),
        avg_fee=("Fee", "mean"),
    ).reindex(SENTIMENT_ORDER)


def statistical_tests(closed, merged):
    groups = [closed[closed["classification"] == c]["Closed PnL"].values for c in closed["classification"].unique()]
    f, p_anova = stats.f_oneway(*groups)

    sent2_map = {"Extreme Fear": "Fear-side", "Fear": "Fear-side", "Neutral": "Neutral",
                 "Greed": "Greed-side", "Extreme Greed": "Greed-side"}
    closed = closed.copy()
    closed["sent2"] = closed["classification"].map(sent2_map)
    t, p_ttest = stats.ttest_ind(
        closed[closed["sent2"] == "Fear-side"]["Closed PnL"],
        closed[closed["sent2"] == "Greed-side"]["Closed PnL"],
        equal_var=False,
    )

    daily = merged.groupby("date").agg(
        total_pnl=("Closed PnL", "sum"), sentiment_value=("value", "mean")
    ).reset_index()
    corr, p_corr = stats.pearsonr(daily["sentiment_value"], daily["total_pnl"])

    return {
        "anova_F": f, "anova_p": p_anova,
        "ttest_fear_vs_greed_t": t, "ttest_fear_vs_greed_p": p_ttest,
        "daily_corr_r": corr, "daily_corr_p": p_corr,
    }, daily


if __name__ == "__main__":
    fg, hd = load_data()
    merged = merge_datasets(fg, hd)

    summary, closed = sentiment_summary(merged)
    bias = directional_bias(merged)
    activity = activity_stats(merged)
    tests, daily = statistical_tests(closed, merged)

    summary.to_csv("summary_by_sentiment.csv")
    bias.to_csv("bias_by_sentiment.csv")
    activity.to_csv("allstats_by_sentiment.csv")
    daily.to_csv("daily.csv", index=False)

    print(summary)
    print(bias)
    print(activity)
    print(tests)
