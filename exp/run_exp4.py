"""
Experiment 4 Runner: LLM-Based Sentiment Analysis for Stock Return Prediction.

Implements the full pipeline: sentiment scoring → trading signals → portfolio
construction → performance evaluation. Uses FinBERT and simulated GPT models
on S&P 100 stocks over 2022-2024.
"""

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.sentiment_backtester import (
    BACKTEST_TICKERS,
    SENTIMENT_MODELS,
    download_price_data,
    compute_daily_returns,
    generate_synthetic_news_sentiment,
    generate_trading_signals,
    construct_portfolio_returns,
    compute_directional_accuracy,
    run_look_ahead_bias_test,
    run_distraction_effect_test,
    run_full_backtest,
    build_performance_summary_table,
)
from src.utils import ensure_dirs, save_json, setup_logging, compute_performance_metrics

logger = logging.getLogger(__name__)


def plot_cumulative_returns(
    portfolio_returns_dict: dict,
    spy_returns: pd.Series,
    output_path: Path,
    title: str = "Cumulative Returns: LLM Sentiment Strategies vs. S&P 500",
) -> None:
    """Plot cumulative returns for all strategies and benchmark.

    Args:
        portfolio_returns_dict: Dict of {label: daily_returns_series}.
        spy_returns: SPY benchmark daily returns.
        output_path: Path to save the figure.
        title: Plot title.
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    colors = ["steelblue", "darkorange", "mediumseagreen", "mediumpurple",
              "crimson", "saddlebrown", "teal", "olive"]

    for i, (label, returns) in enumerate(portfolio_returns_dict.items()):
        if returns is None or len(returns) == 0:
            continue
        cum_ret = (1 + returns).cumprod() - 1
        ax.plot(cum_ret.index, cum_ret.values * 100,
                label=label, color=colors[i % len(colors)], linewidth=1.5)

    if spy_returns is not None and len(spy_returns) > 0:
        spy_cum = (1 + spy_returns).cumprod() - 1
        ax.plot(spy_cum.index, spy_cum.values * 100,
                label="SPY (Buy & Hold)", color="black", linewidth=2.0,
                linestyle="--", alpha=0.8)

    ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Cumulative Return (%)", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved cumulative returns chart to {output_path}")


def plot_performance_heatmap(
    summary_df: pd.DataFrame,
    metric: str,
    output_path: Path,
) -> None:
    """Plot performance metric heatmap across models and strategies.

    Args:
        summary_df: Performance summary DataFrame.
        metric: Metric column name to plot.
        output_path: Path to save the figure.
    """
    no_tc = summary_df[summary_df["Transaction_Cost"] == "no_tc"].copy()
    pivot = no_tc.pivot(index="Model", columns="Strategy", values=metric)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_yticks(range(len(pivot.index)))
    ax.set_xticklabels(pivot.columns, fontsize=10)
    ax.set_yticklabels(pivot.index, fontsize=10)
    ax.set_title(f"Performance Heatmap: {metric}", fontsize=12)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9)

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved heatmap to {output_path}")


def run_exp4() -> dict:
    """Run Experiment 4: LLM Sentiment Analysis Backtesting.

    Returns:
        Dictionary of results and performance metrics.
    """
    setup_logging()
    ensure_dirs()

    data_dir = Path(__file__).parent.parent / "data"
    results_dir = Path(__file__).parent.parent / "results"

    logger.info("=" * 60)
    logger.info("EXP 4: LLM Sentiment Analysis Backtesting")
    logger.info("=" * 60)

    tickers = BACKTEST_TICKERS
    start = "2022-01-01"
    end = "2024-12-31"

    logger.info(f"Universe: {len(tickers)} tickers")
    logger.info(f"Period: {start} to {end}")

    # Run full backtest
    backtest_results = run_full_backtest(
        tickers=tickers,
        start=start,
        end=end,
        models=SENTIMENT_MODELS,
        strategies=["long_only", "short_only", "long_short"],
        data_dir=data_dir,
        rf_annual=0.04,
    )

    if not backtest_results:
        logger.error("Backtest failed - no results")
        return {}

    logger.info(f"Price data shape: {backtest_results.get('price_data_shape', 'N/A')}")

    # Build performance summary table
    summary_df = build_performance_summary_table(backtest_results)
    logger.info(f"\nPerformance Summary (no transaction costs, long_short):")
    ls_no_tc = summary_df[
        (summary_df["Strategy"] == "long_short") &
        (summary_df["Transaction_Cost"] == "no_tc")
    ]
    for _, row in ls_no_tc.iterrows():
        logger.info(
            f"  {row['Model']}: CR={row['Cumulative_Return']:.2%}, "
            f"SR={row['Sharpe_Ratio']:.3f}, "
            f"MDD={row['Max_Drawdown']:.2%}, "
            f"DA={row['Directional_Accuracy']:.3f}"
        )

    # Benchmark
    spy_metrics = backtest_results.get("benchmark_spy", {})
    if spy_metrics:
        logger.info(f"\nSPY Benchmark: CR={spy_metrics.get('cumulative_return', 0):.2%}, "
                    f"SR={spy_metrics.get('sharpe_ratio', 0):.3f}")

    # Bias tests
    bias_tests = backtest_results.get("bias_tests", {})
    if "look_ahead" in bias_tests:
        la = bias_tests["look_ahead"]
        logger.info(f"\nLook-Ahead Bias Test: {la['interpretation']}")
    if "distraction" in bias_tests:
        dt = bias_tests["distraction"]
        logger.info(f"Distraction Effect Test: {dt['interpretation']}")

    # Sub-period analysis
    logger.info("\nSub-Period Analysis (FinBERT, long_short):")
    finbert_sub = backtest_results.get("sub_period_analysis", {}).get("FinBERT", {})
    for period, metrics in finbert_sub.items():
        logger.info(f"  {period}: CR={metrics.get('cumulative_return', 0):.2%}, "
                    f"SR={metrics.get('sharpe_ratio', 0):.3f}")

    # Visualizations
    # Collect portfolio returns for plotting
    prices = download_price_data(tickers, start, end, data_dir)
    returns = compute_daily_returns(prices)
    spy_cache = data_dir / "spy_prices.parquet"
    if spy_cache.exists():
        spy_prices = pd.read_parquet(spy_cache)
    else:
        import yfinance as yf
        try:
            spy_raw = yf.download("SPY", start=start, end=end, auto_adjust=True, progress=False)
            spy_prices = spy_raw[["Close"]].rename(columns={"Close": "SPY"})
            spy_prices.to_parquet(spy_cache)
        except Exception:
            spy_prices = pd.DataFrame()
    spy_ret_df = compute_daily_returns(spy_prices)
    spy_returns = spy_ret_df["SPY"] if not spy_ret_df.empty and "SPY" in spy_ret_df.columns else pd.Series(dtype=float)

    portfolio_returns_dict = {}
    for model in SENTIMENT_MODELS:
        sentiment_df = generate_synthetic_news_sentiment(
            tickers=prices.columns.tolist(),
            dates=returns.index,
            model=model,
            seed=42,
        )
        signals_df = generate_trading_signals(sentiment_df)
        port_ret = construct_portfolio_returns(signals_df, returns, "long_short")
        portfolio_returns_dict[f"{model} (L/S)"] = port_ret

    cum_ret_path = results_dir / "cumulative_return_chart.png"
    plot_cumulative_returns(portfolio_returns_dict, spy_returns, cum_ret_path)

    # Heatmap
    if len(summary_df) > 0:
        heatmap_path = results_dir / "sharpe_ratio_heatmap.png"
        plot_performance_heatmap(summary_df, "Sharpe_Ratio", heatmap_path)

    # Save outputs
    summary_df.to_csv(results_dir / "performance_summary.csv", index=False)

    bias_df = pd.DataFrame([
        {"Test": "Look-Ahead Bias", **bias_tests.get("look_ahead", {})},
        {"Test": "Distraction Effect", **bias_tests.get("distraction", {})},
    ])
    bias_df.to_csv(results_dir / "bias_test_results.csv", index=False)

    # Sub-period table
    sub_rows = []
    for model, periods in backtest_results.get("sub_period_analysis", {}).items():
        for period, metrics in periods.items():
            sub_rows.append({"Model": model, "Period": period, **metrics})
    if sub_rows:
        pd.DataFrame(sub_rows).to_csv(results_dir / "sub_period_analysis.csv", index=False)

    logger.info(f"Saved performance_summary.csv")
    logger.info(f"Saved bias_test_results.csv")
    logger.info(f"Saved cumulative_return_chart.png")

    # Compile final results
    results = {
        "n_tickers": len(tickers),
        "date_range": f"{start} to {end}",
        "price_data_shape": str(backtest_results.get("price_data_shape", "")),
        "benchmark_spy": spy_metrics,
        "performance_summary": summary_df.to_dict("records"),
        "bias_tests": bias_tests,
        "sub_period_analysis": {
            model: {p: m for p, m in periods.items()}
            for model, periods in backtest_results.get("sub_period_analysis", {}).items()
        },
    }

    save_json(results, results_dir / "exp4_results.json")
    logger.info("Experiment 4 complete.")

    return results


if __name__ == "__main__":
    results = run_exp4()
    if results:
        print(f"\nBacktest complete: {results['n_tickers']} tickers, {results['date_range']}")
        perf = pd.DataFrame(results["performance_summary"])
        if len(perf) > 0:
            ls_no_tc = perf[(perf["Strategy"] == "long_short") & (perf["Transaction_Cost"] == "no_tc")]
            print("\nLong-Short Strategy Performance (no TC):")
            for _, row in ls_no_tc.iterrows():
                print(f"  {row['Model']}: CR={row['Cumulative_Return']:.2%}, SR={row['Sharpe_Ratio']:.3f}")
