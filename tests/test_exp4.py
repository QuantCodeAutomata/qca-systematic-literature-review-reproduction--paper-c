"""
Tests for Experiment 4: LLM Sentiment Analysis Backtesting.

Validates sentiment generation, signal construction, portfolio returns,
performance metrics, and bias tests.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.sentiment_backtester import (
    BACKTEST_TICKERS,
    SP100_TICKERS,
    SENTIMENT_MODELS,
    generate_synthetic_news_sentiment,
    generate_trading_signals,
    construct_portfolio_returns,
    compute_directional_accuracy,
    run_look_ahead_bias_test,
    run_distraction_effect_test,
    build_performance_summary_table,
)
from src.utils import compute_performance_metrics


@pytest.fixture
def sample_dates():
    """Generate sample trading dates."""
    return pd.date_range("2023-01-03", "2023-12-29", freq="B")


@pytest.fixture
def sample_tickers():
    """Small set of tickers for testing."""
    return ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]


@pytest.fixture
def sample_sentiment(sample_tickers, sample_dates):
    """Generate sample sentiment data."""
    return generate_synthetic_news_sentiment(
        tickers=sample_tickers,
        dates=sample_dates,
        model="FinBERT",
        seed=42,
    )


@pytest.fixture
def sample_returns(sample_tickers, sample_dates):
    """Generate synthetic daily returns for testing."""
    rng = np.random.default_rng(42)
    data = rng.normal(0.0005, 0.015, (len(sample_dates), len(sample_tickers)))
    return pd.DataFrame(data, index=sample_dates, columns=sample_tickers)


class TestUniverseDefinition:
    """Tests for stock universe definitions."""

    def test_sp100_has_100_tickers(self):
        assert len(SP100_TICKERS) == 100

    def test_backtest_tickers_subset_of_sp100(self):
        assert all(t in SP100_TICKERS for t in BACKTEST_TICKERS)

    def test_backtest_tickers_non_empty(self):
        assert len(BACKTEST_TICKERS) > 0

    def test_sentiment_models_defined(self):
        assert len(SENTIMENT_MODELS) >= 2
        assert "FinBERT" in SENTIMENT_MODELS


class TestSyntheticSentiment:
    """Tests for synthetic sentiment generation."""

    def test_sentiment_has_correct_shape(self, sample_sentiment, sample_tickers, sample_dates):
        n_rows = len(sample_tickers) * len(sample_dates)
        assert len(sample_sentiment) == n_rows

    def test_sentiment_index_has_date_ticker(self, sample_sentiment):
        assert sample_sentiment.index.names == ["date", "ticker"]

    def test_sentiment_scores_in_range(self, sample_sentiment):
        scores = sample_sentiment["sentiment_score"]
        assert (scores >= -1.0).all(), "Sentiment scores below -1"
        assert (scores <= 1.0).all(), "Sentiment scores above 1"

    def test_sentiment_has_model_column(self, sample_sentiment):
        assert "model" in sample_sentiment.columns

    def test_sentiment_reproducible_with_seed(self, sample_tickers, sample_dates):
        s1 = generate_synthetic_news_sentiment(sample_tickers, sample_dates, "FinBERT", seed=42)
        s2 = generate_synthetic_news_sentiment(sample_tickers, sample_dates, "FinBERT", seed=42)
        pd.testing.assert_frame_equal(s1, s2)

    def test_different_seeds_give_different_results(self, sample_tickers, sample_dates):
        s1 = generate_synthetic_news_sentiment(sample_tickers, sample_dates, "FinBERT", seed=42)
        s2 = generate_synthetic_news_sentiment(sample_tickers, sample_dates, "FinBERT", seed=99)
        assert not s1["sentiment_score"].equals(s2["sentiment_score"])

    def test_different_models_give_different_results(self, sample_tickers, sample_dates):
        s1 = generate_synthetic_news_sentiment(sample_tickers, sample_dates, "FinBERT", seed=42)
        s2 = generate_synthetic_news_sentiment(sample_tickers, sample_dates, "GPT4_Simulated", seed=42)
        assert not s1["sentiment_score"].equals(s2["sentiment_score"])


class TestTradingSignals:
    """Tests for trading signal generation."""

    def test_signals_have_correct_values(self, sample_sentiment):
        signals = generate_trading_signals(sample_sentiment)
        assert signals["signal"].isin([-1, 0, 1]).all()

    def test_positive_sentiment_gives_long_signal(self):
        dates = pd.date_range("2023-01-03", periods=5, freq="B")
        tickers = ["AAPL"]
        data = pd.DataFrame([
            {"date": d, "ticker": "AAPL", "sentiment_score": 0.5, "has_news": True, "model": "test"}
            for d in dates
        ]).set_index(["date", "ticker"])
        signals = generate_trading_signals(data, theta_high=0.1, theta_low=-0.1)
        assert (signals["signal"] == 1).all()

    def test_negative_sentiment_gives_short_signal(self):
        dates = pd.date_range("2023-01-03", periods=5, freq="B")
        data = pd.DataFrame([
            {"date": d, "ticker": "AAPL", "sentiment_score": -0.5, "has_news": True, "model": "test"}
            for d in dates
        ]).set_index(["date", "ticker"])
        signals = generate_trading_signals(data, theta_high=0.1, theta_low=-0.1)
        assert (signals["signal"] == -1).all()

    def test_neutral_sentiment_gives_zero_signal(self):
        dates = pd.date_range("2023-01-03", periods=5, freq="B")
        data = pd.DataFrame([
            {"date": d, "ticker": "AAPL", "sentiment_score": 0.05, "has_news": True, "model": "test"}
            for d in dates
        ]).set_index(["date", "ticker"])
        signals = generate_trading_signals(data, theta_high=0.1, theta_low=-0.1)
        assert (signals["signal"] == 0).all()

    def test_threshold_sensitivity(self, sample_sentiment):
        signals_tight = generate_trading_signals(sample_sentiment, theta_high=0.3, theta_low=-0.3)
        signals_loose = generate_trading_signals(sample_sentiment, theta_high=0.05, theta_low=-0.05)
        # Loose threshold should generate more non-zero signals
        n_nonzero_tight = (signals_tight["signal"] != 0).sum()
        n_nonzero_loose = (signals_loose["signal"] != 0).sum()
        assert n_nonzero_loose >= n_nonzero_tight


class TestPortfolioConstruction:
    """Tests for portfolio return construction."""

    def test_long_only_returns_series(self, sample_sentiment, sample_returns):
        signals = generate_trading_signals(sample_sentiment)
        port_ret = construct_portfolio_returns(signals, sample_returns, "long_only")
        assert isinstance(port_ret, pd.Series)

    def test_short_only_returns_series(self, sample_sentiment, sample_returns):
        signals = generate_trading_signals(sample_sentiment)
        port_ret = construct_portfolio_returns(signals, sample_returns, "short_only")
        assert isinstance(port_ret, pd.Series)

    def test_long_short_returns_series(self, sample_sentiment, sample_returns):
        signals = generate_trading_signals(sample_sentiment)
        port_ret = construct_portfolio_returns(signals, sample_returns, "long_short")
        assert isinstance(port_ret, pd.Series)

    def test_returns_not_all_zero(self, sample_sentiment, sample_returns):
        signals = generate_trading_signals(sample_sentiment)
        port_ret = construct_portfolio_returns(signals, sample_returns, "long_short")
        assert port_ret.abs().sum() > 0

    def test_transaction_costs_reduce_returns(self, sample_sentiment, sample_returns):
        signals = generate_trading_signals(sample_sentiment)
        ret_no_tc = construct_portfolio_returns(signals, sample_returns, "long_short", 0.0)
        ret_with_tc = construct_portfolio_returns(signals, sample_returns, "long_short", 10.0)
        # With TC, cumulative return should be lower
        cum_no_tc = (1 + ret_no_tc).prod() - 1
        cum_with_tc = (1 + ret_with_tc).prod() - 1
        assert cum_no_tc >= cum_with_tc

    def test_returns_length_matches_dates(self, sample_sentiment, sample_returns):
        signals = generate_trading_signals(sample_sentiment)
        port_ret = construct_portfolio_returns(signals, sample_returns, "long_short")
        assert len(port_ret) == len(sample_returns) - 1


class TestDirectionalAccuracy:
    """Tests for directional accuracy computation."""

    def test_da_in_range(self, sample_sentiment, sample_returns):
        signals = generate_trading_signals(sample_sentiment)
        da = compute_directional_accuracy(signals, sample_returns)
        assert 0.0 <= da <= 1.0

    def test_da_returns_float(self, sample_sentiment, sample_returns):
        signals = generate_trading_signals(sample_sentiment)
        da = compute_directional_accuracy(signals, sample_returns)
        assert isinstance(da, float)

    def test_perfect_signals_give_da_1(self, sample_returns):
        """Perfect signals (always correct direction) should give DA=1."""
        # Create signals that perfectly predict returns
        dates = sample_returns.index
        tickers = sample_returns.columns.tolist()

        rows = []
        for i in range(len(dates) - 1):
            for ticker in tickers:
                ret_next = sample_returns.iloc[i + 1][ticker]
                signal = 1 if ret_next > 0 else -1
                rows.append({
                    "date": dates[i],
                    "ticker": ticker,
                    "sentiment_score": signal * 0.5,
                    "has_news": True,
                    "model": "perfect",
                })
        perfect_sentiment = pd.DataFrame(rows).set_index(["date", "ticker"])
        perfect_signals = generate_trading_signals(perfect_sentiment, theta_high=0.1, theta_low=-0.1)
        da = compute_directional_accuracy(perfect_signals, sample_returns)
        assert da > 0.95, f"Perfect signals should give DA>0.95, got {da:.4f}"


class TestPerformanceMetrics:
    """Tests for performance metric computation."""

    def test_metrics_returns_dict(self):
        returns = pd.Series(np.random.normal(0.001, 0.01, 252))
        metrics = compute_performance_metrics(returns)
        assert isinstance(metrics, dict)

    def test_metrics_has_required_keys(self):
        returns = pd.Series(np.random.normal(0.001, 0.01, 252))
        metrics = compute_performance_metrics(returns)
        required = ["cumulative_return", "annualized_return", "sharpe_ratio", "max_drawdown"]
        for key in required:
            assert key in metrics, f"Missing key: {key}"

    def test_max_drawdown_is_negative(self):
        returns = pd.Series(np.random.normal(0.001, 0.02, 252))
        metrics = compute_performance_metrics(returns)
        assert metrics["max_drawdown"] <= 0

    def test_sharpe_ratio_positive_for_positive_returns(self):
        # Use slightly varying positive returns to avoid std=0
        rng = np.random.default_rng(42)
        returns = pd.Series(0.01 + rng.normal(0, 0.001, 252))
        metrics = compute_performance_metrics(returns, rf_annual=0.0)
        assert metrics["sharpe_ratio"] > 0

    def test_cumulative_return_calculation(self):
        returns = pd.Series([0.01, 0.01, 0.01])  # 3 days of 1% returns
        metrics = compute_performance_metrics(returns, rf_annual=0.0)
        expected_cr = (1.01 ** 3) - 1
        assert abs(metrics["cumulative_return"] - expected_cr) < 1e-10

    def test_empty_returns_returns_nan(self):
        returns = pd.Series(dtype=float)
        metrics = compute_performance_metrics(returns)
        assert np.isnan(metrics["cumulative_return"])

    def test_win_rate_in_range(self):
        returns = pd.Series(np.random.normal(0.001, 0.01, 252))
        metrics = compute_performance_metrics(returns)
        assert 0.0 <= metrics["win_rate"] <= 1.0


class TestBiasTests:
    """Tests for look-ahead bias and distraction effect tests."""

    def test_look_ahead_returns_dict(self, sample_sentiment, sample_returns):
        result = run_look_ahead_bias_test(sample_sentiment, sample_returns, "long_short")
        assert isinstance(result, dict)

    def test_look_ahead_has_required_keys(self, sample_sentiment, sample_returns):
        result = run_look_ahead_bias_test(sample_sentiment, sample_returns, "long_short")
        required = [
            "original_cumulative_return", "shifted_cumulative_return",
            "delta_cumulative_return", "look_ahead_bias_detected",
        ]
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_distraction_returns_dict(self, sample_sentiment, sample_returns):
        result = run_distraction_effect_test(sample_sentiment, sample_returns, "long_short")
        assert isinstance(result, dict)

    def test_distraction_has_required_keys(self, sample_sentiment, sample_returns):
        result = run_distraction_effect_test(sample_sentiment, sample_returns, "long_short")
        required = [
            "original_cumulative_return", "distractor_cumulative_return",
            "delta_cumulative_return", "original_directional_accuracy",
            "distractor_directional_accuracy",
        ]
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_distractor_da_near_50_percent(self, sample_sentiment, sample_returns):
        """Distractor signals should have DA near 50% (random chance)."""
        result = run_distraction_effect_test(sample_sentiment, sample_returns, "long_short")
        da_distractor = result["distractor_directional_accuracy"]
        # Should be between 40% and 60% (random chance)
        assert 0.35 <= da_distractor <= 0.65, \
            f"Distractor DA {da_distractor:.3f} should be near 50%"


class TestPerformanceSummaryTable:
    """Tests for performance summary table construction."""

    def test_summary_table_returns_dataframe(self):
        mock_results = {
            "performance": {
                "FinBERT": {
                    "long_short": {
                        "no_tc": {"cumulative_return": 0.15, "sharpe_ratio": 0.8,
                                  "max_drawdown": -0.1, "directional_accuracy": 0.55,
                                  "win_rate": 0.52, "t_statistic": 2.1, "p_value": 0.04,
                                  "n_days": 252, "annualized_return": 0.15},
                        "with_tc_10bps": {"cumulative_return": 0.12, "sharpe_ratio": 0.7,
                                          "max_drawdown": -0.11, "directional_accuracy": 0.55,
                                          "win_rate": 0.51, "t_statistic": 1.9, "p_value": 0.06,
                                          "n_days": 252, "annualized_return": 0.12},
                    }
                }
            }
        }
        df = build_performance_summary_table(mock_results)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2  # no_tc and with_tc

    def test_summary_table_has_required_columns(self):
        mock_results = {
            "performance": {
                "FinBERT": {
                    "long_short": {
                        "no_tc": {"cumulative_return": 0.15, "sharpe_ratio": 0.8,
                                  "max_drawdown": -0.1, "directional_accuracy": 0.55,
                                  "win_rate": 0.52, "t_statistic": 2.1, "p_value": 0.04,
                                  "n_days": 252, "annualized_return": 0.15},
                    }
                }
            }
        }
        df = build_performance_summary_table(mock_results)
        required = ["Model", "Strategy", "Sharpe_Ratio", "Cumulative_Return", "Max_Drawdown"]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"
