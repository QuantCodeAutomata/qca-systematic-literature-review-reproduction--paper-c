"""
Data download script for the systematic literature review reproduction project.

Downloads stock price data for S&P 100 constituents using yfinance.
Optionally uses Massive API if MASSIVE_TOKEN environment variable is set.
"""

import logging
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent


def download_sp100_prices(
    start: str = "2022-01-01",
    end: str = "2024-12-31",
    use_massive: bool = False,
) -> pd.DataFrame:
    """Download S&P 100 adjusted close prices.

    Prefers Massive API if MASSIVE_TOKEN is set, otherwise uses yfinance.

    Args:
        start: Start date string.
        end: End date string.
        use_massive: Force use of Massive API.

    Returns:
        DataFrame of adjusted close prices.
    """
    from src.sentiment_backtester import BACKTEST_TICKERS

    massive_token = os.getenv("MASSIVE_TOKEN")

    if massive_token and use_massive:
        return _download_via_massive(BACKTEST_TICKERS, start, end, massive_token)
    else:
        return _download_via_yfinance(BACKTEST_TICKERS, start, end)


def _download_via_yfinance(
    tickers: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Download price data using yfinance."""
    import yfinance as yf

    logger.info(f"Downloading {len(tickers)} tickers via yfinance ({start} to {end})...")
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]]
        prices.columns = tickers[:1]

    prices = prices.ffill(limit=5)
    logger.info(f"Downloaded: {prices.shape[0]} days x {prices.shape[1]} tickers")
    return prices


def _download_via_massive(
    tickers: list[str],
    start: str,
    end: str,
    api_key: str,
) -> pd.DataFrame:
    """Download price data using Massive API.

    Args:
        tickers: List of ticker symbols.
        start: Start date.
        end: End date.
        api_key: Massive API key.

    Returns:
        DataFrame of adjusted close prices.
    """
    try:
        from massive import RESTClient
        client = RESTClient(api_key=api_key)

        all_prices = {}
        for ticker in tickers:
            try:
                aggs = []
                for a in client.list_aggs(
                    ticker=ticker,
                    multiplier=1,
                    timespan="day",
                    from_=start,
                    to=end,
                    limit=50000,
                ):
                    aggs.append(a)

                if aggs:
                    df = pd.DataFrame([{
                        "date": pd.Timestamp(a.timestamp, unit="ms"),
                        "close": a.close,
                    } for a in aggs])
                    df = df.set_index("date")["close"]
                    all_prices[ticker] = df
                    logger.info(f"Downloaded {ticker}: {len(df)} days")

            except Exception as e:
                logger.warning(f"Failed to download {ticker} via Massive: {e}")

        if all_prices:
            prices = pd.DataFrame(all_prices)
            prices.index = pd.DatetimeIndex(prices.index)
            return prices
        else:
            logger.warning("Massive API returned no data. Falling back to yfinance.")
            return _download_via_yfinance(tickers, start, end)

    except ImportError:
        logger.warning("Massive library not available. Using yfinance.")
        return _download_via_yfinance(tickers, start, end)


def download_spy_benchmark(
    start: str = "2022-01-01",
    end: str = "2024-12-31",
) -> pd.Series:
    """Download SPY ETF prices as benchmark.

    Args:
        start: Start date.
        end: End date.

    Returns:
        Series of SPY adjusted close prices.
    """
    import yfinance as yf
    spy = yf.download("SPY", start=start, end=end, auto_adjust=True, progress=False)
    return spy["Close"].squeeze()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    prices = download_sp100_prices()
    output_path = DATA_DIR / "prices.parquet"
    prices.to_parquet(output_path)
    print(f"Saved price data to {output_path}: {prices.shape}")
