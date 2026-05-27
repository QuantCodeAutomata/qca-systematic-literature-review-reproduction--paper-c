"""Shared utilities for the systematic literature review reproduction project."""

import os
import json
import time
import logging
import hashlib
import sqlite3
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def ensure_dirs() -> None:
    """Ensure all required directories exist."""
    for d in [DATA_DIR, RESULTS_DIR, DATA_DIR / "cache"]:
        d.mkdir(parents=True, exist_ok=True)


def save_json(data: Any, path: Path) -> None:
    """Save data as JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Saved JSON to {path}")


def load_json(path: Path) -> Any:
    """Load data from JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def retry_with_backoff(func, max_retries: int = 3, base_delay: float = 2.0):
    """Execute function with exponential backoff retry logic.

    Args:
        func: Callable to execute.
        max_retries: Maximum number of retry attempts.
        base_delay: Base delay in seconds (doubled each retry).

    Returns:
        Result of func() on success.

    Raises:
        Exception: Last exception if all retries fail.
    """
    last_exc = None
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            last_exc = e
            if attempt < max_retries - 1:
                delay = base_delay ** attempt
                logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {delay}s...")
                time.sleep(delay)
    raise last_exc


def get_cache_key(text: str, model: str = "") -> str:
    """Generate MD5 cache key for a text + model combination."""
    return hashlib.md5(f"{text}|{model}".encode()).hexdigest()


class SQLiteCache:
    """Simple SQLite-backed key-value cache for API responses."""

    def __init__(self, db_path: Path):
        self.db_path = str(db_path)
        self._init_db()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS cache "
            "(key TEXT PRIMARY KEY, value TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.commit()
        conn.close()

    def get(self, key: str) -> Optional[str]:
        """Retrieve cached value by key."""
        conn = sqlite3.connect(self.db_path)
        row = conn.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        conn.close()
        return row[0] if row else None

    def set(self, key: str, value: str) -> None:
        """Store value in cache."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("INSERT OR REPLACE INTO cache (key, value) VALUES (?,?)", (key, value))
        conn.commit()
        conn.close()


def compute_performance_metrics(
    daily_returns: pd.Series,
    rf_annual: float = 0.04,
    periods_per_year: int = 252,
) -> dict:
    """Compute standard portfolio performance metrics.

    Args:
        daily_returns: Series of daily portfolio returns.
        rf_annual: Annual risk-free rate (default 4%).
        periods_per_year: Trading days per year (default 252).

    Returns:
        Dictionary with performance metrics.
    """
    returns = np.array(daily_returns.dropna())
    if len(returns) == 0:
        return {k: np.nan for k in [
            "cumulative_return", "annualized_return", "sharpe_ratio",
            "max_drawdown", "mean_daily_return", "daily_return_std",
            "t_statistic", "p_value", "win_rate"
        ]}

    rf_daily = rf_annual / periods_per_year

    # Cumulative return
    cum_return = float(np.prod(1 + returns) - 1)

    # Annualized return
    n = len(returns)
    ann_return = float((1 + cum_return) ** (periods_per_year / n) - 1)

    # Sharpe ratio
    excess = returns - rf_daily
    sharpe = (
        float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(periods_per_year))
        if np.std(excess) > 1e-10 else 0.0
    )

    # Maximum drawdown
    wealth = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(wealth)
    drawdown = (wealth - peak) / peak
    mdd = float(drawdown.min())

    # t-test for mean return != 0
    from scipy.stats import ttest_1samp
    nonzero = returns[returns != 0]
    if len(nonzero) > 1:
        t_stat, p_val = ttest_1samp(nonzero, 0)
    else:
        t_stat, p_val = np.nan, np.nan

    # Win rate
    win_rate = float(np.mean(returns > 0)) if len(returns) > 0 else np.nan

    return {
        "cumulative_return": cum_return,
        "annualized_return": ann_return,
        "sharpe_ratio": sharpe,
        "max_drawdown": mdd,
        "mean_daily_return": float(np.mean(returns)),
        "daily_return_std": float(np.std(returns, ddof=1)),
        "t_statistic": float(t_stat) if not np.isnan(t_stat) else np.nan,
        "p_value": float(p_val) if not np.isnan(p_val) else np.nan,
        "win_rate": win_rate,
        "n_days": n,
    }


def setup_logging(level: int = logging.INFO) -> None:
    """Configure logging for the project."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
