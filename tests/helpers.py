"""Shared synthetic-data helpers and fakes for the data-layer tests (no network)."""

import numpy as np
import pandas as pd

from core.data.fetch import FetchError


def make_frame(start="2024-01-01", periods=30, base=100.0, seed=0, freq="B"):
    """Small synthetic OHLCV frame on business days, date-indexed."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=periods) if freq == "B" else pd.date_range(start, periods=periods)
    close = base * (1 + rng.normal(0, 0.005, periods)).cumprod()
    frame = pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adj_close": close * 0.98,
            "volume": rng.integers(1_000, 5_000, periods).astype(float),
        },
        index=idx,
    )
    frame.index.name = "date"
    return frame


class FakeFetcher:
    """Serves synthetic data by ticker; records calls; can fail chosen batches."""

    name = "fake"

    def __init__(self, data, fail_if=None):
        self.data = data            # {ticker: full DataFrame}
        self.fail_if = fail_if      # callable(tickers) -> bool
        self.calls = []             # [(tickers, start, end)]

    def fetch_prices(self, tickers, start, end=None):
        self.calls.append((list(tickers), start, end))
        if self.fail_if is not None and self.fail_if(list(tickers)):
            raise FetchError("simulated batch failure")
        out = {}
        for t in tickers:
            if t not in self.data:
                continue
            frame = self.data[t]
            frame = frame[frame.index >= pd.Timestamp(start)]
            if end is not None:
                frame = frame[frame.index <= pd.Timestamp(end)]
            if len(frame):
                out[t] = frame.copy()
        return out
