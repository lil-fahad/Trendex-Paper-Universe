"""
feeds/alpaca_feed.py
--------------------
Market data feed for the Trendex Paper Universe system.

Responsibilities
----------------
* Connect to Alpaca's Historical Data API via alpaca-py.
* Discover the tradable US equity universe (active, tradable, non-OTC).
* Fetch multi-symbol OHLCV minute bars efficiently in a single bulk request.
* Return data as a dict[symbol → pd.DataFrame] for downstream processing.

All network calls are synchronous so the engine loop remains simple.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from alpaca.trading.enums import AssetClass, AssetStatus

from utils.logger import get_logger

logger = get_logger(__name__)


class AlpacaFeed:
    """
    Pulls market data and universe metadata from Alpaca.

    Parameters
    ----------
    config : dict
        Top-level config dict loaded from config.yaml.
    """

    def __init__(self, config: dict) -> None:
        alpaca_cfg = config["alpaca"]
        api_key = os.environ.get("ALPACA_API_KEY", alpaca_cfg.get("api_key", ""))
        secret_key = os.environ.get("ALPACA_SECRET_KEY", alpaca_cfg.get("secret_key", ""))

        self._data_client = StockHistoricalDataClient(
            api_key=api_key,
            secret_key=secret_key,
        )
        self._trading_client = TradingClient(
            api_key=api_key,
            secret_key=secret_key,
            paper=True,
        )

        universe_cfg = config.get("universe", {})
        self._max_symbols: int = int(universe_cfg.get("max_symbols", 300))
        self._top_volume_filter: bool = bool(universe_cfg.get("top_volume_filter", True))
        self._min_price: float = float(universe_cfg.get("min_price", 1.0))

        data_cfg = config.get("data", {})
        self._lookback_bars: int = int(data_cfg.get("lookback_bars", 60))

        # Cached universe list (refreshed periodically by the engine)
        self._universe: list[str] = []

    # ------------------------------------------------------------------
    # Universe discovery
    # ------------------------------------------------------------------

    def get_universe(self) -> list[str]:
        """
        Fetch and return a filtered list of tradable US equity symbols.

        Filters applied
        ---------------
        * status == active
        * tradable == True
        * asset_class == us_equity
        * exchange != OTC
        * optionally trimmed to ``max_symbols`` (top-volume proxy: alphabetical
          ordering is replaced by volume ranking when top_volume_filter is True)
        """
        logger.info("Fetching asset universe from Alpaca…")

        request = GetAssetsRequest(
            asset_class=AssetClass.US_EQUITY,
            status=AssetStatus.ACTIVE,
        )
        assets = self._trading_client.get_all_assets(request)

        symbols: list[str] = []
        for asset in assets:
            if not asset.tradable:
                continue
            if asset.exchange and asset.exchange.value == "OTC":
                continue
            symbols.append(asset.symbol)

        logger.info("Universe before cap: %d symbols", len(symbols))

        if self._top_volume_filter and len(symbols) > self._max_symbols:
            # Without live volume data at universe-build time, we proxy
            # "top volume" by fetching the latest single bar for all symbols
            # and sorting by volume descending.  This adds latency but is
            # only called once at startup (or periodically).
            symbols = self._rank_by_volume(symbols)

        symbols = symbols[: self._max_symbols]
        logger.info("Universe after cap: %d symbols", len(symbols))
        self._universe = symbols
        return symbols

    # ------------------------------------------------------------------
    # Bar data
    # ------------------------------------------------------------------

    def fetch_bars(
        self,
        symbols: Optional[list[str]] = None,
    ) -> dict[str, pd.DataFrame]:
        """
        Fetch the latest ``lookback_bars`` minute bars for every symbol.

        Parameters
        ----------
        symbols : list[str] | None
            Override the cached universe.  If None, uses ``self._universe``.

        Returns
        -------
        dict[str, pd.DataFrame]
            Keys are ticker symbols.  Each DataFrame has columns:
            open, high, low, close, volume with a UTC DatetimeIndex.
            Symbols with no data are silently omitted.
        """
        target = symbols or self._universe
        if not target:
            logger.warning("fetch_bars called with empty symbol list.")
            return {}

        end = datetime.now(tz=timezone.utc)
        start = end - timedelta(minutes=self._lookback_bars * 2)  # buffer for gaps

        request = StockBarsRequest(
            symbol_or_symbols=target,
            timeframe=TimeFrame.Minute,
            start=start,
            end=end,
            limit=self._lookback_bars,
            feed="iex",  # free data feed; switch to "sip" with paid plan
        )

        try:
            bar_set = self._data_client.get_stock_bars(request)
        except Exception as exc:
            logger.error("Failed to fetch bars: %s", exc)
            return {}

        result: dict[str, pd.DataFrame] = {}
        for symbol, bars in bar_set.items():
            if not bars:
                continue
            df = pd.DataFrame(
                [
                    {
                        "timestamp": b.timestamp,
                        "open": float(b.open),
                        "high": float(b.high),
                        "low": float(b.low),
                        "close": float(b.close),
                        "volume": float(b.volume),
                    }
                    for b in bars
                ]
            )
            df.set_index("timestamp", inplace=True)
            df.sort_index(inplace=True)
            result[symbol] = df

        logger.debug("Fetched bars for %d / %d symbols.", len(result), len(target))
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _rank_by_volume(self, symbols: list[str]) -> list[str]:
        """
        Return symbols sorted by descending last-bar volume.

        Fetches a single bar for each symbol to get a volume proxy.
        Falls back to the original list on error.
        """
        try:
            end = datetime.now(tz=timezone.utc)
            start = end - timedelta(minutes=10)
            request = StockBarsRequest(
                symbol_or_symbols=symbols,
                timeframe=TimeFrame.Minute,
                start=start,
                end=end,
                limit=1,
                feed="iex",
            )
            bar_set = self._data_client.get_stock_bars(request)
            vol_map: dict[str, float] = {}
            for sym, bars in bar_set.items():
                if bars:
                    vol_map[sym] = float(bars[-1].volume)
            # Sort symbols present in vol_map by volume desc, then append remainder
            ranked = sorted(vol_map, key=lambda s: vol_map[s], reverse=True)
            missing = [s for s in symbols if s not in vol_map]
            return ranked + missing
        except Exception as exc:
            logger.warning("Volume ranking failed (%s); using original order.", exc)
            return symbols
