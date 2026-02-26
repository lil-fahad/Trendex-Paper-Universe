"""
engine.py
---------
Core trading engine for Trendex Paper Universe.

Architecture
------------
The engine runs a continuous loop (configurable interval) that executes
the following pipeline every tick:

    1. Fetch account state and open positions from the broker.
    2. Check risk circuit-breakers (daily loss halt).
    3. Fetch minute bars for the entire symbol universe.
    4. For each symbol, compute technical features and generate a signal.
    5. Execute exits (stop-loss / take-profit) on open positions.
    6. Execute entries for symbols with a BUY signal that pass risk checks.
    7. Persist a trade-log entry and sleep until the next tick.

The engine is designed to run as a background thread from the Streamlit
dashboard (app.py) and communicates state via a shared ``EngineState``
dataclass that is written by the engine and read by the dashboard.

Usage (standalone)
------------------
    python engine.py

Usage (from dashboard)
----------------------
    from engine import TrendexEngine, EngineState
    state = EngineState()
    engine = TrendexEngine(state=state)
    engine.start()   # starts a daemon thread
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import yaml

from brokers.alpaca_paper import AlpacaPaperBroker, AccountInfo, Position
from feeds.alpaca_feed import AlpacaFeed
from models.model_adapter import ModelAdapter
from risk.risk_manager import RiskManager
from utils.features import latest_feature_row
from utils.logger import configure_root_logger, get_logger

logger = get_logger(__name__)

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")


# ---------------------------------------------------------------------------
# Shared state (written by engine, read by dashboard)
# ---------------------------------------------------------------------------

@dataclass
class EngineState:
    """Thread-safe snapshot of engine status shared with the dashboard."""

    running: bool = False
    last_cycle_at: Optional[datetime] = None
    equity: float = 0.0
    cash: float = 0.0
    daily_pl: float = 0.0
    daily_pl_pct: float = 0.0
    open_positions: dict[str, Position] = field(default_factory=dict)
    trade_log: list[dict] = field(default_factory=list)
    universe_size: int = 0
    cycle_count: int = 0
    error_message: str = ""

    # RLock so dashboard reads are non-blocking when engine writes
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def update(self, **kwargs) -> None:
        with self._lock:
            for k, v in kwargs.items():
                setattr(self, k, v)

    def snapshot(self) -> dict:
        """Return a copy of all public fields as a plain dict."""
        with self._lock:
            return {
                "running": self.running,
                "last_cycle_at": self.last_cycle_at,
                "equity": self.equity,
                "cash": self.cash,
                "daily_pl": self.daily_pl,
                "daily_pl_pct": self.daily_pl_pct,
                "open_positions": dict(self.open_positions),
                "trade_log": list(self.trade_log),
                "universe_size": self.universe_size,
                "cycle_count": self.cycle_count,
                "error_message": self.error_message,
            }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class TrendexEngine:
    """
    Multi-stock paper-trading engine.

    Parameters
    ----------
    config_path : str
        Path to config.yaml.
    state : EngineState
        Shared state object written to on every cycle.
    """

    def __init__(
        self,
        config_path: str = _CONFIG_PATH,
        state: Optional[EngineState] = None,
    ) -> None:
        self._config = self._load_config(config_path)
        configure_root_logger(self._config["engine"].get("log_level", "INFO"))

        self._state = state or EngineState()
        self._loop_interval: int = int(
            self._config["engine"].get("loop_interval_seconds", 60)
        )
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Initialise subsystems
        self._feed = AlpacaFeed(self._config)
        self._broker = AlpacaPaperBroker(self._config)
        self._model = ModelAdapter(self._config["model"])
        self._risk = RiskManager(self._config["risk"])

        logger.info("TrendexEngine initialised.")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the engine loop in a background daemon thread."""
        if self._state.running:
            logger.warning("Engine is already running.")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="TrendexEngine", daemon=True
        )
        self._thread.start()
        logger.info("Engine started (interval=%ds).", self._loop_interval)

    def stop(self) -> None:
        """Signal the engine loop to stop after the current cycle."""
        self._stop_event.set()
        self._state.update(running=False)
        logger.info("Engine stop requested.")

    def is_running(self) -> bool:
        return self._state.running

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        """Continuous trading loop executed in the background thread."""
        self._state.update(running=True, error_message="")
        logger.info("Engine loop started.")

        # Discover universe once at startup
        universe = self._feed.get_universe()
        self._state.update(universe_size=len(universe))

        while not self._stop_event.is_set():
            cycle_start = time.monotonic()
            try:
                self._run_cycle(universe)
            except Exception as exc:
                logger.error("Unhandled error in engine cycle: %s", exc, exc_info=True)
                self._state.update(error_message=str(exc))

            elapsed = time.monotonic() - cycle_start
            sleep_time = max(0.0, self._loop_interval - elapsed)
            logger.debug("Cycle took %.1fs; sleeping %.1fs.", elapsed, sleep_time)
            self._stop_event.wait(timeout=sleep_time)

        self._state.update(running=False)
        logger.info("Engine loop stopped.")

    def _run_cycle(self, universe: list[str]) -> None:
        """Execute one full trading cycle."""
        logger.info("--- Cycle %d starting ---", self._state.cycle_count + 1)

        # --- 1. Account & positions ---
        account: Optional[AccountInfo] = self._broker.get_account()
        if account is None:
            logger.warning("Could not retrieve account info; skipping cycle.")
            return

        open_positions: dict[str, Position] = self._broker.get_positions()
        self._state.update(
            equity=account.equity,
            cash=account.cash,
            daily_pl=account.daily_pl,
            daily_pl_pct=account.daily_pl_pct,
            open_positions=open_positions,
        )

        # --- 2. Daily loss halt ---
        if self._risk.is_halted(account):
            logger.warning("Daily loss halt active; skipping entries this cycle.")
            self._state.update(
                cycle_count=self._state.cycle_count + 1,
                last_cycle_at=datetime.now(tz=timezone.utc),
            )
            return

        # --- 3. Fetch bars ---
        bars_map: dict[str, pd.DataFrame] = self._feed.fetch_bars(universe)
        if not bars_map:
            logger.warning("No bar data received; skipping cycle.")
            return

        # --- 4. Generate signals ---
        signals: dict[str, int] = {}
        for symbol, bars in bars_map.items():
            feature_row = latest_feature_row(bars)
            if feature_row is None:
                continue
            signals[symbol] = self._model.predict(feature_row)

        # --- 5. Exit pass (stop-loss / take-profit) ---
        for symbol, position in list(open_positions.items()):
            current_price = bars_map.get(symbol)
            if current_price is None or current_price.empty:
                continue
            price = float(current_price["close"].iloc[-1])
            should_exit, reason = self._risk.should_exit(position, price)
            if should_exit:
                if self._broker.close_position(symbol):
                    self._log_trade(symbol, "SELL", position.qty, price, reason)

        # --- 6. Entry pass ---
        # Re-fetch positions after any exits
        open_positions = self._broker.get_positions()
        self._state.update(open_positions=open_positions)

        for symbol, signal in signals.items():
            if signal != 1:
                continue
            if symbol not in bars_map or bars_map[symbol].empty:
                continue
            price = float(bars_map[symbol]["close"].iloc[-1])
            if not self._risk.can_enter(symbol, price, account, open_positions):
                continue
            qty = self._risk.position_size(price, account)
            if qty <= 0:
                continue
            if self._broker.buy(symbol, qty):
                self._log_trade(symbol, "BUY", qty, price, "signal")
                # Update local copy to prevent double-entry in same cycle
                open_positions[symbol] = None  # placeholder

        self._state.update(
            cycle_count=self._state.cycle_count + 1,
            last_cycle_at=datetime.now(tz=timezone.utc),
            open_positions=self._broker.get_positions(),
        )
        logger.info("--- Cycle %d complete ---", self._state.cycle_count)

    # ------------------------------------------------------------------
    # Trade log
    # ------------------------------------------------------------------

    def _log_trade(
        self, symbol: str, side: str, qty: float, price: float, reason: str
    ) -> None:
        entry = {
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "price": price,
            "reason": reason,
        }
        with self._state._lock:
            self._state.trade_log.append(entry)
            # Keep last 500 entries to avoid unbounded memory growth
            if len(self._state.trade_log) > 500:
                self._state.trade_log = self._state.trade_log[-500:]

    # ------------------------------------------------------------------
    # Config loader
    # ------------------------------------------------------------------

    @staticmethod
    def _load_config(path: str) -> dict:
        """Load YAML config and expand environment variable placeholders."""
        with open(path, "r") as fh:
            raw = fh.read()

        # Expand ${VAR} placeholders using os.environ
        import re

        def _replace(match):
            var = match.group(1)
            return os.environ.get(var, "")

        expanded = re.sub(r"\$\{([^}]+)\}", _replace, raw)
        config = yaml.safe_load(expanded)
        return config


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    state = EngineState()
    engine = TrendexEngine(state=state)
    engine.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        engine.stop()
        logger.info("Shutdown complete.")
