"""
risk/risk_manager.py
--------------------
Position-sizing and trade-gate risk manager for Trendex Paper Universe.

Responsibilities
----------------
* Gate new entries (max positions, daily loss halt, buying-power check).
* Compute share quantity from USD-per-trade and current price.
* Evaluate stop-loss and take-profit conditions on open positions.
* Enforce a max daily loss circuit-breaker that halts all new trades.

The engine calls ``RiskManager`` on every cycle to decide:
  1. Can we open a new position?   → ``can_enter(symbol, price, account)``
  2. How many shares?              → ``position_size(price, account)``
  3. Should we exit a position?    → ``should_exit(position, current_price)``
  4. Is the daily loss limit hit?  → ``is_halted(account)``
"""

from __future__ import annotations

from brokers.alpaca_paper import AccountInfo, Position
from utils.logger import get_logger

logger = get_logger(__name__)


class RiskManager:
    """
    Stateless risk layer.  All decisions are deterministic given inputs.

    Parameters
    ----------
    config : dict
        The ``risk`` sub-section from ``config.yaml``.
    """

    def __init__(self, config: dict) -> None:
        self._max_open: int = int(config.get("max_open_positions", 20))
        self._usd_per_trade: float = float(config.get("usd_per_trade", 500.0))
        self._stop_loss: float = float(config.get("stop_loss_pct", 0.02))
        self._take_profit: float = float(config.get("take_profit_pct", 0.04))
        self._max_daily_loss: float = float(config.get("max_daily_loss_pct", 0.05))

        logger.debug(
            "RiskManager config: max_pos=%d usd_per_trade=%.2f sl=%.2f%% tp=%.2f%% max_daily=%.2f%%",
            self._max_open,
            self._usd_per_trade,
            self._stop_loss * 100,
            self._take_profit * 100,
            self._max_daily_loss * 100,
        )

    # ------------------------------------------------------------------
    # Gate checks
    # ------------------------------------------------------------------

    def is_halted(self, account: AccountInfo) -> bool:
        """
        Return True if the daily loss circuit-breaker has been triggered.

        The engine should skip all new entries when this returns True.
        """
        if account.daily_pl_pct <= -self._max_daily_loss:
            logger.warning(
                "DAILY LOSS HALT: daily P&L = %.2f%% (limit: -%.2f%%)",
                account.daily_pl_pct * 100,
                self._max_daily_loss * 100,
            )
            return True
        return False

    def can_enter(
        self,
        symbol: str,
        price: float,
        account: AccountInfo,
        open_positions: dict[str, Position],
    ) -> bool:
        """
        Return True if opening a new position for *symbol* is permitted.

        Checks (in order):
        1. Daily loss circuit-breaker
        2. Max open positions
        3. Already holding this symbol
        4. Sufficient buying power
        """
        if self.is_halted(account):
            return False

        if len(open_positions) >= self._max_open:
            logger.debug("can_enter(%s): max positions reached (%d).", symbol, self._max_open)
            return False

        if symbol in open_positions:
            logger.debug("can_enter(%s): already holding.", symbol)
            return False

        required = self._usd_per_trade
        if account.buying_power < required:
            logger.debug(
                "can_enter(%s): insufficient buying power (%.2f < %.2f).",
                symbol,
                account.buying_power,
                required,
            )
            return False

        return True

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    def position_size(self, price: float, account: AccountInfo) -> float:
        """
        Compute the number of shares to buy.

        Uses a fixed USD-per-trade notional scaled by current equity so
        that the system naturally sizes down after losses.

        Returns
        -------
        float
            Share quantity (≥ 0).  Returns 0 if price ≤ 0.
        """
        if price <= 0:
            return 0.0

        # Scale notional: if account equity has grown/shrunk, adjust proportionally
        # but cap at the configured usd_per_trade maximum.
        notional = min(self._usd_per_trade, account.equity * 0.02)
        qty = notional / price

        # Alpaca supports fractional shares; round to 6 decimal places
        return round(qty, 6)

    # ------------------------------------------------------------------
    # Exit checks
    # ------------------------------------------------------------------

    def should_exit(self, position: Position, current_price: float) -> tuple[bool, str]:
        """
        Determine whether an open position should be closed.

        Returns
        -------
        (should_exit: bool, reason: str)
            reason is one of: "stop_loss", "take_profit", or "" (hold).
        """
        entry = position.avg_entry_price
        if entry <= 0:
            return False, ""

        pnl_pct = (current_price - entry) / entry

        if pnl_pct <= -self._stop_loss:
            logger.info(
                "STOP LOSS hit for %s: entry=%.4f current=%.4f pnl=%.2f%%",
                position.symbol,
                entry,
                current_price,
                pnl_pct * 100,
            )
            return True, "stop_loss"

        if pnl_pct >= self._take_profit:
            logger.info(
                "TAKE PROFIT hit for %s: entry=%.4f current=%.4f pnl=%.2f%%",
                position.symbol,
                entry,
                current_price,
                pnl_pct * 100,
            )
            return True, "take_profit"

        return False, ""
