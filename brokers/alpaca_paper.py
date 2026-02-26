"""
brokers/alpaca_paper.py
-----------------------
Alpaca paper-trading broker layer for Trendex Paper Universe.

Responsibilities
----------------
* Submit market orders (buy / sell).
* Track and query open positions.
* Retrieve account information (equity, cash, daily P&L).
* Provide a clean interface so the engine never calls alpaca-py directly.

All methods are synchronous.  Errors are caught, logged, and returned as
``None`` / empty collections so the engine can continue safely.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Position:
    symbol: str
    qty: float
    side: str           # "long" or "short"
    avg_entry_price: float
    current_price: float
    unrealized_pl: float
    unrealized_plpc: float  # fraction


@dataclass
class AccountInfo:
    equity: float
    cash: float
    buying_power: float
    daily_pl: float         # absolute USD change since last close
    daily_pl_pct: float     # fraction


# ---------------------------------------------------------------------------
# Broker class
# ---------------------------------------------------------------------------

class AlpacaPaperBroker:
    """
    Thin wrapper around the alpaca-py TradingClient for paper trading.

    Parameters
    ----------
    config : dict
        Top-level config dict loaded from config.yaml.
    """

    def __init__(self, config: dict) -> None:
        alpaca_cfg = config["alpaca"]
        api_key = os.environ.get("ALPACA_API_KEY", alpaca_cfg.get("api_key", ""))
        secret_key = os.environ.get("ALPACA_SECRET_KEY", alpaca_cfg.get("secret_key", ""))

        self._client = TradingClient(
            api_key=api_key,
            secret_key=secret_key,
            paper=True,
        )
        logger.info("AlpacaPaperBroker initialised (paper=True).")

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------

    def get_account(self) -> Optional[AccountInfo]:
        """Return current account snapshot or ``None`` on error."""
        try:
            acct = self._client.get_account()
            equity = float(acct.equity)
            last_equity = float(acct.last_equity)
            daily_pl = equity - last_equity
            daily_pl_pct = daily_pl / last_equity if last_equity else 0.0
            return AccountInfo(
                equity=equity,
                cash=float(acct.cash),
                buying_power=float(acct.buying_power),
                daily_pl=daily_pl,
                daily_pl_pct=daily_pl_pct,
            )
        except Exception as exc:
            logger.error("get_account failed: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    def get_positions(self) -> dict[str, Position]:
        """
        Return all open positions keyed by symbol.

        Returns an empty dict on error.
        """
        try:
            raw = self._client.get_all_positions()
            positions: dict[str, Position] = {}
            for p in raw:
                positions[p.symbol] = Position(
                    symbol=p.symbol,
                    qty=float(p.qty),
                    side=p.side.value,
                    avg_entry_price=float(p.avg_entry_price),
                    current_price=float(p.current_price),
                    unrealized_pl=float(p.unrealized_pl),
                    unrealized_plpc=float(p.unrealized_plpc),
                )
            return positions
        except Exception as exc:
            logger.error("get_positions failed: %s", exc)
            return {}

    def get_position(self, symbol: str) -> Optional[Position]:
        """Return a single open position or ``None`` if not held."""
        return self.get_positions().get(symbol)

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    def buy(self, symbol: str, qty: float) -> bool:
        """
        Submit a market buy order.

        Parameters
        ----------
        symbol : str
            Ticker symbol.
        qty : float
            Number of shares (fractional supported by Alpaca paper).

        Returns
        -------
        bool
            ``True`` if the order was accepted by Alpaca, ``False`` otherwise.
        """
        return self._submit_order(symbol, qty, OrderSide.BUY)

    def sell(self, symbol: str, qty: float) -> bool:
        """
        Submit a market sell order.

        Parameters
        ----------
        symbol : str
            Ticker symbol.
        qty : float
            Number of shares to sell.

        Returns
        -------
        bool
            ``True`` if the order was accepted by Alpaca, ``False`` otherwise.
        """
        return self._submit_order(symbol, qty, OrderSide.SELL)

    def close_position(self, symbol: str) -> bool:
        """Close the entire open position for *symbol* via a market order."""
        position = self.get_position(symbol)
        if position is None:
            logger.warning("close_position: no open position for %s.", symbol)
            return False
        qty = abs(position.qty)
        side = OrderSide.SELL if position.side == "long" else OrderSide.BUY
        return self._submit_order(symbol, qty, side)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _submit_order(self, symbol: str, qty: float, side: OrderSide) -> bool:
        """Internal market-order submission with error handling."""
        try:
            request = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                time_in_force=TimeInForce.DAY,
            )
            order = self._client.submit_order(request)
            logger.info(
                "Order submitted: %s %s %.4f shares → id=%s",
                side.value.upper(),
                symbol,
                qty,
                order.id,
            )
            return True
        except Exception as exc:
            logger.error("Order failed [%s %s %.4f]: %s", side.value, symbol, qty, exc)
            return False
