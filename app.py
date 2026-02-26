"""
app.py
------
Streamlit dashboard for Trendex Paper Universe.

Sections
--------
1. Sidebar – configuration panel (universe size, USD per trade, thresholds,
             model path, start / stop button).
2. Status banner – running indicator, last cycle time, equity, daily P&L.
3. Open Positions table – live snapshot from the engine state.
4. Trade Log table – last 100 entries.
5. Auto-refresh – the page reloads every ``REFRESH_INTERVAL`` seconds when
   the engine is running.

The dashboard communicates with the engine through a single
``EngineState`` object stored in ``st.session_state``.  The engine runs
in a background daemon thread spawned on first start.

Run locally
-----------
    streamlit run app.py
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
import yaml

from engine import TrendexEngine, EngineState

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Trendex Paper Universe",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

REFRESH_INTERVAL = 10  # seconds between dashboard auto-refreshes
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")


# ---------------------------------------------------------------------------
# Session-state bootstrap
# ---------------------------------------------------------------------------

def _load_default_config() -> dict:
    """Load config.yaml without expanding env vars (for display in UI)."""
    try:
        with open(_CONFIG_PATH, "r") as fh:
            return yaml.safe_load(fh)
    except Exception:
        return {}


if "engine_state" not in st.session_state:
    st.session_state.engine_state = EngineState()

if "engine" not in st.session_state:
    st.session_state.engine = None

if "config" not in st.session_state:
    st.session_state.config = _load_default_config()


# ---------------------------------------------------------------------------
# Sidebar – Configuration Panel
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("⚙️ Configuration")
    st.divider()

    cfg = st.session_state.config
    universe_cfg = cfg.get("universe", {})
    risk_cfg = cfg.get("risk", {})
    model_cfg = cfg.get("model", {})

    st.subheader("Universe")
    max_symbols = st.slider(
        "Max Symbols",
        min_value=10,
        max_value=500,
        value=int(universe_cfg.get("max_symbols", 300)),
        step=10,
    )
    top_volume = st.checkbox(
        "Top-volume filter",
        value=bool(universe_cfg.get("top_volume_filter", True)),
    )

    st.subheader("Risk")
    usd_per_trade = st.number_input(
        "USD per trade",
        min_value=10.0,
        max_value=50000.0,
        value=float(risk_cfg.get("usd_per_trade", 500.0)),
        step=50.0,
    )
    max_positions = st.number_input(
        "Max open positions",
        min_value=1,
        max_value=100,
        value=int(risk_cfg.get("max_open_positions", 20)),
        step=1,
    )
    stop_loss_pct = st.slider(
        "Stop Loss %",
        min_value=0.5,
        max_value=10.0,
        value=float(risk_cfg.get("stop_loss_pct", 0.02)) * 100,
        step=0.25,
    )
    take_profit_pct = st.slider(
        "Take Profit %",
        min_value=0.5,
        max_value=20.0,
        value=float(risk_cfg.get("take_profit_pct", 0.04)) * 100,
        step=0.5,
    )

    st.subheader("Model")
    buy_threshold = st.slider(
        "Buy threshold",
        min_value=0.50,
        max_value=0.99,
        value=float(model_cfg.get("buy_threshold", 0.60)),
        step=0.01,
    )
    sell_threshold = st.slider(
        "Sell threshold",
        min_value=0.01,
        max_value=0.50,
        value=float(model_cfg.get("sell_threshold", 0.40)),
        step=0.01,
    )

    st.divider()

    # --- Start / Stop Button ---
    engine: TrendexEngine | None = st.session_state.engine
    state: EngineState = st.session_state.engine_state

    if not state.running:
        if st.button("▶️ Start Engine", use_container_width=True, type="primary"):
            # Apply sidebar settings back to config before starting
            cfg["universe"]["max_symbols"] = max_symbols
            cfg["universe"]["top_volume_filter"] = top_volume
            cfg["risk"]["usd_per_trade"] = usd_per_trade
            cfg["risk"]["max_open_positions"] = max_positions
            cfg["risk"]["stop_loss_pct"] = stop_loss_pct / 100.0
            cfg["risk"]["take_profit_pct"] = take_profit_pct / 100.0
            cfg["model"]["buy_threshold"] = buy_threshold
            cfg["model"]["sell_threshold"] = sell_threshold

            # Write updated config to a temporary file
            import tempfile

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".yaml", delete=False, dir=tempfile.gettempdir()
            ) as tmp:
                yaml.dump(cfg, tmp)
                tmp_path = tmp.name

            new_engine = TrendexEngine(
                config_path=tmp_path,
                state=state,
            )
            new_engine.start()
            st.session_state.engine = new_engine
            st.rerun()
    else:
        if st.button("⏹️ Stop Engine", use_container_width=True, type="secondary"):
            if st.session_state.engine:
                st.session_state.engine.stop()
            st.rerun()

    st.divider()
    st.caption("Trendex Paper Universe v1.0")


# ---------------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------------

state: EngineState = st.session_state.engine_state
snap = state.snapshot()

st.title("📈 Trendex Paper Universe")

# --- Status Banner ---
col1, col2, col3, col4, col5 = st.columns(5)

status_color = "🟢" if snap["running"] else "🔴"
col1.metric("Status", f"{status_color} {'Running' if snap['running'] else 'Stopped'}")
col2.metric("Equity", f"${snap['equity']:,.2f}")
col3.metric(
    "Daily P&L",
    f"${snap['daily_pl']:,.2f}",
    delta=f"{snap['daily_pl_pct']*100:.2f}%",
    delta_color="normal",
)
col4.metric("Open Positions", len(snap["open_positions"]))
col5.metric("Universe Size", snap["universe_size"])

if snap["last_cycle_at"]:
    st.caption(f"Last cycle: {snap['last_cycle_at'].strftime('%Y-%m-%d %H:%M:%S UTC')}")

if snap["error_message"]:
    st.error(f"⚠️ Engine error: {snap['error_message']}")

st.divider()

# --- Open Positions Table ---
st.subheader("📊 Open Positions")
positions = snap["open_positions"]
if positions:
    rows = []
    for sym, pos in positions.items():
        if pos is None:
            continue
        rows.append(
            {
                "Symbol": sym,
                "Side": pos.side.upper(),
                "Qty": pos.qty,
                "Avg Entry": f"${pos.avg_entry_price:.4f}",
                "Current Price": f"${pos.current_price:.4f}",
                "Unrealised P&L": f"${pos.unrealized_pl:.2f}",
                "P&L %": f"{pos.unrealized_plpc * 100:.2f}%",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
else:
    st.info("No open positions.")

st.divider()

# --- Trade Log ---
st.subheader("📋 Trade Log (last 100)")
trade_log = snap["trade_log"]
if trade_log:
    df_log = pd.DataFrame(reversed(trade_log[-100:]))
    df_log.columns = [c.upper() for c in df_log.columns]
    st.dataframe(df_log, use_container_width=True, hide_index=True)
else:
    st.info("No trades executed yet.")

st.divider()

# --- Cycle counter ---
st.caption(f"Cycle count: {snap['cycle_count']}")

# ---------------------------------------------------------------------------
# Auto-refresh when engine is running
# ---------------------------------------------------------------------------

if snap["running"]:
    time.sleep(REFRESH_INTERVAL)
    st.rerun()
