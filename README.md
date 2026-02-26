# Trendex Paper Universe

> **Production-ready multi-stock paper-trading system** powered by Alpaca,
> featuring a real-time Streamlit dashboard, pluggable ML models, and
> comprehensive risk management.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Project Structure](#project-structure)
3. [Setup](#setup)
4. [Configure Alpaca Paper Trading](#configure-alpaca-paper-trading)
5. [How to Run Locally](#how-to-run-locally)
6. [How to Deploy on Hugging Face Spaces](#how-to-deploy-on-hugging-face-spaces)
7. [Plugging in a Custom Model](#plugging-in-a-custom-model)
8. [Configuration Reference](#configuration-reference)

---

## Architecture

```
┌───────────────────────────────────────────────────────┐
│                     app.py  (Streamlit)               │
│  Config Panel │ Status │ Positions │ Trade Log         │
└───────────────────────┬───────────────────────────────┘
                        │  shared EngineState
┌───────────────────────▼───────────────────────────────┐
│                    engine.py                          │
│  1. fetch account & positions                         │
│  2. risk circuit-breaker                              │
│  3. fetch multi-symbol minute bars                    │
│  4. compute features → model signals                  │
│  5. exit pass  (stop-loss / take-profit)              │
│  6. entry pass (BUY signal + risk gate)               │
└──────┬────────────────┬──────────────┬────────────────┘
       │                │              │
┌──────▼──────┐ ┌───────▼──────┐ ┌────▼──────────────┐
│ feeds/      │ │ models/      │ │ risk/             │
│ alpaca_feed │ │ model_adapter│ │ risk_manager      │
└─────────────┘ └──────────────┘ └───────────────────┘
       │
┌──────▼──────┐
│ brokers/    │
│ alpaca_paper│
└─────────────┘
       │
  utils/features.py
  utils/logger.py
```

**Key design decisions**

| Concern | Decision |
|---------|----------|
| Concurrency | Engine runs as a daemon thread; dashboard reads a shared `EngineState` object via an RLock |
| Universe | Up to 300 active, tradable, non-OTC US equities; optionally ranked by recent volume |
| Data | Alpaca Iex minute bars; bulk multi-symbol request per cycle |
| Models | Auto-detected from file extension: `.pkl/.joblib` → sklearn, `.pt` → PyTorch, `.h5` → Keras; falls back to MA-crossover rule if no model is configured |
| Risk | Max positions, USD-per-trade, stop-loss %, take-profit %, daily-loss circuit-breaker |
| Logging | Rotating file (`logs/trendex.log`) + stdout |

---

## Project Structure

```
trendex-paper-universe/
├── app.py                 # Streamlit dashboard
├── engine.py              # Trading engine loop
├── config.yaml            # All settings (keys via env vars)
├── requirements.txt
├── .gitignore
├── README.md
├── models/
│   └── model_adapter.py   # sklearn / torch / keras loader
├── feeds/
│   └── alpaca_feed.py     # Universe discovery + bar data
├── brokers/
│   └── alpaca_paper.py    # Order submission + account info
├── risk/
│   └── risk_manager.py    # Entry/exit/sizing rules
├── utils/
│   ├── features.py        # Technical-indicator computation
│   └── logger.py          # Structured rotating logger
└── data/                  # Runtime output (logs, CSV, etc.)
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/lil-fahad/Trendex-Paper-Universe.git
cd Trendex-Paper-Universe
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Configure Alpaca Paper Trading

1. Create a free account at <https://alpaca.markets> and open a **Paper Trading** account.
2. Generate API keys under **Paper Trading → API Keys**.
3. Export them as environment variables:

```bash
export ALPACA_API_KEY="PKxxxxxxxxxxxxxxxx"
export ALPACA_SECRET_KEY="xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

> The `config.yaml` references `${ALPACA_API_KEY}` and `${ALPACA_SECRET_KEY}`.
> The engine expands these placeholders at startup, so **never hard-code keys**.

---

## How to Run Locally

### Dashboard (recommended)

```bash
streamlit run app.py
```

Open <http://localhost:8501> in your browser.
Use the sidebar to set universe size, risk parameters, and click **▶️ Start Engine**.

### Headless engine (no UI)

```bash
python engine.py
```

Logs are written to `logs/trendex.log` and to stdout.

---

## How to Deploy on Hugging Face Spaces

1. Create a new **Streamlit** Space at <https://huggingface.co/spaces>.
2. Push this repository to the Space:

```bash
git remote add hf https://huggingface.co/spaces/<your-org>/<space-name>
git push hf main
```

3. Add your Alpaca credentials as **Repository Secrets** in the Space settings:

| Secret name       | Value                    |
|-------------------|--------------------------|
| `ALPACA_API_KEY`  | your paper API key       |
| `ALPACA_SECRET_KEY` | your paper secret key  |

Hugging Face injects secrets as environment variables at runtime, so the
engine picks them up automatically.

4. The Space will run `streamlit run app.py` automatically (default Streamlit command).

---

## Plugging in a Custom Model

Set the `model.path` key in `config.yaml` (or override via the dashboard) to the path of your trained model file:

| Framework | File extension | Expected output |
|-----------|---------------|-----------------|
| scikit-learn | `.pkl` or `.joblib` | `predict_proba` → probability, or `predict` → -1/0/1 |
| PyTorch | `.pt` | single sigmoid output OR 3-class softmax `[sell, hold, buy]` |
| Keras | `.h5` | same convention as PyTorch |

Leave `model.path` empty to use the built-in **MA crossover + RSI** rule-based signal.

---

## Configuration Reference

All settings live in `config.yaml`:

```yaml
alpaca:
  api_key: "${ALPACA_API_KEY}"       # loaded from environment
  secret_key: "${ALPACA_SECRET_KEY}" # loaded from environment
  base_url: "https://paper-api.alpaca.markets"

universe:
  max_symbols: 300        # cap on number of symbols
  top_volume_filter: true # sort by recent volume before capping
  exclude_otc: true
  min_price: 1.0          # USD minimum share price

data:
  timeframe: "1Min"
  lookback_bars: 60       # bars fetched per symbol per cycle

model:
  path: ""                # path to model file; empty = rule-based
  buy_threshold: 0.6
  sell_threshold: 0.4

risk:
  max_open_positions: 20
  usd_per_trade: 500.0
  stop_loss_pct: 0.02     # 2%
  take_profit_pct: 0.04   # 4%
  max_daily_loss_pct: 0.05 # 5% daily loss halt

engine:
  loop_interval_seconds: 60
  log_level: "INFO"
```

---

## License

MIT
